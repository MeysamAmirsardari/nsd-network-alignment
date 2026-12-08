"""
S8: artifact-token detection for the three ViTs, and the H3 attention entropy.
All settings follow spec.yaml.

Part A - diagnostics on the 1,000 shared images (GPU, then CPU)
  extract_norms_and_attention()  per-patch L2 norms at every S4 layer of each ViT;
                                 for CLIP also the CLS->patch attention at the H3 layer.
  finalize()                     norm histograms, k x median threshold per model and
                                 layer, keep-masks in S4's `patch_keep_masks` format
                                 (1,000 rows, shared-id order, same as S4's features),
                                 summary table, example figure, and the fixed numeric
                                 threshold used for H3 (s8_h3_threshold.json).

Part B - H3 on every image each subject saw (spec h3.images: all_seen)
  NsdStimuli + extract_h3_attention()  CLIP CLS->patch attention (mean over heads) at
                                 spec h3.layer, plus the norms used to flag artifacts,
                                 saved in resumable chunks.
  h3_entropy_table()             per-image entropy / log(196), with and without
                                 artifact removal (spec h3.artifact_removal).

Artifact tokens for the attention at block L are flagged from the norms of block L-1's
output: those tokens are the keys block L attends to.

Requires s4_extract.py and spec.yaml in the working folder, so S8 uses exactly the same
checkpoints, preprocessing and hook points as S4.
"""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from s4_extract import (
    get_layer_module_paths,
    get_module_by_name,
    load_model_and_transform,
    load_spec,
)

VIT_KEYS = ("clip_vitb16", "deit3_vitb16", "dinov2_vitb14")


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def load_shared1000(drive_dir, spec_path="spec.yaml", n_images=1000):
    """Image paths in shared-id order (1..n), found the same way s4_extract.py does.

    Returns (paths, ids) where ids is a DataFrame with shared_id and, if the CSV in
    spec paths.images exists, its id columns (e.g. nsd_id, coco_id).
    """
    spec = load_spec(spec_path)
    drive = Path(drive_dir)
    sids = np.arange(1, n_images + 1)
    paths = [drive / spec["features"]["images"] / f"{sid:04d}.png" for sid in sids]
    if not paths[0].exists():
        paths = [drive / spec["paths"]["stimuli"].format(shared_id=sid) for sid in sids]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")

    ids = pd.DataFrame({"shared_id": sids})
    csv = drive / spec["paths"]["images"]
    if csv.exists():
        meta = pd.read_csv(csv)
        id_cols = [c for c in meta.columns if c.lower() in ("nsd_id", "nsdid", "coco_id", "cocoid", "in_set", "half")]
        if "shared_id" in meta.columns:
            ids = ids.merge(meta[["shared_id"] + id_cols], on="shared_id", how="left")
        elif len(meta) == n_images:
            ids = pd.concat([ids, meta[id_cols].reset_index(drop=True)], axis=1)
        else:
            print(f"{csv.name}: no shared_id column and {len(meta)} rows; storing shared_id only")
    print(f"Found {len(paths)} images; ids: {list(ids.columns)}")
    return paths, ids


class NsdStimuli:
    """Images from NSD's nsd_stimuli.hdf5 for a list of 0-based nsd ids, readable by slice.

    The ids are sorted (h5py reads increasing indices fastest); use `.ids` for the row order.
    """

    def __init__(self, hdf5_path, nsd_ids, dataset="imgBrick"):
        self.path, self.dataset = str(hdf5_path), dataset
        self.nsd_ids = np.unique(np.asarray(nsd_ids, dtype=np.int64))
        self._f = None
        with h5py.File(self.path, "r") as f:
            n, *shape = f[dataset].shape
        if self.nsd_ids.min() < 0 or self.nsd_ids.max() >= n:
            raise ValueError(f"nsd ids must be 0-based and < {n}")
        print(f"{len(self.nsd_ids)} images from {Path(self.path).name} [{dataset}], image shape {shape}")

    @property
    def ids(self):
        return pd.DataFrame({"nsd_id": self.nsd_ids})

    def __len__(self):
        return len(self.nsd_ids)

    def __getitem__(self, idx):
        if self._f is None:
            self._f = h5py.File(self.path, "r")
        rows = self.nsd_ids[idx]
        if np.ndim(rows) == 0:
            return self._f[self.dataset][int(rows)]
        return self._f[self.dataset][rows.tolist()]


def to_pil(item):
    """A file path or an (H, W, 3) array -> RGB PIL image."""
    if isinstance(item, (str, Path)):
        return Image.open(item).convert("RGB")
    a = np.asarray(item)
    if a.dtype != np.uint8:
        if a.max() <= 1.0:
            a = a * 255.0
        a = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(a)


def _write_ids(f, ids):
    for col in ids.columns:
        f.create_dataset(f"ids/{col}", data=ids[col].to_numpy())


def _read_ids(f):
    ids = pd.DataFrame({c: f[f"ids/{c}"][:] for c in f["ids"]})
    for c in ids.columns:  # h5py returns stored strings as bytes
        if ids[c].dtype == object:
            ids[c] = ids[c].map(lambda v: v.decode() if isinstance(v, bytes) else v)
    return ids


def to_btd(act, batch_size):
    """Return activations as (batch, tokens, dim); OpenCLIP may use (tokens, batch, dim)."""
    if isinstance(act, tuple):
        act = act[0]
    if act.shape[0] != batch_size and act.shape[1] == batch_size:
        act = act.permute(1, 0, 2)
    return act


def num_prefix_tokens(model, source):
    """CLS (+ register) tokens that come before the patch tokens."""
    if source == "open_clip":
        return 1
    return int(getattr(model, "num_prefix_tokens", 1))


# --------------------------------------------------------------------------- #
# CLIP attention: recompute softmax(qk^T / sqrt(d)) from the block's LN output
# --------------------------------------------------------------------------- #
class ClipAttnCapture:
    """Captures the attention probabilities of one OpenCLIP ResidualAttentionBlock.

    Two OpenCLIP layouts are handled:
      * newer versions: a custom `Attention` module. Its fused SDPA kernel is switched
        off for this block so the explicit softmax runs, and the probabilities are
        read from the input to `attn_drop` (an identity in eval mode).
      * older versions: `nn.MultiheadAttention`, called with need_weights=False. The
        weights are recomputed from ln_1's output and the in_proj weights, and on the
        first batch the recomputed attention output is checked against the real one.
    """

    def __init__(self, block):
        self.block = block
        self.ln_out = None
        self.attn_out = None
        self.drop_probs = None
        attn = block.attn
        if isinstance(attn, torch.nn.MultiheadAttention):
            self.mode = "mha"
            self.handles = [
                block.ln_1.register_forward_hook(self._save_ln),
                attn.register_forward_hook(self._save_attn),
            ]
        elif hasattr(attn, "attn_drop") and hasattr(attn, "use_sdpa"):
            if getattr(attn, "logit_scale", None) is not None:
                raise NotImplementedError("Scaled-cosine attention is not supported")
            self.mode = "eager"
            attn.use_sdpa = False
            self.handles = [attn.attn_drop.register_forward_hook(self._save_drop)]
        else:
            raise TypeError(f"Unrecognised attention module: {type(attn).__name__}")
        print(f"CLIP attention capture mode: {self.mode}")

    def _save_ln(self, _m, _i, out):
        self.ln_out = out.detach()

    def _save_attn(self, _m, _i, out):
        self.attn_out = (out[0] if isinstance(out, tuple) else out).detach()

    def _save_drop(self, _m, inp, _out):
        self.drop_probs = inp[0].detach()  # (B, H, T, T), already softmaxed

    def probs(self, batch_size, check=False):
        if self.mode == "eager":
            p = self.drop_probs
            if p is None or p.shape[0] != batch_size:
                raise RuntimeError("Attention probabilities were not captured for this batch")
            if check:
                row_sums = p.sum(-1)
                err = (row_sums - 1).abs().max().item()
                if err > 1e-3:
                    raise RuntimeError(f"Captured attention rows do not sum to 1 (max err {err:.2e})")
                print(f"Attention capture check passed (rows sum to 1, max err {err:.1e})")
            self.drop_probs = None
            return p
        mha = self.block.attn
        x = to_btd(self.ln_out, batch_size)  # (B, T, D)
        B, T, D = x.shape
        H = mha.num_heads
        d = D // H
        q, k, v = F.linear(x, mha.in_proj_weight, mha.in_proj_bias).chunk(3, dim=-1)
        q = q.view(B, T, H, d).transpose(1, 2)
        k = k.view(B, T, H, d).transpose(1, 2)
        v = v.view(B, T, H, d).transpose(1, 2)
        p = torch.softmax(q @ k.transpose(-2, -1) / d**0.5, dim=-1)  # (B, H, T, T)
        if check:
            out = mha.out_proj((p @ v).transpose(1, 2).reshape(B, T, D))
            ref = to_btd(self.attn_out, batch_size)
            err = (out - ref).abs().max().item()
            if err > 1e-3:
                raise RuntimeError(f"Recomputed attention does not match the model (max err {err:.2e})")
            print(f"Attention recomputation check passed (max err {err:.1e})")
        return p

    def remove(self):
        for h in self.handles:
            h.remove()


# --------------------------------------------------------------------------- #
# Pass 1 (GPU): norms and attention
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_norms_and_attention(
    model_key,
    images,
    ids,
    spec_path="spec.yaml",
    out_dir="artifact_tokens",
    attn_layer="auto",
    batch_size=32,
    device=None,
):
    """Save per-patch norms for every S4 layer (and CLS attention for `attn_layer`).

    images: list of paths or an array, in the same row order as `ids` (a DataFrame).
    attn_layer: "auto" = spec h3.layer for clip_vitb16 and no attention for other models.

    Output: <out_dir>/s8_norms_<model_key>.h5
    """
    spec = load_spec(spec_path)
    cfg = spec["models"][model_key]
    if cfg["arch"] != "vit":
        raise ValueError(f"{model_key} is not a ViT")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, transform = load_model_and_transform(
        cfg, input_size=spec["features"]["input_size"], device=device
    )
    source = cfg["load"]["source"]
    n_pre = num_prefix_tokens(model, source)
    layer_paths = get_layer_module_paths(model_key, cfg)

    cache, handles = {}, []
    for name, path in layer_paths.items():
        mod = get_module_by_name(model, path)

        def hook(_m, _i, out, name=name):
            cache[name] = out[0] if isinstance(out, tuple) else out

        handles.append(mod.register_forward_hook(hook))

    if attn_layer == "auto":
        attn_layer = h3_settings(spec_path) if model_key == "clip_vitb16" else None
    attn_cap = None
    if attn_layer is not None:
        if source != "open_clip":
            raise NotImplementedError("Attention capture is written for the OpenCLIP ViT only")
        attn_cap = ClipAttnCapture(get_module_by_name(model, layer_paths[f"blocks.{attn_layer}"]))

    norms = {name: [] for name in layer_paths}
    cls_attn = []
    for start in tqdm(range(0, len(images), batch_size), desc=f"S8 {model_key}"):
        x = torch.stack(
            [transform(to_pil(a)) for a in images[start : start + batch_size]]
        ).to(device)
        B = x.shape[0]
        cache.clear()
        if source == "open_clip":
            model.encode_image(x)
        else:
            model(x)
        for name, act in cache.items():
            patches = to_btd(act, B)[:, n_pre:, :]
            norms[name].append(patches.norm(dim=-1).float().cpu().numpy())
        if attn_cap is not None:
            p = attn_cap.probs(B, check=(start == 0))
            # CLS row, patch columns only; still normalised over all tokens.
            cls_attn.append(p[:, :, 0, n_pre:].float().cpu().numpy())

    for h in handles:
        h.remove()
    if attn_cap is not None:
        attn_cap.remove()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"s8_norms_{model_key}.h5"
    n_patches = norms[next(iter(norms))][0].shape[1]
    with h5py.File(out_path, "w") as f:
        f.attrs["model"] = model_key
        f.attrs["n_prefix_tokens"] = n_pre
        f.attrs["n_patches"] = n_patches
        f.attrs["grid"] = int(round(n_patches**0.5))
        _write_ids(f, ids)
        for name, chunks in norms.items():
            f.create_dataset(f"norms/{name}", data=np.concatenate(chunks), dtype="float32")
        if cls_attn:
            ds = f.create_dataset(
                f"attention/blocks.{attn_layer}", data=np.concatenate(cls_attn), dtype="float32"
            )
            ds.attrs["shape"] = "(images, heads, patches)"
            ds.attrs["note"] = "CLS->patch softmax weights over all tokens; not renormalised"
    print(f"Saved {out_path}  (prefix tokens: {n_pre}, patches: {n_patches})")
    return out_path


# --------------------------------------------------------------------------- #
# Pass 2 (CPU): thresholds, masks, diagnostics
# --------------------------------------------------------------------------- #
def load_norms(path):
    with h5py.File(path, "r") as f:
        ids = _read_ids(f)
        norms = {k: f[f"norms/{k}"][:] for k in f["norms"]}
        attrs = dict(f.attrs)
        attn = {k: f[f"attention/{k}"][:] for k in f["attention"]} if "attention" in f else {}
    norms = dict(sorted(norms.items(), key=lambda kv: int(kv[0].split(".")[-1])))
    return ids, norms, attn, attrs


def make_keep_masks(norms, k=4.0):
    """keep = norm <= k * median(norm of all patches in that layer). True = keep."""
    masks, rows = {}, []
    for layer, nrm in norms.items():
        med = float(np.median(nrm))
        thr = k * med
        keep = nrm <= thr
        masks[layer] = keep
        flagged = ~keep
        rows.append(
            dict(
                layer=layer,
                median_norm=med,
                threshold=thr,
                max_norm=float(nrm.max()),
                max_over_median=float(nrm.max() / med),
                frac_tokens_flagged=float(flagged.mean()),
                mean_flagged_per_image=float(flagged.sum(1).mean()),
                frac_images_with_any=float(flagged.any(1).mean()),
            )
        )
    return masks, pd.DataFrame(rows)


def save_keep_masks(path, ids, masks, k, model_key):
    with h5py.File(path, "w") as f:
        f.attrs["model"] = model_key
        f.attrs["rule"] = f"keep = norm <= {k} x median(layer norms)"
        _write_ids(f, ids)
        for layer, keep in masks.items():
            f.create_dataset(f"keep/{layer}", data=keep, dtype="bool")


def load_keep_masks_for_s4(path):
    """Dict {'blocks.i': bool (images, patches)} for S4's `patch_keep_masks` argument."""
    with h5py.File(path, "r") as f:
        return {k: f[f"keep/{k}"][:] for k in f["keep"]}


def plot_norm_histograms(norms, model_key, out_png, k=None):
    """One small panel per layer: patch-norm histogram (log counts) + threshold line."""
    import matplotlib.pyplot as plt

    layers = list(norms)
    ncols = 4
    nrows = int(np.ceil(len(layers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.6 * nrows), squeeze=False)
    for ax, layer in zip(axes.flat, layers):
        v = norms[layer].ravel()
        ax.hist(v, bins=120, log=True, color="#3a6ea5", edgecolor="none")
        if k is not None:
            thr = k * np.median(v)
            ax.axvline(thr, color="#333333", ls="--", lw=1)
            ax.text(thr, ax.get_ylim()[1], f"{k:g}x median ", ha="right", va="top", fontsize=7, color="#333333")
        ax.set_title(layer, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes.flat[len(layers):]:
        ax.axis("off")
    fig.suptitle(f"{model_key}: patch-token L2 norms per layer (count, log scale)", fontsize=10)
    fig.supxlabel("token norm", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_examples(images, idx, norms_layer, cls_attn, keep, grid, out_png, title=""):
    """Rows = images; columns = image, norm map, attention (raw), attention (artifacts removed)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(idx), 4, figsize=(10, 2.6 * len(idx)), squeeze=False)
    for r, i in enumerate(idx):
        raw = cls_attn[i].mean(0)
        clean = raw * keep[i]
        panels = [
            (to_pil(images[i]), None, "image"),
            (norms_layer[i].reshape(grid, grid), "Blues", "token norm"),
            ((raw / raw.sum()).reshape(grid, grid), "Blues", "CLS attention, raw"),
            ((clean / clean.sum()).reshape(grid, grid), "Blues", "CLS attention, artifacts removed"),
        ]
        for c, (img, cmap, name) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(name, fontsize=8)
            if c == 1:
                rows, cols = np.where(~keep[i].reshape(grid, grid))
                ax.scatter(cols, rows, s=12, facecolors="none", edgecolors="#111111", lw=0.8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))  # keep the title clear of the column headers
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Entropy
# --------------------------------------------------------------------------- #
def h3_settings(spec_path="spec.yaml"):
    h3 = load_spec(spec_path)["h3"]
    if h3.get("model", "clip_vitb16") != "clip_vitb16":
        raise ValueError("S8's attention capture is written for clip_vitb16")
    return int(h3["layer"])


def entropy_mean_heads(attn, keep=None, eps=1e-12):
    """Shannon entropy (nats) of CLS->patch attention, one value per image.

    attn: (images, patches), already averaged over heads (spec h3.attention), or
          (images, heads, patches), which is averaged here.
    keep: (images, patches) bool; False tokens are dropped and the rest renormalised.
    Returns (entropy, n_patches_used).
    """
    a = np.asarray(attn, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(axis=1)
    if keep is not None:
        a = a * keep
        n_used = keep.sum(1)
    else:
        n_used = np.full(len(a), a.shape[1])
    a = a / a.sum(axis=1, keepdims=True)
    return -(a * np.log(a + eps)).sum(1), n_used


def entropy_columns(attn, keep, n_patches):
    """Columns for the H3 table; main ones follow spec h3.entropy (divide by log(n_patches))."""
    h_raw, _ = entropy_mean_heads(attn)
    h_cln, n_kept = entropy_mean_heads(attn, keep)
    return dict(
        n_artifact_tokens=n_patches - n_kept,
        entropy_raw=h_raw / np.log(n_patches),           # main: artifact_removal = false
        entropy_clean=h_cln / np.log(n_patches),         # main: artifact_removal = true
        entropy_clean_by_kept=h_cln / np.log(n_kept),    # extra: max entropy after removal is log(n_kept)
        entropy_raw_nats=h_raw,
        entropy_clean_nats=h_cln,
    )


# --------------------------------------------------------------------------- #
# Part A driver (CPU)
# --------------------------------------------------------------------------- #
def k_dir(out_dir, k):
    """Folder for everything that depends on K, e.g. artifact_tokens/k4/ or artifact_tokens/k2.5/."""
    return Path(out_dir) / f"k{float(k):g}"


def finalize(out_dir="artifact_tokens", k=4.0, spec_path="spec.yaml", images=None, n_examples=8, seed=0):
    """Histograms, masks, summary table, H3 threshold, example figure, shared-image entropy.

    Reads the K-independent norms from <out_dir>/ and writes everything that depends on K to
    <out_dir>/k<K>/, so runs with different K sit side by side and never overwrite each other.
    """
    out_dir = Path(out_dir)
    kdir = k_dir(out_dir, k)
    kdir.mkdir(parents=True, exist_ok=True)
    layer = h3_settings(spec_path)
    mask_layer = f"blocks.{layer - 1}"
    summaries = []
    for model_key in VIT_KEYS:
        path = out_dir / f"s8_norms_{model_key}.h5"
        if not path.exists():
            print(f"skip {model_key}: {path} not found")
            continue
        ids, norms, attn, attrs = load_norms(path)
        plot_norm_histograms(norms, model_key, kdir / f"s8_hist_{model_key}.png", k=k)
        masks, summary = make_keep_masks(norms, k=k)
        save_keep_masks(kdir / f"s8_masks_{model_key}_k{k:g}.h5", ids, masks, k, model_key)
        summaries.append(summary.assign(model=model_key))

        if model_key != "clip_vitb16":
            continue
        thr = float(summary.set_index("layer").loc[mask_layer, "threshold"])
        pd.Series(dict(model=model_key, attn_layer=layer, mask_layer=mask_layer, k=k, threshold=thr,
                       rule=f"artifact if norm > {k} x median norm of {mask_layer} on the 1,000 shared images")
                  ).to_json(kdir / "s8_h3_threshold.json", indent=2)
        key = f"blocks.{layer}"
        if key in attn:
            n_patches = int(attrs["n_patches"])
            ent = ids.assign(**entropy_columns(attn[key], masks[mask_layer], n_patches))
            ent.to_csv(kdir / f"s8_entropy_shared1000_layer{layer}_k{k:g}.csv", index=False)
            if images is not None:
                idx = np.random.default_rng(seed).choice(len(ids), n_examples, replace=False)
                plot_examples(
                    images, idx, norms[mask_layer], attn[key], masks[mask_layer],
                    int(attrs["grid"]), kdir / f"s8_examples_{model_key}.png",
                    title=f"{model_key}: block {layer} attention; circles = artifact tokens in {mask_layer}",
                )
        else:
            print(f"No attention for {key} in {path.name}; rerun CLIP with attn_layer={layer} for the example figure")

    summary = pd.concat(summaries, ignore_index=True)
    cols = ["model", "layer"] + [c for c in summary.columns if c not in ("model", "layer")]
    summary[cols].to_csv(kdir / f"s8_summary_k{k:g}.csv", index=False)
    print(f"K = {k:g}: outputs in {kdir}")
    return summary[cols]


# --------------------------------------------------------------------------- #
# Part B: H3 on all images each subject saw
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_h3_attention(
    images,
    spec_path="spec.yaml",
    out_dir="artifact_tokens",
    chunk_size=5000,
    batch_size=64,
    device=None,
):
    """CLIP CLS->patch attention (mean over heads) at spec h3.layer, plus block L-1 norms.

    images: an NsdStimuli (or anything sliceable with an `.ids` DataFrame).
    Writes <out_dir>/h3_chunks/part_XXX.h5; finished chunks are skipped on rerun, so a
    dropped Colab session can simply be restarted.
    """
    spec = load_spec(spec_path)
    layer = h3_settings(spec_path)
    cfg = spec["models"]["clip_vitb16"]
    chunk_dir = Path(out_dir) / "h3_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ids = images.ids
    starts = list(range(0, len(images), chunk_size))
    todo = [c for c, s0 in enumerate(starts) if not (chunk_dir / f"part_{c:03d}.h5").exists()]
    print(f"{len(images)} images in {len(starts)} chunks; {len(todo)} to do")
    if not todo:
        return chunk_dir

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, transform = load_model_and_transform(cfg, input_size=spec["features"]["input_size"], device=device)
    paths = get_layer_module_paths("clip_vitb16", cfg)
    mask_mod = get_module_by_name(model, paths[f"blocks.{layer - 1}"])
    cache = {}
    handle = mask_mod.register_forward_hook(lambda _m, _i, out: cache.__setitem__("x", out))
    attn_cap = ClipAttnCapture(get_module_by_name(model, paths[f"blocks.{layer}"]))
    n_pre = num_prefix_tokens(model, "open_clip")

    first = True
    for c in todo:
        s0, s1 = starts[c], min(starts[c] + chunk_size, len(images))
        norms, attn = [], []
        for b0 in tqdm(range(s0, s1, batch_size), desc=f"H3 chunk {c + 1}/{len(starts)}"):
            batch = images[b0 : min(b0 + batch_size, s1)]
            x = torch.stack([transform(to_pil(a)) for a in batch]).to(device)
            B = x.shape[0]
            model.encode_image(x)
            norms.append(to_btd(cache["x"], B)[:, n_pre:, :].norm(dim=-1).float().cpu().numpy())
            p = attn_cap.probs(B, check=first)
            first = False
            attn.append(p[:, :, 0, n_pre:].mean(dim=1).float().cpu().numpy())
        tmp = chunk_dir / f"part_{c:03d}.h5.tmp"
        with h5py.File(tmp, "w") as f:
            f.attrs["attn_layer"] = layer
            f.attrs["mask_layer"] = f"blocks.{layer - 1}"
            _write_ids(f, ids.iloc[s0:s1])
            f.create_dataset("norms", data=np.concatenate(norms), dtype="float32")
            f.create_dataset("cls_attn_mean_heads", data=np.concatenate(attn), dtype="float32")
        tmp.rename(chunk_dir / f"part_{c:03d}.h5")

    handle.remove()
    attn_cap.remove()
    return chunk_dir


def h3_entropy_table(out_dir="artifact_tokens", k=None, threshold=None):
    """Combine the H3 chunks into one table (one row per nsd_id).

    k: which finalize() run to use; reads <out_dir>/k<K>/s8_h3_threshold.json (K x median on
       the 1,000 shared images) and writes the table to the same folder. If omitted and only
       one K folder exists, that one is used.
    threshold: a fixed norm threshold instead; the table goes to <out_dir>/threshold<value>/.
    """
    out_dir = Path(out_dir)
    if threshold is not None:
        layer, tag = None, f"threshold{float(threshold):g}"
        dest = out_dir / tag
    else:
        if k is None:
            found = sorted(p.parent.name for p in out_dir.glob("k*/s8_h3_threshold.json"))
            if len(found) != 1:
                raise ValueError(f"Pass k=...; threshold files found for: {found or 'none (run finalize first)'}")
            dest = out_dir / found[0]
        else:
            dest = k_dir(out_dir, k)
        info = pd.read_json(dest / "s8_h3_threshold.json", typ="series")
        threshold, layer = float(info["threshold"]), int(info["attn_layer"])
        tag = f"k{float(info['k']):g}"
    dest.mkdir(parents=True, exist_ok=True)
    parts = sorted((out_dir / "h3_chunks").glob("part_*.h5"))
    if not parts:
        raise FileNotFoundError("No H3 chunks; run extract_h3_attention first")
    tables = []
    for part in parts:
        with h5py.File(part, "r") as f:
            ids = _read_ids(f)
            norms = f["norms"][:]
            attn = f["cls_attn_mean_heads"][:]
            chunk_layer = int(f.attrs["attn_layer"])
        if layer is not None and chunk_layer != layer:
            raise ValueError(f"{part.name} is layer {chunk_layer}, threshold file is layer {layer}")
        keep = norms <= threshold
        tables.append(ids.assign(**entropy_columns(attn, keep, attn.shape[1])))
    table = pd.concat(tables, ignore_index=True)
    out = dest / f"s8_h3_entropy_layer{chunk_layer}_{tag}.csv"
    table.to_csv(out, index=False)
    print(f"Saved {out}: {len(table)} images")
    print(table.drop(columns=[c for c in table.columns if c.endswith("_id")]).describe().T[["mean", "std", "min", "max"]])
    return table
