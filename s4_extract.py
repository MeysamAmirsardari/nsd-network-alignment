from pathlib import Path
import h5py
import numpy as np
import open_clip
from PIL import Image
from sklearn.random_projection import SparseRandomProjection
import timm
import torch
from torchvision import transforms
from tqdm import tqdm
import yaml


def load_spec(spec_path="spec.yaml"):
    with open(spec_path, "r") as f:
        return yaml.safe_load(f)


def build_transform(mean, std, input_size=224):
    # Spec: 425 px -> 224 px, bilinear, no crop, checkpoint-specific mean/std
    return transforms.Compose([
        transforms.Resize(
            (input_size, input_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def load_model_and_transform(model_cfg, input_size=224, device="cpu"):
    load_info = model_cfg["load"]
    source = load_info["source"]

    if source == "timm":
        if model_cfg["arch"] == "vit":
            model = timm.create_model(
                load_info["name"],
                pretrained=True,
                img_size=input_size,
                dynamic_img_size=True,
            )
        else:
            model = timm.create_model(load_info["name"], pretrained=True)
        data_cfg = timm.data.resolve_model_data_config(model)
        mean, std = data_cfg["mean"], data_cfg["std"]
    elif source == "open_clip":
        model, _, preprocess = open_clip.create_model_and_transforms(
            load_info["name"], pretrained=load_info["pretrained"]
        )
        norm = [t for t in preprocess.transforms if isinstance(t, transforms.Normalize)][0]
        mean, std = norm.mean, norm.std
    else:
        raise ValueError(f"Unknown model source: {source}")

    model.eval().to(device)
    transform = build_transform(mean, std, input_size=input_size)
    return model, transform

def get_module_by_name(model, name):
    module = model
    for part in name.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def get_layer_module_paths(model_key, model_cfg):
    layers = model_cfg["layers"]
    if model_key == "clip_vitb16":
        return {f"blocks.{i}": f"visual.transformer.resblocks.{i}" for i in layers}
    elif model_key in ("deit3_vitb16", "dinov2_vitb14"):
        return {f"blocks.{i}": f"blocks.{i}" for i in layers}
    elif model_key == "clip_convnext_base":
        return {layer: f"visual.trunk.{layer}" for layer in layers}
    else:  # resnet50, convnext_base
        return {layer: layer for layer in layers}


def maybe_project(features, max_dim=5080, seed=1234):
    if features.shape[1] <= max_dim:
        return features.astype(np.float32)
    proj = SparseRandomProjection(n_components=max_dim, random_state=seed)
    return proj.fit_transform(features).astype(np.float32)


@torch.no_grad()
def extract_model_features(
    model_key,
    spec_path="spec.yaml",
    drive_dir="./drive",
    batch_size=32,
    device=None,
    patch_keep_masks=None,  # Optional dict {layer_name: bool array (1000, N_patches)} from S8
):
    spec = load_spec(spec_path)
    model_cfg = spec["models"][model_key]
    feat_cfg = spec["features"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    model, transform = load_model_and_transform(
        model_cfg, input_size=feat_cfg["input_size"], device=device
    )
    layer_paths = get_layer_module_paths(model_key, model_cfg)
    arch = model_cfg["arch"]

    # Register forward hooks
    batch_cache = {}
    hooks = []
    for clean_name, mod_path in layer_paths.items():
        mod = get_module_by_name(model, mod_path)

        def make_hook(name):
            def hook(_module, _inp, out):
                # OpenCLIP ViT resblocks may output (seq, batch, dim) if batch_first=False
                if isinstance(out, tuple):
                    out = out[0]
                batch_cache[name] = out.detach()
            return hook

        hooks.append(mod.register_forward_hook(make_hook(clean_name)))

    # Load images in exact shared_id order 1..1000
    drive_path = Path(drive_dir)
    img_paths = [drive_path / feat_cfg["images"] / f"{sid:04d}.png" for sid in range(1, 1001)]
    # Fallback if spec paths.stimuli is used:
    if not img_paths[0].exists():
        img_paths = [
            drive_path / spec["paths"]["stimuli"].format(shared_id=sid)
            for sid in range(1, 1001)
        ]

    # Storage buffers
    if arch == "cnn":
        buffers = {name: {"global_average": []} for name in layer_paths}
    else:
        buffers = {name: {"cls": [], "patch_mean": []} for name in layer_paths}

    for start in tqdm(range(0, len(img_paths), batch_size), desc=f"Extracting {model_key}"):
        batch_imgs = [
            transform(Image.open(p).convert("RGB"))
            for p in img_paths[start : start + batch_size]
        ]
        x = torch.stack(batch_imgs).to(device)
        batch_cache.clear()

        if model_cfg["load"]["source"] == "open_clip":
            model.encode_image(x)
        else:
            model(x)

        for name, act in batch_cache.items():
            if arch == "cnn":
                # (B, C, H, W) -> global average pool -> (B, C)
                pooled = act.mean(dim=(-2, -1)).cpu().numpy()
                buffers[name]["global_average"].append(pooled)
            else:
                # Ensure (B, Tokens, D) — OpenCLIP ViTs often use (Tokens, B, D)
                if act.shape[0] != x.shape[0] and act.shape[1] == x.shape[0]:
                    act = act.permute(1, 0, 2)

                cls_tok = act[:, 0, :].cpu().numpy()
                patches = act[:, 1:, :].cpu().numpy()  # (B, N_patches, D)

                if patch_keep_masks is not None and name in patch_keep_masks:
                    mask = patch_keep_masks[name][start : start + x.shape[0]]  # (B, N_patches)
                    # Masked mean over non-artifact patch tokens
                    mask_f = mask[..., None].astype(np.float32)
                    patch_mean = (patches * mask_f).sum(axis=1) / np.clip(mask_f.sum(axis=1), 1, None)
                else:
                    patch_mean = patches.mean(axis=1)

                buffers[name]["cls"].append(cls_tok)
                buffers[name]["patch_mean"].append(patch_mean)

    for h in hooks:
        h.remove()

    # Concatenate, apply optional sparse random projection, and write HDF5
    out_path = drive_path / spec["paths"]["features"].format(model=model_key)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_dim = feat_cfg["projection"]["n_components"]
    seed = feat_cfg["projection"]["seed"]

    with h5py.File(out_path, "w") as h5f:
        h5f.attrs["model"] = model_key
        h5f.attrs["arch"] = arch
        for layer_name, pool_dict in buffers.items():
            grp = h5f.create_group(layer_name)
            for pool_name, chunks in pool_dict.items():
                arr = np.concatenate(chunks, axis=0)  # (1000, D)
                arr = maybe_project(arr, max_dim=max_dim, seed=seed)
                grp.create_dataset(pool_name, data=arr, dtype="float32")

    print(f"Saved {out_path}")
    return out_path