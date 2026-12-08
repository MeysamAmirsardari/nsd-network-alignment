from pathlib import Path
import urllib.request
import zipfile
import boto3
from botocore import UNSIGNED
from botocore.config import Config
import numpy as np
import pandas as pd
from pycocotools.coco import COCO
import scipy.io as sio
from tqdm import tqdm
import yaml


NSD_S3_BUCKET = "natural-scenes-dataset"
COCO_ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def load_spec(spec_path="spec.yaml"):
    with open(spec_path, "r") as f:
        return yaml.safe_load(f)


def ensure_raw_metadata(raw_dir):
    """Download NSD metadata and COCO 2017 instance annotations if missing."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    s3_files = {
        "nsddata/experiments/nsd/nsd_stim_info_merged.csv": raw_dir / "nsd_stim_info_merged.csv",
        "nsddata/experiments/nsd/nsd_expdesign.mat": raw_dir / "nsd_expdesign.mat",
    }
    for s3_key, local_path in s3_files.items():
        if not local_path.exists():
            print(f"Downloading {local_path.name}...")
            s3.download_file(NSD_S3_BUCKET, s3_key, str(local_path))

    ann_dir = raw_dir / "annotations"
    coco_zip = raw_dir / "annotations_trainval2017.zip"
    if not (ann_dir / "instances_train2017.json").exists():
        if not coco_zip.exists():
            print("Downloading COCO 2017 annotations (~241 MB)...")
            urllib.request.urlretrieve(COCO_ANNOTATIONS_URL, coco_zip)
        print("Extracting COCO annotations...")
        with zipfile.ZipFile(coco_zip, "r") as zf:
            zf.extractall(raw_dir)

    return (
        raw_dir / "nsd_stim_info_merged.csv",
        raw_dir / "nsd_expdesign.mat",
        ann_dir / "instances_train2017.json",
        ann_dir / "instances_val2017.json",
    )


def verify_against_shared1000(cov_df, shared_csv_path):
    """Verify exact 1,000/1,000 (nsd_id, coco_id) alignment with shared1000.csv."""
    shared_csv_path = Path(shared_csv_path)
    if not shared_csv_path.exists():
        print(f"Skipping shared1000 verification ({shared_csv_path} not found).")
        return

    shared = pd.read_csv(shared_csv_path)
    merged = shared[["shared_id", "nsd_id", "coco_id"]].merge(
        cov_df, on=["nsd_id", "coco_id"], how="inner"
    )
    assert len(merged) == len(shared), (
        f"Alignment mismatch: expected {len(shared)} matches with {shared_csv_path.name}, "
        f"got {len(merged)}."
    )
    print(f"Verified {len(merged)}/{len(shared)} shared images match cleanly.")


def build_coco_covariates(
    drive_dir="./data",
    spec_path="spec.yaml",
    raw_subdir="coco_raw",
    out_filename="coco_covariates.csv",
):
    """Build S9 COCO covariates for every NSD image seen across Subjects 1..8."""
    drive_dir = Path(drive_dir)
    spec = load_spec(spec_path) if Path(spec_path).exists() else {}

    stim_csv, exp_mat, train_json, val_json = ensure_raw_metadata(drive_dir / raw_subdir)

    # 1. Collect the union of all 1-based nsd_ids shown across Subjects 1..8
    expdesign = sio.loadmat(exp_mat)
    subjectim = expdesign["subjectim"]  # shape: (8, 10000), 1-based nsd_ids
    all_seen_nsd_ids = np.unique(subjectim[subjectim > 0]).astype(int)

    # 2. Map 1-based nsd_id -> (coco_id, coco_split)
    stim_info = pd.read_csv(stim_csv)
    stim_info["nsd_id"] = stim_info["nsdId"].astype(int)
    seen_df = (
        stim_info[stim_info["nsd_id"].isin(all_seen_nsd_ids)]
        .copy()
        .sort_values("nsd_id")
        .reset_index(drop=True)
    )
    assert len(seen_df) == len(all_seen_nsd_ids), (
        f"Expected {len(all_seen_nsd_ids)} images in stim_info, found {len(seen_df)}."
    )

    # 3. Extract COCO instance covariates per image
    coco_train = COCO(train_json)
    coco_val = COCO(val_json)
    cat_lookup = {
        c["id"]: (c["name"], c["supercategory"])
        for c in coco_train.loadCats(coco_train.getCatIds())
    }

    records = []
    for row in tqdm(seen_df.itertuples(index=False), total=len(seen_df), desc="Building S9 covariates"):
        coco_id = int(row.cocoId)
        coco_split = row.cocoSplit
        coco_api = coco_train if coco_split == "train2017" else coco_val

        img_meta = coco_api.loadImgs([coco_id])[0]
        img_area = float(img_meta["width"] * img_meta["height"])

        ann_ids = coco_api.getAnnIds(imgIds=[coco_id], iscrowd=False)
        anns = coco_api.loadAnns(ann_ids)

        obj_count = len(anns)
        if obj_count > 0:
            areas = [float(a["area"]) for a in anns]
            object_area = sum(areas) / img_area
            max_object_area = max(areas) / img_area

            # Primary category = category of the largest annotated object
            largest_ann = anns[int(np.argmax(areas))]
            coco_category, coco_supercategory = cat_lookup[largest_ann["category_id"]]
            all_categories = "|".join(sorted({cat_lookup[a["category_id"]][0] for a in anns}))
        else:
            object_area = 0.0
            max_object_area = 0.0
            coco_category, coco_supercategory = "none", "none"
            all_categories = ""

        records.append({
            "nsd_id": int(row.nsd_id),
            "coco_id": coco_id,
            "coco_split": coco_split,
            "coco_category": coco_category,
            "coco_supercategory": coco_supercategory,
            "all_categories": all_categories,
            "object_count": obj_count,
            "object_area": object_area,
            "max_object_area": max_object_area,
        })

    cov_df = pd.DataFrame(records)

    # 4. Verify alignment against shared1000.csv before saving
    shared_rel = spec.get("paths", {}).get("images", "shared1000.csv")
    verify_against_shared1000(cov_df, drive_dir / shared_rel)

    out_path = drive_dir / out_filename
    cov_df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(cov_df)} rows, {cov_df.shape[1]} columns).")
    return out_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="S9: Build COCO covariates for all seen NSD images.")
    parser.add_argument("--drive_dir", default="./data", help="Root shared drive directory")
    parser.add_argument("--spec", default="spec.yaml", help="Path to spec.yaml")
    parser.add_argument("--out", default="coco_covariates.csv", help="Output CSV filename inside drive_dir")
    args = parser.parse_args()

    build_coco_covariates(drive_dir=args.drive_dir, spec_path=args.spec, out_filename=args.out)