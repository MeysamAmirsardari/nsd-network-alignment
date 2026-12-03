"""S2 loaders: read the NSD data that s2_data.ipynb writes to the shared Drive.

In a Colab notebook:

    !wget -q -N https://raw.githubusercontent.com/MeysamAmirsardari/nsd-network-alignment/main/nsd_data.py
    import nsd_data as nd
    nd.DATA = '/content/drive/MyDrive/NSD_shared'   # only if your Drive shortcut is somewhere else

    images = nd.load_images()          # one row per shared image: ids, repeats, in_set, half
    rois = nd.load_rois(1, half='A')   # {roi: 375 images x vertices}
    trials = nd.load_parcels(1)        # every trial: nsd_id + 360 Glasser parcel means (H3)

ROIs, vertex stride, NCSNR cutoff, image set and half split all come from spec.yaml (S1).
"""
import json
import urllib.request
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

DATA = '/content/drive/MyDrive/NSD_shared'
REPO = 'https://raw.githubusercontent.com/MeysamAmirsardari/nsd-network-alignment/main'
N_LH = 163842  # fsaverage vertices per hemisphere; vertex >= N_LH is the right hemisphere

spec = yaml.safe_load(urllib.request.urlopen(f'{REPO}/spec.yaml'))


def load_images():
    """One row per shared image, row k - 1 = shared id k: nsd_id, coco_id, repeats per subject, in_set, half."""
    return pd.read_csv(Path(DATA) / 'shared1000.csv')


def roi_columns(vertex, glasser, names, roi):
    """Columns of `roi` in a subject file: every 6th vertex of each hemisphere, left then right (same as APA)."""
    in_roi = glasser == names.index(roi)
    stride = spec['rois']['vertex_stride']
    return np.concatenate([np.flatnonzero(in_roi & (vertex < N_LH))[::stride],
                           np.flatnonzero(in_roi & (vertex >= N_LH))[::stride]])


def _read(subj, rows=None):
    with h5py.File(Path(DATA) / 'fsaverage' / f'subj{subj:02d}.h5', 'r') as f:
        vertex, glasser, ncsnr = f['vertex'][:], f['glasser'][:], f['ncsnr'][:]
        names = json.loads(f.attrs['glasser_names'])
        betas = f['betas'][rows] if rows is not None else None
    cols = {roi: roi_columns(vertex, glasser, names, roi) for roi in spec['rois']['names']}
    return betas, cols, {roi: ncsnr[vertex[c]] for roi, c in cols.items()}


def load_rois(subj, half=None, average=True, min_ncsnr=spec['rois']['min_ncsnr']):
    """Per-ROI responses to the S1 images (or only half 'A' / 'B'), rows in shared-id order.

    average=True gives {roi: images x vertices}, the mean over repeats. A missing value
    becomes 0, the z-scored mean (as APA). average=False gives {roi: images x 3 repeats x
    vertices}, NaN where a repeat is missing.

    min_ncsnr=None keeps every vertex, so all subjects have the same columns (needed to
    average across subjects); load_ncsnr gives the matching NCSNR values.
    """
    images = load_images()
    rows = np.flatnonzero(images.in_set & ((images.half == half) if half else True))
    betas, cols, ncsnr = _read(subj, rows)  # betas: images x 3 repeats x vertices, float16
    rois = {}
    for roi, c in cols.items():
        x = betas[..., c if min_ncsnr is None else c[ncsnr[roi] >= min_ncsnr]].astype(np.float32)
        if average:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)  # a vertex missing in every repeat
                x = np.nan_to_num(np.nanmean(x, axis=1))
        rois[roi] = x
    return rois


def load_ncsnr(subj):
    """{roi: NCSNR of each vertex}, same columns as load_rois(..., min_ncsnr=None)."""
    return _read(subj)[2]


def load_parcels(subj):
    """Every trial the subject saw, in order: nsd_id and the mean of each Glasser parcel (lh.V1 ... rh.p24)."""
    with h5py.File(Path(DATA) / 'fsaverage' / f'subj{subj:02d}.h5', 'r') as f:
        names = json.loads(f.attrs['glasser_names'])[1:]
        trials = pd.DataFrame(f['trials/parcels'][:], columns=[f'{h}.{n}' for h in ('lh', 'rh') for n in names])
        trials.insert(0, 'nsd_id', f['trials/nsd_id'][:])
    return trials
