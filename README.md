# NSD network alignment

Team code for our project on brain–model alignment across visual cortex regions: do vision models reproduce how regions relate to each other (alignment pattern analysis on NSD), or only match each region on its own?

| File | What | |
|---|---|---|
| [`spec.yaml`](spec.yaml) | **S1.** Every analysis choice: subjects, images, half split, ROIs, models and layers, metrics, stats. Every notebook reads it | |
| [`s2_data.ipynb`](s2_data.ipynb) | **S2.** Builds the brain data on Drive: image table and half split, fsaverage betas for the ROIs, parcel means for every trial, and a copy for the APA code | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeysamAmirsardari/nsd-network-alignment/blob/main/s2_data.ipynb) |
| [`nsd_data.py`](nsd_data.py) | **S2 loaders.** Per-ROI response matrices, NCSNR, all-trial parcel means | |
| [`nsd_shared_betas.ipynb`](nsd_shared_betas.ipynb) | Volume (1.8 mm) betas for the shared images, for the two-route replication | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeysamAmirsardari/nsd-network-alignment/blob/main/nsd_shared_betas.ipynb) |

Sign the [NSD Data Access Agreement](https://naturalscenesdataset.org) before running anything.

## Loading the data in any notebook

```python
!wget -q -N https://raw.githubusercontent.com/MeysamAmirsardari/nsd-network-alignment/main/nsd_data.py
import nsd_data as nd

images = nd.load_images()          # one row per shared image: ids, repeats, in_set, half
rois = nd.load_rois(1, half='A')   # {roi: 375 images x vertices}
trials = nd.load_parcels(1)        # every trial: nsd_id + 360 Glasser parcel means
```

Set `nd.DATA` if your Drive shortcut isn't at `/content/drive/MyDrive/NSD_shared`.
