# NSD network alignment

Team code for our project on brain–model alignment across visual cortex regions: do vision models reproduce how regions relate to each other (alignment pattern analysis on NSD), or only match each region on its own?

| File | What | |
|---|---|---|
| [`spec.yaml`](spec.yaml) | **S1.** Every analysis choice: subjects, images, half split, ROIs, models and layers, metrics, stats. Every notebook reads it | |
| [`s2_data.ipynb`](s2_data.ipynb) | **S2.** Builds the brain data on Drive: image table and half split, fsaverage betas for the ROIs, parcel means for every trial, and a copy for the APA code | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeysamAmirsardari/nsd-network-alignment/blob/main/s2_data.ipynb) |
| [`nsd_data.py`](nsd_data.py) | **S2 loaders.** Per-ROI response matrices, NCSNR, all-trial parcel means | |
| [`s3_brain_apa.ipynb`](s3_brain_apa.ipynb) | **S3.** The brain-to-brain reference, computed with the APA code: brain-to-brain profiles, leave-one-subject-out baseline, split-half noise ceilings, brain-to-brain APS. RSA and ridge. Writes `results/s3_brain.csv` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeysamAmirsardari/nsd-network-alignment/blob/main/s3_brain_apa.ipynb) |
| [`s4_extract.py`](s4_extract.py) | **S4** (Joseph). Feature extraction: forward hooks on the spec's layers, each checkpoint's own preprocessing, pooling. Writes `features/{model}.h5` | |
| [`s5_alignment.ipynb`](s5_alignment.ipynb) | **S5** (Kaushik). Model-side alignment and APA: every layer against every subject's ROIs, best layer per ROI on half A, APS against S3, bootstrap. Writes `results/s5/`. Reads `configs/spec.yaml` from the data folder (`DATA_DIR`) | |
| [`s5_train_models.ipynb`](s5_train_models.ipynb) | **S5 on Colab, keeping the trained ridge models.** S5's scoring unchanged (same `results/s5/` files), plus the fitted models of each ROI's best layer, or of every layer | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeysamAmirsardari/nsd-network-alignment/blob/main/s5_train_models.ipynb) |
| [`s5_plots.py`](s5_plots.py) | **S5 check plots** (Kaushik). Four figures per model: scores against the noise ceilings, APS against brain-to-brain, best layer per ROI, cross-region profiles. Writes `results/s5/plots/` | |
| [`s6_results.py`](s6_results.py) | **S6** (Kaushik). The results table: checks any S6 table, merges S3's and every S5 table into `results/s6_all.csv`, loads filtered rows (e.g. best layers only) | |
| [`s6_schema.md`](s6_schema.md) | **S6 schema** (Kaushik). What each column value means, who writes which file, common lookups | |
| [`s7_stats.ipynb`](s7_stats.ipynb) | **S7 and the shared figures.** Runs the APA paper's own aggregation on the S6 table (scores / lower noise ceiling, best layer, APS, bootstrap CIs, equivalence; V6 and V6A out), then H1 (model vs brain-to-brain APS, score vs APS ranking) and H2 (ViT minus CNN per pair), with FDR. Also rebuilds `s6_all.csv` and any missing S5 plots. Writes `results/s7/` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeysamAmirsardari/nsd-network-alignment/blob/main/s7_stats.ipynb) |
| [`s8_artifacts.py`](s8_artifacts.py) | **S8** (Jingyuan). High-norm artifact tokens in the three ViTs (norms, k × median threshold, keep-masks for S4's `patch_mean`) and H3's CLIP attention entropy. Writes `artifact_tokens/` | |
| [`s9_covariates.py`](s9_covariates.py) | **S9** (Joseph). COCO category, object count and object area for every image the subjects saw. Writes `coco_covariates.csv` | |
| [`nsd_shared_betas.ipynb`](nsd_shared_betas.ipynb) | Volume (1.8 mm) betas for the shared images, for the two-route replication | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeysamAmirsardari/nsd-network-alignment/blob/main/nsd_shared_betas.ipynb) |

Sign the [NSD Data Access Agreement](https://naturalscenesdataset.org) before running anything.

## Who does what

| | Component | Owner | Needs |
|---|---|---|---|
| S1 | Spec: every analysis choice ([`spec.yaml`](spec.yaml)) | whole team; Kaushik writes it up | |
| S2 | Brain data: (a) shared images, per-ROI responses, fixed half split; (b) every image each subject saw, per trial | Meysam | S1 |
| S3 | Brain-side APA: brain-to-brain profiles, leave-one-subject-out baseline, split-half ceilings | Meysam | S2 |
| S4 | Feature extraction template: hooks, each model's own preprocessing, pooling, random projection, one storage format | Joseph | S1 |
| S5 | Model-side alignment and APA: RSA, ridge, layer selection on half A, scores on half B, model profiles, APS, bootstrap | Kaushik | S1, S2 |
| S6 | Results table: `model, layer, roi, subject, metric, split, pooling, score` (`results:` in the spec) | Kaushik | |
| S7 | Statistics: equivalence tests, paired bootstrap, permutation tests, rank correlation, FDR | Meysam | S6 |
| S8 | Artifact tokens: find high-norm tokens in each ViT, features with and without them | Jingyuan | S4 |
| S9 | COCO covariates: category, object count, object size for every image each subject saw | Joseph | S1 |
| Plots | Standard figures from the S6 table | Meysam | S6 |

## Loading the data in any notebook

```python
!wget -q -N https://raw.githubusercontent.com/MeysamAmirsardari/nsd-network-alignment/main/nsd_data.py
import nsd_data as nd

images = nd.load_images()          # one row per shared image: ids, repeats, in_set, half
rois = nd.load_rois(1, half='A')   # {roi: 375 images x vertices}
trials = nd.load_parcels(1)        # every trial: nsd_id + 360 Glasser parcel means
```

Set `nd.DATA` if your Drive shortcut isn't at `/content/drive/MyDrive/NSD_shared`.
