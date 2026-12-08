# S6 · Results table schema

Every component writes its scores in one long format, so S7 (statistics), the plotting functions and the hypothesis tests read a single table. The columns are fixed in `configs/spec.yaml` (`results.columns`). This file explains the allowed values. `notebooks/s6_results.py` checks a file against it and merges everything.

## Columns

| Column | Type | Allowed values | Meaning |
|---|---|---|---|
| `model` | text | a model key from spec.yaml (`resnet50`, `clip_vitb16`, `clip_convnext_base`, `deit3_vitb16`, `convnext_base`, `dinov2_vitb14`), or a brain predictor (`subj01`–`subj08`, `all-other-subjects`, `split-half`, `brain-brain`) | who is predicting |
| `layer` | text | a model layer exactly as named in the features file (`blocks.0`–`blocks.11`, `layer1.0`, `stages.2.blocks.4`, ...), or the predictor ROI for brain rows. Empty only for `brain-brain` APS rows | which layer (or brain ROI) |
| `roi` | text | one of the 19 spec ROIs (V1 ... LO3) | target ROI. For APS rows: the ROI whose pattern it is |
| `subject` | text | `subj01`–`subj08` | target subject |
| `metric` | text | `rsa`, `linear_predictivity` (ridge R², main), `linear_predictivity_r` (ridge Pearson r), `aps_rsa`, `aps_linear_predictivity`, `aps_linear_predictivity_r` | what the score is |
| `split` | text | `A` or `B` | A = odd shared ids (375 images): ridge fitting and layer selection. B = even shared ids (391 images): every reported score. APS rows are always B |
| `pooling` | text | `cls`, `patch_mean` (ViTs), `global_average` (CNNs), `none` (brain rows) | how features were pooled |
| `score` | number | any; NaN allowed (e.g. an ROI with no vertex left) | the value |

A row is unique on all columns except `score`.

## Who writes what

| File | Writer | Rows |
|---|---|---|
| `results/s3_brain.csv` | S3 (Meysam) | brain predictors: noise ceilings, brain-brain profiles, brain-brain APS |
| `results/s5/{model}.csv` | S5 (each model owner) | one model: every layer x ROI x subject, both splits, plus APS |
| `results/s6_all.csv` | `s6_results.merge()` | everything above, validated |

`results/s5/{model}_best_layers.csv` and `_summary.csv` are convenience views, not part of the S6 table.

## Common lookups

- **Noise ceilings:** `s3_brain.csv` rows with `layer == roi`, split B. Upper = `all-other-subjects`, lower = mean over `subjXX`, `split-half` = within one subject.
- **Brain-brain APS (ceiling for model APS):** `model == 'brain-brain'`.
- **A model's reported score per ROI:** the layer with the best subject-mean split-A score, read at split B. `s6_results.load(..., best_layer=True)` does this. Ridge r uses the R² layer; APS uses the layer of its own metric.

## Use

```python
import sys; sys.path.insert(0, '../notebooks')   # from any notebook in NSD_shared
import s6_results as s6
s6.DATA = '..'
s6.validate_file('results/s5/convnext_base.csv')  # raises with a list of problems, else a coverage table
s6.merge()                                        # writes results/s6_all.csv
h2 = s6.load(models=['convnext_base', 'deit3_vitb16'], split='B', pooling=['cls', 'global_average'], best_layer=True)
```
