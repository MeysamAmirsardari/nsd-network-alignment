"""S6 · Results table: one long-format table that every component writes and reads.

Columns (spec.yaml `results.columns`): model, layer, roi, subject, metric, split, pooling, score.
See configs/s6_schema.md for what each value means.

    import s6_results as s6
    s6.DATA = '..'                      # the NSD_shared folder
    report = s6.validate_file('results/s5/deit3_vitb16.csv')   # raises on errors, returns a coverage table
    table = s6.merge()                  # s3_brain.csv + every results/s5/{model}.csv -> results/s6_all.csv
    rows = s6.load(models=['deit3_vitb16'], metrics=['rsa'], split='B', best_layer=True)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DATA = '..'

METRICS = ['rsa', 'linear_predictivity', 'linear_predictivity_r',
           'aps_rsa', 'aps_linear_predictivity', 'aps_linear_predictivity_r']
POOLINGS = ['none', 'cls', 'patch_mean', 'global_average']
BRAIN_PREDICTORS = ['all-other-subjects', 'split-half', 'brain-brain']
KEY = ['model', 'layer', 'roi', 'subject', 'metric', 'split', 'pooling']


def spec():
    return yaml.safe_load((Path(DATA) / 'configs' / 'spec.yaml').read_text())


def _layer_names(sp, model):
    return [f'blocks.{l}' if isinstance(l, int) else str(l) for l in sp['models'][model]['layers']]


def read(path):
    """Read an S6 csv with every column as text except score."""
    df = pd.read_csv(Path(DATA) / path, dtype={c: str for c in KEY}, keep_default_na=False, na_values={'score': ['', 'nan', 'NaN']})
    return df


def validate(df, name='table'):
    """Check one S6 table. Raises ValueError listing every problem; returns a coverage summary per model."""
    sp = spec()
    cols, rois = sp['results']['columns'], sp['rois']['names']
    subjects = [f'subj{s:02d}' for s in sp['data']['subjects']]
    models = list(sp['models'])
    errors = []

    if list(df.columns) != cols:
        raise ValueError(f'{name}: columns {list(df.columns)}, expected {cols}')

    def bad(mask, msg):
        if mask.any():
            errors.append(f'{msg}: {int(mask.sum())} rows, e.g. {df[mask].head(2).to_dict("records")}')

    bad(~df.model.isin(models + subjects + BRAIN_PREDICTORS), 'unknown model')
    bad(~df.roi.isin(rois), 'unknown roi')
    bad(~df.subject.isin(subjects), 'unknown subject')
    bad(~df.metric.isin(METRICS), 'unknown metric')
    bad(~df.split.isin(['A', 'B']), 'split must be A or B')
    bad(df.metric.str.startswith('aps_') & (df.split != 'B'), 'APS rows must be split B')
    bad(~df.pooling.isin(POOLINGS), 'unknown pooling')
    is_model = df.model.isin(models)
    bad(is_model & (df.pooling == 'none'), 'model rows need a pooling')
    bad(~is_model & (df.pooling != 'none'), 'brain rows use pooling none')
    bad((df.layer == '') & (df.model != 'brain-brain'), 'empty layer')
    for m in df.model[is_model].unique():
        sel = df.model == m
        bad(sel & ~df.layer.isin(_layer_names(sp, m)), f'{m}: layer not in spec.yaml')
    bad(df.duplicated(KEY, keep=False), 'duplicate rows (same model, layer, roi, subject, metric, split, pooling)')
    bad(~np.isfinite(df.score) & ~df.score.isna(), 'score is infinite')
    if errors:
        raise ValueError(f'{name} failed S6 checks:\n  - ' + '\n  - '.join(errors))

    # Coverage: how complete each model is, so missing subjects or layers are easy to spot
    m = df[is_model]
    if m.empty:
        return pd.DataFrame()
    cov = m.groupby(['model', 'pooling']).agg(subjects=('subject', 'nunique'), layers=('layer', 'nunique'),
                                              rois=('roi', 'nunique'), rows=('score', 'size'),
                                              nan_scores=('score', lambda s: int(s.isna().sum())))
    cov['complete'] = (cov.subjects == len(subjects)) & (cov.rois == len(rois))
    return cov.reset_index()


def validate_file(path):
    return validate(read(path), name=str(path))


def merge(out='results/s6_all.csv', include_brain=True):
    """Validate and combine S3's brain rows and every S5 model table into one S6 table."""
    root = Path(DATA)
    parts = [('results/s3_brain.csv', read('results/s3_brain.csv'))] if include_brain else []
    for p in sorted((root / 'results' / 's5').glob('*.csv')):
        if p.stem.endswith(('_best_layers', '_summary')):
            continue
        parts.append((str(p.relative_to(root)), read(p.relative_to(root))))
    for name, df in parts:
        validate(df, name)
    table = pd.concat([df for _, df in parts], ignore_index=True)
    report = validate(table, 'merged table')
    if out:
        path = root / out
        table.to_csv(path.with_suffix('.part'), index=False)
        path.with_suffix('.part').replace(path)
        print(f'{len(table)} rows from {len(parts)} files -> {path}')
    return table if not out else report


def best_layers(df):
    """Best layer per (model, pooling, metric, roi) on the subject-mean half-A score (as S5 and APA)."""
    base = df[df.model.isin(list(spec()['models'])) & ~df.metric.str.startswith('aps_') & (df.split == 'A')]
    sel = base[base.metric != 'linear_predictivity_r']
    mean = sel.groupby(['model', 'pooling', 'metric', 'roi', 'layer'], as_index=False).score.mean()
    best = mean.loc[mean.groupby(['model', 'pooling', 'metric', 'roi']).score.idxmax(),
                    ['model', 'pooling', 'metric', 'roi', 'layer']]
    r = best[best.metric == 'linear_predictivity'].assign(metric='linear_predictivity_r')
    return pd.concat([best, r], ignore_index=True)


def load(models=None, metrics=None, split=None, pooling=None, best_layer=False, path='results/s6_all.csv'):
    """Filtered rows of the merged table. best_layer=True keeps each ROI's half-A best layer, and APS rows at the
    layer chosen by their underlying metric."""
    df = read(path)
    if best_layer:
        b = best_layers(df)
        aps = b.assign(metric='aps_' + b.metric)
        keep = pd.concat([b, aps], ignore_index=True)
        df = df.merge(keep, on=['model', 'pooling', 'metric', 'roi', 'layer'])
    for col, val in (('model', models), ('metric', metrics), ('split', split), ('pooling', pooling)):
        if val is not None:
            df = df[df[col].isin([val] if isinstance(val, str) else val)]
    return df.reset_index(drop=True)
