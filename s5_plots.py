"""S5 check plots for one model, read from the S5 outputs and S3's brain table.

    import s5_plots
    s5_plots.DATA = '..'                 # the NSD_shared folder
    s5_plots.plot_model('deit3_vitb16')  # -> results/s5/plots/deit3_vitb16_*.png

Four figures per model and pooling:
  1. scores:   RSA and ridge R² per ROI at the best layer (half B), against the upper and lower noise ceilings
  2. aps:      APS per ROI, model vs brain-to-brain, with 95% bootstrap CIs over subjects
  3. layers:   best layer per ROI (chosen on half A), as a position in the spec's layer list
  4. profiles: the model's cross-region profile (layers x target ROIs) next to the brain's (predictor ROI x target ROI)
Cross-model comparisons (H1, H2) belong to the shared plotting step, not here.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

DATA = '..'
METRICS = {'rsa': 'RSA', 'linear_predictivity': 'Ridge R²'}


def _spec():
    return yaml.safe_load((Path(DATA) / 'configs' / 'spec.yaml').read_text())


def _ci(values, n, seed_offset=0, ci=95):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    means = [np.random.default_rng(i).choice(v, len(v)).mean() for i in range(n)]
    lo, hi = np.percentile(means, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return v.mean(), lo, hi


def plot_model(model, out_dir='results/s5/plots'):
    root, spec = Path(DATA), _spec()
    rois, subjects = spec['rois']['names'], [f'subj{s:02d}' for s in spec['data']['subjects']]
    n_boot = spec['stats']['bootstrap']
    out = root / out_dir
    out.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(root / 'results' / 's5' / f'{model}.csv', dtype={'layer': str})
    best = pd.read_csv(root / 'results' / 's5' / f'{model}_best_layers.csv', dtype={'best_layer': str})
    s3 = pd.read_csv(root / 'results' / 's3_brain.csv', dtype={'layer': str}, keep_default_na=False,
                     na_values={'score': ['', 'nan', 'NaN']})
    spec_layers = [f'blocks.{l}' if isinstance(l, int) else str(l) for l in spec['models'][model]['layers']]
    n_subj = table.subject.nunique()
    s3 = s3[s3.subject.isin(table.subject.unique())]  # ceilings and brain APS for the same subjects as the model
    x = np.arange(len(rois))
    written = []

    diag = s3[(s3.layer == s3.roi) & (s3.split == 'B')]
    for pool, t in table.groupby('pooling'):
        b = best[best.pooling == pool]
        tag = f'{model} ({pool}, {n_subj} subject{"s" if n_subj > 1 else ""})'

        def at_best(metric, select_metric=None):
            """Half-B rows of `metric` at the layer chosen by select_metric's half-A score, per ROI."""
            layer = b[b.metric == (select_metric or metric)].set_index('roi').best_layer
            r = t[(t.metric == metric) & (t.split == 'B')]
            return {roi: r[(r.roi == roi) & (r.layer == layer.get(roi))].score.values for roi in rois}

        # 1. Scores vs noise ceilings
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
        for ax, (metric, label) in zip(axes, METRICS.items()):
            d = diag[diag.metric == metric]
            upper = d[d.model == 'all-other-subjects'].groupby('roi').score.mean().reindex(rois)
            lower = d[d.model.isin(subjects)].groupby('roi').score.mean().reindex(rois)
            ax.fill_between(x, lower, upper, color='0.85', label='noise ceiling (lower to upper)')
            stats = np.array([_ci(v, n_boot) for v in at_best(metric).values()])
            ax.errorbar(x, stats[:, 0], yerr=[stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]],
                        fmt='o', capsize=3, color='C0', label=model)
            ax.set_xticks(x, rois, rotation=90)
            ax.set_title(f'{label}, best layer, half B')
            ax.set_ylabel(label)
        axes[0].legend(fontsize=8)
        fig.suptitle(tag)
        fig.tight_layout()
        written.append(out / f'{model}_{pool}_1_scores.png')
        fig.savefig(written[-1], dpi=150)
        plt.close(fig)

        # 2. APS vs brain-brain
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
        for ax, (metric, label) in zip(axes, METRICS.items()):
            bb = s3[(s3.model == 'brain-brain') & (s3.metric == f'aps_{metric}')]
            bstats = np.array([_ci(bb[bb.roi == roi].score.values, n_boot) for roi in rois])
            mstats = np.array([_ci(v, n_boot) for v in at_best(f'aps_{metric}', metric).values()])
            for s, color, name, off in ((bstats, 'k', 'brain-brain', -0.15), (mstats, 'C1', model, 0.15)):
                ax.errorbar(x + off, s[:, 0], yerr=[s[:, 0] - s[:, 1], s[:, 2] - s[:, 0]], fmt='o',
                            capsize=3, color=color, label=name)
            ax.axhline(0, color='0.7', lw=0.8)
            ax.set_xticks(x, rois, rotation=90)
            ax.set_title(f'APS from {label}, half B')
        axes[0].set_ylabel('APS (Pearson r of alignment patterns)')
        axes[0].legend(fontsize=8)
        fig.suptitle(tag)
        fig.tight_layout()
        written.append(out / f'{model}_{pool}_2_aps.png')
        fig.savefig(written[-1], dpi=150)
        plt.close(fig)

        # 3. Best layer by ROI
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for i, (metric, label) in enumerate(METRICS.items()):
            layer = b[b.metric == metric].set_index('roi').best_layer.reindex(rois)
            pos = [spec_layers.index(l) if l in spec_layers else np.nan for l in layer]
            ax.plot(x + (i - 0.5) * 0.2, pos, 'o', label=label)
        ax.set_yticks(range(len(spec_layers)), spec_layers, fontsize=7)
        ax.set_xticks(x, rois, rotation=90)
        ax.set_ylabel('best layer (half A)')
        ax.legend(fontsize=8)
        ax.set_title(tag)
        fig.tight_layout()
        written.append(out / f'{model}_{pool}_3_layers.png')
        fig.savefig(written[-1], dpi=150)
        plt.close(fig)

        # 4. Cross-region profiles: model layers vs brain predictor ROIs, subject means, half B
        fig, axes = plt.subplots(2, 2, figsize=(14, 12), gridspec_kw={'height_ratios': [len(spec_layers), len(rois)]})
        for col, (metric, label) in enumerate(METRICS.items()):
            m = (t[(t.metric == metric) & (t.split == 'B')].pivot_table(index='layer', columns='roi', values='score')
                 .reindex(index=[l for l in spec_layers if l in set(t.layer)], columns=rois))
            g = (s3[s3.model.isin(subjects) & (s3.metric == metric) & (s3.split == 'B')]
                 .pivot_table(index='layer', columns='roi', values='score').reindex(index=rois, columns=rois))
            for ax, data, ylabel, name in ((axes[0, col], m, 'model layer', model),
                                           (axes[1, col], g, 'predictor ROI (another subject)', 'brain')):
                im = ax.imshow(data.values, aspect='auto', cmap='viridis')
                ax.set_xticks(x, rois, rotation=90)
                ax.set_yticks(range(len(data.index)), data.index, fontsize=7)
                ax.set(xlabel='target ROI', ylabel=ylabel, title=f'{label}: {name}')
                fig.colorbar(im, ax=ax, shrink=0.8)
        fig.suptitle(f'{tag}: each row is one alignment pattern')
        fig.tight_layout()
        written.append(out / f'{model}_{pool}_4_profiles.png')
        fig.savefig(written[-1], dpi=150)
        plt.close(fig)

    for p in written:
        print('wrote', p)
    return written


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 2:
        DATA = sys.argv[2]
    plot_model(sys.argv[1])
