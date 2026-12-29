"""Tables, statistics and figures from results/runs_*.csv (no API tokens needed).

  python 03_analyze.py                      # deep set (12 datasets), writes results/*.csv and figures/*.png
  python 03_analyze.py --runs results/runs_breadth.csv --out breadth

Unit of analysis = dataset (mean over folds). Classification gains are in AUC points, regression gains in R2
points; the two are never pooled in one average. "Gap recovered" = (arm - drop) / (pca30col - drop), only where
the leaderboard-style pca30col beats drop by at least 0.02.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--runs', nargs='+', default=['results/runs_api.csv'])
ap.add_argument('--out', default='deep')
a = ap.parse_args()

Path('results').mkdir(exist_ok=True)
Path('figures').mkdir(exist_ok=True)
df = pd.concat([pd.read_csv(p) for p in a.runs], ignore_index=True)
df['kind'] = np.where(df.task == 'regression', 'regression', 'classification')

# extra rich-derived features per arm = columns beyond the tabular ones
n_tab = df[df.arm == 'drop'].groupby('dataset').n_features.first()
df['extra'] = df.n_features - df.dataset.map(n_tab)

g = df.groupby(['dataset', 'arm'])
m = g.primary.mean().unstack()
se = (g.primary.std(ddof=1) / np.sqrt(g.primary.count())).unstack()
nf = g.n_folds.first() if 'n_folds' in df else g.size()
extra = g.extra.mean().unstack()
kind = df.groupby('dataset').kind.first()
nrich = df.groupby('dataset').n_rich_cols.first()
folds = g.size().unstack().min(axis=1)
m.to_csv(f'results/{a.out}_mean_by_dataset.csv')

# ------------------------------------------------------------------ main table
cols = [c for c in ['drop', 'pca4', 'pca30col', 'probe', 'probe+pca4', 'tprobe', 'tprobe+pca4', 'placebo_probe'] if c in m]
tab = pd.DataFrame({c: m[c].map('{:.3f}'.format) + ' ±' + se[c].map('{:.3f}'.format) for c in cols})
tab.insert(0, 'metric', kind.map({'classification': 'AUC', 'regression': 'R2'}))
tab.insert(1, 'rich cols', nrich)
tab.insert(2, 'folds', folds)
tab.to_csv(f'results/{a.out}_table.csv')
print(tab.to_string())


# ------------------------------------------------------------------ statistics across datasets
def paired(x, y):
    d = (x - y).dropna()
    if len(d) < 5:
        return dict(n=len(d), mean=d.mean(), lo=np.nan, hi=np.nan, wins=int((d > 0).sum()), p=np.nan)
    rng = np.random.default_rng(0)
    boots = [d.iloc[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    try:
        p = stats.wilcoxon(d).pvalue
    except ValueError:
        p = np.nan
    return dict(n=len(d), mean=d.mean(), lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5),
                wins=int((d > 0).sum()), p=p)


rows = []
pairs = [(x, 'drop') for x in ['pca1', 'pca4', 'pca8', 'pca32', 'pca30col', 'probe', 'probe+pca4',
                                'placebo_probe', 'placebo_pca8', 'leaky_probe'] if x in m] + \
        [('probe+pca4', 'pca30col'), ('probe+pca4', 'pca4'), ('probe', 'placebo_probe'), ('probe', 'leaky_probe'),
         ('pca8', 'placebo_pca8')]
for k_name, sel in [('classification', kind == 'classification'), ('regression', kind == 'regression')]:
    for x, y in pairs:
        if x in m and y in m:
            r = paired(m.loc[sel, x], m.loc[sel, y])
            rows.append(dict(kind=k_name, arm=x, versus=y, **r))
st = pd.DataFrame(rows)
st.to_csv(f'results/{a.out}_stats.csv', index=False)
print('\n', st.round(4).to_string(index=False))

# gap recovered vs the leaderboard-style pca30col
if 'pca30col' in m:
    gap = (m['pca30col'] - m['drop'])
    ok = gap > 0.02
    rec = pd.DataFrame({c: (m[c] - m['drop'])[ok] / gap[ok] for c in ['pca4', 'probe', 'probe+pca4'] if c in m})
    print(f'\ngap recovered ({ok.sum()} datasets where pca30col beats drop by >0.02): median')
    print(rec.median().round(3).to_string())
    rec.to_csv(f'results/{a.out}_gap_recovered.csv')

# tprobe only ran on 6 image datasets: report it on exactly those, never pooled with the others
if 'tprobe' in m:
    sub = m['tprobe'].notna()
    t = m.loc[sub, [c for c in ['drop', 'pca4', 'probe', 'probe+pca4', 'tprobe', 'tprobe+pca4', 'pca30col'] if c in m]]
    t.round(4).to_csv(f'results/{a.out}_tprobe_subset.csv')
    gap_t = (m['pca30col'] - m['drop'])[sub]
    print('\ntprobe subset (%d image datasets; see results/%s_tprobe_subset.csv, AUC and R2 not averaged together)' % (sub.sum(), a.out))
    print('gap recovered, median:', {c: round(float(np.median((m.loc[sub, c] - m.loc[sub, 'drop']) / gap_t)), 3)
                                       for c in ['probe+pca4', 'tprobe', 'tprobe+pca4']})

# ------------------------------------------------------------------ figure 1: budget curve
PAL = {'pca': '#3B6EA8', 'probe': '#D1495B', 'hybrid': '#2E8B57', 'tprobe': '#8E5BB5', 'placebo': '#8A8A8A'}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, kd, ylabel in zip(axes, ['classification', 'regression'], ['gain over drop (AUC points)', 'gain over drop (R2 points)']):
    sel = kind == kd
    d0 = m.loc[sel, 'drop']
    ks = [k for k in (1, 2, 4, 8, 32) if f'pca{k}' in m]
    gains = [(m.loc[sel, f'pca{k}'] - d0).mean() for k in ks]
    xs = [extra.loc[sel, f'pca{k}'].mean() for k in ks]
    ax.plot(xs, gains, 'o-', color=PAL['pca'], label='PCA-k (unsupervised)')
    for arm, lab, col, mk in [('probe', 'linear probe (OOF)', PAL['probe'], 's'), ('probe+pca4', 'probe + PCA-4', PAL['hybrid'], 'D'),
                              ('placebo_probe', 'placebo probe (shuffled embeddings)', PAL['placebo'], 'x')]:
        if arm in m and m.loc[sel, arm].notna().any():
            s2 = sel & m[arm].notna()
            ax.scatter(extra.loc[s2, arm].mean(), (m.loc[s2, arm] - m.loc[s2, 'drop']).mean(), s=70, color=col, marker=mk, label=lab, zorder=3)
    if 'pca30col' in m:
        ax.scatter(extra.loc[sel, 'pca30col'].mean(), (m.loc[sel, 'pca30col'] - d0).mean(), s=110, color='black', marker='*',
                   label='PCA-30 per column (leaderboard)', zorder=3)
    ax.axhline(0, color='#bbb', lw=0.8)
    ax.set_xscale('log')
    ax.set_xlabel('extra features handed to TabPFN-4 (all rich columns together)')
    ax.set_ylabel(ylabel)
    ax.set_title(f'{kd} ({int(sel.sum())} datasets, mean)')
axes[0].legend(fontsize=8, loc='lower right')
plt.tight_layout()
plt.savefig(f'figures/{a.out}_budget_curve.png', dpi=150)
plt.close()

# ------------------------------------------------------------------ figure 2: per-dataset curves
ds = list(m.index)
ncol = 4
nrow = int(np.ceil(len(ds) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.8 * nrow), squeeze=False)
for ax, d in zip(axes.ravel(), ds):
    ks = [k for k in (1, 2, 4, 8, 32) if f'pca{k}' in m.columns and not np.isnan(m.loc[d, f'pca{k}'])]
    ax.plot([extra.loc[d, f'pca{k}'] for k in ks], [m.loc[d, f'pca{k}'] for k in ks], 'o-', color=PAL['pca'], ms=3)
    ax.axhline(m.loc[d, 'drop'], color='#999', ls='--', lw=1)
    for arm, col, mk in [('probe', PAL['probe'], 's'), ('probe+pca4', PAL['hybrid'], 'D'), ('tprobe+pca4', PAL['tprobe'], '^'),
                         ('placebo_probe', PAL['placebo'], 'x'), ('pca30col', 'black', '*')]:
        if arm in m.columns and not np.isnan(m.loc[d, arm]):
            ax.scatter(extra.loc[d, arm], m.loc[d, arm], color=col, marker=mk, s=40 if arm != 'pca30col' else 80, zorder=3)
    ax.set_xscale('log')
    ax.set_title(f'{d} ({"R2" if kind[d] == "regression" else "AUC"}, {nrich[d]} rich col)', fontsize=9)
    ax.tick_params(labelsize=7)
for ax in axes.ravel()[len(ds):]:
    ax.axis('off')
plt.tight_layout()
plt.savefig(f'figures/{a.out}_per_dataset.png', dpi=130)
plt.close()

# ------------------------------------------------------------------ figure 3: what drives the gain (ablation)
abl = [x for x in ['pca8', 'placebo_pca8', 'probe', 'placebo_probe', 'leaky_probe', 'probe+pca4', 'pca30col'] if x in m]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, kd in zip(axes, ['classification', 'regression']):
    sel = kind == kd
    vals = [(m.loc[sel, x] - m.loc[sel, 'drop']).mean() for x in abl]
    errs = [(m.loc[sel, x] - m.loc[sel, 'drop']).std(ddof=1) / np.sqrt(sel.sum()) for x in abl]
    cols_ = [PAL['placebo'] if 'placebo' in x else (PAL['pca'] if x.startswith('pca') else PAL['probe']) for x in abl]
    ax.bar(range(len(abl)), vals, yerr=errs, color=cols_, capsize=3)
    ax.set_xticks(range(len(abl)))
    ax.set_xticklabels(abl, rotation=35, ha='right', fontsize=8)
    ax.axhline(0, color='#888', lw=0.8)
    ax.set_title(f'{kd}: gain over drop (mean over datasets ± SE)')
plt.tight_layout()
plt.savefig(f'figures/{a.out}_ablation.png', dpi=150)
plt.close()
print(f'\nwrote results/{a.out}_*.csv and figures/{a.out}_*.png')
