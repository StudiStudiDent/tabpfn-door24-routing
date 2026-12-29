"""One-page explainer per dataset: what the probe number is, what it sorts, what TabPFN-4 gets. Free (no API tokens).

  python 07_explainer.py --datasets sentiment women_clothing mango_mass --fold 0 [--class Positive]

Writes figures/explain_<dataset>.png (1600x900) and figures/explain_<dataset>.md.
Panels: (1) the dataset's budget curve from results/runs_*.csv, (2) ten items sorted by the OOF probe score,
(3) score distribution per class / scatter against the target, (4) five test rows as TabPFN sees them.

Score = the probe feature for binary and regression; for multiclass P(class) of the chosen class (default: the class
with the highest one-vs-rest AUC on the train OOF predictions; the last class is 1 - sum of the C-1 probe columns).
Probe fit and test features are exactly compress.probe_oof (train-only, test = mean of the 5 fold models).
"""
import argparse
import html
import re
import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

import compress  # noqa: E402
import data  # noqa: E402

PAL = {'pca': '#3B6EA8', 'probe': '#D1495B', 'hybrid': '#2E8B57', 'tprobe': '#8E5BB5', 'placebo': '#8A8A8A'}
CLASS_COLORS = ['#3B6EA8', '#D1495B', '#2E8B57', '#E0A030', '#8E5BB5', '#4A4A4A']
SKIP_TAB = ('Unnamed', 'Clothing ID')          # index / id columns say nothing to a reader

ap = argparse.ArgumentParser()
ap.add_argument('--datasets', nargs='+', default=['sentiment', 'women_clothing', 'mango_mass'])
ap.add_argument('--fold', type=int, default=0)
ap.add_argument('--class', dest='cls', nargs='+', default=[], help='multiclass: the class whose probability is the score; '
                'CLASS for all, or DATASET:CLASS (e.g. sentiment:Positive)')
a = ap.parse_args()

Path('figures').mkdir(exist_ok=True)
RUNS = pd.concat([pd.read_csv('results/runs_api.csv'), pd.read_csv('results/runs_breadth.csv')], ignore_index=True)
MEAN_CSV = pd.read_csv('results/all_mean_by_dataset.csv', index_col=0)


def clean(s, n=90):
    s = html.unescape(str(s))
    s = re.sub(r'[\x80-\x9f]|Û[ÒÓ_]?', '', s)
    s = re.sub(r'\s+', ' ', s).strip()
    s = s if len(s) <= n else s[:n - 1].rstrip() + '…'
    return s.replace('$', r'\$')


def budget_panel(ax, key, task):
    d = RUNS[RUNS.dataset == key].copy()
    n_tab = d[d.arm == 'drop'].n_features.mean()
    d['extra'] = d.n_features - n_tab
    g = d.groupby('arm')
    m, extra, nf = g.primary.mean(), g.extra.mean(), g.fold.nunique()
    # panel numbers must equal the published per-dataset means
    for arm, v in m.items():
        ref = MEAN_CSV.loc[key, arm]
        assert np.isclose(v, ref, atol=1e-9), (key, arm, v, ref)
    ks = sorted(int(x[3:]) for x in m.index if re.fullmatch(r'pca\d+', x))
    ks = [k for k in ks if k != 30]
    metric = 'R²' if task == 'regression' else ('AUC' if task == 'binary' else 'macro AUC (one-vs-rest)')
    ax.plot([extra[f'pca{k}'] for k in ks], [m[f'pca{k}'] for k in ks], 'o-', color=PAL['pca'], ms=5,
            label='PCA-k (unsupervised)')
    ax.axhline(m['drop'], color='#777', ls='--', lw=1.2, label=f'drop the column ({m["drop"]:.3f})')
    for arm, lab, col, mk, dy in [('probe', 'linear probe (OOF)', PAL['probe'], 's', -16),
                                  ('probe+pca4', 'probe + PCA-4', PAL['hybrid'], 'D', 9)]:
        ax.scatter(extra[arm], m[arm], s=80, color=col, marker=mk, label=f'{lab} ({m[arm]:.3f})', zorder=4)
        ax.annotate(f'{m[arm]:.3f}', (extra[arm], m[arm]), textcoords='offset points', xytext=(0, dy),
                    ha='center', fontsize=9, color=col)
    ax.scatter(extra['pca30col'], m['pca30col'], s=170, color='black', marker='*', zorder=4,
               label=f'PCA-30 per column ({m["pca30col"]:.3f})')
    ax.set_xscale('log')
    xt = [1, 2, 4, 8, 16, 32, 64]
    ax.set_xticks([t for t in xt if t <= max(extra) * 1.5 and t >= min(extra[extra > 0]) * 0.7])
    ax.set_xticklabels([str(t) for t in ax.get_xticks()])
    ax.minorticks_off()
    ax.set_xlabel('extra columns handed to TabPFN-4 (log scale)', fontsize=9)
    lo, hi = min(m[['drop', 'probe', 'probe+pca4', 'pca30col']].min(), m[[f'pca{k}' for k in ks]].min()), m.max()
    ax.set_ylim(lo - 0.55 * (hi - lo), hi + 0.14 * (hi - lo))
    ax.set_ylabel(metric, fontsize=9)
    ax.set_title(f'1  Budget curve, mean of {nf["drop"]} folds', fontsize=11, loc='left', fontweight='bold')
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, loc='lower center', ncol=2, framealpha=0.9)
    ax.grid(alpha=0.25)
    return m


def label_text(fold, i, ytitle, y):
    if fold.task == 'regression':
        return f'{y[i]:.3g}'
    c = fold.classes[int(y[i])]
    return str(c) if isinstance(c, str) else f'{ytitle} {c}'


for key in a.datasets:
    fold = data.load_fold(key, a.fold)
    did_name, modality = data.ALL_DATASETS[key]
    sp = data.mb.load_split(data.mb.MulTaBenchDatasetID[did_name], a.fold, with_image_files=(modality == 'image'))
    ytitle = sp.y_train.name if sp.y_train.name else 'target'
    Etr, Ete = compress.concat_rich(fold)
    ncls = len(fold.classes) if fold.classes is not None else 0
    Ftr, Fte = compress.probe_oof(Etr, fold.y_train, Ete, fold.task, ncls, compress.LinearProbe())

    # ---- the one number per row
    chosen = None
    if fold.task == 'multiclass':
        Ptr = np.hstack([Ftr, 1 - Ftr.sum(1, keepdims=True)])
        Pte = np.hstack([Fte, 1 - Fte.sum(1, keepdims=True)])
        aucs = [roc_auc_score(fold.y_train == c, Ptr[:, c]) for c in range(ncls)]
        want = dict(x.split(':', 1) for x in a.cls if ':' in x).get(key) or next((x for x in a.cls if ':' not in x), None)
        if want is None:
            chosen = int(np.argmax(aucs))
        else:
            chosen = [str(c) for c in fold.classes].index(want)
        score = Pte[:, chosen]
        cname = str(fold.classes[chosen])
        score_name = f'P({ytitle}={cname})' if not isinstance(fold.classes[chosen], str) else f'P({cname})'
        score_desc = f'{score_name} (train-OOF one-vs-rest AUC {aucs[chosen]:.3f})'
    elif fold.task == 'binary':
        score = Fte[:, 0]
        score_name = f'P({fold.classes[1]})'
        score_desc = f'probe feature = {score_name}'
    else:
        score = Fte[:, 0]
        score_name = f'predicted {ytitle}'
        score_desc = f'probe feature = {score_name}'
    n = len(score)
    order = np.argsort(score, kind='stable')
    pos = np.clip(np.round((np.arange(10) + 0.5) / 10 * n).astype(int), 0, n - 1)
    items = order[pos]                                   # indices into the test rows, lowest to highest score

    # ---- the content shown for an item
    ti = fold.test_index[items]
    if modality == 'text':
        parts = [sp.x_test[c].iloc[fold.test_index].astype(str).reset_index(drop=True) for c, _, _ in fold.rich]
        full_text = [' | '.join(p[i] for p in parts) for i in range(n)]
        content = [clean(full_text[i]) for i in items]
        raw = [html.unescape(full_text[i]) for i in items]
    else:
        folder = Path(sp.image_folder)
        paths = sp.x_test[sp.image_column].iloc[fold.test_index].reset_index(drop=True)
        content = [str(paths[i]) for i in items]
        raw = [str(folder / paths[i]) for i in items]
    labels = [label_text(fold, i, ytitle, fold.y_test) for i in items]

    # ---- markdown (same spirit as 04_examples.py)
    out = [f'# {key}, fold {a.fold}: 10 test rows at the 5th, 15th ... 95th percentile of the probe score', '',
           f'Score: {score_desc}. Probe fitted on train rows only, out-of-fold; test score = mean of the 5 fold models.',
           f'Test rows: {n}. Target: {ytitle}.', '']
    for r, (i, c, lab) in enumerate(zip(items, content, labels), 1):
        out.append(f'- item {r:2d} | score {score[i]:.3f} | true {lab} | {c if modality == "image" else repr(clean(full_text[i], 160))}')
    out.append('')
    Path(f'figures/explain_{key}.md').write_text('\n'.join(out).replace(r'\$', '$'))

    # ---- figure
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1.2], height_ratios=[1.45, 1], left=0.055, right=0.985,
                  top=0.88, bottom=0.07, wspace=0.14, hspace=0.34)
    ax1, ax2, ax3, ax4 = (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
                          fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]))
    task_word = {'binary': 'binary', 'multiclass': f'{ncls} classes', 'regression': 'regression'}[fold.task]
    fig.suptitle(f'{key}  ({modality}, {task_word}): from {Etr.shape[1]} embedding numbers to one',
                 fontsize=15, fontweight='bold', x=0.055, ha='left', y=0.965)
    fig.text(0.055, 0.915, f'Score: {score_desc}. Fold {a.fold}, {len(fold.y_train)} train rows, {n} test rows.',
             fontsize=10, color='#444')
    budget_panel(ax1, key, fold.task)

    # panel 2: sorted items
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')
    ax2.set_title(f'2  Sorted by one number: {score_name} (low to high)', fontsize=11, loc='left', fontweight='bold')
    cmap = plt.get_cmap('RdYlBu_r')
    if modality == 'text':
        rh = 1 / 10
        for r in range(10):
            y0 = 1 - (r + 1) * rh
            col = cmap(0.15 + 0.7 * r / 9)
            ax2.add_patch(FancyBboxPatch((0.0, y0 + 0.008), 0.99, rh - 0.016, boxstyle='round,pad=0,rounding_size=0.01',
                                         fc='#F6F6F6', ec='#CCCCCC', lw=0.8, transform=ax2.transAxes))
            ax2.add_patch(plt.Rectangle((0.0, y0 + 0.008), 0.012, rh - 0.016, fc=col, ec='none', transform=ax2.transAxes))
            ax2.text(0.025, y0 + rh / 2 + 0.012, f'{score[items[r]]:.2f}', fontsize=10, fontweight='bold', va='center')
            ax2.text(0.025, y0 + rh / 2 - 0.022, f'true: {labels[r]}', fontsize=7.5, va='center', color='#333')
            ax2.text(0.20, y0 + rh / 2, '\n'.join(textwrap.wrap(content[r], 62)[:2]), fontsize=8.5, va='center',
                     family='DejaVu Sans')
    else:
        from PIL import Image
        for r in range(10):
            row, colx = divmod(r, 5)
            x0, w = colx / 5, 1 / 5
            ytop = 1 - row * 0.5
            img = Image.open(raw[r]).convert('RGB')
            img.thumbnail((360, 360))
            ih, iw = img.size[1], img.size[0]
            bw, bh = w * 0.9, 0.5 * 0.72
            ins = ax2.inset_axes([x0 + w * 0.05, ytop - 0.02 - bh, bw, bh])
            ins.imshow(np.asarray(img))
            ins.set_xticks([])
            ins.set_yticks([])
            for s in ins.spines.values():
                s.set_color(cmap(0.15 + 0.7 * r / 9))
                s.set_linewidth(3)
            ax2.text(x0 + w / 2, ytop - 0.02 - bh - 0.035, f'score {score[items[r]]:.2f}', fontsize=9.5, fontweight='bold',
                     ha='center', va='top')
            ax2.text(x0 + w / 2, ytop - 0.02 - bh - 0.095, f'true: {labels[r]}', fontsize=8.5, ha='center', va='top',
                     color='#333')

    # panel 3
    ax3.tick_params(labelsize=8)
    if fold.task == 'regression':
        rho = stats.spearmanr(score, fold.y_test).statistic
        ax3.scatter(fold.y_test, score, s=14, alpha=0.55, color=PAL['probe'], edgecolor='none')
        lim = [min(fold.y_test.min(), score.min()), max(fold.y_test.max(), score.max())]
        ax3.plot(lim, lim, color='#888', lw=1, ls=':')
        ax3.set_xlabel(f'true {ytitle}', fontsize=9)
        ax3.set_ylabel('probe score (predicted)', fontsize=9)
        ax3.set_title(f'3  Probe vs target, test rows: Spearman rho = {rho:.2f}', fontsize=11, loc='left', fontweight='bold')
        ax3.grid(alpha=0.25)
    else:
        bins = np.linspace(0, 1, 26)
        if fold.task == 'binary':
            grp = [(fold.y_test == c, str(fold.classes[c])) for c in range(2)]
        else:
            grp = [(fold.y_test == c, str(fold.classes[c]) if isinstance(fold.classes[c], str) else f'{ytitle} {fold.classes[c]}')
                   for c in range(ncls)]
        for c, (msk, nm) in enumerate(grp):
            if msk.sum() < 2:
                continue
            ax3.hist(score[msk], bins=bins, density=True, histtype='stepfilled', alpha=0.28, color=CLASS_COLORS[c % 6])
            ax3.hist(score[msk], bins=bins, density=True, histtype='step', lw=1.6, color=CLASS_COLORS[c % 6],
                     label=f'{nm} (n={int(msk.sum())})')
        auc_te = roc_auc_score(fold.y_test == chosen, score) if fold.task == 'multiclass' else roc_auc_score(fold.y_test, score)
        ax3.set_xlim(0, min(1.0, score.max() * 1.05))
        ax3.set_xlabel(f'probe score {score_name}', fontsize=9)
        ax3.set_ylabel('density within class', fontsize=9)
        ax3.legend(fontsize=7.5, loc='upper right', framealpha=0.9)
        ax3.set_title(f'3  {score_name} by true class: AUC of the score alone = {auc_te:.2f}', fontsize=11, loc='left',
                      fontweight='bold')
        ax3.grid(alpha=0.25)

    # panel 4: five rows as TabPFN sees them
    ax4.axis('off')
    ax4.set_title('4  What TabPFN sees: 5 test rows', fontsize=11, loc='left', fontweight='bold')
    tab_cols = [c for c in fold.X_tab_test.columns if not c.startswith(SKIP_TAB)][:3]
    pcs = compress.pca_features(Etr, Ete, 4)[1]
    rows_idx = [0, 2, 5, 7, 9]
    hdr = ['item'] + ['\n'.join(textwrap.wrap(c.replace('_', ' ')[:24], 12, break_long_words=False)) for c in tab_cols] + ['probe\nscore'] + [f'PCA{i}' for i in range(1, 5)]
    body = []
    for r in rows_idx:
        i = items[r]
        cells = [str(r + 1)]
        for c in tab_cols:
            v = fold.X_tab_test[c].iloc[i]
            cells.append(f'{v:.2f}' if isinstance(v, (float, np.floating)) else str(v)[:14])
        cells.append(f'{score[i]:.2f}')
        cells += [f'{pcs[i, j]:.2f}' for j in range(4)]
        body.append(cells)
    tb = ax4.table(cellText=body, colLabels=hdr, loc='upper center', cellLoc='center', bbox=[0, 0.12, 1, 0.78])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    for (rr, cc), cell in tb.get_celld().items():
        cell.set_edgecolor('#CCCCCC')
        if rr == 0:
            cell.set_facecolor('#E8EDF4')
            cell.set_text_props(fontweight='bold', fontsize=7)
        if cc == len(hdr) - 5 and rr > 0:
            cell.set_facecolor('#FBE6E9')
        if cc >= len(hdr) - 4 and rr > 0:
            cell.set_facecolor('#E6EEF7')
    n_extra = Ftr.shape[1] + 4                      # probe columns (1, or C-1 for multiclass) + 4 PCA columns
    probe_note = f'the table shows one of the {Ftr.shape[1]} probe columns' if Ftr.shape[1] > 1 else 'one probe number (red)'
    ax4.text(0, 0.0, f'Plain columns, {probe_note}, four PCA numbers (blue):\n'
                     f'the rich column(s) after compression ({Etr.shape[1]} embedding values -> {n_extra} extra columns).', fontsize=8.5,
             color='#444', va='bottom')
    fig.savefig(f'figures/explain_{key}.png', dpi=100)
    plt.close(fig)
    print(f'{key}: figures/explain_{key}.png, figures/explain_{key}.md  (score {score_desc})')
