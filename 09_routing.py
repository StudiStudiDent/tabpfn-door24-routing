"""Routing rules, tested out-of-sample (analysis of ROUTING_PREREG.md; no API tokens, no network).

  python 09_routing.py

Reads results/runs_api.csv (folds 0,1 only), runs_breadth.csv, runs_native.csv, runs_native2.csv,
results/dataset_features.csv, and writes results/routing_{table,rules,stats}.csv, results/routing_lodo_log.csv and
figures/routing_regret.png.

Design = ROUTING_PREREG.md. Choices that the prereg leaves open (all are analysis details, listed in the printed
summary and in the 'note' column of the outputs):
  * normalised score / regret = (score - drop) / max(oracle - drop, 0.02). The 0.02 floor (same threshold 03_analyze.py
    uses for 'gap recovered') stops datasets where the arms barely beat drop (montgomery: 0.005) from dominating.
    The stump is trained on NORMALISED regret, because AUC and R2 cannot be averaged.
  * probe_oof_score is AUC for classification and R2 for regression, so the stump uses it as a PERCENTILE WITHIN KIND,
    computed inside each LODO iteration from the training datasets only (the held-out dataset's value is ranked against
    the training datasets of its own kind).
  * stump tie-break (equal training regret): the rule that sends more training datasets to native, then feature order,
    then ascending threshold, then direction 'high' before 'low'.
  * tie band per dataset = max(0.002, 2 x SE of the paired fold difference); SE over the 2 folds (ddof=1).
  * two-sided exact sign test (ties excluded); Holm over {H1,H2} x {classification, regression} uses the sign-test p.
  * native cost of the 6 old datasets (runs_native.csv has only the estimator) is imputed with the mean billed tokens
    of the 26 measured native calls in runs_native2.csv; flagged in routing_table.csv.
Everything beyond the prereg is labelled 'exploratory'.

Hybrid extension (exploratory; appended columns/rows only, existing outputs unchanged): arm native_v4_default+probe+pca4 from runs_native2.csv
(all 19 text datasets, folds 0,1), rule R_hyb, 3-arm oracle, tests HYB_vs_{native,emb,pca30col}, figure routing_hybrid.png.
Holm for these is computed only inside that exploratory family (per set), separate from the confirmatory Holm.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

R = Path(__file__).parent / 'results'
FIG = Path(__file__).parent / 'figures'

FEATURES = ['rich_len_median_mean', 'rich_unique_ratio_mean', 'rich_numeric_frac_max', 'probe_oof_score']
EMB = 'probe+pca4'
NAT = 'native_v4_default'
HYB = 'native_v4_default+probe+pca4'   # hybrid arm: raw text + our probe + PCA-4 features (exploratory extension)
HELD_OUT = ['jigsaw', 'data_sci_salary', 'us_accidents', 'wine', 'women_clothing', 'babies_prices', 'book_readability',
            'montgomery', 'scimago', 'rotten_tomatoes', 'vancouver', 'video_games', 'zomato']
OLD6 = ['book_price', 'fake_job', 'kickstarter', 'mercari', 'michelin', 'sentiment']
SENS_DROP = ['scimago', 'rotten_tomatoes']
EMB_TOKENS = 12000
DEN_FLOOR = 0.02
TIE_MIN = 0.002


# ------------------------------------------------------------------ data
def load_arms():
    """-> (fold-level long frame [dataset, fold, arm, primary, kind], native billed-token frame)."""
    api = pd.read_csv(R / 'runs_api.csv')
    api = api[api.fold.isin([0, 1])]
    br = pd.read_csv(R / 'runs_breadth.csv')
    n1 = pd.read_csv(R / 'runs_native.csv')
    n1 = n1[n1.arm == NAT]
    n2 = pd.read_csv(R / 'runs_native2.csv')
    n2 = n2[n2.arm == NAT]
    cols = ['dataset', 'fold', 'arm', 'task', 'primary']
    long = pd.concat([api[cols], br[cols], n1[cols], n2[cols]], ignore_index=True)
    long['kind'] = np.where(long.task == 'regression', 'regression', 'classification')
    return long, n2


def build_table():
    """One row per dataset (text and image), all arms. Text datasets only have the native arm."""
    long, n2 = load_arms()
    feats = pd.read_csv(R / 'dataset_features.csv')
    fm = feats.groupby('dataset')[FEATURES].mean()
    modality = feats.groupby('dataset').modality.first()
    rows = []
    for ds, g in long.groupby('dataset'):
        piv = g.pivot_table(index='fold', columns='arm', values='primary')
        r = dict(dataset=ds, modality=modality.get(ds), kind=g.kind.iloc[0], held_out=ds in HELD_OUT, n_folds=len(piv))
        for arm in ['drop', 'pca4', 'pca30col', 'probe', EMB, NAT]:
            if arm in piv:
                v = piv[arm].dropna()
                r[arm] = v.mean()
                r[arm + '_se'] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
        # paired fold differences -> tie band
        for other, name in [(EMB, 'emb'), ('pca30col', 'p30')]:
            if NAT in piv and other in piv:
                d = (piv[NAT] - piv[other]).dropna()
                r[f'diff_native_{name}'] = d.mean()
                r[f'diff_native_{name}_se'] = d.std(ddof=1) / np.sqrt(len(d))
                r[f'band_{name}'] = max(TIE_MIN, 2 * r[f'diff_native_{name}_se'])
        for f in FEATURES:
            r[f] = fm.loc[ds, f] if ds in fm.index else np.nan
        rows.append(r)
    t = pd.DataFrame(rows).set_index('dataset')
    # native cost
    bt = n2.groupby('dataset').billed_tokens.mean()
    mean_billed = n2.billed_tokens.mean()
    t['native_tokens'] = [bt.get(d, mean_billed) if pd.notna(t.loc[d, NAT]) else np.nan for d in t.index]
    t['native_tokens_source'] = ['billed' if d in bt.index else ('imputed (mean billed of 26 calls)' if pd.notna(t.loc[d, NAT]) else '') for d in t.index]
    t['emb_tokens'] = EMB_TOKENS
    return t, mean_billed, n2


def add_oracle(t):
    """oracle, denominator, outcome per dataset (text datasets with a native score)."""
    t = t.copy()
    t['oracle'] = t[[NAT, EMB]].max(axis=1)
    t['oracle_arm'] = np.where(t[NAT] >= t[EMB], 'native', 'emb')      # exact tie -> native
    t['den'] = np.maximum(t['oracle'] - t['drop'], DEN_FLOOR)
    d = t[NAT] - t[EMB]
    t['outcome'] = np.where(d > t.band_emb, 'native', np.where(d < -t.band_emb, 'emb', 'tie'))
    return t


# ------------------------------------------------------------------ stump
def _pct(x, ref):
    """percentile of x among ref (ties count half)."""
    ref = np.asarray(ref, float)
    return ((ref < x).sum() + 0.5 * (ref == x).sum()) / max(len(ref), 1)


def stump_features(df, held=None):
    """Feature matrix used by the stump: the 3 raw features + probe_oof_score as percentile within kind.
    Percentiles of training rows are leave-self-out among training rows of the same kind; the held-out row is ranked
    against the training rows of its kind (so its own value never enters the ranking)."""
    X = df[FEATURES].copy()
    train_idx = [i for i in df.index if i != held]
    for i in df.index:
        ref = [df.loc[j, 'probe_oof_score'] for j in train_idx if j != i and df.loc[j, 'kind'] == df.loc[i, 'kind']]
        X.loc[i, 'probe_oof_score'] = _pct(df.loc[i, 'probe_oof_score'], ref)
    return X


def choose_stump(X, nat_sc, emb_sc, drop_sc, kinds=None):
    """Pick (feature, direction, threshold) minimising mean normalised regret on the rows given.
    X: DataFrame of features; nat_sc/emb_sc/drop_sc: Series of dataset mean scores. Returns dict + #tied rules."""
    oracle = np.maximum(nat_sc, emb_sc)
    den = np.maximum(oracle - drop_sc, DEN_FLOOR)
    reg_nat = ((oracle - nat_sc) / den).to_numpy()
    reg_emb = ((oracle - emb_sc) / den).to_numpy()
    best, ties = None, 0
    for fi, f in enumerate(FEATURES if all(c in X for c in FEATURES) else list(X.columns)):
        x = X[f].to_numpy(float)
        u = np.unique(x)
        for ti, t in enumerate((u[:-1] + u[1:]) / 2):
            for di, direction in enumerate(['high', 'low']):
                to_native = (x > t) if direction == 'high' else (x < t)
                loss = np.where(to_native, reg_nat, reg_emb).mean()
                key = (round(loss, 12), -int(to_native.sum()), fi, ti, di)
                if best is None or key < best[0]:
                    best, ties = (key, f, direction, t, loss, int(to_native.sum())), 1
                elif key[:2] == best[0][:2]:
                    ties += 1
    _, f, direction, t, loss, nn = best
    return dict(feature=f, direction=direction, threshold=t, train_regret=loss, train_n_native=nn, n_equal_rules=ties)


def apply_stump(rule, x):
    if rule['direction'] == 'high':
        return 'native' if x >= rule['threshold'] else 'emb'
    return 'native' if x <= rule['threshold'] else 'emb'


def lodo(t):
    """Leave-one-dataset-out over the text datasets in t. Returns the log (one row per iteration)."""
    t = t[t[NAT].notna()]
    log = []
    for h in t.index:
        tr = t.drop(h)
        Xall = stump_features(t, held=h)
        rule = choose_stump(Xall.loc[tr.index], tr[NAT], tr[EMB], tr['drop'])
        x = Xall.loc[h, rule['feature']]
        log.append(dict(heldout=h, held_out_set=h in HELD_OUT, kind=t.loc[h, 'kind'], **rule, heldout_value=x,
                        chosen_arm=apply_stump(rule, x), n_train=len(tr)))
    return pd.DataFrame(log)


def add_rules(t, log):
    t = t.copy()
    t['arm_R_emb'] = 'emb'
    t['arm_R_mod'] = 'native'
    t['arm_R_stump'] = log.set_index('heldout').chosen_arm.reindex(t.index)
    t['arm_R_oracle'] = t['oracle_arm']
    for r in ['R_emb', 'R_mod', 'R_stump', 'R_oracle']:
        sc = np.where(t[f'arm_{r}'] == 'native', t[NAT], t[EMB])
        t[f'score_{r}'] = sc
        t[f'regret_{r}'] = t['oracle'] - sc
        t[f'normreg_{r}'] = t[f'regret_{r}'] / t['den']
        t[f'normscore_{r}'] = (sc - t['drop']) / t['den']
        t[f'tokens_{r}'] = np.where(t[f'arm_{r}'] == 'native', t['native_tokens'], t['emb_tokens'])
    return t


# ------------------------------------------------------------------ statistics
def sign_p(d, band):
    d = np.asarray(d, float)
    band = np.asarray(band, float)
    a, b = int((d > band).sum()), int((d < -band).sum())
    p = stats.binomtest(a, a + b, 0.5).pvalue if a + b > 0 else np.nan
    return a, int(len(d) - a - b), b, p


def boot_ci(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(0)
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wilcoxon_p(d):
    d = np.asarray(d, float)
    if len(d) < 6 or np.allclose(d, 0):
        return np.nan
    try:
        return float(stats.wilcoxon(d).pvalue)
    except ValueError:
        return np.nan


def stat_row(test, label, set_name, kind, d, band, a_name, b_name, unit, note=''):
    a, ties, b, p = sign_p(d, band)
    lo, hi = boot_ci(d)
    return dict(test=test, label=label, set=set_name, kind=kind, n=len(d), a=a_name, b=b_name, unit=unit,
                mean_diff=float(np.mean(d)) if len(d) else np.nan, ci_lo=lo, ci_hi=hi, a_wins=a, ties=ties, b_wins=b,
                sign_p=p, wilcoxon_p=wilcoxon_p(d), holm_p=np.nan, claim='', note=note)


def holm(ps):
    ps = [1.0 if pd.isna(p) else p for p in ps]
    order = np.argsort(ps)
    adj = [np.nan] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def build_stats(t, img):
    sets = {'heldout13': t[t.held_out], 'heldout13_no_scimago_RT': t[t.held_out & ~t.index.isin(SENS_DROP)],
            'all19': t, 'all19_no_scimago_RT': t[~t.index.isin(SENS_DROP)]}
    rows = []
    for sname, s in sets.items():
        primary = sname == 'heldout13'
        sens = sname == 'heldout13_no_scimago_RT'
        for kind in ['classification', 'regression', 'pooled_normalised']:
            k = s if kind == 'pooled_normalised' else s[s.kind == kind]
            if not len(k):
                continue
            conf = kind != 'pooled_normalised'
            lab_h = ('confirmatory' if primary else 'sensitivity of confirmatory') if (conf and (primary or sens)) else 'exploratory'
            unit = {'classification': 'AUC', 'regression': 'R2', 'pooled_normalised': 'normalised score (arm-drop)/(oracle-drop), floored'}[kind]
            if kind == 'pooled_normalised':
                d1 = k[f'normscore_R_mod'] - (k[EMB] - k['drop']) / k['den']
                dst = k['normreg_R_mod'] - k['normreg_R_stump']
                dse = k['normreg_R_emb'] - k['normreg_R_stump']
                band = k.band_emb / k.den                      # tie band in normalised units
                p30 = (k[NAT] - k['pca30col']) / k['den']
                bp30 = k.band_p30 / k.den
            else:
                d1 = k[NAT] - k[EMB]
                dst = k['regret_R_mod'] - k['regret_R_stump']
                dse = k['regret_R_emb'] - k['regret_R_stump']
                band = k.band_emb
                p30 = k[NAT] - k['pca30col']
                bp30 = k.band_p30
            rows.append(stat_row('H1', lab_h, sname, kind, d1, band, 'native_v4', EMB, unit,
                                 'native minus probe+pca4; a_wins = native wins'))
            rows.append(stat_row('H1_secondary', ('confirmatory (secondary, outside Holm)' if primary else
                                                  'sensitivity of confirmatory' if sens else 'exploratory') if conf else 'exploratory',
                                 sname, kind, p30, bp30, 'native_v4', 'pca30col', unit, 'native minus pca30col'))
            rows.append(stat_row('H2', lab_h, sname, kind, dst, band, 'R_stump', 'R_mod', unit,
                                 'regret(R_mod) - regret(R_stump); positive = stump better; a_wins = stump has lower regret'))
            rows.append(stat_row('E_stump_vs_emb', 'exploratory', sname, kind, dse, band, 'R_stump', 'R_emb', unit,
                                 'regret(R_emb) - regret(R_stump)'))
    st = pd.DataFrame(rows)
    # Holm over the 4 confirmatory tests (sign-test p)
    m = (st.set == 'heldout13') & st.test.isin(['H1', 'H2']) & st.kind.isin(['classification', 'regression'])
    st.loc[m, 'holm_p'] = holm(st.loc[m, 'sign_p'].tolist())
    for i in st.index[m]:
        if st.loc[i, 'kind'] == 'classification':
            st.loc[i, 'claim'] = 'n=5: descriptive only, no significance claim'
        else:
            st.loc[i, 'claim'] = 'rejected at Holm 0.05' if st.loc[i, 'holm_p'] < 0.05 else 'not rejected at Holm 0.05'
    # image context (exploratory): probe+pca4 vs drop, no routing
    for kind in ['classification', 'regression']:
        k = img[img.kind == kind]
        d = k[EMB] - k['drop']
        r = stat_row('IMG_context', 'exploratory', 'image11', kind, d, np.full(len(d), TIE_MIN), EMB, 'drop',
                     'AUC' if kind == 'classification' else 'R2', 'context only; no routing for images')
        rows_img = r
        st = pd.concat([st, pd.DataFrame([rows_img])], ignore_index=True)
    return st


def rule_summary(t, mean_billed):
    sets = {'heldout13': t[t.held_out], 'heldout13_no_scimago_RT': t[t.held_out & ~t.index.isin(SENS_DROP)],
            'all19': t, 'all19_no_scimago_RT': t[~t.index.isin(SENS_DROP)]}
    rows = []
    for sname, s in sets.items():
        for kind in ['classification', 'regression', 'pooled_normalised']:
            k = s if kind == 'pooled_normalised' else s[s.kind == kind]
            for r in ['R_emb', 'R_mod', 'R_stump', 'R_oracle']:
                rows.append(dict(set=sname, kind=kind, rule=r, n=len(k),
                                 mean_regret=np.nan if kind == 'pooled_normalised' else k[f'regret_{r}'].mean(),
                                 mean_norm_regret=k[f'normreg_{r}'].mean(), mean_norm_score=k[f'normscore_{r}'].mean(),
                                 mean_score=np.nan if kind == 'pooled_normalised' else k[f'score_{r}'].mean(),
                                 n_native=int((k[f'arm_{r}'] == 'native').sum()),
                                 mean_tokens_per_dataset=k[f'tokens_{r}'].mean(),
                                 tokens_basis='all billed' if sname.startswith('heldout') else 'incl. 6 imputed native costs',
                                 label='confirmatory descriptives' if sname == 'heldout13' and kind != 'pooled_normalised' else 'exploratory',
                                 note='R_oracle needs both arms run: its token column shows only the chosen arm' if r == 'R_oracle' else ''))
    out = pd.DataFrame(rows)
    out = pd.concat([out, pd.DataFrame([dict(set='native_calls', kind='', rule='COST native call (billed)', n=26,
                                             mean_tokens_per_dataset=mean_billed, tokens_basis='mean over 26 calls, runs_native2',
                                             label='measured', note='embedding arm = 12,000 flat per call')])], ignore_index=True)
    return out


# ------------------------------------------------------------------ figure
def make_figure(t):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    s = t.sort_values('diff_native_emb', ascending=False)
    col = {'classification': '#2A6F97', 'regression': '#E07A1F'}
    fig, ax = plt.subplots(figsize=(16, 7.5), dpi=100)
    x = np.arange(len(s))
    for i, (ds, r) in enumerate(s.iterrows()):
        ax.bar(i, r.diff_native_emb, color=col[r.kind], alpha=1.0 if r.held_out else 0.45,
               edgecolor='black' if r.held_out else col[r.kind], linewidth=1.8 if r.held_out else 0.8,
               hatch='' if r.held_out else '///', zorder=2)
        ax.errorbar(i, r.diff_native_emb, yerr=2 * r.diff_native_emb_se, color='black', capsize=4, lw=1.4, zorder=3)
    ax.axhline(0, color='#444', lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}{' *' if t.loc[d, 'held_out'] else ''}" for d in s.index], rotation=40, ha='right', fontsize=11)
    for lbl, d in zip(ax.get_xticklabels(), s.index):
        if t.loc[d, 'held_out']:
            lbl.set_fontweight('bold')
    ax.set_ylabel('native_v4 minus probe+pca4  (AUC points for classification, R2 points for regression)', fontsize=11)
    ax.set_title('Native raw text vs best embedding arm, per text dataset (mean of folds 0,1; bars = +-2 SE of the paired fold difference)\n'
                 'positive = native wins; * and solid bars = 13 held-out datasets (confirmatory); hatched = 6 original datasets (exploratory)',
                 fontsize=12)
    ax.legend(handles=[Patch(color=col['classification'], label='classification (AUC)'),
                       Patch(color=col['regression'], label='regression (R2)'),
                       Patch(facecolor='white', edgecolor='black', linewidth=1.8, label='held-out'),
                       Patch(facecolor='white', edgecolor='#888', hatch='///', label='original 6')], fontsize=11, loc='upper right')
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / 'routing_regret.png', dpi=100)
    plt.close(fig)



# ------------------------------------------------------------------ hybrid arm (exploratory extension; R_hyb is listed in the prereg
# as an optional rule, but the prereg fixes no hypothesis, test or number for it -> everything below is labelled 'exploratory')
def load_hybrid_columns(t):
    """Add the hybrid arm to the text table t: score, SE, paired diffs vs native / probe+pca4 / pca30col (+ tie bands),
    billed tokens. Reads runs_native2.csv; the existing columns of t are not touched (new columns are appended)."""
    t = t.copy()
    long, _ = load_arms()
    n2 = pd.read_csv(R / 'runs_native2.csv')
    h = n2[n2.arm == HYB]
    hp = h.pivot_table(index='dataset', columns='fold', values='primary')
    allp = pd.concat([long[['dataset', 'fold', 'arm', 'primary']],
                      h[['dataset', 'fold', 'arm', 'primary']]], ignore_index=True)
    t[HYB] = hp.mean(axis=1).reindex(t.index)
    t[HYB + '_se'] = (hp.std(axis=1, ddof=1) / np.sqrt(hp.notna().sum(axis=1))).reindex(t.index)
    for other, name in [(NAT, 'nat'), (EMB, 'emb'), ('pca30col', 'p30')]:
        dd, ds, bb = {}, {}, {}
        for ds_name, g in allp[allp.dataset.isin(t.index)].groupby('dataset'):
            piv = g.pivot_table(index='fold', columns='arm', values='primary')
            d = (piv[HYB] - piv[other]).dropna()
            dd[ds_name] = d.mean()
            ds[ds_name] = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
            bb[ds_name] = max(TIE_MIN, 2 * ds[ds_name])
        t[f'diff_hyb_{name}'] = pd.Series(dd).reindex(t.index)
        t[f'diff_hyb_{name}_se'] = pd.Series(ds).reindex(t.index)
        t[f'band_hyb_{name}'] = pd.Series(bb).reindex(t.index)
    t['hyb_tokens'] = h.groupby('dataset').billed_tokens.mean().reindex(t.index)
    return t


def add_hybrid_rules(t):
    """R_hyb (always native+probe+pca4) and the 3-arm oracle, for a text table that already went through add_rules.
    Needs columns HYB, hyb_tokens. Regret of R_hyb is measured against the PREREG 2-arm oracle (max(native, probe+pca4)), so it can be
    negative; the 3-arm oracle (max over native, probe+pca4, hybrid) gets its own columns. Exact ties: native, then emb, then hybrid."""
    t = t.copy()
    arms = np.vstack([t[NAT].to_numpy(float), t[EMB].to_numpy(float), t[HYB].to_numpy(float)])
    idx = arms.argmax(axis=0)                                  # argmax returns the first maximum: native, emb, hyb order
    t['oracle3'] = arms.max(axis=0)
    t['oracle3_arm'] = np.array(['native', 'emb', 'hyb'])[idx]
    t['den3'] = np.maximum(t['oracle3'] - t['drop'], DEN_FLOOR)
    t['score_R_hyb'] = t[HYB]
    t['regret_R_hyb'] = t['oracle'] - t[HYB]                   # vs prereg 2-arm oracle
    t['normreg_R_hyb'] = t['regret_R_hyb'] / t['den']
    t['normscore_R_hyb'] = (t[HYB] - t['drop']) / t['den']
    t['tokens_R_hyb'] = t['hyb_tokens']
    t['score_R_oracle3'] = t['oracle3']
    t['regret_R_oracle3'] = t['oracle'] - t['oracle3']         # <= 0: how much the 3-arm oracle beats the 2-arm oracle
    t['normreg_R_oracle3'] = t['regret_R_oracle3'] / t['den']
    t['normscore_R_oracle3'] = (t['oracle3'] - t['drop']) / t['den']
    t['tokens_R_oracle3'] = np.where(t['oracle3_arm'] == 'native', t['native_tokens'],
                                     np.where(t['oracle3_arm'] == 'emb', t['emb_tokens'], t['hyb_tokens']))
    # regret against the 3-arm oracle, for comparing R_mod / R_emb / R_hyb on the same ceiling
    for r, sc in [('R_mod', t[NAT]), ('R_emb', t[EMB]), ('R_hyb', t[HYB])]:
        t[f'regret3_{r}'] = t['oracle3'] - sc
        t[f'normreg3_{r}'] = t[f'regret3_{r}'] / t['den3']
    return t


HYB_SETS = lambda t: {'heldout13': t[t.held_out], 'heldout13_no_scimago_RT': t[t.held_out & ~t.index.isin(SENS_DROP)],
                      'all19': t, 'all19_no_scimago_RT': t[~t.index.isin(SENS_DROP)]}
HYB_NOTE_HOLM = 'Holm over the exploratory hybrid family only (3 comparisons x {classification, regression}, within this set); not combined with the confirmatory Holm family'


def hybrid_rule_summary(t):
    rows = []
    for sname, s in HYB_SETS(t).items():
        for kind in ['classification', 'regression', 'pooled_normalised']:
            k = s if kind == 'pooled_normalised' else s[s.kind == kind]
            if not len(k):
                continue
            pooled = kind == 'pooled_normalised'
            for r, note in [('R_hyb', 'always native+probe+pca4; regret vs prereg 2-arm oracle (negative = hybrid beats the better of native/probe+pca4); tokens = billed'),
                            ('R_oracle3', 'ceiling over {native, probe+pca4, hybrid}; regret vs prereg 2-arm oracle (<= 0); tokens show only the chosen arm')]:
                rows.append(dict(set=sname, kind=kind, rule=r, n=len(k),
                                 mean_regret=np.nan if pooled else k[f'regret_{r}'].mean(),
                                 mean_norm_regret=k[f'normreg_{r}'].mean(), mean_norm_score=k[f'normscore_{r}'].mean(),
                                 mean_score=np.nan if pooled else k[f'score_{r}'].mean(),
                                 n_native=int((k.oracle3_arm == 'native').sum()) if r == 'R_oracle3' else 0,
                                 mean_tokens_per_dataset=k[f'tokens_{r}'].mean(),
                                 tokens_basis='all billed (hybrid)' if r == 'R_hyb' else 'incl. 6 imputed native costs',
                                 label='exploratory', note=note))
            # same rules vs the 3-arm oracle (common ceiling)
            for r in ['R_mod', 'R_emb', 'R_hyb']:
                rows.append(dict(set=sname, kind=kind, rule=r + '_vs_oracle3', n=len(k),
                                 mean_regret=np.nan if pooled else k[f'regret3_{r}'].mean(),
                                 mean_norm_regret=k[f'normreg3_{r}'].mean(), n_native=int((r == 'R_mod') * len(k)),
                                 mean_tokens_per_dataset={'R_mod': k['native_tokens'], 'R_emb': k['emb_tokens'], 'R_hyb': k['hyb_tokens']}[r].mean(),
                                 tokens_basis={'R_mod': 'incl. 6 imputed native costs', 'R_emb': 'flat 12,000', 'R_hyb': 'all billed'}[r],
                                 label='exploratory', note='regret vs the 3-arm oracle (max of native, probe+pca4, hybrid); den = max(oracle3-drop, 0.02)'))
    return pd.DataFrame(rows)


def hybrid_stats(t):
    rows = []
    unit_of = {'classification': 'AUC', 'regression': 'R2', 'pooled_normalised': 'normalised score (arm-drop)/(oracle-drop), floored'}
    for sname, s in HYB_SETS(t).items():
        for kind in ['classification', 'regression', 'pooled_normalised']:
            k = s if kind == 'pooled_normalised' else s[s.kind == kind]
            if not len(k):
                continue
            sc = k['den'] if kind == 'pooled_normalised' else 1.0
            for test, other, name, bname in [('HYB_vs_native', NAT, 'nat', 'native_v4'), ('HYB_vs_emb', EMB, 'emb', EMB),
                                             ('HYB_vs_pca30col', 'pca30col', 'p30', 'pca30col')]:
                d = (k[HYB] - k[other]) / sc
                band = k[f'band_hyb_{name}'] / sc
                rows.append(stat_row(test, 'exploratory', sname, kind, d, band, 'hybrid', bname, unit_of[kind],
                                     f'hybrid minus {bname}; a_wins = hybrid wins; ' + HYB_NOTE_HOLM))
            d3 = (k['oracle3'] - k['oracle']) / sc
            rows.append(stat_row('E_oracle3_vs_oracle2', 'exploratory', sname, kind, d3, np.full(len(k), TIE_MIN) / sc, 'oracle3', 'oracle2',
                                 unit_of[kind], 'ceiling gain from adding the hybrid arm to the menu {native, probe+pca4}; tie band 0.002 (fixed)'))
    st = pd.DataFrame(rows)
    for sname in HYB_SETS(t):
        m = (st.set == sname) & st.test.isin(['HYB_vs_native', 'HYB_vs_emb', 'HYB_vs_pca30col']) & st.kind.isin(['classification', 'regression'])
        st.loc[m, 'holm_p'] = holm(st.loc[m, 'sign_p'].tolist())
    return st


def make_hybrid_figure(t):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    s = t.sort_values('diff_hyb_nat', ascending=False)
    col = {'classification': '#2A6F97', 'regression': '#E07A1F'}
    fig, ax = plt.subplots(figsize=(16, 7.5), dpi=100)
    for i, (ds, r) in enumerate(s.iterrows()):
        ax.bar(i, r.diff_hyb_nat, color=col[r.kind], alpha=1.0 if r.held_out else 0.45,
               edgecolor='black' if r.held_out else col[r.kind], linewidth=1.8 if r.held_out else 0.8,
               hatch='' if r.held_out else '///', zorder=2)
        ax.errorbar(i, r.diff_hyb_nat, yerr=2 * r.diff_hyb_nat_se, color='black', capsize=4, lw=1.4, zorder=3)
    ax.axhline(0, color='#444', lw=1)
    ax.set_xticks(np.arange(len(s)))
    ax.set_xticklabels([f"{d}{' *' if t.loc[d, 'held_out'] else ''}" for d in s.index], rotation=40, ha='right', fontsize=11)
    for lbl, d in zip(ax.get_xticklabels(), s.index):
        if t.loc[d, 'held_out']:
            lbl.set_fontweight('bold')
    ax.set_ylabel('hybrid (native + probe + pca4) minus native_v4  (AUC points / R2 points)', fontsize=11)
    ax.set_title('Does adding our embedding features to native raw text help or hurt? Per text dataset (mean of folds 0,1; bars = +-2 SE of the paired fold difference)\n'
                 'positive = hybrid wins; * and solid bars = 13 held-out datasets; hatched = 6 original datasets. Exploratory.', fontsize=12)
    ax.legend(handles=[Patch(color=col['classification'], label='classification (AUC)'),
                       Patch(color=col['regression'], label='regression (R2)'),
                       Patch(facecolor='white', edgecolor='black', linewidth=1.8, label='held-out'),
                       Patch(facecolor='white', edgecolor='#888', hatch='///', label='original 6')], fontsize=11, loc='upper right')
    ax.grid(axis='y', alpha=0.3, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / 'routing_hybrid.png', dpi=100)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    tab, mean_billed, _ = build_table()
    text = add_oracle(tab[tab.modality == 'text'])
    img = tab[tab.modality == 'image']
    assert len(text) == 19 and text[NAT].notna().all() and len(img) == 11, (len(text), len(img))
    log = lodo(text)
    t = add_rules(text, log)
    t = add_hybrid_rules(load_hybrid_columns(t))     # exploratory hybrid arm; appends columns only

    # --- acceptance: 6 old datasets vs results/native_vs_embeddings.csv
    ref = pd.read_csv(R / 'native_vs_embeddings.csv').set_index('dataset')
    chk = pd.DataFrame({'drop': t['drop'], 'pca30col': t['pca30col'], 'probe': t['probe'], EMB: t[EMB],
                        'native_v4_default': t[NAT]}).loc[ref.index].round(3)
    ok = True
    for c in chk.columns:
        same = np.allclose(chk[c], ref[c].round(3), atol=1e-9)
        ok &= same
        print(f'  acceptance {c:18s} equals native_vs_embeddings.csv to 3 decimals: {same}')
    print('ACCEPTANCE (6 old datasets, 3 decimals):', 'PASS' if ok else 'FAIL')

    # --- outputs
    out = pd.concat([t, img]).reset_index()
    out.to_csv(R / 'routing_table.csv', index=False, float_format='%.6f')
    log.to_csv(R / 'routing_lodo_log.csv', index=False, float_format='%.6f')
    rules = pd.concat([rule_summary(t, mean_billed), hybrid_rule_summary(t)], ignore_index=True)
    rules.to_csv(R / 'routing_rules.csv', index=False, float_format='%.6f')
    st = pd.concat([build_stats(t, img), hybrid_stats(t)], ignore_index=True)
    st.to_csv(R / 'routing_stats.csv', index=False, float_format='%.6f')
    make_figure(t)
    make_hybrid_figure(t)

    # --- print
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print('\nLODO log (feature / direction / threshold chosen per iteration; probe_oof_score threshold is a within-kind percentile):')
    print(log[['heldout', 'held_out_set', 'kind', 'feature', 'direction', 'threshold', 'train_regret', 'n_equal_rules', 'heldout_value', 'chosen_arm']].round(4).to_string(index=False))
    pick = log.groupby(['feature', 'direction']).agg(times=('heldout', 'size'), thr_median=('threshold', 'median'),
                                                     thr_min=('threshold', 'min'), thr_max=('threshold', 'max')).sort_values('times', ascending=False)
    print('\nmost frequent stump choices (all 19 iterations):\n', pick.round(4).to_string())
    lh = log[log.held_out_set].groupby(['feature', 'direction']).size().sort_values(ascending=False)
    print('\nmost frequent stump choices (13 held-out iterations):\n', lh.to_string())
    print('\nrules (mean regret in score units per kind; normalised regret pooled):')
    print(rules[rules.set.isin(['heldout13', 'all19'])][['set', 'kind', 'rule', 'n', 'mean_regret', 'mean_norm_regret', 'n_native', 'mean_tokens_per_dataset']].round(4).to_string(index=False))
    print(f'\nmean billed tokens per native call (26 calls): {mean_billed:.0f}; embedding arm: {EMB_TOKENS}')
    print('\nstats (confirmatory first):')
    cols = ['test', 'label', 'set', 'kind', 'n', 'mean_diff', 'ci_lo', 'ci_hi', 'a_wins', 'ties', 'b_wins', 'sign_p', 'wilcoxon_p', 'holm_p', 'claim']
    print(st[st.set.isin(['heldout13', 'heldout13_no_scimago_RT'])][cols].round(4).to_string(index=False))
    print('\nexploratory, all 19 + image context:')
    print(st[st.set.isin(['all19', 'all19_no_scimago_RT', 'image11'])][cols].round(4).to_string(index=False))
    hs = st[st.test.str.startswith('HYB') | (st.test == 'E_oracle3_vs_oracle2')]
    print('\nHYBRID ARM (exploratory; hybrid minus other arm; Holm only inside this family, per set):')
    print(hs[['test', 'set', 'kind', 'n', 'mean_diff', 'ci_lo', 'ci_hi', 'a_wins', 'ties', 'b_wins', 'sign_p', 'wilcoxon_p', 'holm_p']].round(4).to_string(index=False))
    print('\nhybrid rules (regret vs 2-arm prereg oracle; *_vs_oracle3 vs 3-arm oracle):')
    hr = rules[rules.rule.isin(['R_hyb', 'R_oracle3', 'R_mod_vs_oracle3', 'R_emb_vs_oracle3', 'R_hyb_vs_oracle3']) & rules.set.isin(['heldout13', 'all19'])]
    print(hr[['set', 'kind', 'rule', 'n', 'mean_regret', 'mean_norm_regret', 'mean_tokens_per_dataset']].round(4).to_string(index=False))
    print(f'\nwrote results/routing_{{table,rules,stats}}.csv, results/routing_lodo_log.csv, figures/routing_regret.png, figures/routing_hybrid.png')


if __name__ == '__main__':
    main()
