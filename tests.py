"""Free tests (no API tokens): leakage and sanity of the compressors, using a local stand-in learner."""
import numpy as np
import pandas as pd

import compress
from data import Fold
from predictors import LocalHGB, primary, score

hgb = LocalHGB()


def make_fold(n_tr=800, n_te=800, d=64, signal=True, task='binary', seed=0):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(n_tr + n_te, d)).astype(np.float32)
    tab = pd.DataFrame({'a': rng.normal(size=n_tr + n_te)})
    if task == 'regression':
        y = (E[:, :3].sum(1) if signal else rng.normal(size=len(E))) + 0.5 * rng.normal(size=len(E))
    else:
        z = E[:, :3].sum(1) + 0.5 * rng.normal(size=len(E))
        y = (z > 0).astype(int) if signal else rng.integers(0, 2, len(E))
    return Fold('synthetic', 0, task, tab[:n_tr].reset_index(drop=True), tab[n_tr:].reset_index(drop=True),
                y[:n_tr], y[n_tr:], [('text', E[:n_tr], E[n_tr:])], np.array([0, 1]) if task != 'regression' else None)


def run(fold, arm):
    Xtr, Xte = compress.build_arm(arm, fold)
    pred = hgb(Xtr, fold.y_train, Xte, fold.task, 2 if fold.task != 'regression' else None)
    return primary(fold.task, score(fold.task, fold.y_test, pred)), Xtr.shape[1]


def test_signal_helps_and_placebo_does_not():
    f = make_fold(signal=True)
    drop, _ = run(f, 'drop'); probe, _ = run(f, 'probe'); plc, _ = run(f, 'placebo_probe')
    print(f'  signal:  drop {drop:.3f}  probe {probe:.3f}  placebo_probe {plc:.3f}')
    assert probe > drop + 0.25, 'probe feature should recover the embedding signal'
    assert abs(plc - drop) < 0.07, 'placebo (shuffled embeddings) must not help'


def test_noise_target_gives_no_gain():
    """If the label has no relation to anything, a leak-free pipeline stays at chance on the test set."""
    f = make_fold(signal=False)
    for arm in ('drop', 'probe', 'pca8', 'probe+pca4'):
        s, _ = run(f, arm)
        print(f'  noise target, {arm:11s}: AUC {s:.3f}')
        assert abs(s - 0.5) < 0.07, f'{arm} leaks label information (AUC {s:.3f} on a pure-noise target)'


def test_regression_probe():
    f = make_fold(signal=True, task='regression')
    drop, _ = run(f, 'drop'); probe, _ = run(f, 'probe'); plc, _ = run(f, 'placebo_probe')
    print(f'  regression: drop R2 {drop:.3f}  probe {probe:.3f}  placebo {plc:.3f}')
    assert probe > drop + 0.3 and plc < drop + 0.1


def test_feature_counts():
    f = make_fold()
    for arm, extra in [('drop', 0), ('pca1', 1), ('pca8', 8), ('probe', 1), ('probe+pca4', 5), ('placebo_pca8', 8)]:
        _, n = run(f, arm)
        assert n == 1 + extra, (arm, n)


def test_oof_train_feature_is_not_in_sample():
    """The train feature must be out-of-fold: a leak (in-sample probe) would be far MORE accurate on the train
    rows than on test rows. The test feature is an average of 5 fold models, so it can be somewhat BETTER than
    the single-model OOF train feature (standard stacking behaviour; documented as a limitation)."""
    from sklearn.metrics import roc_auc_score
    f = make_fold(n_tr=300, d=200, signal=True)
    Etr, Ete = compress.concat_rich(f)
    Ftr, Fte = compress.probe_oof(Etr, f.y_train, Ete, 'binary', 2, compress.LinearProbe())
    a_tr, a_te = roc_auc_score(f.y_train, Ftr[:, 0]), roc_auc_score(f.y_test, Fte[:, 0])
    Ltr, _ = compress.leaky_probe(Etr, f.y_train, Ete, 'binary', 2, compress.LinearProbe())
    a_in = roc_auc_score(f.y_train, Ltr[:, 0])
    print(f'  probe AUC: train OOF {a_tr:.3f} | test {a_te:.3f} | leaky in-sample {a_in:.3f}')
    assert a_tr <= a_te + 0.03 and a_tr < a_in - 0.1


def test_leaky_probe_runs():
    """Ablation arm only checked for plumbing (it is an empirical question whether leakage hurts downstream;
    on this synthetic data it does not necessarily). Feature count must match the probe arm."""
    f = make_fold(n_tr=300, d=200, signal=True)
    ok, n1 = run(f, 'probe'); bad, n2 = run(f, 'leaky_probe')
    print(f'  downstream test AUC: OOF probe {ok:.3f}   leaky probe {bad:.3f} (informational)')
    assert n1 == n2


def test_stage1_cache(tmp=None):
    import tempfile
    f = make_fold()
    with tempfile.TemporaryDirectory() as d:
        a, _ = compress.build_arm('probe', f, cache_dir=d)
        b, _ = compress.build_arm('probe+pca4', f, cache_dir=d)      # must reuse the same stage-1 column
        assert np.allclose(a['probe_0'].to_numpy(), b['probe+pca4_0'].to_numpy())


# ---------------------------------------------------------------- routing analysis (09_routing.py); no network, no keys
def _routing():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('routing09', Path(__file__).parent / '09_routing.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synthetic_routing_table(rt, seed=0):
    """19 fake text datasets: native beats probe+pca4 iff the median text length is above 200."""
    rng = np.random.default_rng(seed)
    n = 19
    ln = np.concatenate([rng.uniform(30, 190, 9), rng.uniform(215, 600, 10)])      # clear gap around 200
    rng.shuffle(ln)
    emb = rng.uniform(0.5, 0.9, n)
    drop = emb - rng.uniform(0.1, 0.3, n)
    win = ln > 200
    nat = np.where(win, emb + 0.05, emb - 0.05)
    t = pd.DataFrame({
        'kind': np.where(np.arange(n) % 2 == 0, 'classification', 'regression'),
        'rich_len_median_mean': ln,
        'rich_unique_ratio_mean': rng.uniform(0.3, 1.0, n),
        'rich_numeric_frac_max': rng.uniform(0, 0.5, n),
        'probe_oof_score': rng.uniform(0.3, 0.9, n),
        rt.NAT: nat, rt.EMB: emb, 'drop': drop,
        'band_emb': 0.002, 'band_p30': 0.002, 'pca30col': emb, 'native_tokens': 14000.0, 'emb_tokens': 12000,
        'held_out': False}, index=[f'fake_{i}' for i in range(n)])
    return t, win


def test_routing_stump_recovers_synthetic_rule():
    rt = _routing()
    t, win = _synthetic_routing_table(rt)
    log = rt.lodo(t).set_index('heldout')
    right = sum((log.loc[d, 'chosen_arm'] == 'native') == bool(w) for d, w in zip(t.index, win))
    feats = log.feature.value_counts().to_dict()
    print(f'  synthetic stump: {right}/19 held-out datasets routed correctly; features picked {feats}')
    assert right >= 17


def test_routing_stump_is_leakage_free():
    """A held-out dataset's own outcome scores must not influence its own LODO choice (real results, no network)."""
    rt = _routing()
    tab, _, _ = rt.build_table()
    text = rt.add_oracle(tab[tab.modality == 'text'])
    base = rt.lodo(text).set_index('heldout')
    cols = ['feature', 'direction', 'threshold', 'chosen_arm']
    for h in text.index:
        for dn, de, dd in [(+1.0, -1.0, +1.0), (-1.0, +1.0, -1.0), (+1.0, +1.0, -1.0)]:
            p = text.copy()
            p.loc[h, rt.NAT] += dn
            p.loc[h, rt.EMB] += de
            p.loc[h, 'drop'] += dd
            p = rt.add_oracle(p)
            got = rt.lodo(p).set_index('heldout').loc[h, cols]
            assert (got.values == base.loc[h, cols].values).all(), f'{h}: choice changed when its own outcomes were perturbed'
    print('  perturbing each held-out dataset\'s own scores by +-1.0 leaves its stump choice unchanged (19 datasets x 3 perturbations)')


def test_routing_oracle_regret_is_zero():
    rt = _routing()
    t, _ = _synthetic_routing_table(rt)
    t = rt.add_oracle(t)
    t = rt.add_rules(t, rt.lodo(t))
    assert np.allclose(t['regret_R_oracle'], 0) and (t['regret_R_mod'] >= -1e-12).all() and (t['regret_R_emb'] >= -1e-12).all()
    tab, _, _ = rt.build_table()
    real = rt.add_oracle(tab[tab.modality == 'text'])
    real = rt.add_rules(real, rt.lodo(real))
    assert np.allclose(real['regret_R_oracle'], 0) and (real[[f'regret_R_{r}' for r in ('emb', 'mod', 'stump')]] >= -1e-12).all().all()
    print(f'  oracle regret: synthetic {t.regret_R_oracle.abs().max():.1e}, real {real.regret_R_oracle.abs().max():.1e}')


def test_routing_hybrid_rule_plumbing():
    """R_hyb / 3-arm oracle columns on a synthetic table (no network): oracle3 >= every arm, regret3 >= 0, R_hyb regret = oracle2 - hybrid."""
    rt = _routing()
    t, _ = _synthetic_routing_table(rt)
    rng = np.random.default_rng(1)
    t = rt.add_oracle(t)
    t = rt.add_rules(t, rt.lodo(t))
    t[rt.HYB] = t[rt.EMB] + rng.uniform(-0.03, 0.06, len(t))
    t['hyb_tokens'] = 14000.0
    t = rt.add_hybrid_rules(t)
    assert (t.oracle3 >= t[[rt.NAT, rt.EMB, rt.HYB]].max(axis=1) - 1e-12).all() and (t.oracle3 >= t.oracle - 1e-12).all()
    assert np.allclose(t.regret_R_hyb, t.oracle - t[rt.HYB]) and (t.regret_R_oracle3 <= 1e-12).all()
    assert all((t[f'regret3_{r}'] >= -1e-12).all() for r in ('R_mod', 'R_emb', 'R_hyb'))
    t['held_out'] = [i < 13 for i in range(len(t))]
    rt_rules = rt.hybrid_rule_summary(t)
    assert {'R_hyb', 'R_oracle3', 'R_hyb_vs_oracle3'} <= set(rt_rules.rule) and (rt_rules.label == 'exploratory').all()
    for d, col in [('nat', rt.NAT), ('emb', rt.EMB), ('p30', 'pca30col')]:
        t[f'band_hyb_{d}'] = 0.002
    st = rt.hybrid_stats(t)
    row = st[(st.test == 'HYB_vs_emb') & (st.set == 'all19') & (st.kind == 'classification')].iloc[0]
    k = t[t.kind == 'classification']
    assert row.n == len(k) and np.isclose(row.mean_diff, (k[rt.HYB] - k[rt.EMB]).mean()) and row.a_wins + row.ties + row.b_wins == row.n
    assert st[st.test.str.startswith('HYB')].label.eq('exploratory').all() and st.loc[st.test.str.startswith('HYB') & (st.kind != 'pooled_normalised'), 'holm_p'].notna().all()
    print('  R_hyb, oracle3, vs-oracle3 regrets and hybrid stats plumbing consistent on a synthetic table')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            print(name); fn()
    print('all tests passed')
