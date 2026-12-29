"""Compressors: turn the rich-column embeddings of a fold into a few numeric features for TabPFN.

Everything is fit on TRAIN rows only. Features for train rows are out-of-fold (OOF) wherever a label is used,
so TabPFN never sees a train feature that was computed with that row's own label.

Arms (k = total number of features handed over for ALL rich columns of a table together):
  drop            no rich features (the required baseline)
  pca{k}          unsupervised: first k principal components of the concatenated embeddings
  pca30col        PCA-30 per rich column, as the MulTaBench leaderboard does (reference, not a budget arm)
  probe           1 feature (C-1 for multiclass): OOF predictions of a linear probe on the full embedding
  tprobe          same, but stage 1 is TabPFN itself reading a PCA-64 view of the embedding
  probe+pca4      probe features plus 4 PCA components
  placebo_probe   the `probe` recipe on row-shuffled embeddings (separate permutation for train and test)
  placebo_pca{k}  PCA-k of row-shuffled embeddings (same number of extra columns, no real information)
  leaky_probe     ablation: the probe fitted and read on the SAME train rows (in-sample, no out-of-fold) - shows why OOF matters

Test features: the 5 fold models each predict their held-out train rows AND the test rows in one call; the test
feature is the average over the 5 models (no extra full-train fit, and test/train features come from the same kind
of model).
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')


# ------------------------------------------------------------------ helpers
def concat_rich(fold):
    Etr = np.hstack([e for _, e, _ in fold.rich])
    Ete = np.hstack([e for _, _, e in fold.rich])
    return Etr, Ete


def shuffled(Etr, Ete, seed):
    """Break the link between embedding and row: separate permutation for train and test."""
    rng = np.random.default_rng(seed)
    return Etr[rng.permutation(len(Etr))], Ete[rng.permutation(len(Ete))]


def pca_features(Etr, Ete, k, seed=0):
    k = min(k, Etr.shape[1], Etr.shape[0] - 1)
    p = PCA(n_components=k, random_state=seed).fit(Etr)
    return p.transform(Etr), p.transform(Ete)


def pca_per_column(fold, k=30, seed=0):
    parts_tr, parts_te = [], []
    for _, etr, ete in fold.rich:
        a, b = pca_features(etr, ete, k, seed)
        parts_tr.append(a), parts_te.append(b)
    return np.hstack(parts_tr), np.hstack(parts_te)


def _splitter(task, y, n_splits, seed):
    if task != 'regression':
        n_splits = int(max(2, min(n_splits, np.bincount(y).min())))
        return StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    return KFold(n_splits, shuffle=True, random_state=seed)


def _n_out(task, n_classes):
    return 1 if task in ('binary', 'regression') else n_classes - 1


def _to_features(pred, task):
    """probabilities (n,C) -> (n,1) for binary (p of class 1) or (n,C-1); regression (n,) -> (n,1)."""
    if task == 'regression':
        return np.asarray(pred, float).reshape(-1, 1)
    pred = np.asarray(pred, float)
    return pred[:, 1:2] if task == 'binary' else pred[:, :-1]


# ------------------------------------------------------------------ stage-1 learners
class LinearProbe:
    """Fixed recipe for every dataset: standardise, then ridge / logistic regression with internal CV for
    the regularisation strength. No per-dataset tuning."""

    def fit_predict(self, Ftr, ytr, Fte, task, classes_n=None):
        sc = StandardScaler().fit(Ftr)
        A, B = sc.transform(Ftr), sc.transform(Fte)
        if task == 'regression':
            m = RidgeCV(alphas=np.logspace(1, 5, 9)).fit(A, ytr)
            return m.predict(B)
        m = LogisticRegressionCV(Cs=[1e-4, 1e-3, 1e-2, 1e-1, 1.0], cv=3, max_iter=300, n_jobs=1).fit(A, ytr)
        proba = np.zeros((len(B), classes_n))
        proba[:, m.classes_] = m.predict_proba(B)
        return proba


class TabPFNProbe:
    """Stage 1 is TabPFN itself, reading a PCA-64 view of the embedding (needs a predictor)."""

    def __init__(self, predictor, k=64):
        self.predictor, self.k = predictor, k

    def fit_predict(self, Ftr, ytr, Fte, task, classes_n=None):
        a, b = pca_features(Ftr, Fte, self.k)
        cols = [f'e{i}' for i in range(a.shape[1])]
        return self.predictor(pd.DataFrame(a, columns=cols), ytr, pd.DataFrame(b, columns=cols), task, classes_n)


def probe_oof(Etr, ytr, Ete, task, n_classes, learner, seed=0, n_splits=5):
    """OOF predictions for train rows. Each fold model predicts its held-out train rows and the test rows in ONE
    call; the test feature is the mean over the fold models."""
    n_out = _n_out(task, n_classes)
    Ftr = np.zeros((len(Etr), n_out))
    Fte = np.zeros((len(Ete), n_out))
    splits = list(_splitter(task, ytr, n_splits, seed).split(Etr, ytr if task != 'regression' else None))
    for tr, va in splits:
        pred = _to_features(learner.fit_predict(Etr[tr], ytr[tr], np.vstack([Etr[va], Ete]), task, n_classes), task)
        Ftr[va] = pred[:len(va)]
        Fte += pred[len(va):] / len(splits)
    return Ftr, Fte


def leaky_probe(Etr, ytr, Ete, task, n_classes, learner):
    """Ablation only: probe fitted on all train rows and read on those same rows (in-sample)."""
    pred = _to_features(learner.fit_predict(Etr, ytr, np.vstack([Etr, Ete]), task, n_classes), task)
    return pred[:len(Etr)], pred[len(Etr):]


def _cached(cache_dir, name, fn):
    """Stage-1 features cost API tokens (tprobe) or time: keep them on disk, keyed by (dataset, fold, learner)."""
    if cache_dir is None:
        return fn()
    from pathlib import Path
    p = Path(cache_dir) / f'{name}.npz'
    if p.exists():
        z = np.load(p)
        return z['tr'], z['te']
    tr, te = fn()
    p.parent.mkdir(exist_ok=True)
    np.savez(p, tr=tr, te=te)
    return tr, te


# ------------------------------------------------------------------ arms
PCA_KS = (1, 2, 4, 8, 32)
ARMS = (['drop'] + [f'pca{k}' for k in PCA_KS] + ['pca30col', 'probe', 'probe+pca4', 'tprobe', 'tprobe+pca4',
        'placebo_probe', 'placebo_pca8', 'leaky_probe'])
# cheap arms (one TabPFN call each) for the breadth run over many datasets
CHEAP_ARMS = ['drop', 'pca4', 'pca30col', 'probe', 'probe+pca4', 'placebo_probe']


def build_arm(arm, fold, predictor=None, seed=0, cache_dir=None):
    """Return (X_train, X_test) DataFrames for the arm: tabular columns + compressed rich features."""
    Xtr, Xte = fold.X_tab_train.copy(), fold.X_tab_test.copy()
    if arm == 'drop':
        return Xtr, Xte
    Etr, Ete = concat_rich(fold)
    n_classes = len(fold.classes) if fold.classes is not None else 0
    if arm.startswith('placebo'):
        Etr, Ete = shuffled(Etr, Ete, seed + 17)
    ident = f'{fold.name}__f{fold.fold}'

    def stage1(kind):                 # kind: 'probe' | 'tprobe' | 'placebo_probe'
        learner = TabPFNProbe(predictor) if kind == 'tprobe' else LinearProbe()
        return _cached(cache_dir, f'{ident}__stage1_{kind}',
                       lambda: probe_oof(Etr, fold.y_train, Ete, fold.task, n_classes, learner, seed))

    if arm == 'pca30col':
        F = pca_per_column(fold, 30, seed)
    elif arm.startswith('placebo_pca'):
        F = pca_features(Etr, Ete, int(arm.replace('placebo_pca', '')), seed)
    elif arm.startswith('pca'):
        F = pca_features(Etr, Ete, int(arm[3:]), seed)
    elif arm in ('probe', 'placebo_probe', 'tprobe'):
        F = stage1(arm)
    elif arm == 'leaky_probe':
        F = leaky_probe(Etr, fold.y_train, Ete, fold.task, n_classes, LinearProbe())
    elif arm in ('probe+pca4', 'tprobe+pca4'):
        P = stage1(arm.split('+')[0])
        Q = pca_features(Etr, Ete, 4, seed)
        F = (np.hstack([P[0], Q[0]]), np.hstack([P[1], Q[1]]))
    else:
        raise ValueError(arm)
    cols = [f'{arm}_{i}' for i in range(F[0].shape[1])]
    Xtr = pd.concat([Xtr, pd.DataFrame(F[0], columns=cols)], axis=1)
    Xte = pd.concat([Xte, pd.DataFrame(F[1], columns=cols)], axis=1)
    return Xtr, Xte
