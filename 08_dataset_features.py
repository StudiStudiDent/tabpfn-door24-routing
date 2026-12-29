"""Dataset-level features for the routing study (ROUTING_PREREG.md). Free: no TabPFN API, no keys.

Writes results/dataset_features.csv: one row per (dataset, fold) for all 30 datasets (data.ALL_DATASETS), folds 0
and 1. Everything is computed on the TRAIN rows of the fold only (the same capped, subsampled rows that
data.load_fold returns, i.e. fold.train_index into multabench's x_train). Test rows are never read.

Feature definitions (the pre-registration leaves them unpinned in code; this file pins them):

  modality, task, n_classes   from data.ALL_DATASETS / fold.task / len(fold.classes) (0 for regression)
  n_train                     number of train rows after the cap (<= 2000)
  n_tab_cols                  number of non-rich columns (fold.X_tab_train.shape[1])
  n_rich_cols                 number of rich columns (columns with cached embeddings: text or image)

  For each rich column c (text datasets only; raw strings re-read from multabench with the same row subsample as
  05_native_text.py; cast to string, missing values dropped):
    len_c        median character length of the values
    uniq_c       n_unique / n over the non-missing values
    num_c        share of values for which pd.to_numeric(v, errors='coerce') is not NaN (a value that is a
                 number or a numeric string counts; dates do NOT count as numeric)
    trunc_c      share of values with length > 2500 characters (the client truncation limit)
  rich_len_median_mean        mean over rich columns of len_c
  rich_len_median_max         max over rich columns of len_c
  rich_unique_ratio_mean      mean over rich columns of uniq_c
  rich_numeric_frac_max       max over rich columns of num_c
  frac_trunc2500              max over rich columns of trunc_c
  Image datasets: the five text-length features above are NaN by design (the rich column holds image files).

  probe_oof_score   LinearProbe (compress.probe_oof, 5-fold, seed 0, same recipe as the 'probe' arm) on the
                    concatenated embeddings; its out-of-fold predictions on the train rows are scored with
                    predictors.score / predictors.primary: binary AUC, multiclass macro one-vs-rest AUC
                    (probabilities completed to C columns, last column = 1 - sum of the C-1 features),
                    regression R2.
  hgb_drop_score    LocalHGB (HistGradientBoosting, random_state 0) on the tabular columns only (no rich
                    columns), 3-fold CV on the train rows (stratified for classification, shuffle, seed 0);
                    predictions pooled out-of-fold, then scored the same way as probe_oof_score. If a
                    dataset has no tabular column, a constant predictor is scored (AUC 0.5, R2 about 0).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

import compress
import data
import predictors

OUT = Path(__file__).parent / 'results' / 'dataset_features.csv'
FOLDS = (0, 1)
TRUNC = 2500


def raw_text_columns(key, fold):
    """Raw strings of the rich columns for the same train rows as the fold (as in 05_native_text.py)."""
    did_name, _ = data.ALL_DATASETS[key]
    sp = data.mb.load_split(data.mb.MulTaBenchDatasetID[did_name], fold.fold, with_image_files=False)
    return {c: sp.x_train[c].iloc[fold.train_index].reset_index(drop=True) for c, _, _ in fold.rich}


def text_features(cols):
    lens, uniqs, nums, truncs = [], [], [], []
    for s in cols.values():
        s = s.dropna().astype('string')
        n = max(len(s), 1)
        L = s.str.len()
        lens.append(float(L.median()))
        uniqs.append(s.nunique() / n)
        nums.append(float(pd.to_numeric(s, errors='coerce').notna().mean()))
        truncs.append(float((L > TRUNC).mean()))
    return dict(rich_len_median_mean=float(np.mean(lens)), rich_len_median_max=float(np.max(lens)),
                rich_unique_ratio_mean=float(np.mean(uniqs)), rich_numeric_frac_max=float(np.max(nums)),
                frac_trunc2500=float(np.max(truncs)))


def _oof_to_proba(F, task, n_classes):
    if task == 'binary':
        return np.hstack([1 - F, F])
    last = np.clip(1 - F.sum(1, keepdims=True), 0, 1)
    return np.hstack([F, last])


def probe_score(fold):
    Etr, _ = compress.concat_rich(fold)
    n_classes = len(fold.classes) if fold.classes is not None else 0
    F, _ = compress.probe_oof(Etr, fold.y_train, Etr[:2], fold.task, n_classes, compress.LinearProbe(), seed=0)
    pred = F[:, 0] if fold.task == 'regression' else _oof_to_proba(F, fold.task, n_classes)
    return predictors.primary(fold.task, predictors.score(fold.task, fold.y_train, pred))


def hgb_drop_score(fold):
    X, y, task = fold.X_tab_train, fold.y_train, fold.task
    n_classes = len(fold.classes) if fold.classes is not None else 0
    if X.shape[1] == 0:
        pred = np.full(len(y), y.mean()) if task == 'regression' else np.tile(np.bincount(y, minlength=n_classes) / len(y), (len(y), 1))
        if task != 'regression':
            pred = pred + np.random.default_rng(0).normal(0, 1e-9, pred.shape)
    else:
        if task == 'regression':
            splits = KFold(3, shuffle=True, random_state=0).split(X)
            pred = np.zeros(len(y))
        else:
            splits = StratifiedKFold(3, shuffle=True, random_state=0).split(X, y)
            pred = np.zeros((len(y), n_classes))
        hgb = predictors.LocalHGB()
        for tr, va in splits:
            pred[va] = hgb(X.iloc[tr], y[tr], X.iloc[va], task, n_classes)
    return predictors.primary(task, predictors.score(task, y, pred))


def main():
    rows, t0 = [], time.time()
    for key, (_, modality) in data.ALL_DATASETS.items():
        for f in FOLDS:
            t = time.time()
            fold = data.load_fold(key, f)
            row = dict(dataset=key, fold=f, modality=modality, task=fold.task,
                       n_classes=len(fold.classes) if fold.classes is not None else 0,
                       n_train=len(fold.y_train), n_tab_cols=fold.X_tab_train.shape[1], n_rich_cols=len(fold.rich))
            if modality == 'text':
                row.update(text_features(raw_text_columns(key, fold)))
            else:
                row.update({k: np.nan for k in ('rich_len_median_mean', 'rich_len_median_max',
                                                'rich_unique_ratio_mean', 'rich_numeric_frac_max', 'frac_trunc2500')})
            row['probe_oof_score'] = probe_score(fold)
            row['hgb_drop_score'] = hgb_drop_score(fold)
            rows.append(row)
            print(f'{key:16s} f{f} {modality:5s} {time.time() - t:5.1f}s probe={row["probe_oof_score"]:.3f} '
                  f'hgb={row["hgb_drop_score"]:.3f}', flush=True)
    cols = ['dataset', 'fold', 'modality', 'task', 'n_classes', 'n_train', 'n_tab_cols', 'n_rich_cols',
            'rich_len_median_mean', 'rich_len_median_max', 'rich_unique_ratio_mean', 'rich_numeric_frac_max',
            'frac_trunc2500', 'probe_oof_score', 'hgb_drop_score']
    df = pd.DataFrame(rows)[cols]
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f'wrote {OUT} ({len(df)} rows) in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    sys.exit(main())
