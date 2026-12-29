"""Estimate the TabPFN-4 token cost of every (dataset, arm) BEFORE spending anything.

`estimate_cost` sends only row/column counts (no data, no quota). Output: results/cost_estimate.csv and a
total for the whole planned run. Needs the token (api_keys.local / TABPFN_TOKEN) but consumes none.
"""
import argparse

import numpy as np
import pandas as pd

import compress
import data
import keys

ap = argparse.ArgumentParser()
ap.add_argument('--datasets', nargs='+', default=list(data.DATASETS))
ap.add_argument('--arms', nargs='+', default=compress.ARMS)
ap.add_argument('--folds', type=int, default=3)
ap.add_argument('--n_estimators', type=int, default=4)
a = ap.parse_args()

tc = keys.init_tabpfn()


def est(n_tr, n_te, n_feat):
    r = tc.estimate_cost(np.zeros((n_tr, n_feat)), np.zeros((n_te, n_feat)), model_version='v4',
                         operation='predict', n_estimators=a.n_estimators)
    return int(r.estimated_cost)


rows = []
for key in a.datasets:
    f = data.load_fold(key, 0)
    n_tr, n_te = len(f.y_train), len(f.y_test)
    for arm in a.arms:
        # (not tprobe: building it would call the API) -> shapes only
        if arm.startswith('tprobe'):
            n_tab = f.X_tab_train.shape[1]
            n_out = 1 if f.task != 'multiclass' else len(f.classes) - 1
            extra = n_out + (4 if arm.endswith('pca4') else 0)
            n_tr1 = int(n_tr * 0.8)
            # 5 fold models, each predicts its ~20 % held-out train rows + all test rows; stage 1 is cached and
            # shared by tprobe and tprobe+pca4, so it is charged to `tprobe` only (if both are in the run)
            stage1 = 5 * est(n_tr1, (n_tr - n_tr1) + n_te, 64)
            stage2 = est(n_tr, n_te, n_tab + extra)
            shared = arm.endswith('pca4') and 'tprobe' in a.arms
            tok, nfeat, calls = (stage2 if shared else stage1 + stage2), n_tab + extra, (1 if shared else 6)
        else:
            X, _ = compress.build_arm(arm, f)
            tok, nfeat, calls = est(n_tr, n_te, X.shape[1]), X.shape[1], 1
        rows.append(dict(dataset=key, arm=arm, n_train=n_tr, n_test=n_te, n_features=nfeat, calls=calls, tokens=tok))
        print(f'{key:13s} {arm:14s} feats {nfeat:4d} calls {calls} tokens {tok:8d}', flush=True)

df = pd.DataFrame(rows)
df.to_csv('results/cost_estimate.csv', index=False)
per_fold = df.tokens.sum()
print(f'\nestimated tokens for ONE fold of everything: {per_fold:,}   x {a.folds} folds = {per_fold * a.folds:,}')
print(tc.get_api_usage())
