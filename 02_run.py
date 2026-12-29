"""Run the arms against TabPFN-4. Every (dataset, fold, arm) is cached as one JSON file, so the run can be
stopped and restarted without paying twice.

  python 02_run.py --datasets sentiment --folds 0 --arms drop probe          # tiny pilot
  python 02_run.py                                                           # everything planned
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

import compress
import data
from predictors import ApiPredictor, LocalHGB, primary, score

CACHE = Path('cache')
STAGE1 = CACHE / 'stage1'          # stage-1 features (OOF predictions), reused by tprobe / tprobe+pca4
ap = argparse.ArgumentParser()
ap.add_argument('--datasets', nargs='+', default=list(data.DATASETS))
ap.add_argument('--breadth', action='store_true', help='the 18 extra datasets instead of the 12 deep ones')
ap.add_argument('--arms', nargs='+', default=None)
ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2])
ap.add_argument('--local', action='store_true', help='use the free local stand-in learner (testing only)')
ap.add_argument('--tag', default='api')
ap.add_argument('--cheap', action='store_true', help='only the cheap arms (breadth run)')
a = ap.parse_args()
if a.breadth and a.datasets == list(data.DATASETS):
    a.datasets = list(data.DATASETS_BREADTH)
if a.arms is None:
    a.arms = compress.CHEAP_ARMS if a.cheap else compress.ARMS

predictor = LocalHGB() if a.local else ApiPredictor()
CACHE.mkdir(exist_ok=True)
STAGE1.mkdir(exist_ok=True)
Path('results').mkdir(exist_ok=True)

for fold_i in a.folds:                  # fold-major: every dataset gets fold 0 first, so a stopped run is balanced
    for key in a.datasets:
        fold = None
        for arm in a.arms:
            path = CACHE / f'{a.tag}__{key}__f{fold_i}__{arm}.json'
            if path.exists():
                continue
            if fold is None:
                fold = data.load_fold(key, fold_i)
            n_classes = len(fold.classes) if fold.classes is not None else None
            t = time.time()
            c0, tok0 = getattr(predictor, 'calls', 0), getattr(predictor, 'est_tokens', 0)
            Xtr, Xte = compress.build_arm(arm, fold, predictor=predictor, cache_dir=STAGE1 / a.tag)
            pred = predictor(Xtr, fold.y_train, Xte, fold.task, n_classes)
            s = score(fold.task, fold.y_test, pred)
            rec = dict(dataset=key, fold=fold_i, arm=arm, task=fold.task, n_train=len(fold.y_train),
                       n_test=len(fold.y_test), n_features=int(Xtr.shape[1]), primary=primary(fold.task, s),
                       n_rich_cols=len(fold.rich), seconds=round(time.time() - t, 1),
                       api_calls=getattr(predictor, 'calls', 0) - c0,
                       est_tokens=getattr(predictor, 'est_tokens', 0) - tok0, **s)
            path.write_text(json.dumps(rec))
            print(f'{key:13s} f{fold_i} {arm:14s} feats {Xtr.shape[1]:4d}  {"R2" if fold.task=="regression" else "AUC"} '
                  f'{rec["primary"]:.4f}  ({rec["seconds"]}s, {rec["api_calls"]} calls, ~{rec["est_tokens"]:,} tok)', flush=True)

rows = [json.loads(p.read_text()) for p in sorted(CACHE.glob(f'{a.tag}__*.json'))]
pd.DataFrame(rows).to_csv(f'results/runs_{a.tag}.csv', index=False)
print(f'wrote results/runs_{a.tag}.csv ({len(rows)} runs)')
