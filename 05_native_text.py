"""Reference arm: let TabPFN read the raw text columns itself (no embeddings from us).

Needs the raw strings, which data.load_fold does not keep, so they are re-read here with the SAME row subsample
(fold.train_index / fold.test_index). Compares against the other arms in results/runs_api.csv.

  python 05_native_text.py --models v4_default v3.5_default --datasets sentiment fake_job --folds 0     (old tag 'native')

Newer runs (cost-controlled):
  python 05_native_text.py --tag native2 --datasets jigsaw rotten_tomatoes --folds 0 --dry-run          # plan only
  python 05_native_text.py --tag native2 --datasets jigsaw rotten_tomatoes --folds 0                    # real, 2 calls
  python 05_native_text.py --tag native2 --datasets ... --folds 0 1 --with-arm probe+pca4
  python 05_native_text.py --tag localtest --local --datasets sentiment --folds 0                       # free, no API

Cost control in real mode: billed tokens per call are the difference of the account's `current_usage` before and
after the call (stored as `billed_tokens` in the result JSON). A preflight aborts if the planned calls could push the
account past --max-frac of its limit; --max-billed stops the run once this run has billed more than that.
Only integers (current_usage, usage_limit) are ever printed; the token is never touched in this file.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

import data
from predictors import ApiPredictor, LocalHGB, primary, score

PER_CALL_MAX = 40_300        # conservative upper bound of tokens for one call (preflight)
PER_CALL_FALLBACK = 12_000   # typical estimate when estimate_cost cannot be asked (dry-run is fully offline)

ap = argparse.ArgumentParser()
ap.add_argument('--datasets', nargs='+', default=['sentiment', 'fake_job', 'kickstarter', 'michelin', 'book_price', 'mercari'])
ap.add_argument('--models', nargs='+', default=['v4_default'])
ap.add_argument('--folds', nargs='+', type=int, default=[0, 1])
ap.add_argument('--tag', default='native', help="cache/result tag; 'native' = old runs (still readable), use native2 for new")
ap.add_argument('--dry-run', action='store_true', help='list planned calls and an estimated cost; no fit/predict/billing call')
ap.add_argument('--local', action='store_true', help='free pipeline test: LocalHGB, no API, keys are never imported')
ap.add_argument('--with-arm', choices=['probe+pca4'], default=None, help='hybrid: raw strings + compress.build_arm features')
ap.add_argument('--seed', type=int, default=None, help='random_state for TabPFN (also seeds the probe); adds suffix _s{seed}')
ap.add_argument('--max-billed', type=int, default=900_000, help='stop once this run has billed more tokens than this')
ap.add_argument('--max-frac', type=float, default=0.95, help='preflight: abort if usage + planned*40300 > max_frac*limit')
a = ap.parse_args()

for k in a.datasets:
    if k not in data.ALL_DATASETS:
        sys.exit(f'unknown dataset key {k!r}; valid: {sorted(data.ALL_DATASETS)}')

CACHE = Path('cache')
CACHE.mkdir(exist_ok=True)
Path('results').mkdir(exist_ok=True)
models = ['local_hgb'] if a.local else a.models
suffix = (f'+{a.with_arm}' if a.with_arm else '') + (f'_s{a.seed}' if a.seed is not None else '')


def cache_path(key, fold_i, model):
    return CACHE / f'{a.tag}__{key}__f{fold_i}__{model}{suffix}.json'


plan = [(key, fold_i, model) for fold_i in a.folds for key in a.datasets for model in models
        if not cache_path(key, fold_i, model).exists()]

# ------------------------------------------------------------------ dry run: nothing leaves this machine
if a.dry_run:
    print(f'DRY RUN  tag={a.tag}  arm suffix={suffix or "(none)"}  local={a.local}')
    for key, fold_i, model in plan:
        print(f'  planned: {key:16s} f{fold_i} {model:13s} -> {cache_path(key, fold_i, model).name}')
    n = len(plan)
    print(f'{n} planned calls ({len(a.datasets) * len(a.folds) * len(models) - n} already cached).')
    print(f'estimated cost: {n} x {PER_CALL_FALLBACK:,} = {n * PER_CALL_FALLBACK:,} tokens '
          f'(FALLBACK of {PER_CALL_FALLBACK:,} per call: estimate_cost needs token + network, not used in a dry run); '
          f'worst case at {PER_CALL_MAX:,}/call = {n * PER_CALL_MAX:,}')
    print('no fit/predict call and no billing call were made.')
    sys.exit(0)


# ------------------------------------------------------------------ real-mode helpers (never print token/headers)
def read_usage():
    """(current_usage, usage_limit) as ints from the server's usage endpoint; nothing else is kept or printed."""
    from tabpfn_client.client import ServiceClient
    from tabpfn_client.config import get_access_token
    r = ServiceClient.get_api_usage(get_access_token())
    return int(r['current_usage']), int(r['usage_limit'])


def predictor_for(model):
    if a.local:
        return LocalHGB()
    return ApiPredictor(model_path=model, text_handling='advanced' if model.startswith('v3.5') else None,
                        random_state=a.seed)


def local_codes(Xtr, Xte):
    """LocalHGB cannot read strings: code them as categories with the TRAIN categories."""
    Xtr, Xte = Xtr.copy(), Xte.copy()
    for c in Xtr.columns:
        if Xtr[c].dtype == object:
            cats = pd.Categorical(Xtr[c].astype('string')).categories
            Xtr[c] = pd.Categorical(Xtr[c].astype('string'), categories=cats)
            Xte[c] = pd.Categorical(Xte[c].astype('string'), categories=cats)
    return Xtr, Xte


billed_run = 0
if plan and not a.local:
    predictors = {m: predictor_for(m) for m in models}          # imports keys here, nowhere else
    try:
        cur, lim = read_usage()
    except Exception as e:                                      # type only: never echo a message that could carry headers
        sys.exit(f'ABORT: cannot read the account usage ({type(e).__name__}); cost control needs it.')
    print(f'usage before: current_usage={cur} usage_limit={lim}; planned calls={len(plan)}', flush=True)
    if lim != -1 and cur + len(plan) * PER_CALL_MAX > a.max_frac * lim:
        sys.exit(f'PREFLIGHT ABORT: {cur} + {len(plan)}*{PER_CALL_MAX} = {cur + len(plan) * PER_CALL_MAX} '
                 f'> {a.max_frac}*{lim} = {a.max_frac * lim:.0f}')
    usage_now = cur
else:
    predictors = {m: predictor_for(m) for m in models}

stopped = False
for key, fold_i, model in plan:
    if stopped:
        break
    path = cache_path(key, fold_i, model)
    fold = data.load_fold(key, fold_i)
    did_name, _ = data.ALL_DATASETS[key]
    sp = data.mb.load_split(data.mb.MulTaBenchDatasetID[did_name], fold_i, with_image_files=False)
    raw_cols = [c for c, _, _ in fold.rich]
    if a.with_arm:                                  # tabular + compressed embedding features (+ raw strings below)
        import compress
        Xtr, Xte = compress.build_arm(a.with_arm, fold, seed=a.seed or 0)
    else:
        Xtr, Xte = fold.X_tab_train.copy(), fold.X_tab_test.copy()
    for c in raw_cols:                              # raw strings, same rows as the embeddings
        Xtr[c] = sp.x_train[c].iloc[fold.train_index].astype('string').reset_index(drop=True).astype(object)
        Xte[c] = sp.x_test[c].iloc[fold.test_index].astype('string').reset_index(drop=True).astype(object)
    if a.local:
        Xtr, Xte = local_codes(Xtr, Xte)
    pred_fn = predictors[model]
    n_classes = len(fold.classes) if fold.classes is not None else None
    arm = f'native_{model}{suffix}'
    base = dict(dataset=key, fold=fold_i, arm=arm, with_arm=a.with_arm, seed=a.seed, local=a.local)
    t = time.time()
    tok0 = getattr(pred_fn, 'est_tokens', 0)        # predictor keeps a running total; store the per-call difference
    try:
        pred = pred_fn(Xtr, fold.y_train, Xte, fold.task, n_classes)
        err = None
    except Exception as e:                          # report, do not hide (e.g. v4 may reject string columns)
        err = str(e)[:300]
    billed = None
    if not a.local:                                 # cost of this call = usage delta (also on errors)
        try:
            after, lim = read_usage()
            billed, usage_now = after - usage_now, after
            billed_run += billed
        except Exception as e:
            print(f'WARNING: could not read usage after the call ({type(e).__name__}); stopping the run.', flush=True)
            stopped = True
    if err is not None:
        path.write_text(json.dumps(dict(**base, error=err, billed_tokens=billed)))
        print(f'{key:16s} f{fold_i} {model:13s} ERROR {err[:150]}  billed={billed}', flush=True)
    else:
        s = score(fold.task, fold.y_test, pred)
        rec = dict(**base, task=fold.task, primary=primary(fold.task, s), n_rich_cols=len(raw_cols),
                   est_tokens=getattr(pred_fn, 'est_tokens', 0) - tok0, est_per_call=True, billed_tokens=billed,
                   seconds=round(time.time() - t, 1), **s)
        path.write_text(json.dumps(rec))
        print(f'{key:16s} f{fold_i} {model:13s} {rec["primary"]:.4f}  ({rec["seconds"]}s)  billed={billed}  '
              f'run_total={billed_run}', flush=True)
    if not a.local and billed_run > a.max_billed:
        print(f'BREAKER: this run billed {billed_run} > --max-billed {a.max_billed}; stopping. '
              f'Finished results stay cached.', flush=True)
        stopped = True

rows = [json.loads(p.read_text()) for p in sorted(CACHE.glob(f'{a.tag}__*.json'))]
for r in rows:                                      # early cache files stored the predictor's running total in est_tokens
    if 'est_tokens' in r and not r.pop('est_per_call', False):
        r['est_tokens'] = PER_CALL_FALLBACK         # = the flat per-call estimate (every total was a multiple of it)
if rows:
    pd.DataFrame(rows).to_csv(f'results/runs_{a.tag}.csv', index=False)
