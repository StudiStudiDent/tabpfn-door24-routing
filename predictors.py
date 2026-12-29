"""Predictors with a common signature  f(Xtr, ytr, Xte, task, n_classes) -> predictions.

  ApiPredictor   TabPFN-4 through the hosted API (uses tokens)
  LocalHGB       HistGradientBoosting, ONLY for free pipeline tests (never reported as a result)

Metrics: binary ROC-AUC, multiclass macro one-vs-rest ROC-AUC (+ log loss), regression R2 (+ RMSE).
"""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import log_loss, mean_squared_error, r2_score, roc_auc_score

warnings.filterwarnings('ignore')


def _full_proba(proba, classes_seen, n_classes):
    out = np.zeros((len(proba), n_classes))
    out[:, classes_seen] = proba
    return out


class LocalHGB:
    def __call__(self, Xtr, ytr, Xte, task, n_classes=None):
        Xtr, Xte = _cat_codes(Xtr, Xte)
        if task == 'regression':
            return HistGradientBoostingRegressor(random_state=0).fit(Xtr, ytr).predict(Xte)
        m = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
        return _full_proba(m.predict_proba(Xte), m.classes_, n_classes)


def _cat_codes(Xtr, Xte):
    A, B = Xtr.copy(), Xte.copy()
    for c in A.columns:
        if str(A[c].dtype) == 'category':
            A[c], B[c] = A[c].cat.codes, B[c].cat.codes
    return A, B


class ApiPredictor:
    """TabPFN-4 (API default). Retries on rate limits (HTTP 429)."""

    def __init__(self, n_estimators=None, text_handling=None, retries=6, model_path=None, random_state=None):
        import keys
        self.tc = keys.init_tabpfn()
        self.n_estimators, self.retries, self.text_handling = n_estimators, retries, text_handling
        self.model_path, self.random_state = model_path, random_state
        self.calls, self.est_tokens = 0, 0          # running totals; est_tokens from the free estimate_cost

    def _estimate(self, Xtr, Xte):
        """Token estimate from shapes only (nothing is sent but counts, nothing is charged)."""
        try:
            version = 'v3.5' if (self.model_path or '').startswith('v3.5') else 'v4'
            r = self.tc.estimate_cost(np.zeros(Xtr.shape), np.zeros(Xte.shape), model_version=version,
                                      operation='predict', n_estimators=self.n_estimators or 4)
            return int(r.estimated_cost)
        except Exception:
            return 0

    def __call__(self, Xtr, ytr, Xte, task, n_classes=None):
        kw = {}
        if self.model_path:
            kw['model_path'] = self.model_path
        if self.n_estimators:
            kw['n_estimators'] = self.n_estimators
        if self.text_handling:
            kw['text_handling'] = self.text_handling
        if self.random_state is not None:
            kw['random_state'] = self.random_state
        self.calls += 1
        self.est_tokens += self._estimate(Xtr, Xte)
        for attempt in range(self.retries):
            try:
                if task == 'regression':
                    m = self.tc.TabPFNRegressor(**kw).fit(Xtr, ytr)
                    return np.asarray(m.predict(Xte))
                m = self.tc.TabPFNClassifier(**kw).fit(Xtr, ytr)
                return _full_proba(m.predict_proba(Xte), m.classes_.astype(int), n_classes)
            except Exception as e:                          # rate limit / transient server error
                msg = str(e)
                if attempt + 1 == self.retries or not any(s in msg for s in ('429', 'rate', 'Rate', '503', '502', 'timeout')):
                    raise
                time.sleep(20 * (attempt + 1))


def score(task, y_true, pred):
    if task == 'regression':
        return dict(r2=float(r2_score(y_true, pred)), rmse=float(np.sqrt(mean_squared_error(y_true, pred))))
    if task == 'binary':
        return dict(auc=float(roc_auc_score(y_true, pred[:, 1])), logloss=float(log_loss(y_true, pred, labels=[0, 1])))
    present = np.unique(y_true)
    p = pred[:, present] / np.clip(pred[:, present].sum(1, keepdims=True), 1e-12, None)
    auc = roc_auc_score(y_true, p, multi_class='ovr', average='macro', labels=present)
    return dict(auc=float(auc), logloss=float(log_loss(y_true, np.clip(pred, 1e-12, 1), labels=list(range(pred.shape[1])))))


def primary(task, s):
    return s['r2'] if task == 'regression' else s['auc']
