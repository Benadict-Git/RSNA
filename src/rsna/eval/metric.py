"""The competition metric: unweighted mean of per-label ROC-AUC."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from rsna.labels.targets import TARGETS


def per_label_auc(y_true: pd.DataFrame, y_pred: pd.DataFrame) -> pd.Series:
    """AUC per target, aligned on the shared index. NaN for a target with a single class."""
    common = y_true.index.intersection(y_pred.index)
    y_true, y_pred = y_true.loc[common], y_pred.loc[common]
    scores = {}
    for t in TARGETS:
        y = y_true[t].to_numpy()
        p = y_pred[t].to_numpy()
        if len(np.unique(y)) < 2:
            scores[t] = np.nan
        else:
            scores[t] = roc_auc_score(y, p)
    return pd.Series(scores)


def mean_auc(y_true: pd.DataFrame, y_pred: pd.DataFrame) -> float:
    return float(per_label_auc(y_true, y_pred).mean())


def _mean_auc_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    scores = []
    for j in range(y_true.shape[1]):
        y, p = y_true[:, j], y_pred[:, j]
        if len(np.unique(y)) >= 2:
            scores.append(roc_auc_score(y, p))
    return float(np.mean(scores)) if scores else float("nan")


def bootstrap_mean_auc(
    y_true: pd.DataFrame, y_pred: pd.DataFrame, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float, float]:
    """Point estimate + 95% CI for mean AUC, from resampling studies with replacement.

    With as few as the 58 gold studies (fewer still in any single val split), a bare
    mean_auc number is easy to over-trust - this quantifies how much of it is noise.
    Operates on raw arrays (not `.loc`) because pandas `.loc` on a duplicate-valued
    index silently drops the duplicates a bootstrap resample depends on.
    """
    common = y_true.index.intersection(y_pred.index)
    yt = y_true.loc[common, TARGETS].to_numpy()
    yp = y_pred.loc[common, TARGETS].to_numpy()
    n = len(common)
    rng = np.random.default_rng(seed)
    point = _mean_auc_arrays(yt, yp)
    boots = []
    for _ in range(n_boot):
        sample = rng.integers(0, n, size=n)
        m = _mean_auc_arrays(yt[sample], yp[sample])
        if not np.isnan(m):
            boots.append(m)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)
