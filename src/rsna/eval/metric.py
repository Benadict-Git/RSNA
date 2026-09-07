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
