"""Combine multiple models' predictions the way the metric rewards: rank-averaged, since
per-label ROC-AUC only depends on rank order, not the raw probability scale any one model
happens to produce."""

from __future__ import annotations

import pandas as pd

from rsna.labels.targets import TARGETS


def rank_average(predictions: list[pd.DataFrame]) -> pd.DataFrame:
    """Each element: DataFrame indexed by StudyInstanceUID with TARGETS columns."""
    ranked = [p[TARGETS].rank(pct=True) for p in predictions]
    out = sum(ranked) / len(ranked)
    return out
