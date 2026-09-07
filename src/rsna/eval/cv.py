"""K-fold cross-validation over the 58 gold-labeled studies.

58 studies is a small, noisy validation set, so every comparison here (e.g. "does source
weighting beat equal-weight fusion?") is done with the same K-fold split and weights fit
only on the training folds, to avoid overfitting conclusions to this tiny set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from rsna.eval.metric import per_label_auc
from rsna.labels.fusion import rank_fuse
from rsna.labels.targets import TARGETS


def source_quality_weights(sources: dict[str, pd.DataFrame], gold: pd.DataFrame) -> dict[str, float]:
    """Weight each source by how well it agrees with gold (mean AUC - 0.5, floored)."""
    weights = {}
    for name, df in sources.items():
        common = gold.index.intersection(df.index)
        auc = per_label_auc(gold.loc[common], df.loc[common]).mean()
        weights[name] = max(auc - 0.5, 0.02)
    return weights


def cv_compare_fusion(
    sources: dict[str, pd.DataFrame],
    gold: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Out-of-fold mean AUC for equal-weight vs quality-weighted rank fusion."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    idx = gold.index.to_numpy()
    rows = []
    for fold, (train_i, test_i) in enumerate(kf.split(idx)):
        train_studies, test_studies = idx[train_i], idx[test_i]
        weights = source_quality_weights(sources, gold.loc[train_studies])

        equal_pred = rank_fuse(sources)
        weighted_pred = rank_fuse(sources, weights=weights)
        test_studies = np.intersect1d(test_studies, equal_pred.index)

        eq_auc = per_label_auc(gold.loc[test_studies], equal_pred.loc[test_studies]).mean()
        w_auc = per_label_auc(gold.loc[test_studies], weighted_pred.loc[test_studies]).mean()
        rows.append({"fold": fold, "equal_weight_auc": eq_auc, "quality_weighted_auc": w_auc})
    return pd.DataFrame(rows)
