"""K-fold cross-validation over the 58 gold-labeled studies.

58 studies is a small, noisy validation set, so every comparison here (e.g. "does source
weighting beat equal-weight fusion?") is done with the same K-fold split and weights fit
only on the training folds, to avoid overfitting conclusions to this tiny set.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from rsna.eval.metric import per_label_auc
from rsna.labels.fusion import rank_fuse
from rsna.labels.targets import TARGETS


def gold_kfold_splits(gold_index: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold (train_studies, test_studies) splits over the gold study UIDs.

    Shared by every gold-set CV in this module (and meant for a training kernel's model
    CV too) so every comparison we draw conclusions from - fusion method, model
    checkpoint, whatever - uses the same split for a given seed/n_splits.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    idx = np.asarray(gold_index)
    return [(idx[train_i], idx[test_i]) for train_i, test_i in kf.split(idx)]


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
    splits = gold_kfold_splits(gold.index.to_numpy(), n_splits=n_splits, seed=seed)
    equal_pred = rank_fuse(sources)
    rows = []
    for fold, (train_studies, test_studies) in enumerate(splits):
        weights = source_quality_weights(sources, gold.loc[train_studies])
        weighted_pred = rank_fuse(sources, weights=weights)
        test_studies = np.intersect1d(test_studies, equal_pred.index)

        eq_auc = per_label_auc(gold.loc[test_studies], equal_pred.loc[test_studies]).mean()
        w_auc = per_label_auc(gold.loc[test_studies], weighted_pred.loc[test_studies]).mean()
        rows.append({"fold": fold, "equal_weight_auc": eq_auc, "quality_weighted_auc": w_auc})
    return pd.DataFrame(rows)


def cv_compare_methods(
    sources: dict[str, pd.DataFrame],
    gold: pd.DataFrame,
    methods: dict[str, Callable[[dict[str, pd.DataFrame]], pd.DataFrame]],
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Out-of-fold mean AUC per fold for each named fusion method (equal-weight, no
    per-fold weight fitting - each method is `sources -> fused DataFrame`), evaluated
    only against that fold's held-out gold studies. Used to A/B e.g. `rank_fuse` vs
    `prob_fuse` as the consensus-target builder.
    """
    splits = gold_kfold_splits(gold.index.to_numpy(), n_splits=n_splits, seed=seed)
    fused_by_method = {name: fn(sources) for name, fn in methods.items()}
    rows = []
    for fold, (_, test_studies) in enumerate(splits):
        row: dict[str, float | int] = {"fold": fold}
        for name, fused in fused_by_method.items():
            test = np.intersect1d(test_studies, fused.index)
            row[name] = per_label_auc(gold.loc[test], fused.loc[test]).mean()
        rows.append(row)
    return pd.DataFrame(rows)
