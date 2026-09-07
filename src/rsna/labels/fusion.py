"""Fuse multiple weak-label sources into a single consensus label per (study, target).

The metric only cares about rank order per label, so the fusion combines sources by
averaging ranks (each source's probabilities are converted to a percentile rank across
studies before averaging) rather than raw probabilities - this stops any one source's
over/under-confident scale from dominating.
"""

from __future__ import annotations

import pandas as pd

from rsna.labels.targets import TARGETS


def rank_fuse(sources: dict[str, pd.DataFrame], weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Average per-target percentile ranks across sources.

    Uses the union of every source's studies: a source's own percentile rank is computed
    over the studies it actually covers, then reindexed onto the union with missing values
    filled at 0.5 (neutral) so one source's occasional gap doesn't drop a study entirely.
    """
    names = list(sources)
    if weights is None:
        weights = {n: 1.0 for n in names}
    union_index = sources[names[0]].index
    for n in names[1:]:
        union_index = union_index.union(sources[n].index)

    total_w = sum(weights[n] for n in names)
    fused = pd.DataFrame(0.0, index=union_index, columns=TARGETS)
    for n in names:
        ranks = sources[n][TARGETS].rank(pct=True)
        ranks = ranks.reindex(union_index).fillna(0.5)
        fused += ranks * (weights[n] / total_w)
    return fused


def build_consensus_targets(
    sources: dict[str, pd.DataFrame],
    gold: pd.DataFrame,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """The Phase-1 deliverable: one soft training target per (study, label) for all studies.

    Rank-fuse every available weak-label source (including any, like the
    `yunusgmsoy_merged_v5` dataset, that already fold real gold labels in for the 58 known
    studies - that only helps those specific rows), then hard-override the 58 gold studies
    with their exact 0.0/1.0 labels so the true signal is never diluted by fusion noise.
    """
    fused = rank_fuse(sources, weights=weights)
    fused.loc[gold.index, TARGETS] = gold[TARGETS].to_numpy()
    return fused
