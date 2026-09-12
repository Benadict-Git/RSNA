"""Fuse multiple weak-label sources into a single consensus label per (study, target).

The metric only cares about rank order per label, so the fusion combines sources by
averaging ranks (each source's probabilities are converted to a percentile rank across
studies before averaging) rather than raw probabilities - this stops any one source's
over/under-confident scale from dominating.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rsna.labels.targets import TARGETS


def prob_fuse(sources: dict[str, pd.DataFrame], weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Average each source's raw probability estimate directly (no rank transform).

    `rank_fuse` is the right combination rule when the output only has to be *ranked*
    (matching the model-ensembling use in `rsna.ensemble.rank`) - but a percentile rank
    has mean 0.5 and roughly uniform spread for every label by construction, which
    throws away each label's true prevalence (e.g. Effusion is common, Fracture is
    rare - a rank-fused value can't reflect that). When the fused output is itself used
    as a soft BCE training target rather than just a ranking, that flattened scale can
    starve the model of gradient signal. `prob_fuse` keeps each source's probability
    scale intact so the fused target's distribution stays closer to the true label
    prevalence.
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
        probs = sources[n][TARGETS].reindex(union_index).fillna(0.5)
        fused += probs * (weights[n] / total_w)
    return fused


_LOGIT_EPS = 0.02


def logit_fuse(
    sources: dict[str, pd.DataFrame],
    weights: dict[str, float] | None = None,
    temperature: float = 1.3,
) -> pd.DataFrame:
    """Average sources in logit space, then sharpen with a temperature.

    `prob_fuse` averages probabilities, and averaging six differently-calibrated sources
    drags confident calls toward 0.5: three sources at 0.9 and three at 0.3 become a
    mushy 0.6. Measured against the public labels the raptor checkpoints were trained on,
    our prob_fuse consensus had 2.5x as many targets in the uninformative 0.35-0.65 band
    (23% vs 9%) - and a model trained on it plateaued 0.04 below theirs with architecture,
    corpus and training budget otherwise matched (experiments/log.md, 2026-09-12).

    Averaging logits (a geometric mean of odds) keeps confidence, and `temperature` > 1
    sharpens further. Both steps are monotonic within each label, so per-label rank order
    - and therefore gold agreement AUC - is exactly what plain logit averaging gives; only
    the sharpness of the training signal changes. The default 1.3 was chosen by matching
    the published labels' sharpness profile (7.2% vs their 9.1% mushy, 67.9% vs 68.8%
    confident), not by tuning on any outcome.
    """
    names = list(sources)
    if weights is None:
        weights = {n: 1.0 for n in names}
    union_index = sources[names[0]].index
    for n in names[1:]:
        union_index = union_index.union(sources[n].index)

    total_w = sum(weights[n] for n in names)
    z = pd.DataFrame(0.0, index=union_index, columns=TARGETS)
    for n in names:
        p = sources[n][TARGETS].reindex(union_index).fillna(0.5).clip(_LOGIT_EPS, 1 - _LOGIT_EPS)
        z += np.log(p / (1 - p)) * (weights[n] / total_w)
    return 1.0 / (1.0 + np.exp(-temperature * z))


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
    fuse_fn=prob_fuse,
) -> pd.DataFrame:
    """The Phase-1 deliverable: one soft training target per (study, label) for all studies.

    Fuse every available weak-label source (including any, like the `yunusgmsoy_merged_v5`
    dataset, that already fold real gold labels in for the 58 known studies - that only
    helps those specific rows), then hard-override the 58 gold studies with their exact
    0.0/1.0 labels so the true signal is never diluted by fusion noise.

    Defaults to `prob_fuse` (see its docstring for why) rather than `rank_fuse` - pass
    `fuse_fn=rank_fuse` to get the original Phase-1 behavior.
    """
    fused = fuse_fn(sources, weights=weights)
    fused.loc[gold.index, TARGETS] = gold[TARGETS].to_numpy()
    return fused
