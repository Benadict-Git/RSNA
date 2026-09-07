"""Phase 1 deliverable: build data/processed/consensus_targets.csv - one soft training
target per (study, label) for all 4,407 training studies, ready to hand to a training
kernel as a Kaggle Dataset.

Run: uv run python -m rsna.labels.build_consensus
"""

from __future__ import annotations

from pathlib import Path

from rsna.eval.cv import cv_compare_fusion
from rsna.eval.gold import load_gold
from rsna.eval.metric import per_label_auc
from rsna.labels.fusion import build_consensus_targets, rank_fuse
from rsna.labels.sources import load_all_sources
from rsna.labels.targets import ID_COL

OUT_PATH = Path(__file__).resolve().parents[3] / "data" / "processed" / "consensus_targets.csv"


def main() -> None:
    gold = load_gold()
    sources = load_all_sources()
    # yunusgmsoy_merged_v5 already folds real gold labels in for the 58 known studies, so it
    # can't be used to independently *evaluate* fusion quality against gold - but it's still
    # valid, and likely higher-quality, evidence for the other 4,349 studies, and is included
    # in the final consensus fusion below.
    independent = {k: v for k, v in sources.items() if k != "yunusgmsoy_merged_v5"}

    cv = cv_compare_fusion(independent, gold, n_splits=5)
    print("5-fold CV, source agreement with gold (mean over folds):")
    print(cv[["equal_weight_auc", "quality_weighted_auc"]].mean())
    # Quality-weighting doesn't clearly beat equal weighting at n=58 (see experiments log) -
    # use plain equal-weight rank fusion, but include every available source (yunusgmsoy too).
    consensus = build_consensus_targets(sources, gold)
    print(f"consensus targets: {consensus.shape[0]} studies x {consensus.shape[1]} labels")

    resub_auc = per_label_auc(gold, consensus.loc[gold.index])
    print("sanity check - consensus vs gold on the 58 gold rows (should be ~1.0, hard override):")
    print(resub_auc.round(3))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    consensus.to_csv(OUT_PATH, index_label=ID_COL)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
