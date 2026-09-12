"""Phase 1 deliverable: build data/processed/consensus_targets.csv - one soft training
target per (study, label) for all 4,407 training studies, ready to hand to a training
kernel as a Kaggle Dataset.

Run: uv run python -m rsna.labels.build_consensus
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rsna.eval.cv import cv_compare_fusion, cv_compare_methods
from rsna.eval.gold import load_gold
from rsna.eval.metric import per_label_auc
from rsna.labels.fusion import build_consensus_targets, logit_fuse, prob_fuse, rank_fuse
from rsna.labels.sources import load_all_sources
from rsna.labels.targets import TARGETS, ID_COL

OUT_PATH = Path(__file__).resolve().parents[3] / "data" / "processed" / "consensus_targets.csv"
SHARP_PATH = OUT_PATH.with_name("consensus_targets_sharp.csv")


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
    # use plain equal-weight rank fusion for this comparison, but include every available
    # source (yunusgmsoy too) in whichever method is chosen as the final consensus below.

    # rank_fuse is right for combining *model prediction* outputs (rsna.ensemble.rank) since
    # the metric only rewards rank order - but as a soft BCE *training target*, it flattens
    # every label to the same ~uniform(0,1) distribution regardless of true prevalence
    # (confirmed: every label's fused mean sits at ~0.50 in the original consensus file).
    # Compare it against prob_fuse (raw probability averaging, prevalence-preserving) on the
    # same gold-agreement CV before deciding which one actually builds the consensus file.
    method_cv = cv_compare_methods(
        independent, gold, {"rank_fuse": rank_fuse, "prob_fuse": prob_fuse}, n_splits=5
    )
    print("\n5-fold CV, rank_fuse vs prob_fuse agreement with gold (mean over folds):")
    print(method_cv[["rank_fuse", "prob_fuse"]].mean())

    rank_pred, prob_pred = rank_fuse(sources), prob_fuse(sources)
    gold_prevalence = gold[TARGETS].mean()
    print("\nper-label mean value vs. true gold prevalence (lower gap = better preserved):")
    diag = pd.DataFrame(
        {
            "gold_prevalence": gold_prevalence,
            "rank_fuse_mean": rank_pred[TARGETS].mean(),
            "prob_fuse_mean": prob_pred[TARGETS].mean(),
        }
    )
    print(diag.round(3))

    # Decision: prob_fuse preserves prevalence (the whole point) and doesn't cost gold
    # agreement - use it as the consensus-target builder. See experiments/log.md.
    fuse_fn = prob_fuse
    consensus = build_consensus_targets(sources, gold, fuse_fn=fuse_fn)
    print(f"\nconsensus targets ({fuse_fn.__name__}): {consensus.shape[0]} studies x {consensus.shape[1]} labels")

    resub_auc = per_label_auc(gold, consensus.loc[gold.index])
    print("sanity check - consensus vs gold on the 58 gold rows (should be ~1.0, hard override):")
    print(resub_auc.round(3))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    consensus.to_csv(OUT_PATH, index_label=ID_COL)
    print(f"wrote {OUT_PATH}")

    # Sharpened variant: same sources, averaged in logit space and temperature-sharpened.
    # Written alongside rather than replacing the original so the kernels that were trained
    # and validated against prob_fuse keep the exact file they were built on. See
    # logit_fuse's docstring for why this exists.
    sharp = build_consensus_targets(sources, gold, fuse_fn=logit_fuse)
    v = sharp[TARGETS].to_numpy().ravel()
    print(f"\nsharp variant (logit_fuse): mushy(.35-.65)={((v >= .35) & (v <= .65)).mean():.1%} "
          f"confident={((v <= .15) | (v >= .85)).mean():.1%}  "
          f"(prob_fuse was 23.0% / 56.8%; published raptor labels 9.1% / 68.8%)")
    sharp.to_csv(SHARP_PATH, index_label=ID_COL)
    print(f"wrote {SHARP_PATH}")


if __name__ == "__main__":
    main()
