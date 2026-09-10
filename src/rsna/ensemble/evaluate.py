"""Score every blend of a set of saved gold-set predictions against the real 58 labels.

Each ensemble candidate we consider costs a submission slot to test on the leaderboard,
but nothing to test here: the training/eval kernels write their gold-set predictions as
`gold_preds_<name>.csv`, and this ranks every subset of them locally. That is how we
established (see experiments/log.md) that our old 0.67 model made the raptor blend worse
rather than better, without spending a submission to find out.

Run: uv run python -m rsna.ensemble.evaluate data/processed/gold_preds
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

from rsna.eval.gold import load_gold
from rsna.eval.metric import bootstrap_mean_auc
from rsna.labels.targets import ID_COL, TARGETS


def load_predictions(pred_dir: Path) -> dict[str, pd.DataFrame]:
    """Every gold_preds_<name>.csv in `pred_dir`, keyed by <name>."""
    out = {}
    for path in sorted(pred_dir.glob("gold_preds_*.csv")):
        name = path.stem.removeprefix("gold_preds_")
        out[name] = pd.read_csv(path).set_index(ID_COL)[TARGETS]
    return out


def rank_blend(preds: dict[str, pd.DataFrame], names: tuple[str, ...]) -> pd.DataFrame:
    """Equal-weight mean of per-label percentile ranks - the metric only reads order."""
    ranks = [preds[n].rank(pct=True) for n in names]
    return sum(ranks) / len(ranks)


def main() -> None:
    pred_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/gold_preds")
    preds = load_predictions(pred_dir)
    if not preds:
        raise SystemExit(f"no gold_preds_*.csv found in {pred_dir}")
    gold = load_gold()

    rows = []
    names = list(preds)
    for size in range(1, len(names) + 1):
        for combo in combinations(names, size):
            blend = rank_blend(preds, combo) if size > 1 else preds[combo[0]]
            # 500 resamples, not the default 2000: this sweeps every subset, and the CI is
            # only being read for whether candidates overlap, not reported to 3 decimals.
            point, lo, hi = bootstrap_mean_auc(gold, blend, n_boot=500)
            rows.append({"members": "+".join(combo), "n": size, "mean_auc": point, "ci_lo": lo, "ci_hi": hi})

    table = pd.DataFrame(rows).sort_values("mean_auc", ascending=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    best = table.iloc[0]
    print(f"\nbest: {best['members']}  mean_auc={best['mean_auc']:.4f} "
          f"(95% CI [{best['ci_lo']:.3f}, {best['ci_hi']:.3f}])")


if __name__ == "__main__":
    main()
