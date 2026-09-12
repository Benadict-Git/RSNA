"""Does choosing blend members *per label* beat one global blend - and can we trust it?

A global blend gives every label the same members. But a model that loses overall can
still be the best available on a specific finding (ours scores 0.98 on Effusion while
losing on average), so per-label membership could recover value a global blend discards.

The trap: picking 12 per-label switches on the same 58 studies we then score on is
textbook selection bias - with that many degrees of freedom on n=58, *something* will
look better by chance. So this does not report the in-sample gain. It bootstraps the
studies, performs the per-label selection on each in-bag sample, and scores that selected
configuration on the out-of-bag studies it never saw. The OOB gain over the plain base
blend is the honest estimate of what the *procedure* buys; the per-label win rates are
the diagnostic of which labels drive it.

Run: uv run python -m rsna.ensemble.per_label data/processed/gold_preds
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from rsna.ensemble.evaluate import load_predictions
from rsna.eval.gold import load_gold
from rsna.labels.targets import TARGETS

BASE = ("maxspan", "native384dense")
CANDIDATES = {
    "base": BASE,
    "base+ours": BASE + ("ours",),
    "base+widedense": BASE + ("widedense",),
    "all": BASE + ("widedense", "ours"),
}
N_BOOT = 1000
WIN_RATE_THRESHOLD = 0.80  # a label must beat base in >=80% of in-bag resamples to count


def _auc_matrix(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-label AUC for (n, 12) arrays; NaN where a label has a single class."""
    out = np.full(p.shape[1], np.nan)
    for j in range(p.shape[1]):
        if len(np.unique(y[:, j])) > 1:
            out[j] = roc_auc_score(y[:, j], p[:, j])
    return out


def main() -> None:
    pred_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/gold_preds")
    preds = load_predictions(pred_dir)
    gold = load_gold()
    common = gold.index
    for p in preds.values():
        common = common.intersection(p.index)
    y = gold.loc[common, TARGETS].to_numpy()
    ranks = {n: p.loc[common, TARGETS].rank(pct=True).to_numpy() for n, p in preds.items()}
    cands = {c: np.mean([ranks[m] for m in members], axis=0) for c, members in CANDIDATES.items()}
    names = list(cands)
    n = len(common)

    # In-sample per-label view (diagnostic only - this is the number NOT to trust).
    full = pd.DataFrame({c: _auc_matrix(y, cands[c]) for c in names}, index=TARGETS)
    print("=== in-sample per-label AUC (diagnostic; selection on this would be biased) ===")
    print(full.round(4).to_string())
    print(f"\nglobal base mean: {np.nanmean(full['base']):.4f} | "
          f"oracle per-label max mean: {np.nanmean(full.max(axis=1)):.4f}  <- upper bound, biased")

    # Out-of-bag estimate of the selection procedure.
    rng = np.random.default_rng(42)
    oob_gain, oob_base, oob_sel = [], [], []
    win_counts = pd.DataFrame(0, index=TARGETS, columns=names)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        oob = np.setdiff1d(np.arange(n), idx)
        if len(oob) < 10:
            continue
        in_auc = np.stack([_auc_matrix(y[idx], cands[c][idx]) for c in names], axis=1)  # (12, C)
        in_auc = np.nan_to_num(in_auc, nan=-np.inf)
        choice = in_auc.argmax(axis=1)  # per-label winning candidate on in-bag
        for j, k in enumerate(choice):
            win_counts.iloc[j, k] += 1
        sel_pred = np.stack([cands[names[k]][:, j] for j, k in enumerate(choice)], axis=1)
        a_sel = np.nanmean(_auc_matrix(y[oob], sel_pred[oob]))
        a_base = np.nanmean(_auc_matrix(y[oob], cands["base"][oob]))
        oob_sel.append(a_sel)
        oob_base.append(a_base)
        oob_gain.append(a_sel - a_base)

    gain = np.array(oob_gain)
    lo, hi = np.percentile(gain, [2.5, 97.5])
    print(f"\n=== out-of-bag: per-label selection vs plain base, {len(gain)} resamples ===")
    print(f"OOB base mean AUC     : {np.mean(oob_base):.4f}")
    print(f"OOB selected mean AUC : {np.mean(oob_sel):.4f}")
    print(f"OOB gain              : {gain.mean():+.4f}  (95% CI [{lo:+.4f}, {hi:+.4f}])")
    print(f"P(gain > 0)           : {(gain > 0).mean():.2f}")

    rates = win_counts.div(win_counts.sum(axis=1), axis=0)
    print(f"\n=== per-label in-bag win rate (share of resamples each candidate was chosen) ===")
    print(rates.round(2).to_string())
    robust = rates.drop(columns="base").max(axis=1)
    robust = robust[robust >= WIN_RATE_THRESHOLD]
    if robust.empty:
        print(f"\nno label beats base in >={WIN_RATE_THRESHOLD:.0%} of resamples - "
              "nothing here survives the overfitting guard")
    else:
        print(f"\nlabels where a non-base candidate wins >={WIN_RATE_THRESHOLD:.0%} of resamples:")
        for lab, r in robust.items():
            print(f"  {lab:18s} -> {rates.loc[lab].drop('base').idxmax():15s} ({r:.0%})")


if __name__ == "__main__":
    main()
