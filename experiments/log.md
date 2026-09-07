# Experiment / score log

Format: date, phase, what changed, local signal, public LB (once submitted), notes.

## 2026-09-07 — Phase 1: weak-label consensus

Built `data/processed/consensus_targets.csv` (4,407 studies x 12 labels) by rank-fusing 6
public weak-label sources (`stevenleehans` x3 variants, `pilkwang_v2`, `yunusgmsoy_merged_v5`,
`laymond_qwen3`), hard-overridden with the true 0/1 values for the 58 gold-labeled studies.

- Fixed a bug in the `laymond_qwen3` loader: its `<target>__label` column is numeric 0.0/1.0
  in this export, not the `YES/NO/UNK` strings I first assumed — was silently defaulting
  every row to 0.5 (no signal). After the fix its gold-agreement mean AUC is 0.830, in line
  with the other independent sources (0.87-0.89), not 0.500.
- Per-source mean AUC against the 58 gold studies (independent sources only —
  `yunusgmsoy_merged_v5` folds the real gold labels in for exactly these 58 rows, so it's
  not a fair quality signal on this set, though it's still valid extra evidence for the
  other 4,349 studies and is included in the final fused consensus):
  - stevenleehans_v4_blend: 0.893 (best single source)
  - stevenleehans_v2: 0.887
  - stevenleehans_full: 0.878
  - pilkwang_v2: 0.870
  - laymond_qwen3: 0.830 (after the label-parsing fix)
- 5-fold CV (weights fit on train folds only) comparing equal-weight vs gold-quality-weighted
  rank fusion of the 5 independent sources: equal = 0.8908, weighted = 0.8914 — no
  meaningful difference at n=58. **Decision: use plain equal-weight rank fusion** — quality
  weighting isn't proven to help and adds a tunable knob that's easy to overfit at this
  sample size.
- Rank fusion (not probability averaging) chosen because the competition metric is AUC-only
  (rank-invariant per label), matching the reasoning in the public `pilkwang/rsna-knee-baseline-v1`
  notebook.

No model trained yet / no LB submission yet — this is training-signal prep only.

Next: Phase 2 (formalize the gold-set CV harness for model evaluation, not just label
fusion) and Phase 3 (first Kaggle training kernel).
