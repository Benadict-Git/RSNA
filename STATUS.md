# RSNA Knee — status handoff

Written 2026-09-12 ~23:55 IST, for picking this up in a fresh session/tool (e.g.
Antigravity). Read `RESEARCH.md` for full competition context and `experiments/log.md`
for the complete decision-by-decision history — this file is the short version plus
"what to do right now."

## Where things stand

- **Best submission: public LB 0.931** (rank ~1087/3357, top ~32%). Top-10 cutoff is
  ~0.950 (gap 0.019).
- That 0.931 is a rank-mean blend of two public CC0 checkpoints from `dreaddevelopment`
  (`raptor-knee-maxspan` + `raptor-knee-native384dense`), run via
  `kernels/infer_raptor_blend`. It is NOT anything we trained.
- **Our own trained model** (raptor architecture, our own labels) has gone
  0.644 → 0.8213 → 0.8742 → 0.8745 → 0.8797 (gold-set AUC) across four training cycles,
  but has **never once improved the 0.931 blend** when added to it — measured locally
  via `rsna.ensemble.evaluate`, costing zero submission slots.

## Right now, as of this writing

- **Cycle 4 is COMPLETE**: trained on `consensus_targets_sharp.csv` (logit-fused, T=1.3).
  - Single-model gold AUC peaked at **0.8797** (epoch 9), up **+0.0052** from Cycle 3's 0.8745
    plateau, validating that target softness had been holding back gradient signal.
  - **Ensemble evaluation (`rsna.ensemble.evaluate`)**: `maxspan+native384dense` remains best
    at **0.9249** (95% CI [0.901, 0.949]). Adding `ours` (3-way blend) yields **0.9219** (dilution,
    -0.0030). Sweeping small weights peaked at w=0.05 with 0.9256 (+0.0007, pure noise).
  - Per-label analysis: `base` outperforms `ours` on 11 of 12 labels (by -0.026 to -0.115).
  - **Verdict**: As planned, `ours` did not reach the ~0.90 range required to avoid dilution.
    No submission made; **0.931 public LB stands**. This training line is now at rest.
- **GPU quota: ~8.3h left** this week (resets 2026-09-19T00:00 UTC).
- **Submission slots: 5/5 remaining today**.

## Key files

- `experiments/log.md` — the full history, one entry per experiment, with exact numbers.
  Always check this before re-deriving something.
- `kernels/train_raptor/train_raptor.py` — the training kernel. `RESUME=True` warm-starts
  from whatever checkpoint is attached via `kernel-metadata.json`'s
  `benadictinfanta/rsna-knee-raptor-ours` dataset source. `LABELS_FILE` controls which
  consensus CSV it trains on (currently `consensus_targets_sharp.csv`).
- `src/rsna/labels/fusion.py` — `prob_fuse` (original) and `logit_fuse` (new, sharpened).
- `src/rsna/ensemble/evaluate.py` — local, free blend-testing against the 58 real gold
  studies. Always run this before spending a submission slot on any new ensemble member.
- `src/rsna/ensemble/per_label.py` — per-label blend selection with an out-of-bag
  overfitting guard. Result so far: no per-label switch survives OOB (it's noise on
  n=58) — don't try this again without new evidence.
- `data/processed/gold_preds/` — cached gold-set predictions per model
  (`gold_preds_<name>.csv`), used by the two eval scripts above. `ours` is updated with
  Cycle 4's predictions (0.8797).
- `kaggle_datasets/raptor-ours/` — staging for the `benadictinfanta/rsna-knee-raptor-ours`
  checkpoint dataset. `kaggle datasets version -p kaggle_datasets/raptor-ours -r zip` to
  publish a new checkpoint so the next cycle can warm-start from it.

## Things deliberately declined (don't redo these)

- **`pilkwang/rsna-knee-weights`** (20 undocumented checkpoints) and
  **`mattiaangeli/knee-mri-fold-weights`** (5 more) — no manifest/fingerprint, no way to
  verify a loaded architecture matches the weights. Loading wrong would "produce
  predictions, not errors."
- **Forking the newer 0.941-scoring notebooks** (`maverickss26/...`,
  `manderson240/...`) — both are restructured forks of the same mega-ensemble as above,
  and their score comes from hand-tuned per-label constants against the *public* LB
  (`LEGACY_MEMBER_WEIGHT_BY_TARGET = {'Lateral Meniscus': 15.0, ...}`). That's the same
  procedure the per-label OOB test just showed produces illusory gains on a small
  sample. High risk of collapsing on the private leaderboard split that actually decides
  the competition.

## Operational notes

- No local GPU. All training/inference happens as Kaggle kernels (`kaggle kernels push
  -p kernels/<name>`), with results pulled back via `kaggle kernels output`.
- `kaggle quota` shows GPU hours left. Training kernels self-limit to a ~7.5h wall-clock
  budget and checkpoint after every improving epoch, so a run stopped by the budget (or
  even killed) never loses its best checkpoint — but starting a run with less quota than
  it needs wastes the partial run.
- Submission slots: 5/day on the competition, reset daily. None used today as of this
  writing.
- Everything is committed to git (`master` branch) after each meaningful step — check
  `git log --oneline` for the full sequence if this file goes stale.
