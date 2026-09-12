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
  0.644 → 0.8213 → 0.8742 → 0.8745 (gold-set AUC) across three training cycles, but has
  **never once improved the 0.931 blend** when added to it — measured locally via
  `rsna.ensemble.evaluate`, costing zero submission slots. See "Cycle 4" below for why
  this might finally change.

## Right now, as of this writing

- **A 4th training cycle (`benadictinfanta/rsna-knee-train-raptor`, kernel v6) is
  RUNNING on Kaggle**, about 4.5h into its ~7.5h budget. Check with:
  ```
  kaggle kernels status benadictinfanta/rsna-knee-train-raptor
  ```
  When it's `COMPLETE`, pull the log and checkpoint:
  ```
  kaggle kernels output benadictinfanta/rsna-knee-train-raptor -p <some tmp dir>
  ```
  The log has one `epoch N: train_loss=... gold_mean_auc=...` line per epoch — that's
  the number that matters.
- **GPU quota: ~13.4h left** this week (resets 2026-09-19T00:00 UTC). This cycle 4 run
  will consume roughly another 3h from here.
- **Why cycle 4 exists**: cycles 2→3 plateaued (0.8742 → 0.8745, i.e. nothing) even
  though training budget nearly matched the public recipe. That pointed at the *labels*,
  not the model. Investigated: our 6-source `prob_fuse` consensus has 2.5x as many
  "mushy" (0.35–0.65) targets as the labels the public checkpoints were trained on
  (23% vs 9%) — averaging 6 differently-calibrated sources in probability space drags
  confident calls toward 0.5. Built `logit_fuse` (averages in logit space + a
  temperature) to fix this without changing gold-agreement AUC (it's monotonic per
  label, so rank order — and hence AUC — is unchanged; only sharpness changes). Cycle 4
  warm-starts from the cycle-3 checkpoint but trains on `consensus_targets_sharp.csv`
  instead of `consensus_targets.csv`.
- **What to do when it finishes**: pull `gold_preds_ours.csv` from the kernel output,
  drop it into `data/processed/gold_preds/`, and run:
  ```
  uv run python -m rsna.ensemble.evaluate data/processed/gold_preds
  ```
  This checks locally (no submission slot spent) whether the new checkpoint's gold AUC
  rose meaningfully (target: something clearly above 0.875, ideally near 0.90) **and**
  whether it now helps the `maxspan+native384dense` blend. If gold AUC is still ~0.87,
  the label-sharpening idea didn't pan out either — log it and let this line of
  training rest; 0.931 stands as the answer. If it did help, the next step is running
  `kernels/infer_raptor_blend`-style inference on the full test set with `ours` added to
  the blend, validating the submission schema, then `kaggle competitions submit`.
  **Do not submit before running the local blend check.**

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
  (`gold_preds_<name>.csv`), used by the two eval scripts above. `ours` is currently
  cycle 3's predictions (0.8745); update after cycle 4.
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
