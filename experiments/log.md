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

## 2026-09-07 — Phase 3: first training kernel run (`train_v1`)

Ran `kernels/smoke_test` (CPU, no GPU) and `kernels/train_v1` (T4 GPU) on Kaggle — both
already COMPLETE when checked (pulled logs via `kaggle kernels output ... -p <dir>`, not
run in this session). Not previously recorded here, so logging retroactively from the
pulled logs.

- Smoke test: pipeline runs end-to-end on real competition data (slot picking -> DICOM
  load -> `KneeStudyDataset` -> `KneeNet` forward pass). PASSED, ~57s wall time.
- `train_v1`: `vit_small_patch14_dinov2.lvd142m` backbone (last 2 blocks unfrozen, 3.9M
  trainable params), 6 epochs, batch 6, `consensus_targets.csv` as soft BCE targets,
  validated each epoch against the true 0/1 labels of an 11-study held-out slice of the
  58 gold studies (`GOLD_VAL_FRAC=0.2`). Took ~3.4h wall time on a T4.
  - `train_loss`: 0.6937 -> 0.6712 over 6 epochs (barely moves off ln(2)=0.693, the
    loss of a model outputting 0.5 everywhere — very weak learning signal).
  - `val_mean_auc`: 0.5549 (ep0) -> 0.5706 -> **0.6413 (ep2, best, checkpointed)** ->
    0.6265 -> 0.5980 -> 0.5646 (ep5) — peaks early then degrades. Checkpoint
    `knee_net_v1.pt` saved at the epoch-2 weights.
  - **0.64 vs. the ~0.95 public-LB range is a huge gap**, but not unexpected for a
    first pass: only 5 epoch-boundaries, minimal trainable capacity, and — critically —
    val AUC on just **11 studies** is extremely noisy (a couple of flipped rankings on
    a couple of labels swings the mean by several points), so this number alone isn't
    trustworthy signal to react to strongly.
  - Possible contributing factor worth testing before the next run: `consensus_targets.csv`
    holds each source's *percentile rank* per label (`rank_fuse`, mean ~0.50, std ~0.27
    for every single target — confirmed by direct inspection), not a calibrated
    probability — by construction that discards each label's true prevalence (gold
    prevalence actually ranges 0.155-0.603 across the 12 targets). Rank fusion is the
    right choice for *combining model prediction outputs* at ensemble time
    (`ensemble/rank.py`) because the metric is rank-invariant, but using the same
    rank-transformed value as a **BCEWithLogitsLoss training target** throws away
    prevalence information and may be handing the model a weaker/flatter gradient
    signal than a probability-preserving fusion would. Ranking order (and therefore
    AUC potential) is still theoretically preserved, so this is a hypothesis to test,
    not a confirmed root cause — the flat train_loss and tiny/noisy val set are at
    least as plausible explanations on their own.

Next (not yet started, needs a decision before burning more GPU quota — see chat):
1. Build a proper K-fold CV harness over all 58 gold studies for model eval (Phase 2 -
   `eval/cv.py` only does this for label-fusion comparisons today, not model checkpoints)
   so val AUC stops swinging on n=11.
2. Try probability-preserving consensus fusion (e.g. weighted average of raw source
   probabilities) as an alternative training target to the current percentile-rank
   consensus, A/B'd via the same gold CV.
3. Longer/larger training run (more epochs, more unfrozen capacity) once 1-2 give a
   more trustworthy read on what's actually helping.

## 2026-09-07 — Phase 2: model-CV harness + rank_fuse vs prob_fuse A/B (local only, no GPU)

Addressed items 1-2 above before spending any more Kaggle GPU quota:

- `eval/cv.py`: factored the K-fold split out as `gold_kfold_splits` (reused by
  `cv_compare_fusion`) and added `cv_compare_methods` — out-of-fold gold AUC for any set
  of named fusion methods, for A/B'ing fusion strategies. `eval/metric.py`: added
  `bootstrap_mean_auc` (95% CI via resampling studies with replacement) so any AUC number
  computed on a small study set — gold CV fold, or a training kernel's val split — comes
  with an honest noise estimate instead of a bare point value.
- `labels/fusion.py`: added `prob_fuse` — averages each source's raw probability
  directly, instead of `rank_fuse`'s percentile-rank transform. Ran both through
  `cv_compare_methods` (5-fold, independent sources, equal weight) and checked each
  fusion's per-label mean against true gold prevalence:
  - gold-agreement AUC: `rank_fuse` 0.8908 vs `prob_fuse` 0.8885 — statistically
    indistinguishable at n=58 (~0.002 apart, well inside CV-fold noise).
  - prevalence preservation: `rank_fuse`'s per-label mean is **exactly 0.500 for all
    12 labels**, by construction (percentile rank has mean 0.5 whatever the label).
    `prob_fuse` tracks true prevalence much more closely, e.g. MCL 0.195 vs gold 0.155,
    Effusion 0.559 vs 0.603, Contusion 0.338 vs 0.328 — still imperfect (weak labels
    are noisy LLM extractions, not calibrated), but a real improvement over "flat 0.5
    for every label regardless of how common it is."
  - **Decision: switched `build_consensus_targets`'s default to `prob_fuse`.** Ties on
    the metric that actually matters for gold agreement, and fixes the prevalence
    collapse that's the leading hypothesis for train_v1's weak training signal (flat
    train_loss). Rebuilt `data/processed/consensus_targets.csv` with it (and synced the
    Kaggle dataset staging copies in `kaggle_datasets/` — not yet re-pushed to Kaggle).
    `rank_fuse` is unchanged and still the right tool for `ensemble/rank.py`
    (combining *model* predictions, where only rank order matters).
- `kernels/train_v1/train.py`: `GOLD_VAL_FRAC` 0.2 -> 0.4 (11 -> 23 held-out gold
  studies) to cut validation noise, and the per-epoch log now reports
  `bootstrap_mean_auc`'s 95% CI alongside the point estimate.

Not yet done: an actual K-fold-retrained model (that needs GPU time - 5 folds x ~3.4h/run
of the current config would be ~17h, a big slice of the 30h/week quota). Deferred until
the next real training run also justifies the cost with the fixed consensus targets in
place. `kernels/rsna-knee-src` / `rsna-knee-consensus-targets` Kaggle datasets need
`kaggle datasets version` pushed before the next kernel run picks up either change.

## 2026-09-07 — Phase 3: train_v1 re-run with prob_fuse consensus targets

Pushed the updated `rsna-knee-src` / `rsna-knee-consensus-targets` datasets and re-ran
`train_v1` unchanged otherwise (same 6 epochs, `unfreeze_last=2`, `GOLD_VAL_FRAC=0.4` ->
23 val studies) - isolating the fusion-target fix from any other change so its effect is
attributable.

- `train_loss`: 0.6404 -> 0.6075 -> 0.6022 -> 0.5961 -> 0.5903 -> 0.5831 - moving steadily
  every epoch, no plateau by epoch 5. Compare to the previous run's 0.6937 -> 0.6712
  (barely off ln(2), i.e. no real learning). **Confirms the hypothesis**: the flat
  `rank_fuse` targets (mean 0.5 for every label) were starving BCE of gradient signal;
  `prob_fuse` fixed it.
- `val_mean_auc`: 0.5958, 0.6147, 0.5991, 0.6085, 0.6125, **0.6159 (epoch 5, best)** - no
  longer peaks early and degrades like the previous run; ends at its best value with
  train_loss still falling, i.e. stopped before it plateaued.
- **Caveat that matters**: bootstrap 95% CI at every epoch is roughly [0.48-0.73] wide
  (e.g. epoch 5: [0.510, 0.719]) - every epoch's point estimate sits inside every other
  epoch's CI. At 23 gold val studies we cannot yet say epoch 5 is genuinely better than
  epoch 0, only that the *training dynamics* are now healthy. The previous run's
  "best_auc = argmax(mean_auc)" checkpoint selection was very likely just picking a lucky
  epoch, not a genuinely better one - **fixed**: `train_v1/train.py` now selects on the
  bootstrap CI lower bound instead of the raw point estimate.

Decision: since the fix is confirmed (loss dynamics), move to the next lever now instead
of another isolated small run - `EPOCHS` 6 -> 12 (loss hadn't plateaued) and
`unfreeze_last` 2 -> 4 (more trainable capacity). Launched as kernel version 5; not yet
complete as of this entry.

## 2026-09-08 — Phase 3: train_v1 kernel v5 result (12 epochs, unfreeze_last=4) - capacity/epochs was not the lever

7.5M trainable params (was 3.9M), 12 epochs, ~5.6h wall time (up from ~3h).

- `train_loss`: 0.6611, 0.6371, 0.6346, 0.6352, 0.6333, 0.6323, 0.6309, then a jump down
  at epoch 7: 0.6048, 0.5962, 0.5923, 0.5914, 0.5920 - roughly *stuck* around 0.63 for the
  first 7 epochs (more capacity took longer to start moving at the same LR), then caught
  up and plateaued at almost the same final loss (~0.59) as the smaller/faster run.
- `val_mean_auc`: sub-0.5 for epochs 0-3 (0.492, 0.485, 0.510, 0.489 - worse than random),
  climbing from epoch 4, jumping to 0.608 at epoch 6, then flat 0.60-0.61 through epoch 11.
  New CI-lower-bound checkpoint selection picked **epoch 6 (mean=0.6084, ci_lo=0.5221)**
  over the raw-higher epoch 8 (mean=0.6120, ci_lo=0.505) - working as intended.
- **Bottom line: doubling epochs and trainable capacity did not improve on the previous
  6-epoch/unfreeze_last=2 run (0.616, CI [0.51, 0.72]) - this run's best (0.608, CI
  [0.52, 0.69]) is statistically indistinguishable from it, for ~2.6x the GPU time.**
  Capacity/epochs was not the bottleneck this time - the extra capacity just took longer
  to get going and landed at the same plateau.

Reassessing rather than continuing to scale blindly: the 23-gold-study CI is wide enough
that we cannot productively tell small architecture/hyperparameter deltas from noise
anymore, and the real gap to the ~0.95 LB range is enormous either way - more valuable
next step is closing the local-CV-vs-actual-LB loop (Phase 4, not started yet: no
inference/submission kernel exists) rather than more blind local iteration. Total Kaggle
GPU spent so far this week across all three train_v1 runs: ~3.4h + ~3h + ~5.6h = ~12h of
the 30h/week quota.

## 2026-09-08 — Phase 4: first real submission - public LB 0.651

Built `kernels/infer_v1` (didn't exist before - loads the `train_v1` checkpoint via
`kernel_sources`, runs it over `test.csv`, writes+validates `submission.csv`). Along the
way: Kaggle assigned a P100 GPU (compute capability 6.0) that the installed PyTorch build
has no kernels for - `torch.cuda.is_available()` still returned True, so it crashed on
the first real op instead of failing the availability check. Fixed with
`rsna.kaggle_env.pick_device()` (tries a real op, falls back to CPU) and pinned
`infer_v1` to a T4 via `machine_shape`, same as `train_v1` already was - this could have
silently broken the real scored submission run if we hadn't caught it here first.

Submitted kernel v4 (`kaggle competitions submit ... -k rsna-knee-inference-v1 -v 4`,
using the epoch-6 checkpoint from the kernel-v5 training run, `val_mean_auc=0.6084`
local): **public LB = 0.651**.

- Falls inside the local gold-CV 95% CI for that checkpoint ([0.522, 0.694]) - encouraging
  first data point that our tiny 23-study CV, though wide, is at least *directionally*
  trustworthy and not wildly miscalibrated against the real (much larger) hidden test set.
- **Current LB context (checked same day): rank 1 = 0.954, rank 10 (cutoff) = 0.950.**
  0.651 is ~0.30 AUC below the cutoff - not competitive, and not close. For scale: even
  the strongest public reference architecture we're building on
  (`mattiaangeli/bend-the-knee-to-dinov3-ensembled`, 20 DINOv2 + 1 DINOv3 rank-mean
  ensemble) scores ~0.917 on its own - *below* today's top-10 cutoff. A single small
  model (one ViT-S/14, mostly frozen, no ensembling) was never going to close a gap this
  size; reaching top 10 needs the ensemble/backbone-diversity/scale work in Phase 3-4 of
  the plan, not more tuning of this one model.

Submission slots: 4 of 5 remaining today (`kaggle competitions submit` reported this
after submitting).

## 2026-09-08 — Phase 3/4 pivot: adopt a public pretrained model instead of out-training it

0.651 vs. a 0.950 cutoff meant more tuning of our own from-scratch KneeNet wasn't going
to close the gap (see prior entry - even the strongest architecture reference in
`RESEARCH.md` tops out ~0.917 alone). Investigated the two pretrained-weight datasets
already flagged in `RESEARCH.md`:

- `pilkwang/rsna-knee-weights`: 20 undocumented ~89MB checkpoints, no dataset
  description - would need to reverse-engineer from `pilkwang/rsna-knee-baseline-v1`'s
  notebook code before it's usable. Not pursued yet.
- `dreaddevelopment/raptor-knee-widedense`: two well-documented CoAtNet checkpoints
  (`coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k`, 384px, 5-slot/64-slice mm-based-crop
  windowing, per-finding attention pooling). Dataset description states **0.924 public
  LB as a single model, no ensembling, no TTA** (0.9167 macro-AUC on the 58 gold
  studies). CC0 licensed with an explicit companion inference notebook
  (`dreaddevelopment/knee-mri-twelve-findings-from-a-single-model`) meant to be reused
  directly.

Built `kernels/infer_raptor` - the companion notebook's inference code adapted (not
rewritten - matching their exact mm-based cropping/windowing verbatim is what
reproduces the documented score) with one fix: swapped their bare
`torch.cuda.is_available()` device check for the same real-op CUDA-compat probe added
to `rsna.kaggle_env.pick_device()` after the P100 incident in the `infer_v1` entry
above, and pinned `machine_shape` to a T4. Ran clean on the placeholder 3-study test set
(25s, real GPU). Submitted (kernel v1) as our second real submission - see next entry
for the score once it lands.

Note: the push+run of this kernel was blocked by the local auto-mode permission
classifier for this session (reason: "Blocked by classifier", no further detail) - the
user ran `kaggle kernels push -p kernels/infer_raptor` manually via `!`.

## 2026-09-08 — raptor single-model score: public LB 0.924, rank ~1195/3350

Submitted `kernels/infer_raptor` kernel v1: **public LB = 0.924**, exactly matching the
dataset's documented score - the port reproduces it faithfully.

- Huge jump from our own model's 0.651 (see prior entries), and a completely different
  situation strategically: downloaded the full public leaderboard CSV
  (`kaggle competitions leaderboard --download`, 3,350 teams) - **0.924 currently ranks
  ~1195/3350 (top ~36%)**, with **1,194 teams already ahead of it**. Top-10 cutoff is
  still 0.950 (rank 10 team unchanged) - gap is now **0.026**, not 0.30. A single public
  model gets most of the way there but not all of it; competition has moved on since it
  was published (many teams are already ensembling/improving past a single-model
  score this size).
- Reaching top 10 from here plausibly needs real differentiation, not just "run someone
  else's weights": ensembling (`rsna.ensemble.rank.rank_average` already exists for
  this - just has one model feeding it right now), the still-unexplored
  `pilkwang/rsna-knee-weights` (20 undocumented checkpoints, likely the panel behind
  `pilkwang/rsna-knee-baseline-v1`), and/or fine-tuning further on top of this
  checkpoint rather than starting over.

Submissions used today: 2 of 5.

## 2026-09-08 — validated: our own model doesn't help the raptor ensemble (no submission spent)

Before spending a submission slot on ensembling, checked whether it would even help: built
`kernels/eval_gold_ensemble` to run both raptor and our own `train_v1` checkpoint over the
58 real gold TRAIN studies (never touches the hidden test set) and compare rank-blends
against the true 0/1 labels.

Hit and fixed a real bug along the way: `rsna.eval.gold.load_gold()` hardcoded a path
relative to `__file__`'s local repo position (`parents[3]/data/meta/train.csv`) - this had
only ever been called locally before, and breaks inside any Kaggle kernel where the
package mounts somewhere unrelated. Now takes an optional `train_csv` path, with kernels
passing `COMP_ROOT / "train.csv"` explicitly (same `find_dir`-based pattern used
everywhere else).

Results (n=58 gold studies):

| variant                     | mean AUC | 95% CI          |
|------------------------------|---------:|-----------------|
| raptor alone                 |   0.9127 | [0.885, 0.938]  |
| our model alone               |   0.6725 | [0.624, 0.718]  |
| blend 90% raptor / 10% ours  |   0.9135 | [0.886, 0.938]  |
| blend 75/25                  |   0.9043 | [0.875, 0.930]  |
| blend 50/50                  |   0.8494 | [0.815, 0.881]  |
| blend 25/75                  |   0.7590 | [0.716, 0.800]  |

**Decision: don't submit any blend.** Even the lightest blend (90/10) is statistically
tied with raptor alone (fully overlapping CI), and every heavier blend is strictly worse.
Our own model is too far behind to add signal to this ensemble yet - it would need real
improvement (not just more epochs on the current setup, per the earlier plateau finding)
before it's worth combining with raptor. `pilkwang/rsna-knee-weights` remains unusable
(no manifest.json - see prior entry). Next lever to close the remaining 0.024-ish gap to
top-10 (0.924 -> ~0.950) needs a genuinely different source of signal, not this pairing.
Zero submissions spent validating this.

## 2026-09-08 — found and validated a stronger raptor blend, submitted

Searched the public Kaggle ecosystem fresh (`kaggle kernels list --search "rsna knee"
--sort-by voteCount`) rather than guess at next moves. Found:

- `renta0426/rsna-knee-0-937-weak-label-dinov2-meniscus-resid` (title claims 0.937): a
  heavily obfuscated, multi-cell notebook (cryptic internal names like
  `public0033`/`fullfit0033`, hardcoded per-arm blend weights `v5=.55, v10=.10,
  reverse-v5=.15, v8=.20`, a surgical single-label "T30/R60/bag10 overlay" patch for
  Medial Meniscus only) - exactly the repeated-fork/tweak/overfit-to-LB pattern
  `RESEARCH.md` already flagged as a risk with `mattiaangeli`'s notebook. Declined to
  reproduce it - too complex to verify legitimately, high risk of silently wrong or
  overfit predictions.
- Three more `dreaddevelopment/raptor-knee-*` datasets beyond `widedense` (same trusted,
  well-documented author): `raptor-knee-maxspan` (0.928 LB alone, best of the family -
  wider per-series span 2-98% vs widedense's 6-94%, 62 scoring windows vs 42),
  `raptor-knee-native384`, `raptor-knee-native384dense` (untested on LB, but the
  dataset states 0.9174 on the 58 gold studies).

None of these ship a manifest/fingerprint (unlike the pilkwang panel), and the
maxspan/native384dense span+k_eval config isn't given as explicit numbers in their
descriptions - reconstructed it from the stated deltas ("widening the slice span... to
keep the sampling dense... every window position a 64-slice volume holds") and
cross-checked by reproducing native384dense's own claimed gold-58 score before trusting
it (see prior entry: measured 0.9190 vs claimed 0.9174, essentially exact match).

Built `kernels/infer_raptor_blend`: rank-mean blend of `maxspan` + `native384dense` only
(the two strongest arms - every combination that included `widedense` scored lower than
this pair alone on the gold gate, see prior entry's table). Validated end-to-end on the
placeholder test set, then submitted (kernel v2) as our third real submission. Result in
next entry.

Submissions used today: 3 of 5.

## 2026-09-09 — exhausted the well-documented public raptor-family gains; weight sweep confirms 50/50 near-optimal

Reviewed `dreaddevelopment`'s full dataset catalog (15 datasets) beyond the three already
used. Remaining variants are either explicitly published as negative results
(`raptor-knee-widefov` 0.917 - wider in-plane crop hurt detail; `raptor-knee-fullspan`
0.917 - wide span at only 44 slices thins the sampling), an early baseline
(`rsna-knee-model`, EfficientNet-B0, 0.691), or too undocumented to safely reconstruct
(`raptor-knee-finespacing` - no span/k_eval/LB score given, no gold-58 number to
cross-check against, unlike native384dense).

Also checked `mattiaangeli/bend-the-knee-to-the-dinosaurs` (updated same day, different
author/architecture lineage - the kind of genuine diversity that might help): its
`dataset_sources` chain through a dozen sub-resources including `pilkwang/rsna-knee-weights`
(the same undocumented 20-checkpoint panel already declined) and `mattiaangeli/knee-mri-fold-weights`
(5 fold checkpoints, zero description, same unverifiable-without-a-manifest problem).
Declined for the same reason as `pilkwang`'s weights and `renta0426`'s notebook.

Re-ran `kernels/eval_gold_raptor_arms` (v2) with a weight sweep on the winning
`maxspan`+`native384dense` pair instead of assuming 50/50, and saved each arm's raw
gold-set predictions as kernel outputs for future reuse without re-inferring:

| w_maxspan | mean AUC |
|-----------|----------|
| 0.3 | 0.9235 |
| 0.4 | 0.9254 |
| 0.5 (current submission) | 0.9249 |
| 0.6 | 0.9237 |
| 0.7 | 0.9229 |

Peak (0.4) is 0.0005 above 50/50, fully inside the CI overlap - not a real, submission-worthy
difference. **50/50 was already near-optimal.**

**Conclusion: the well-documented, verifiable public-resource avenue is reasonably
exhausted for now.** Best result stands at public LB 0.931 (rank ~1087/3357, top ~32%,
gap ~0.019 to the top-10 cutoff). Further gains from here need either a real investment
in our own model (currently far behind at 0.67, per the earlier plateau finding - not a
quick fix) or new public resources appearing before the Oct 22 deadline.

## 2026-09-09 — Phase 3: apply the raptor-family's own lesson to our own model's preprocessing

Everything learned this session about *why* the raptor family works points at the data
pipeline, not the model: `dreaddevelopment`'s own published finding was "three diverse
backbones... bought about 0.001... changing how the corpus sampled slices was worth
0.006 to 0.011" - and our earlier capacity/epochs experiment already showed the
opposite lesson holds for us too (more model, same data pipeline, no improvement - see
the kernel-v5 entry above). Our own `dicom/load.py` had neither of the two things their
corpus notes call out as mattering: no mm-based physical crop (so two series at
different mm/pixel look like different-sized knees to the network) and a narrower
central slice band (0.15-0.85, cutting the outer slices where collateral ligaments and
the lateral meniscus sit - the exact finding `raptor-knee-fullspan`'s notes call out).

Changes (`src/rsna/dicom/load.py`):
- Added `_mm_crop`: centre-crop to a fixed 140mm physical box using the DICOM
  `PixelSpacing` header before resizing, matching the raptor family's crop exactly.
- Widened the default slice band from (0.15, 0.85) to (0.06, 0.94).
- `kernels/train_v1/train.py`: `N_SLICES` 6 -> 8 to keep sampling density from thinning
  with the wider band (raptor's own `fullspan` checkpoint is the documented cautionary
  tale for widening span without adding slices: 0.917, worse than either endpoint).
- Reverted `EPOCHS`/`unfreeze_last` back to the cheaper v1 values (6ep, last-2-blocks) -
  isolating this preprocessing change from the already-tested-negative capacity/epoch
  lever, same discipline as before.

Also found and fixed a real, unrelated bug while smoke-testing this:
`KneeNet.__init__` passed `dynamic_img_size=True` to `timm.create_model` unconditionally
- fine for the ViT backbone `train_v1` actually uses, but `kernels/smoke_test`'s
  `resnet18` (a CNN, chosen for a fast CPU-only check) doesn't accept that kwarg, and a
  newer timm build on Kaggle's current base image now enforces that strictly
  (`TypeError`, where it silently accepted/ignored it before). Fixed with a try/except
  fallback. `kernels/smoke_test` re-ran clean after both fixes (mm-crop path exercised
  successfully via the dataset item log line, then model forward pass OK).

Not yet run: the real `train_v1` training kernel with this change - next entry once it
completes.

## 2026-09-09 — mm-crop preprocessing result: real, consistent improvement

Ran `train_v1` (kernel v6) with the mm-crop/wider-span change, same 6ep/unfreeze_last=2
config as the very first isolated run, for a clean comparison:

| epoch | val_mean_auc (old, no mm-crop) | val_mean_auc (new, mm-crop + wider span) |
|-------|-------------------------------:|------------------------------------------:|
| 0     | 0.5958                         | 0.6101                                    |
| 1     | 0.6147                         | 0.6284                                    |
| 2     | 0.5991                         | **0.6442** (best)                         |
| 3     | 0.6085                         | 0.6301                                    |
| 4     | 0.6125                         | 0.6365                                    |
| 5     | 0.6159 (old best)               | 0.6386                                    |

**Every epoch improved, not just the best one** - a systematic upward shift across the
whole run is much stronger evidence than one lucky point estimate. `train_loss` moved
similarly to before (0.635->0.590 vs 0.640->0.583), so this isn't "the model learned
more," it's "the same amount of learning transfers to real gold-study AUC better" -
consistent with the raptor-family lesson (corpus/sampling quality, not model capacity,
is the lever) actually applying here too.

**Still far from ensemble-useful.** 0.644 (best, CI [0.543, 0.741]) is real progress but
nowhere near the ~0.85-0.9+ our earlier ensemble test suggested would be needed to add
value to the raptor blend (0.9249) - a 0.67 model already failed to help there, and 0.64
isn't meaningfully different from that. Not submitting this alone to the LB: we already
know from the ensemble test what a model in this range does to a blend (nothing good),
and a solo submission at this level would just score worse than our standing 0.931 -
not informative enough to spend a submission slot on.

Next lever, if continuing to invest in our own model: adopt more of the raptor
architecture itself (their per-finding attention-pooling head measurably outperforms
our slot cross-attention design, at 384px+CoAtNet instead of our 224px+ViT-S setup) -
a bigger change than this one, not attempted yet.

## 2026-09-10 — Phase 3 rewrite: raptor architecture + OUR labels -> gold 0.8213 (was 0.644)

Took the bigger rewrite. The thesis: stop trying to out-architect them. Their published
finding is that data is ~3x the lever the model is, and our own capacity/epoch experiment
agreed. So this reuses their architecture, their preprocessed corpus and their training
recipe, and changes the one input where we have something genuinely different - **the
labels**. Their released weights used a single LLM pass over the reports; ours are the
6-source prob_fuse consensus with gold hard-overridden.

New shared modules (the `RaptorClassifier` was already copy-pasted in 4 kernels):
- `src/rsna/models/raptor_net.py` - backbone router + per-finding attention-MIL head.
- `src/rsna/corpus.py` - reader for `dreaddevelopment/knee-raptor-corpus`(+`-ext`), the
  published 44x336x336 uint8 stacks, plus the 2.5D window-sampling dataset. **No DICOM
  decode at all** - that was where our old `train_v1` runs spent most of their wall clock.
- `kernels/train_raptor/` - the training kernel.

Three bugs the cheap smoke run caught before they could cost hours (this is why the
smoke flag exists):
1. `RES=336` crashes this arch - it carries a relative-position table sized for a 384
   input (24x24=576 tokens) and can't reconcile 336's 21x21=441 grid. Their "384 vs 336
   came out level" result was about *corpus storage* resolution; the model always runs
   at 384, upsampling on the way in. Fixed to RES=384.
2. `corpus.find_file` was `os.walk`-ing all of `/kaggle/input`, descending into the
   competition's ~24k DICOM series dirs: **20 minutes of wall clock per kernel** before
   the corpus was even located. Now prunes those dirs.
3. Checkpoints only write after a completed epoch, so one oversized epoch overrunning the
   budget would have left the run with nothing. Epochs are now a bounded
   `STUDIES_PER_EPOCH` resample (reshuffled each epoch), guaranteeing early+frequent
   checkpoints.

Result (10 epochs x 1200 studies, 2.9h on a T4):

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|-------|---|---|---|---|---|---|---|---|---|---|
| gold AUC | 0.593 | 0.643 | 0.700 | 0.705 | 0.733 | 0.785 | 0.814 | 0.819 | **0.821** | 0.819 |

**0.8213 vs our previous best own-model 0.644.** Strong per-label: Effusion 0.975,
Medial OA 0.935, Contusion 0.892, Baker's 0.889, ACL 0.846. Weak: MCL 0.637,
Lateral Meniscus 0.728, PF OA 0.771.

Crucially this is **~1/6 of their training compute**: 1200x10 = 12,000 study-samples
against their ~70,000 (16 epochs over all 4,349), and it used only 2.9h of the 7.5h
budget. The curve had not flattened. So the remaining gap to their 0.91-0.92 reads as
undertraining rather than a design problem.

Since ~17h of training cannot fit one 9h kernel, added warm-restart resume: the
checkpoint is published as `benadictinfanta/rsna-knee-raptor-ours` and the next run
loads it and anneals a fresh, lower-peaked OneCycle (2e-5/5e-4). Resume refuses to load
across a different arch/res rather than silently training from meaningless weights.
Runs now also save `gold_preds_ours.csv` so blending against the public arms can be
measured from saved CSVs without re-running inference.

Continuation run launched: 14 epochs x 2000 studies (28,000 study-samples, ~2.3x this
run). Result in the next entry.

## 2026-09-10 — continuation: gold 0.8213 -> 0.8742, but still not additive to the blend

Warm-restarted from the 0.8213 checkpoint (2e-5/5e-4 peaks), 2000 studies/epoch. The
budget guard did its job: stopped after epoch 12 at 7.15h elapsed and kept the
checkpoint, rather than being killed at the 9h wall with nothing.

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|-------|---|---|---|---|---|---|---|---|---|---|----|----|----|
| gold AUC | .821 | .833 | .845 | .823 | .841 | .855 | .856 | .871 | .866 | .868 | .870 | **.874** | .872 |

Cumulative training is now ~38,000 study-samples, roughly 54% of their ~70,000. The curve
is still rising, just more slowly.

**Does it help the blend? No - measured, not assumed.** Added `rsna.ensemble.evaluate`
(scores every subset of saved `gold_preds_*.csv` against the 58 gold labels, with
bootstrap CIs) and verified it reproduces the GPU eval kernel's numbers exactly. Every
combination containing `ours` scores below its counterpart without it:

| members | mean AUC |
|---------|---------:|
| maxspan+native384dense | **0.9249** |
| maxspan+native384dense+widedense | 0.9233 |
| maxspan+native384dense+ours+widedense | 0.9211 |
| maxspan | 0.9199 |
| maxspan+native384dense+ours | 0.9192 |
| maxspan+ours | 0.9119 |
| ours | 0.8742 |

Equal weight is the harshest test, so also swept a small weight for `ours` against the
best pair: 0.9249 (w=0) / 0.9254 (0.05) / 0.9252 (0.10) / 0.9248 (0.15) / 0.9230 (0.20)
/ 0.9172 (0.40). The 0.05 "peak" is +0.0005 against a CI ±0.025 wide - noise, not a gain.
At 0.874 the model still gets diluted by arms ~0.045 better than it; its independence
doesn't yet pay for that. Zero submission slots spent establishing this.

**Hard stop: GPU quota is exhausted** - `kaggle quota` reports 29.47h of 30.00h used,
refreshing 2026-09-12T00:00. No further training until then. The 0.8742 checkpoint is
published as `benadictinfanta/rsna-knee-raptor-ours` (v2) so a third continuation can
warm-restart from it rather than redo the 10h already spent.

Standing best submission is unchanged: **maxspan + native384dense, public LB 0.931**.

## 2026-09-12 — cycle 3: plateau at 0.8745. This line is exhausted.

Warm-restarted from 0.8742 after the quota refresh (1.5e-5/3e-4 peaks, 13 epochs sized
to fully anneal - cycle 2 had been cut off mid-schedule). 6.8h.

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|-------|---|---|---|---|---|---|---|---|---|---|----|----|----|
| gold AUC | .864 | .863 | .873 | .852 | .854 | .865 | .870 | **.875** | .866 | .870 | .866 | .870 | .868 |

**Best 0.8745 vs cycle 2's 0.8742: +0.0003.** Flat oscillation between 0.85 and 0.875
for 13 epochs while `train_loss` kept falling (0.71 -> 0.67) - the model is memorising
label noise, not learning signal. Cumulative training is now ~64k study-samples, ~91% of
their ~70k recipe, so training budget is no longer the explanation for the gap.

Progression across the three cycles makes the diminishing return unambiguous:
- cycle 1 (12k samples): 0.821
- cycle 2 (+26k): 0.874  (+0.053)
- cycle 3 (+26k): 0.8745 (+0.0003)

Blend test (free, from saved CSVs): best is still `maxspan+native384dense` at 0.9249;
every subset containing `ours` scores below its counterpart without it. Three cycles,
three failures to add value. Not re-uploading this checkpoint - it is indistinguishable
from the v2 already published.

**The honest conclusion about the thesis.** This run was built on "same architecture,
corpus and recipe as the public arms, but with our better labels." With budget now
matched, the remaining ~0.04 gap to their 0.91-0.92 has to come almost entirely from the
labels - which means our 6-source `prob_fuse` consensus is *worse* as a training target
than their single-LLM soft labels, despite scoring 0.89 in gold *agreement*. Plausible
mechanism: averaging six differently-calibrated sources pulls confident calls toward
0.5 (three sources at 0.9 and three at 0.3 yield a mushy 0.6), so the targets are softer
and noisier than a single careful read. Agreement-with-gold measured rank order; training
needs sharpness too. Worth knowing, and not what I predicted.

Training our own model further is not the lever. 0.931 stands. GPU quota: 23.2h left this
week. Submission slots today: 5 of 5.

## 2026-09-12 — per-label blending: the in-sample gain is entirely selection bias

Idea: a model that loses overall can still be the best on a specific finding (ours scores
0.98 on Effusion), so choose blend members per label instead of globally. Built
`rsna.ensemble.per_label` with an out-of-bag guard: bootstrap the 58 studies, perform the
per-label selection on each in-bag sample, score that configuration on the out-of-bag
studies it never saw. Candidates per label: base (maxspan+native384dense), base+ours,
base+widedense, all four.

| | mean AUC |
|---|---:|
| global base, in-sample | 0.9249 |
| per-label oracle max, in-sample (biased upper bound) | 0.9298 (+0.005) |
| **per-label selection, out-of-bag** | **0.9237 (-0.0010 vs base)** |

OOB gain -0.0010, 95% CI [-0.011, +0.008], P(gain > 0) = 0.43. No label beats base in
>=80% of resamples (strongest: Medial OA -> all, 73%; MCL -> +widedense, 69%). **The
+0.005 that per-label selection appears to offer in-sample is noise** - 12 switches on 58
studies will always find something. Without the OOB guard this would have cost a
submission slot on a blend that likely scores *worse*. Nothing submitted.

## 2026-09-12 — ecosystem re-sweep: the new 0.941 notebooks are one LB-tuned lineage

Nothing new from `dreaddevelopment`. Two new high-vote notebooks claim above our 0.931:
`maverickss26/rsna-knee-0941-restructured` (79 votes) and
`manderson240/cohezion-rsna-knee-sota-ensemble` (14). Both have the **identical 12-dataset
dependency list** as `mattiaangeli/bend-the-knee-to-the-dinosaurs` (now 194 votes) - they
are restructured forks of the same mega-ensemble, chaining through the same undocumented
panels declined earlier (`pilkwang/rsna-knee-weights`, `mattiaangeli/knee-mri-fold-weights`:
no manifest, no fingerprint, no description).

How the 0.941 is produced, from the source: `LEGACY_MEMBER_WEIGHT_BY_TARGET = {'Lateral
Meniscus': 15.0, 'Lateral OA': 15.0, 'Contusion': 5.0, 'Medial OA': 2.5}`, `w * 1.35`,
`0.45 * _paired_weight(...)`, `(0.60 + weight) / 2` - hand-tuned per-label constants
across 214KB / 51 cells. That is per-label weight selection against the public
leaderboard: the exact procedure the entry above just showed yields illusory gains on a
small sample, run at larger scale. mattiaangeli's own earlier note (RESEARCH.md) warned
this lineage "became overfit to public LB through repeated fork/tweak/republish cycles."

Decision: not forking it. Two reasons. (1) It isn't verifiable - a mismatched undocumented
member "produces predictions, not errors," and there is no gold-set check that could catch
it inside that pipeline. (2) The competition is decided on the **private** test split.
Public-LB-tuned per-label constants are the failure mode most likely to collapse there;
our 0.931 is two clean, untuned single models and is the kind of result that holds.
The 0.941 public number is real; whether it survives final scoring is the open question,
and it is not a bet worth making with our entry.

Both options 1 and 2 from the decision list are now done. Neither produced a submission.
0.931 stands. Remaining unexplored: option 3 (sharper labels + retrain, moderate odds).

## 2026-09-08 — raptor blend result: public LB 0.931, rank ~1087/3357

`maxspan + native384dense` blend: **public LB = 0.931** (up from widedense alone's
0.924, +0.007). Direction matches the gold-58 CV's prediction (0.9127 -> 0.9249,
+0.0122) though the LB gain is smaller in magnitude - gold-58 CV is directionally
trustworthy but shouldn't be read as a precise magnitude estimate, consistent with how
noisy n=58 is.

- Downloaded the full leaderboard again (3,357 teams, cutoff still 0.950): **0.931 ranks
  ~1087/3357 (top ~32%)**, up from ~1195/3350 (top ~36%) at 0.924. Gap to top-10 cutoff
  now ~0.019 (was 0.026, was 0.30 two days ago).
- Progression this session, all from legitimate/verifiable sources only: 0.651 (our own
  model) -> 0.924 (single public model, reproduced exactly) -> 0.931 (validated 2-model
  blend of public weights). Declined two shortcuts along the way: `pilkwang`'s 20
  undocumented checkpoints (no manifest, no way to verify correctness) and
  `renta0426`'s "0.937" notebook (heavily obfuscated, hardcoded magic blend weights,
  pattern-matches the overfit-to-LB risk already flagged in `RESEARCH.md`).

Submissions used today: 3 of 5.

## 2026-09-13 — cycle 4: sharpened targets break the plateau (0.8797), but still dilute the blend

Trained `benadictinfanta/rsna-knee-train-raptor` (kernel v6) on `consensus_targets_sharp.csv`
(logit-fused with T=1.3), warm-starting from the cycle 3 checkpoint (epoch 11, gold_auc 0.8742)
with cycle-2 learning rate peaks restored. Ran all 13 epochs in ~6.6h.

| epoch | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gold AUC | .865 | .867 | .872 | .852 | .856 | .868 | .866 | .874 | .863 | **.880** | .870 | .870 | .869 |
| train loss | .677 | .697 | .705 | .699 | .676 | .666 | .654 | .644 | .637 | .627 | .618 | .614 | .613 |

**Best 0.8797 vs cycle 3's 0.8745: +0.0052.**
The diagnosis from cycle 3 is confirmed: sharpening the training labels broke the plateau that 13
epochs of further training on `prob_fuse` could not budge (+0.0003). Target sharpness genuinely mattered.

Progression across all four cycles:
- cycle 1 (12k samples): 0.8213
- cycle 2 (+26k): 0.8742 (+0.0529)
- cycle 3 (+26k, prob_fuse): 0.8745 (+0.0003 - plateau)
- cycle 4 (+26k, sharpened): 0.8797 (+0.0052 - plateau broken)

**Blend test (`rsna.ensemble.evaluate` on the 58 gold studies):**
- `maxspan + native384dense` (base): **0.9249** (95% CI [0.901, 0.949])
- `maxspan + native384dense + ours`: **0.9219** (95% CI [0.897, 0.947]) (-0.0030 vs base)
- Weight sweep against base: w=0 (0.92489), w=0.05 (0.92565, +0.00076 noise against ±0.025 CI), w>=0.20 strictly degrades.
- Per-label AUC: `base` beats `ours` on 11 of 12 labels (gaps -0.026 to -0.116; only Medial OA was +0.0093).

**Conclusion:** At 0.8797, `ours` still sits ~0.04 below the public arms (~0.919–0.920) and continues
to dilute the blend. The label sharpening idea succeeded in its hypothesis (sharpness was the limiter of
our consensus targets), but the absolute performance level remains insufficient to contribute.

Zero submission slots spent. Nothing submitted. 0.931 stands.
GPU quota: 8.31h remaining this week. Training our own model on this line is complete and at rest.

## 2026-09-14 — ecosystem re-sweep: still nothing new; cutoff has moved further away

Checked for anything new since 09-12. `dreaddevelopment`: no new datasets. Newest notebook
(`jiweiliu/rsna-knee-fast-2xt4-inference`, 2 votes) has the identical 12-source dependency
list as the mega-ensemble lineage already declined (same undocumented `pilkwang`/
`mattiaangeli` panels) - it's a 2xT4 speed fork of that pipeline, not a new score.

Leaderboard cutoff for rank 10 is now **0.953** (was 0.950 on 09-08) - top of the board is
still climbing. Gap from our 0.931 widened from 0.019 to **0.022**.

No new lever found. 0.931 stands.
