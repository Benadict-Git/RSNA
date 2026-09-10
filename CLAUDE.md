# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Entry for the Kaggle competition `rsna-knee-abnormality-detection`: predict 12
per-study probabilities (ACL, MCL, Medial/Lateral Meniscus, Medial/Lateral/PF OA,
Effusion, Synovitis, Baker's, Contusion, Fracture) from knee MRI series + a free-text
radiology report (train only). Scored as the unweighted mean of per-label ROC-AUC
(rank-invariant — only within-label rank order matters, not calibration). It's a code
competition: the final submission is a notebook that runs on Kaggle with internet off.

Read `RESEARCH.md` first for the task/data/rules summary and links to the full
strategy plan. `experiments/log.md` is the running experiment/decision log — check it
before redoing an analysis, and append to it after any experiment or fusion-method
comparison.

**Competition rule 4.b**: never send report text or any competition data to a hosted
LLM API. Report NLP must be rule-based, or a model run entirely inside a Kaggle kernel.
The weak-label sources under `data/notes/weak-labels/` are already-computed outputs
published by other competitors as Kaggle Datasets — we only load their CSVs
(`src/rsna/labels/sources.py`), we never re-derive them by calling an LLM ourselves.

## No local GPU

This machine has no GPU. The local `.venv` (CPU-only torch, see `pyproject.toml`'s
`pytorch-cpu` index override) exists only for writing and smoke-testing code — real
training happens on Kaggle kernels under `kernels/`. Keep this in mind before adding any
dependency or code path that assumes CUDA is available locally.

## Commands

```bash
uv sync                                    # install/update the local dev venv
uv run python -m rsna.labels.build_consensus   # rebuild data/processed/consensus_targets.csv
```

There is no test suite yet (no `tests/` directory, no pytest config). Modules are
verified either via ad hoc `uv run python -c ...` checks locally, or end-to-end via
`kernels/smoke_test/` on real Kaggle infra (see below).

### Pushing to Kaggle

Kernels and datasets are pushed with the `kaggle` CLI (already a dependency via
`.venv/bin/hf`-style entry points — check `kaggle kernels push -p kernels/<name>` and
`kaggle datasets version -p kaggle_datasets/<name> -m "..."` are on PATH via the venv).
Before pushing a kernel, sync any `src/rsna` changes into
`kaggle_datasets/rsna-src/src/rsna` (currently a plain copy, not a symlink — diff them)
and re-push that dataset, or the kernel will run against stale code.

## Architecture

### `src/rsna` — the shared package, used both locally and inside Kaggle kernels

- `labels/` — turns public weak-label datasets + the 58 real gold-labeled studies into
  one soft training target per (study, label).
  - `sources.py`: per-source loaders (`SOURCES` dict of name → (csv path, loader)).
    Each publisher exports a different schema (plain probabilities, prob+confidence,
    Qwen3 YES/NO/UNK-or-numeric label+confidence) — one loader function per shape.
  - `fusion.py`: `rank_fuse` — averages each source's **percentile rank** per label
    (not raw probability) across the union of studies, since the metric only rewards
    rank order. `build_consensus_targets` rank-fuses everything, then hard-overrides
    the 58 gold studies with their true 0/1 labels.
  - `build_consensus.py`: the Phase-1 entrypoint script; writes
    `data/processed/consensus_targets.csv`.
  - `targets.py`: the shared `TARGETS` list (the 12 label names, in canonical order)
    and `ID_COL` — imported everywhere else that touches labels.
- `eval/` — the 58 gold-labeled studies are the only ground truth available; everything
  here is built around that being small and noisy.
  - `gold.py`: loads the gold subset of `train.csv`.
  - `metric.py`: `per_label_auc` / `mean_auc` — the actual competition metric.
  - `cv.py`: K-fold CV *over the 58 gold studies*, fitting any fusion weights only on
    the training folds — used to decide things like equal vs. quality-weighted fusion
    without overfitting conclusions to n=58.
  - `submission.py`: schema/range validation for a `submission.csv` before upload.
- `dicom/` — DICOM series → model input tensors.
  - `load.py`: reads a series' slices (ordered by `InstanceNumber`), samples slices
    from the central 15–85% band of the stack, normalizes via 1st/99th percentile
    clipping, resizes to a `(n_slices, img_size, img_size)` tensor.
  - `slots.py`: maps each study's variable-count series onto a fixed set of 6 "slots"
    (3 anatomical planes × fat-suppression on/off), picking the most diagnostically
    informative series per slot — this is what gives every study a fixed-shape
    multi-view input regardless of how many series it actually has.
- `models/` — `KneeStudyDataset` (torch `Dataset` yielding a
  `(N_SLOT, n_slices, img_size, img_size)` tensor + per-slot presence mask + targets)
  and `KneeNet`: a shared timm backbone encodes every slice of every slot, slices are
  mean-pooled per slot, a learned per-slot embedding is added, then 12 learned
  finding-queries cross-attend over the slot vectors (`SlotHead`) to produce the 12
  logits. Backbone is mostly frozen; only the last `unfreeze_last` transformer blocks
  are fine-tuned. This is an original implementation of the pattern used by the
  strongest public reference notebook — see `RESEARCH.md` for the reference.
- `ensemble/rank.py` — `rank_average`: combines multiple *models'* predictions the same
  rank-averaged way `labels/fusion.py` combines weak-label *sources*, for the same
  reason (AUC-only metric).
- `kaggle_env.py` — `find_dir` / `log`: locate an attached dataset/competition under
  `/kaggle/input` without hardcoding its exact nesting depth (differs between
  competition sources and Dataset sources), and a timestamped logger. Used by every
  kernel script.

### `kernels/` — standalone scripts pushed to Kaggle via `kaggle kernels push`

Each subdirectory is one kernel: a `kernel-metadata.json` (id, attached
dataset/competition sources, GPU/internet flags) plus a single script. Because a Kaggle
kernel can't `pip install` the local package, every script starts with a
`_bootstrap_find_src()` that locates the `rsna-knee-src` dataset under
`/kaggle/input` *before* `rsna.kaggle_env` is importable, `sys.path.insert`s it, and
only then imports from `rsna`.

- `smoke_test/`: CPU-only, no-GPU sanity check of the real pipeline (slot picking →
  DICOM loading → dataset → model forward pass) on a handful of real studies — run
  this on Kaggle before spending GPU quota on a full training kernel.
- `train_v1/`: the real GPU training kernel — trains `KneeNet` on
  `consensus_targets.csv`, validates on a held-out slice of the 58 gold studies.

### `kaggle_datasets/` — local staging for Kaggle Datasets pushed via `kaggle datasets version`

- `rsna-src/src/rsna`: a synced copy of `src/rsna` (must be manually kept in sync — see
  Commands above), published as the `benadictinfanta/rsna-knee-src` dataset so kernels
  can import the package.
- `consensus-targets/`: staging for the generated `consensus_targets.csv`, published as
  `benadictinfanta/rsna-knee-consensus-targets`.

### `data/` (gitignored — reproducible, not tracked)

- `meta/`: competition CSVs (`train.csv`, `test.csv`, `train_series.csv`,
  `test_series.csv`, `sample_submission.csv`).
- `notes/weak-labels/`: the public weak-label source CSVs consumed by
  `labels/sources.py`.
- `notes/reference-notebooks/`: full pulls of public reference kernels (via
  `kaggle kernels pull <ref>`), for reading — see `RESEARCH.md` for which ones and why.
- `processed/`: generated artifacts, e.g. `consensus_targets.csv`.
- `samples/{train,test}_series/`: a small local dev sample of real DICOM series (the
  full series data is large and lives only on Kaggle / isn't fully downloaded locally).
