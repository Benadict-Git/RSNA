# Research notes — RSNA Knee Abnormality Detection

Kaggle competition `rsna-knee-abnormality-detection`. Deadline 2026-10-22. Goal: top 10
(~3,244 teams). See `/home/benny/.claude/plans/encapsulated-imagining-quilt.md` for the full plan.

## Task & metric
- Per study, predict 12 probabilities: ACL, MCL, Medial Meniscus, Lateral Meniscus,
  Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture.
- Score = unweighted mean of 12 per-label ROC-AUC. Calibration-invariant — only rank order
  within each label matters. Every label weighted equally regardless of prevalence.
- Code competition: submission notebook runs on Kaggle, 9h limit, internet off.
- Leaderboard snapshot 2026-09-07: rank 1 = 0.954, rank 10 = 0.950 (cutoff for top 10).

## Data
- `train.csv`: 4,407 studies, columns = StudyInstanceUID, Report (free text, 9+ languages),
  12 label columns. **Only 58 studies have real (gold) labels** — the rest are NaN.
- `test.csv`: StudyInstanceUID only — **no Report column**. Reports are train-only signal.
- `train_series.csv` / `test_series.csv`: StudyInstanceUID, SeriesInstanceUID,
  Fluid_Sensitive, Fat_Suppression, Anatomical_Plane (Sagittal/Coronal/Axial). ~5.5
  series/study on average.
- Actual DICOM series live under `train_series/<study>/<series>/*.dcm` and
  `test_series/<study>/<series>/*.dcm` (large — not fully downloaded locally; only a small
  dev sample is kept under `data/samples/`, use Kaggle kernels for full-scale work).

## Rules
- Rule 4.b (Data Security): must not send report text (or any competition data) to an
  external hosted LLM API. Report NLP must be rule-based or run via open weights inside a
  Kaggle kernel — never a call out to Anthropic/OpenAI/etc.
- Kaggle-only compute expected; final submission must run standalone, no internet.

## Public ecosystem (reuse, don't rebuild from scratch)
Weak-label datasets (LLM-read reports → 12 labels for all 4,407 studies):
- `stevenleehans/rsna-knee-llm-report-labels` (43 votes)
- `pilkwang/rsna-knee-llm-labels` (16 votes, referenced directly by pilkwang's baseline)
- `laymond/rsna-knee-abnormality-qwen3-8b-weak-labels`
- `yunusgmsoy/rsna-knee-llm-labels-4-source-merged` (already a multi-source merge)
- `lixin73/rsna-knee-llm-report-labels-sol56`, `flight0234/rsna-knee-hybrid-report-labels`

Preprocessed imaging (skip raw DICOM decode):
- `alenic/rsna-knee-abnormality-detection-jpeg-224x224` (11GB JPEGs)
- `dreaddevelopment/knee-raptor-corpus` + `-ext` (16GB preprocessed slice stacks)
- `barun2104/rsna-knee-mri-processed-3d-volumes` (17GB 3D volumes)

Pretrained weights:
- `dreaddevelopment/raptor-knee-widedense` (543MB, 51 votes, "twelve findings" model)
- `pilkwang/rsna-knee-weights`

Reference notebooks pulled in full to `data/notes/reference-notebooks/` (gitignored,
`kaggle kernels pull <ref>` to refetch):
- `pilkwang/rsna-knee-baseline-v1` (525 votes) — thorough multilingual regex report-labeler
  (9 languages), and the reasoning for rank-based ensembling given the AUC-only metric.
- `mattiaangeli/bend-the-knee-to-dinov3-ensembled` (208 votes) — rank-mean ensemble of 20
  DINOv2 models + 1 DINOv3 ViT-S/16; per-series slot embedding (plane × fat-suppression) +
  12-query cross-attention pooling over concatenated series tokens; geometry-based
  laterality normalization; public score ~0.917. Author's own note: became overfit to
  public LB through repeated fork/tweak/republish cycles — treat as an architecture
  reference, not something to blindly resubmit.
- `prvsiyan/rsna-knee-read-the-report-then-the-knee` (252 votes) — report-first framing.
- `debugendless/rsna-knee-abnormality-detection-baseline` — minimal end-to-end starter
  (small 2.5D CNN, single series/study, 2 epochs) — good smoke-test reference only.

## Strategy
Build on the public ecosystem; differentiate via weak-label fusion quality, backbone
diversity, and rank-based ensembling/pseudo-labeling. Full plan:
`/home/benny/.claude/plans/encapsulated-imagining-quilt.md`.
