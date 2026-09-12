"""Train the raptor architecture on OUR consensus labels.

Why this exists: our own KneeNet tops out around 0.64 on the gold gate against the public
raptor checkpoints' 0.91-0.92, and the earlier experiments showed the gap is not model
capacity (more epochs/unfrozen blocks changed nothing) but the data pipeline. The raptor
author's own published conclusion is the same: "three diverse backbones... bought about
0.001... changing how the corpus sampled slices was worth 0.006 to 0.011. On this problem
the data is roughly three times the lever the model is."

So this run stops trying to out-architect them and instead reuses their architecture,
their preprocessed corpus and their training recipe, changing the one input we have a
genuinely different (and plausibly better) version of: **the labels**. Their released
weights were trained on a single LLM pass over the reports; ours are a 6-source
rank-then-probability fusion with the 58 gold studies hard-overridden (mean AUC 0.89
against gold - see experiments/log.md Phase 1). Same lever they identified as dominant,
pulled in the one direction still open to us.

A checkpoint from here is also a genuinely independent ensemble member (different labels,
different seed) for the `maxspan + native384dense` blend that currently scores 0.931.

Attached sources expected:
- competition: rsna-knee-abnormality-detection (train.csv, for the gold labels)
- dataset: dreaddevelopment/knee-raptor-corpus + -ext (44x336x336 uint8 stacks, no DICOM)
- dataset: benadictinfanta/rsna-knee-consensus-targets (our prob_fuse soft labels)
- dataset: benadictinfanta/rsna-knee-src (our rsna package)

Recipe follows the public (CC0) dreaddevelopment training notebook: k random 2.5D windows
per study per epoch, AdamW with separate backbone/head LRs, OneCycle, BCE with capped
pos_weight, best-epoch-by-gold-AUC checkpointing.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def _bootstrap_find_src() -> Path:
    direct = Path("/kaggle/input/rsna-knee-src")
    if (direct / "rsna").exists():
        return direct
    base = Path("/kaggle/input")
    frontier = [base]
    for _ in range(6):
        next_frontier = []
        for d in frontier:
            if not d.is_dir():
                continue
            if (d / "rsna").exists():
                return d
            next_frontier.extend(p for p in d.iterdir() if p.is_dir())
        frontier = next_frontier
    raise FileNotFoundError("could not find the rsna-knee-src dataset under /kaggle/input")


SRC_ROOT = _bootstrap_find_src()
sys.path.insert(0, str(SRC_ROOT))
from rsna.corpus import StudyWindows, find_file, open_corpus, open_ids  # noqa: E402
from rsna.eval.gold import load_gold  # noqa: E402
from rsna.eval.metric import per_label_auc  # noqa: E402
from rsna.kaggle_env import find_dir, pick_device  # noqa: E402
from rsna.labels.targets import ID_COL, TARGETS  # noqa: E402
from rsna.models.raptor_net import RaptorClassifier, build_backbone  # noqa: E402

COMP_ROOT = find_dir([Path("/kaggle/input/rsna-knee-abnormality-detection")], "train.csv")
# Cycle 4 trains on the sharpened labels. Cycle 3 established that more training on the
# prob_fuse targets is a flat plateau (+0.0003 over 13 epochs), so a warm start from that
# plateau is a clean test: any clear rise above 0.875 is attributable to the label change.
LABELS_FILE = "consensus_targets_sharp.csv"
TARGETS_ROOT = find_dir([Path("/kaggle/input/rsna-knee-consensus-targets")], LABELS_FILE)

# ---- config -----------------------------------------------------------------
# Flip to True and push once before the real run: same code path end to end on a handful
# of studies for a couple of minutes, so a wiring mistake costs that instead of failing
# several hours into a full run (GPU time is the scarce resource here, not code).
SMOKE = False

SEED = 42
ARCH = "coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k"
RES = 384          # must be 384, not the corpus's 336 storage resolution: this arch carries a
                   # relative-position table sized for a 384 input (24x24=576 tokens) and cannot
                   # reconcile the 21x21=441 grid a 336 input produces. Their "384 vs 336 came
                   # out level" result was about what the *corpus is stored at* - the model runs
                   # at 384 either way, upsampling on the way in.
K_TRAIN = 12       # random windows per study per epoch
K_EVAL = 24        # evenly-spaced windows per study at validation
EPOCHS = 13        # sized to what actually fits the budget. The previous cycle asked for
                   # 14 and the guard stopped it at 12, so its OneCycle never annealed and
                   # the kept weights were mid-schedule; 13 x ~33min lands just inside 7.5h.
# Continue from a previous run's checkpoint when one is attached (kernel_sources). Their
# recipe is ~70k study-samples; a 9h Kaggle kernel fits roughly a third of that, so
# reaching their scale means chaining runs. Each run anneals its own OneCycle from a lower
# peak - warm restarts, rather than one schedule pretending to span several kernels.
RESUME = True
# An epoch is a bounded random subsample rather than all ~4,349 studies. A checkpoint is
# only written after a completed epoch, so one enormous epoch that runs past the budget
# would leave the whole run with nothing to show; smaller epochs mean frequent gold
# evaluations and a saved checkpoint early. Studies are resampled every epoch, so the run
# still sees most of the corpus across all epochs.
STUDIES_PER_EPOCH = 2000
BATCH = 4          # 16GB card: their notes say bs 2-4 here, vs bs 8 on a 24GB card
# Back up to cycle-2 peaks (not cycle 3's 1.5e-5/3e-4): the targets have changed, so the
# optimum has moved and the model needs room to re-adapt, not just polish in place.
BB_LR = 2e-5
HEAD_LR = 5e-4
WD = 0.02
NUM_WORKERS = 4
GRAD_CKPT = True   # trades a little speed for a lot of memory; what makes bs 4 fit
TIME_BUDGET_S = 7.5 * 3600  # Kaggle kills the kernel at 9h and a killed kernel saves nothing

if SMOKE:
    EPOCHS, K_TRAIN, K_EVAL, NUM_WORKERS = 1, 4, 4, 2
    TIME_BUDGET_S = 20 * 60

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = pick_device()
log(f"comp={COMP_ROOT} targets={TARGETS_ROOT} device={DEVICE}")

# ---- data -------------------------------------------------------------------
ids = open_ids()
vols, masks = open_corpus()
id2row = {u: i for i, u in enumerate(ids)}
log(f"corpus: {len(ids)} studies, volumes {vols.shape}, masks {masks.shape}")

gold = load_gold(COMP_ROOT / "train.csv")
soft = pd.read_csv(TARGETS_ROOT / LABELS_FILE).set_index(ID_COL)

gold_ids = [u for u in gold.index if u in id2row]
train_ids = [u for u in ids if u in soft.index and u not in set(gold_ids)]
if SMOKE:
    train_ids = train_ids[:24]
    gold_ids = gold_ids[:8]
log(f"train {len(train_ids)} (soft consensus labels) | gold-val {len(gold_ids)} (real 0/1, never trained on)")

labels: dict[str, np.ndarray] = {
    u: soft.loc[u, TARGETS].to_numpy(dtype=np.float32) for u in train_ids
}
for u in gold_ids:
    labels[u] = gold.loc[u, TARGETS].to_numpy(dtype=np.float32)

rng = np.random.default_rng(SEED)
epoch_size = min(STUDIES_PER_EPOCH, len(train_ids))


def epoch_loader() -> DataLoader:
    """A fresh random subsample of the training studies - see STUDIES_PER_EPOCH."""
    subset = list(rng.choice(train_ids, size=epoch_size, replace=False))
    ds = StudyWindows(subset, id2row, labels, RES, K_TRAIN, train=True)
    return DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS,
                      pin_memory=True, drop_last=True)


val_ds = StudyWindows(gold_ids, id2row, labels, RES, K_EVAL, train=False)
val_dl = DataLoader(val_ds, batch_size=max(1, BATCH // 2), shuffle=False, num_workers=NUM_WORKERS)
steps_per_epoch = max(epoch_size // BATCH, 1)

# ---- model ------------------------------------------------------------------
backbone = build_backbone(ARCH, pretrained=True)
if GRAD_CKPT and hasattr(backbone, "set_grad_checkpointing"):
    backbone.set_grad_checkpointing(True)
model = RaptorClassifier(backbone, f_dim=backbone.num_features).to(DEVICE)

resume_from = find_file("raptor_ours.pt") if RESUME else None
if resume_from:
    prev_ck = torch.load(resume_from, map_location="cpu", weights_only=False)
    if prev_ck["arch"] != ARCH or int(prev_ck["res"]) != RES:
        raise SystemExit(
            f"attached checkpoint is {prev_ck['arch']}@{prev_ck['res']}, this run is {ARCH}@{RES} - "
            "resuming across a different architecture or input size would load silently and "
            "train from meaningless weights"
        )
    model.load_state_dict({k: v.to(DEVICE) for k, v in prev_ck["model"].items()}, strict=True)
    log(f"resumed from {resume_from} (epoch {prev_ck.get('epoch')}, gold_auc {prev_ck.get('gold_auc'):.4f})")
elif RESUME:
    log("RESUME set but no raptor_ours.pt attached - starting from ImageNet weights")

head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
opt = torch.optim.AdamW(
    [{"params": bb_params, "lr": BB_LR}, {"params": head_params, "lr": HEAD_LR}], weight_decay=WD
)
sched = torch.optim.lr_scheduler.OneCycleLR(
    opt, max_lr=[BB_LR, HEAD_LR], total_steps=steps_per_epoch * EPOCHS, pct_start=0.15
)

# Cap the positive weighting: some findings are rare enough that the raw (1-p)/p ratio
# would let a handful of positives dominate the gradient.
prev = np.clip(np.stack([labels[u] for u in train_ids]).mean(0), 0.03, 0.7)
pos_weight = torch.tensor(np.clip((1 - prev) / prev, 1, 10), dtype=torch.float32, device=DEVICE)
lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
# fp16, not bf16: T4 (Turing) cuDNN has no bf16 conv engines for these shapes.
scaler = torch.amp.GradScaler(DEVICE, enabled=(DEVICE == "cuda"))

log(f"arch={ARCH} res={RES} bs={BATCH} k={K_TRAIN} epochs<={EPOCHS} grad_ckpt={GRAD_CKPT}")
log(f"trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


@torch.no_grad()
def evaluate() -> tuple[float, pd.Series]:
    model.eval()
    preds = []
    for x, _ in val_dl:
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=(DEVICE == "cuda")):
            out = torch.sigmoid(model(x.to(DEVICE)).float())
        preds.append(out.cpu().numpy())
    pred_df = pd.DataFrame(np.concatenate(preds), columns=TARGETS, index=gold_ids)
    aucs = per_label_auc(gold.loc[gold_ids], pred_df)
    return float(aucs.mean()), aucs, pred_df


best_auc = -np.inf
for epoch in range(EPOCHS):
    ep_start = time.time()
    model.train()
    losses = []
    train_dl = epoch_loader()
    for step, (x, y) in enumerate(train_dl):
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=(DEVICE == "cuda")):
            loss = lossf(model(x).float(), y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(loss.item())
        # Steady-state step rate, visible early enough in epoch 0 to judge from the live
        # log whether the run will fit its budget (the first steps include cudnn autotune
        # and cold memmap pages, so they are not representative).
        if epoch == 0 and step in (4, 20, 60):
            rate = (time.time() - ep_start) / (step + 1)
            log(f"  step {step}: {rate:.2f}s/step -> ~{rate * steps_per_epoch / 60:.0f} min/epoch")

    auc, per_label, gold_pred = evaluate()
    ep_time = time.time() - ep_start
    log(f"epoch {epoch}: train_loss={np.mean(losses):.4f} gold_mean_auc={auc:.4f} ({ep_time/60:.1f} min)")

    if auc > best_auc:
        best_auc = auc
        # Raptor checkpoint format, so this loads unchanged into our existing
        # kernels/infer_raptor* blend kernels alongside the public arms.
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "arch": ARCH,
                "res": RES,
                "lab": TARGETS,
                "epoch": epoch,
                "gold_auc": auc,
                "aucs": per_label.to_dict(),
            },
            "raptor_ours.pt",
        )
        # Also the gold-set predictions themselves: blending this against the public arms
        # can then be measured locally from saved CSVs (kernels/eval_gold_raptor_arms
        # already writes theirs) without re-running any inference.
        gold_pred.to_csv("gold_preds_ours.csv", index_label=ID_COL)
        log(f"  saved raptor_ours.pt (best so far, gold_mean_auc={auc:.4f})")
        log(f"  per-label: {per_label.round(3).to_dict()}")

    # A kernel killed at the 9h wall saves no output at all, so stop while there is still
    # room to write one rather than gambling the whole run on the next epoch fitting.
    elapsed = time.time() - T0
    if elapsed + ep_time * 1.15 > TIME_BUDGET_S:
        log(f"stopping after epoch {epoch}: {elapsed/3600:.2f}h elapsed, next epoch would risk the budget")
        break

log(f"best gold_mean_auc = {best_auc:.4f}")
log("DONE")
