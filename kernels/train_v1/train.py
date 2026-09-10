"""RSNA Knee - training kernel v1.

Trains KneeNet (DINOv2-small backbone + slot cross-attention head) on the consensus
weak-label targets, validating on a held-out slice of the 58 real gold-labeled studies.
Saves the best checkpoint (by gold-holdout mean AUC) as a kernel output artifact.

Attached sources expected:
- competition: rsna-knee-abnormality-detection (train.csv, train_series.csv, train_series/)
- dataset: benadictinfanta/rsna-knee-consensus-targets (consensus_targets.csv)
- dataset: benadictinfanta/rsna-knee-src (our rsna package, as rsna-knee-src/rsna/...)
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
    """Locate the rsna-knee-src dataset before we can import rsna.kaggle_env.find_dir
    (which lives inside it)."""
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
from rsna.dicom.slots import pick_slots  # noqa: E402
from rsna.eval.metric import bootstrap_mean_auc, per_label_auc  # noqa: E402
from rsna.kaggle_env import find_dir, pick_device  # noqa: E402
from rsna.labels.targets import ID_COL, TARGETS  # noqa: E402
from rsna.models.dataset import KneeStudyDataset  # noqa: E402
from rsna.models.knee_net import KneeNet  # noqa: E402

COMP_ROOT = find_dir(
    [Path("/kaggle/input/rsna-knee-abnormality-detection"), Path("data/meta").resolve().parent],
    "train.csv",
)
TARGETS_ROOT = find_dir([Path("/kaggle/input/rsna-knee-consensus-targets")], "consensus_targets.csv")

# ---- config -----------------------------------------------------------------
SEED = 42
N_SLICES = 8  # was 6 - dicom/load.py widened its default slice span (0.06-0.94, mm-based
              # crop added) to match raptor-family evidence; raising n_slices keeps the
              # per-unit-span sampling density from thinning out with the wider span
IMG_SIZE = 224
BATCH_SIZE = 6
EPOCHS = 6  # back to the v1 duration - the v2 run (12ep, unfreeze_last=4) proved capacity/
            # epochs wasn't the bottleneck (see experiments/log.md), so isolate the new
            # mm-crop/wider-span preprocessing change against the cheaper v1 baseline
LR = 3e-4
GOLD_VAL_FRAC = 0.4  # was 0.2 (11 studies) - val AUC on that few studies is mostly noise
GOLD_LOSS_WEIGHT = 5.0
BACKBONE = "vit_small_patch14_dinov2.lvd142m"
NUM_WORKERS = 4
DEVICE = pick_device()

torch.manual_seed(SEED)
np.random.seed(SEED)

log(f"comp={COMP_ROOT} src={SRC_ROOT} targets={TARGETS_ROOT} device={DEVICE}")

# ---- data ---------------------------------------------------------------------
train_meta = pd.read_csv(COMP_ROOT / "train.csv")
train_series = pd.read_csv(COMP_ROOT / "train_series.csv")
targets = pd.read_csv(TARGETS_ROOT / "consensus_targets.csv").set_index(ID_COL)

gold_mask = train_meta[TARGETS].notna().all(axis=1)
gold_studies = train_meta.loc[gold_mask, ID_COL].to_numpy()
rng = np.random.default_rng(SEED)
rng.shuffle(gold_studies)
n_val = max(1, int(len(gold_studies) * GOLD_VAL_FRAC))
val_gold, train_gold = gold_studies[:n_val], gold_studies[n_val:]

all_studies = train_meta[ID_COL].to_numpy()
train_studies = np.setdiff1d(all_studies, val_gold)  # everything except the held-out gold slice
val_studies = val_gold

log(f"studies: total={len(all_studies)} gold={len(gold_studies)} train={len(train_studies)} val={len(val_studies)}")

slot_map = pick_slots(train_series)
series_root = COMP_ROOT / "train_series"

train_ds = KneeStudyDataset(list(train_studies), slot_map, series_root, N_SLICES, IMG_SIZE, targets)
val_ds = KneeStudyDataset(list(val_studies), slot_map, series_root, N_SLICES, IMG_SIZE, targets)

sample_weight = np.where(np.isin(train_studies, gold_studies), GOLD_LOSS_WEIGHT, 1.0)
sampler = torch.utils.data.WeightedRandomSampler(sample_weight, num_samples=len(train_studies), replacement=True)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# ---- model ----------------------------------------------------------------
model = KneeNet(BACKBONE, unfreeze_last=2).to(DEVICE)  # back to v1 - see EPOCHS comment above
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS * len(train_loader))
criterion = nn.BCEWithLogitsLoss()
scaler = torch.amp.GradScaler(DEVICE, enabled=(DEVICE == "cuda"))

log(f"trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


@torch.no_grad()
def predict(loader: DataLoader) -> tuple[np.ndarray, list[str]]:
    model.eval()
    out, studies = [], []
    for imgs, mask, y_or_study in loader:
        imgs, mask = imgs.to(DEVICE), mask.to(DEVICE)
        with torch.amp.autocast(DEVICE, enabled=(DEVICE == "cuda")):
            logits = model(imgs, mask)
        out.append(torch.sigmoid(logits).float().cpu().numpy())
        if isinstance(y_or_study, torch.Tensor):
            studies.extend([None] * len(y_or_study))
        else:
            studies.extend(list(y_or_study))
    return np.concatenate(out), studies


best_auc, best_ci_lo, best_state = -np.inf, -np.inf, None
for epoch in range(EPOCHS):
    model.train()
    losses = []
    for imgs, mask, y in train_loader:
        imgs, mask, y = imgs.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(DEVICE, enabled=(DEVICE == "cuda")):
            logits = model(imgs, mask)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        losses.append(loss.item())

    val_pred, _ = predict(val_loader)
    val_pred_df = pd.DataFrame(val_pred, columns=TARGETS, index=val_studies)
    auc = per_label_auc(targets.loc[val_studies], val_pred_df)
    mean_auc = float(auc.mean())
    # Point estimate alone is easy to over-read at n<=23 gold studies - a bootstrap CI
    # makes the noise floor visible right in the log instead of only on later analysis.
    _, ci_lo, ci_hi = bootstrap_mean_auc(targets.loc[val_studies], val_pred_df)
    log(f"epoch {epoch}: train_loss={np.mean(losses):.4f} val_mean_auc={mean_auc:.4f} (95% CI [{ci_lo:.3f}, {ci_hi:.3f}])")
    # Select on the CI lower bound, not the raw point estimate: at n<=23 gold studies the
    # point estimate is dominated by resampling noise (adjacent epochs' CIs fully overlap -
    # see experiments/log.md), so "argmax(mean_auc)" mostly picks a lucky epoch rather than
    # a genuinely better one. The lower bound rewards a checkpoint that's confidently good.
    if ci_lo > best_ci_lo:
        best_ci_lo, best_auc = ci_lo, mean_auc
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

log(f"best val mean_auc = {best_auc:.4f} (ci_lo={best_ci_lo:.4f})")
torch.save(
    {"state_dict": best_state, "backbone": BACKBONE, "n_slices": N_SLICES, "img_size": IMG_SIZE, "val_mean_auc": best_auc},
    "knee_net_v1.pt",
)
log("saved knee_net_v1.pt")
