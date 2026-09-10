"""RSNA Knee - inference kernel v1.

Loads the checkpoint produced by kernels/train_v1 (attached via kernel_sources) and runs
it over the test studies to produce submission.csv matching sample_submission.csv's
schema. Runs with internet off, same as the real scored submission will.

Attached sources expected:
- competition: rsna-knee-abnormality-detection (test.csv, test_series.csv, test_series/)
- dataset: benadictinfanta/rsna-knee-src (our rsna package, as rsna-knee-src/rsna/...)
- kernel: benadictinfanta/rsna-knee-train-v1 (knee_net_v1.pt output)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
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
from rsna.eval.submission import validate_submission  # noqa: E402
from rsna.kaggle_env import find_dir, pick_device  # noqa: E402
from rsna.labels.targets import ID_COL, TARGETS  # noqa: E402
from rsna.models.dataset import KneeStudyDataset  # noqa: E402
from rsna.models.knee_net import KneeNet  # noqa: E402

COMP_ROOT = find_dir([Path("/kaggle/input/rsna-knee-abnormality-detection")], "test.csv")
CKPT_ROOT = find_dir([Path("/kaggle/input/rsna-knee-train-v1")], "knee_net_v1.pt")

BATCH_SIZE = 8
NUM_WORKERS = 4
DEVICE = pick_device()

log(f"comp={COMP_ROOT} ckpt={CKPT_ROOT} device={DEVICE}")

test_meta = pd.read_csv(COMP_ROOT / "test.csv")
test_series = pd.read_csv(COMP_ROOT / "test_series.csv")
sample_sub = pd.read_csv(COMP_ROOT / "sample_submission.csv")

ckpt = torch.load(CKPT_ROOT / "knee_net_v1.pt", map_location=DEVICE, weights_only=False)
log(f"checkpoint: backbone={ckpt['backbone']} val_mean_auc={ckpt['val_mean_auc']:.4f}")

# pretrained=False: the checkpoint's state_dict already has every backbone weight, so
# rebuilding the architecture needs no internet access (this kernel runs with it off).
model = KneeNet(ckpt["backbone"], unfreeze_last=0, pretrained=False).to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()

slot_map = pick_slots(test_series)
studies = test_meta[ID_COL].tolist()
ds = KneeStudyDataset(
    studies, slot_map, COMP_ROOT / "test_series", n_slices=ckpt["n_slices"], img_size=ckpt["img_size"]
)
loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

preds, study_ids = [], []
with torch.no_grad():
    for imgs, mask, batch_studies in loader:
        imgs, mask = imgs.to(DEVICE), mask.to(DEVICE)
        with torch.amp.autocast(DEVICE, enabled=(DEVICE == "cuda")):
            logits = model(imgs, mask)
        preds.append(torch.sigmoid(logits).float().cpu().numpy())
        study_ids.extend(batch_studies)

preds = np.concatenate(preds)
sub = pd.DataFrame(preds, columns=TARGETS)
sub.insert(0, ID_COL, study_ids)
sub = sub[sample_sub.columns]  # exact column order expected by the scorer
sub.to_csv("submission.csv", index=False)
log(f"wrote submission.csv: {sub.shape}")

validate_submission(Path("submission.csv"), COMP_ROOT / "sample_submission.csv")
log("DONE")
