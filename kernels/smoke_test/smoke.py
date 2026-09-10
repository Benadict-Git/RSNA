"""Cheap CPU smoke test: exercise the real pipeline (slot picking, DICOM loading, dataset,
model forward pass) against real competition data on Kaggle infra, on just a handful of
studies with a tiny backbone, before spending any GPU quota on the full training kernel.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import torch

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
from rsna.dicom.slots import SLOTS, pick_slots  # noqa: E402
from rsna.kaggle_env import find_dir  # noqa: E402
from rsna.labels.targets import ID_COL, TARGETS  # noqa: E402
from rsna.models.dataset import KneeStudyDataset  # noqa: E402
from rsna.models.knee_net import KneeNet  # noqa: E402

COMP_ROOT = find_dir([Path("/kaggle/input/rsna-knee-abnormality-detection")], "train.csv")
TARGETS_ROOT = find_dir([Path("/kaggle/input/rsna-knee-consensus-targets")], "consensus_targets.csv")
log(f"comp={COMP_ROOT} src={SRC_ROOT} targets={TARGETS_ROOT}")

train_meta = pd.read_csv(COMP_ROOT / "train.csv")
train_series = pd.read_csv(COMP_ROOT / "train_series.csv")
targets = pd.read_csv(TARGETS_ROOT / "consensus_targets.csv").set_index(ID_COL)
log(f"train_meta={train_meta.shape} train_series={train_series.shape} targets={targets.shape}")

gold_mask = train_meta[TARGETS].notna().all(axis=1)
sample_studies = train_meta.loc[gold_mask, ID_COL].to_numpy()[:4]
log(f"sample studies: {list(sample_studies)}")

slot_map = pick_slots(train_series)
for s in sample_studies:
    filled = [k for k in slot_map.get(s, {})]
    log(f"  {s}: {len(filled)}/{len(SLOTS)} slots filled -> {filled}")

ds = KneeStudyDataset(list(sample_studies), slot_map, COMP_ROOT / "train_series", n_slices=4, img_size=224, targets=targets)
imgs, mask, y = ds[0]
log(f"dataset item: imgs={tuple(imgs.shape)} mask={mask.tolist()} y={y.tolist()}")

model = KneeNet("resnet18", unfreeze_last=0)
with torch.no_grad():
    out = model(imgs.unsqueeze(0), mask.unsqueeze(0))
log(f"model forward ok: output shape={tuple(out.shape)} values={out.tolist()}")

log("SMOKE TEST PASSED")
