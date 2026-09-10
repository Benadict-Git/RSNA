"""Shared helpers for locating attached data inside a Kaggle kernel.

Kaggle mounts attached sources under /kaggle/input, but the exact nesting depends on
source type - e.g. /kaggle/input/competitions/<comp-slug>/... for competition data vs.
/kaggle/input/datasets/<owner>/<dataset-slug>/... for a Dataset - so callers shouldn't
hardcode a fixed depth.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def pick_device() -> str:
    """"cuda" if available *and* actually usable, else "cpu".

    Kaggle occasionally assigns an old GPU (e.g. a P100, compute capability 6.0) that the
    installed PyTorch build has no kernels for - `torch.cuda.is_available()` still returns
    True, and the run only crashes on the first real op. Cheap enough to check up front on
    every kernel, training or inference, so an infra fluke doesn't burn hours of training
    time or silently wreck the real scored submission run.
    """
    if not torch.cuda.is_available():
        return "cpu"
    try:
        (torch.zeros(1, device="cuda") + 1).cpu()
        return "cuda"
    except RuntimeError as e:
        log(f"cuda present but unusable ({e}); falling back to cpu")
        return "cpu"


def find_dir(candidates: list[Path], marker: str, max_depth: int = 6) -> Path:
    """Return the first directory (from `candidates`, then breadth-first under
    /kaggle/input) that contains `marker` as a direct child."""
    for c in candidates:
        if (c / marker).exists():
            return c
    base = Path("/kaggle/input")
    if base.is_dir():
        frontier = [base]
        for _ in range(max_depth):
            next_frontier = []
            for d in frontier:
                if not d.is_dir():
                    continue
                if (d / marker).exists():
                    return d
                next_frontier.extend(p for p in d.iterdir() if p.is_dir())
            frontier = next_frontier
    raise FileNotFoundError(f"could not find a directory containing {marker}")
