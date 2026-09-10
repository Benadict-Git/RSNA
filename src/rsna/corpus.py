"""Reader for the public preprocessed slice-stack corpus.

`dreaddevelopment/knee-raptor-corpus` (+ `-ext`) publishes every study already reduced to
a fixed 44 x 336 x 336 uint8 stack, so training against it does no DICOM decoding at all.
That matters a lot here: our own `train_v1` runs spent most of their wall time decoding
DICOM every epoch, which is why they could only afford a handful of epochs on a tiny
backbone.

The two parts are memory-mapped and never concatenated on disk - 16GB of copying to
serve reads that are one study each would be pointless. Row order is part 1 then part 2,
matching how the id files concatenate; that ordering is the contract between volumes,
masks and ids, so none of them may be sorted independently.

Corpus layout and the window-sampling scheme are adapted from the public (CC0)
dreaddevelopment training notebook - see `rsna.models.raptor_net` for the same note.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


# Walking these means descending into the competition's ~24k series directories of .dcm
# files, which cost ~20 minutes of a kernel's wall clock before the corpus was even found.
_SKIP_DIRS = {"train_series", "test_series", "train_images", "test_images"}


def find_file(*names: str, root: str = "/kaggle/input") -> str | None:
    """First path under `root` whose basename matches one of `names`."""
    import os

    for d, subdirs, fs in os.walk(root):
        subdirs[:] = [s for s in subdirs if s not in _SKIP_DIRS]
        for n in names:
            if n in fs:
                return os.path.join(d, n)
    return None


class TwoPartVols:
    """The two published corpus parts presented as one (4407, 44, 336, 336) array."""

    def __init__(self, a: np.ndarray, b: np.ndarray):
        self.a, self.b = a, b
        self.n_a = a.shape[0]
        self.shape = (a.shape[0] + b.shape[0],) + tuple(a.shape[1:])

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, row: int) -> np.ndarray:
        return self.a[row] if row < self.n_a else self.b[row - self.n_a]


def open_corpus() -> tuple[TwoPartVols, np.ndarray]:
    """Return (volumes, per-slice presence masks) for the concatenated corpus."""
    av, bv = find_file("all_vols.npy"), find_file("extra_vols.npy")
    am, bm = find_file("all_masks.npy"), find_file("extra_masks.npy")
    if not all((av, bv, am, bm)):
        raise FileNotFoundError(
            "corpus not found - attach both dreaddevelopment/knee-raptor-corpus and -ext"
        )
    vols = TwoPartVols(np.load(av, mmap_mode="r"), np.load(bv, mmap_mode="r"))
    masks = np.concatenate([np.load(am), np.load(bm)], axis=0)
    return vols, masks


def open_ids() -> np.ndarray:
    a, b = find_file("all_ids.npy"), find_file("extra_ids.npy")
    if not (a and b):
        raise FileNotFoundError("corpus id files not found - attach both corpus parts")
    return np.concatenate(
        [np.load(a, allow_pickle=True).astype(str), np.load(b, allow_pickle=True).astype(str)]
    )


class StudyWindows(Dataset):
    """One study -> a bag of K 2.5D windows (3 physically-consecutive slices as RGB).

    Training samples the K window centres at random so each epoch sees a different view of
    the same study; evaluation spreads them evenly for determinism. Augmentation is mild
    intensity jitter only - deliberately no flips, because laterality is signal here, not
    nuisance variation.
    """

    def __init__(
        self,
        ids: list[str],
        id2row: dict[str, int],
        labels: dict[str, np.ndarray],
        res: int,
        k: int,
        train: bool,
        norm: str = "imagenet",
        jitter: float = 0.20,
    ):
        self.ids = ids
        self.id2row = id2row
        self.labels = labels
        self.res, self.k, self.train, self.norm = res, k, train, norm
        self.jitter = jitter
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        self.vols = None
        self.masks = None

    def __len__(self) -> int:
        return len(self.ids)

    def _ensure_open(self) -> None:
        # Opened lazily so each DataLoader worker gets its own memmap rather than
        # inheriting one across a fork.
        if self.vols is None:
            self.vols, self.masks = open_corpus()

    def _centres(self, valid: np.ndarray, depth: int, count: int) -> list[int]:
        lo, hi = int(valid.min()), int(valid.max())
        cs = [c for c in range(lo + 1, hi) if c - 1 >= lo and c + 1 <= hi]
        if not cs:
            cs = [max(1, min((lo + hi) // 2, depth - 2))]
        if self.train:
            pool = cs * (count // len(cs) + 1)
            random.shuffle(pool)
            return pool[:count]
        idx = np.linspace(0, len(cs) - 1, count).round().astype(int)
        return [cs[i] for i in idx]

    def _resize(self, tri: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(tri))
        if t.shape[-1] != self.res or t.shape[-2] != self.res:
            t = F.interpolate(t[None], size=(self.res, self.res), mode="bilinear", align_corners=False)[0]
        return t

    def __getitem__(self, i: int):
        self._ensure_open()
        uid = self.ids[i]
        row = self.id2row[uid]
        depth = self.vols.shape[1]
        valid = np.where(self.masks[row] > 0)[0]
        if len(valid) < 3:
            valid = np.arange(min(3, depth))
        vol = self.vols[row]
        tiles = []
        for c in self._centres(valid, depth, self.k):
            c = max(1, min(c, depth - 2))
            tri = np.stack([vol[c - 1], vol[c], vol[c + 1]], 0).astype(np.float32) / 255.0
            tiles.append(self._resize(tri))
        x = torch.stack(tiles)
        if self.train and self.jitter > 0:
            x = (x * (1.0 + (random.random() - 0.5) * self.jitter)).clamp(0, 1)
        if self.norm == "imagenet":
            x = (x - self._mean) / self._std
        return x, torch.from_numpy(self.labels[uid])
