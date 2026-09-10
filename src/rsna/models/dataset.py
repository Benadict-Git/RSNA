"""torch Dataset yielding one fixed-shape multi-view tensor per study: (N_SLOT, n_slices,
img_size, img_size) plus a per-slot presence mask, and (for training) the 12 soft targets.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from rsna.dicom.load import load_series_tensor
from rsna.dicom.slots import N_SLOT, SLOTS
from rsna.labels.targets import TARGETS


class KneeStudyDataset(Dataset):
    def __init__(
        self,
        studies: list[str],
        slot_map: dict[str, dict[tuple[str, int], str]],
        series_root: Path,
        n_slices: int = 6,
        img_size: int = 224,
        targets: pd.DataFrame | None = None,
    ):
        self.studies = studies
        self.slot_map = slot_map
        self.series_root = Path(series_root)
        self.n_slices = n_slices
        self.img_size = img_size
        self.targets = targets

    def __len__(self) -> int:
        return len(self.studies)

    def __getitem__(self, i: int):
        study = self.studies[i]
        slots = self.slot_map.get(study, {})
        imgs = torch.zeros(N_SLOT, self.n_slices, self.img_size, self.img_size)
        mask = torch.zeros(N_SLOT)
        for k, (plane, fs) in enumerate(SLOTS):
            series = slots.get((plane, fs))
            if series is None:
                continue
            series_dir = self.series_root / study / series
            t = load_series_tensor(series_dir, self.n_slices, self.img_size)
            if t is not None:
                imgs[k] = t
                mask[k] = 1.0

        if self.targets is not None:
            y = torch.tensor(self.targets.loc[study, TARGETS].to_numpy(dtype="float32"))
            return imgs, mask, y
        return imgs, mask, study
