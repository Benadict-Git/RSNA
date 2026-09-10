"""DICOM series loading and preprocessing.

Works identically whether pointed at a local dev sample or the full competition data
mounted read-only inside a Kaggle kernel - only the root path changes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pydicom
import torch
import torch.nn.functional as F


def _instance_number(path: Path) -> int:
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        return int(getattr(ds, "InstanceNumber", 0))
    except Exception:
        return 0


def list_series_files(series_dir: Path) -> list[Path]:
    """All slices of a series, ordered by InstanceNumber (falls back to filename)."""
    files = sorted(series_dir.glob("*.dcm"))
    if not files:
        return []
    try:
        return sorted(files, key=_instance_number)
    except Exception:
        return files


def _read_pixels(path: Path) -> tuple[np.ndarray, float]:
    """Return (pixel array in original intensity units, in-plane pixel spacing in mm)."""
    ds = pydicom.dcmread(str(path), force=True)
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    spacing = getattr(ds, "PixelSpacing", None)
    px_mm = float(spacing[0]) if spacing else 0.5
    return arr * slope + intercept, px_mm


def _normalize(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(arr, (2, 98))
    return np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def _mm_crop(arr: np.ndarray, px_mm: float, crop_mm: float) -> np.ndarray:
    """Centre-crop to a fixed physical size in mm (using the DICOM pixel spacing) before
    resizing, so a knee fills the same fraction of the frame regardless of how tightly the
    scanner's field of view was set - without this, two series at different mm/pixel look
    like different-sized knees to the network even though nothing about the anatomy
    differs (see RESEARCH.md's raptor-family notes on why this mattered there)."""
    h, w = arr.shape
    crop_px = int(round(crop_mm / max(px_mm, 1e-3)))
    crop_px = min(crop_px, min(h, w))
    y0, x0 = (h - crop_px) // 2, (w - crop_px) // 2
    return arr[y0:y0 + crop_px, x0:x0 + crop_px]


def sample_slice_indices(n_files: int, n_slices: int, central_band: tuple[float, float] = (0.06, 0.94)) -> np.ndarray:
    """Evenly spaced slice indices from the central portion of the stack. Widened from an
    earlier (0.15, 0.85) band: the outer slices carry the collateral ligaments and lateral
    meniscus, which were being cut - but a wider band only helps if `n_slices` is raised to
    match (density, not just span, is what matters - a wide band at the old slice count
    scores worse, per raptor-family evidence in RESEARCH.md)."""
    if n_files <= n_slices:
        return np.arange(n_files)
    lo, hi = int(n_files * central_band[0]), int(n_files * central_band[1])
    lo, hi = min(lo, n_files - 1), max(hi, lo + 1)
    return np.linspace(lo, hi - 1, n_slices).round().astype(int)


def load_series_tensor(series_dir: Path, n_slices: int, img_size: int, crop_mm: float | None = 140.0) -> torch.Tensor | None:
    """Return a (n_slices, img_size, img_size) float32 tensor in [0, 1], or None if empty.

    `crop_mm`: physical crop size before resizing (see `_mm_crop`); pass None to resize the
    full frame instead (the old behaviour).
    """
    files = list_series_files(series_dir)
    if not files:
        return None
    idx = sample_slice_indices(len(files), n_slices)
    slices = []
    for i in idx:
        try:
            raw, px_mm = _read_pixels(files[i])
            if crop_mm is not None:
                raw = _mm_crop(raw, px_mm, crop_mm)
            arr = _normalize(raw)
        except Exception:
            arr = np.zeros((img_size, img_size), dtype=np.float32)
        t = torch.from_numpy(arr)[None, None].float()
        t = F.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False)
        slices.append(t[0, 0])
    while len(slices) < n_slices:
        slices.append(slices[-1] if slices else torch.zeros(img_size, img_size))
    return torch.stack(slices)
