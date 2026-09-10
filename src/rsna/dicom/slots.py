"""Map each study's series onto a fixed set of "slots" - one representative series per
(anatomical plane, fat-suppression) combination, so every study is seen by the model as
the same fixed-shape multi-view input regardless of how many series it actually has.
"""

from __future__ import annotations

import pandas as pd

PLANES = ["Sagittal", "Coronal", "Axial"]
SLOTS = [(plane, fs) for plane in PLANES for fs in (0, 1)]  # 6 slots
N_SLOT = len(SLOTS)


def slot_name(plane: str, fat_suppression: int) -> str:
    return f"{plane}_{'FS' if fat_suppression else 'noFS'}"


def pick_slots(series_df: pd.DataFrame) -> dict[str, dict[tuple[str, int], str]]:
    """series_df: StudyInstanceUID, SeriesInstanceUID, Fluid_Sensitive, Fat_Suppression,
    Anatomical_Plane (train_series.csv / test_series.csv schema).

    Returns {study_uid: {(plane, fat_suppression): series_uid}}, picking, per slot, the
    series with the highest Fluid_Sensitive flag (most diagnostically informative) among
    candidates, then the lexicographically-first SeriesInstanceUID as a stable tiebreak.
    """
    df = series_df.copy()
    df["_fs"] = df["Fat_Suppression"].fillna(0).astype(int)
    df["_fluid"] = df["Fluid_Sensitive"].fillna(0).astype(int)

    out: dict[str, dict[tuple[str, int], str]] = {}
    for study, g in df.groupby("StudyInstanceUID"):
        chosen: dict[tuple[str, int], str] = {}
        for plane, fs in SLOTS:
            cand = g[(g["Anatomical_Plane"] == plane) & (g["_fs"] == fs)]
            if cand.empty:
                continue
            cand = cand.sort_values(["_fluid", "SeriesInstanceUID"], ascending=[False, True])
            chosen[(plane, fs)] = cand.iloc[0]["SeriesInstanceUID"]
        out[study] = chosen
    return out
