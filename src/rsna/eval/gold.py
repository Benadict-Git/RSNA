"""Load the 58 gold-labeled studies from train.csv - the only ground truth we have."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rsna.labels.targets import ID_COL, TARGETS

TRAIN_CSV = Path(__file__).resolve().parents[3] / "data" / "meta" / "train.csv"


def load_gold() -> pd.DataFrame:
    """Return the subset of train.csv with fully-populated labels, indexed by study UID."""
    train = pd.read_csv(TRAIN_CSV)
    gold = train[train[TARGETS].notna().all(axis=1)]
    return gold.set_index(ID_COL)[TARGETS]
