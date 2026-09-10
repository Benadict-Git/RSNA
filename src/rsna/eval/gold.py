"""Load the 58 gold-labeled studies from train.csv - the only ground truth we have."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rsna.labels.targets import ID_COL, TARGETS

TRAIN_CSV = Path(__file__).resolve().parents[3] / "data" / "meta" / "train.csv"


def load_gold(train_csv: Path | None = None) -> pd.DataFrame:
    """Return the subset of train.csv with fully-populated labels, indexed by study UID.

    `train_csv` defaults to the local dev copy (`TRAIN_CSV`) - pass the competition's
    real path explicitly (e.g. via `rsna.kaggle_env.find_dir`) when running inside a
    Kaggle kernel, where the package is mounted at an unrelated path and TRAIN_CSV's
    relative-to-`__file__` guess doesn't resolve to anything.
    """
    train = pd.read_csv(train_csv if train_csv is not None else TRAIN_CSV)
    gold = train[train[TARGETS].notna().all(axis=1)]
    return gold.set_index(ID_COL)[TARGETS]
