"""Validate a submission.csv against the competition's expected schema before it's ever
uploaded - cheap local check that catches shape/range/ordering mistakes early."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rsna.labels.targets import ID_COL, TARGETS


def validate_submission(path: Path, sample_submission_path: Path) -> None:
    sub = pd.read_csv(path)
    sample = pd.read_csv(sample_submission_path)

    assert list(sub.columns) == list(sample.columns), (
        f"column mismatch: {list(sub.columns)} != {list(sample.columns)}"
    )
    assert len(sub) == len(sample), f"row count mismatch: {len(sub)} != {len(sample)}"
    assert set(sub[ID_COL]) == set(sample[ID_COL]), "StudyInstanceUID sets differ"
    assert not sub[TARGETS].isna().any().any(), "submission contains NaNs"
    assert ((sub[TARGETS] >= 0.0) & (sub[TARGETS] <= 1.0)).all().all(), "values out of [0, 1]"
    print(f"OK: {path} matches {sample_submission_path} schema, {len(sub)} rows")
