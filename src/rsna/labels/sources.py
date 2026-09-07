"""Load each public weak-label source into a common (StudyInstanceUID x TARGETS) probability
frame, indexed by StudyInstanceUID, values in [0, 1].

Each source was produced by a different LLM (or LLM ensemble) reading the free-text
`Report` column offline, published as a Kaggle Dataset by another competitor. We only ever
consume these published outputs here - we never send report text to a hosted LLM ourselves
(competition rule 4.b).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rsna.labels.targets import ID_COL, TARGETS

WEAK_LABELS_DIR = Path(__file__).resolve().parents[3] / "data" / "notes" / "weak-labels"


def _load_plain(path: Path) -> pd.DataFrame:
    """A source shaped exactly like sample_submission.csv: StudyInstanceUID + 12 targets."""
    df = pd.read_csv(path)
    df = df.set_index(ID_COL)[TARGETS]
    return df.clip(0.0, 1.0)


def _load_conf_verdict(path: Path) -> pd.DataFrame:
    """A source with `<target>`, `<target>__conf` [, `<target>__verdict`] columns.

    The plain `<target>` column is already a probability estimate; conf tells us how much
    to trust it (low conf ~= "no clear mention either way"). We keep the probability as-is
    here and let the caller decide how to use confidence (e.g. as a fusion weight).
    """
    df = pd.read_csv(path)
    df = df.set_index(ID_COL)
    return df[TARGETS].clip(0.0, 1.0)


def _load_conf_columns(path: Path) -> pd.DataFrame:
    """Return the per-target confidence columns aligned to TARGETS, if present."""
    df = pd.read_csv(path)
    df = df.set_index(ID_COL)
    conf_cols = {t: f"{t}__conf" for t in TARGETS}
    if not all(c in df.columns for c in conf_cols.values()):
        return None
    out = df[[conf_cols[t] for t in TARGETS]].copy()
    out.columns = TARGETS
    return out.clip(0.0, 1.0)


def _load_qwen(path: Path) -> pd.DataFrame:
    """laymond's Qwen3-8B source: `<target>__label` + `<target>__confidence`.

    `<target>__label` is either a numeric 0.0/1.0 flag or a YES/NO/UNK string depending on
    export version - handle both. Convert to a probability: positive -> confidence,
    negative -> 1 - confidence, unknown/missing -> 0.5.
    """
    df = pd.read_csv(path)
    df = df.set_index(ID_COL)
    out = pd.DataFrame(index=df.index, columns=TARGETS, dtype=float)
    for t in TARGETS:
        label_col, conf_col = f"{t}__label", f"{t}__confidence"
        raw = df[label_col]
        conf = pd.to_numeric(df[conf_col], errors="coerce").fillna(0.5)
        numeric_label = pd.to_numeric(raw, errors="coerce")
        is_numeric = numeric_label.notna()
        text_label = raw.astype(str).str.upper()

        p = pd.Series(0.5, index=df.index, dtype=float)
        pos = (is_numeric & (numeric_label == 1.0)) | (~is_numeric & (text_label == "YES"))
        neg = (is_numeric & (numeric_label == 0.0)) | (~is_numeric & (text_label == "NO"))
        p[pos] = conf[pos]
        p[neg] = 1.0 - conf[neg]
        out[t] = p
    return out.clip(0.0, 1.0)


# Each entry: name -> (csv path relative to WEAK_LABELS_DIR, loader)
SOURCES = {
    "stevenleehans_v4_blend": (
        "stevenleehans/llm_labels_v4_blend.csv",
        _load_plain,
    ),
    "stevenleehans_v2": ("stevenleehans/llm_labels_v2.csv", _load_plain),
    "stevenleehans_full": ("stevenleehans/llm_labels_full.csv", _load_plain),
    "pilkwang_v2": ("pilkwang/report_labels_v2.csv", _load_conf_verdict),
    "yunusgmsoy_merged_v5": ("yunusgmsoy_merged/report_labels_v5.csv", _load_conf_verdict),
    "laymond_qwen3": ("laymond_qwen3/qwen_knee_weak_labels.csv", _load_qwen),
}


def load_source(name: str) -> pd.DataFrame:
    rel_path, loader = SOURCES[name]
    return loader(WEAK_LABELS_DIR / rel_path)


def load_all_sources() -> dict[str, pd.DataFrame]:
    return {name: load_source(name) for name in SOURCES}
