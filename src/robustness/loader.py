"""Load any robustness condition in the structure the existing eval code expects.

The returned DataFrame has ``premise``, ``hypothesis`` and an integer ``label`` (same
mapping as ``src.dataset.LABEL_NAMES``), so ``PairDataset.from_dataframe`` works on it
directly. The extra columns (id, source_id, condition, language, meta, label_name) are
ignored by that code.
"""

from __future__ import annotations

import pandas as pd

from src.robustness.common import LABEL_TO_INT, condition_path, load_config, read_jsonl


def load_condition(
    name: str, config_path: str | None = None, int_labels: bool = True
) -> pd.DataFrame:
    cfg = load_config(config_path)
    path = condition_path(cfg, name)
    if not path.exists():
        raise FileNotFoundError(f"Condition '{name}' not found at {path}; build it first.")
    df = pd.DataFrame(read_jsonl(path))
    df["label_name"] = df["label"]
    if int_labels:
        df["label"] = df["label_name"].map(LABEL_TO_INT).astype(int)
    return df
