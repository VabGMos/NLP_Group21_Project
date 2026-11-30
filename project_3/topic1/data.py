"""SNLI data for the prompting experiments (Project 3, topic 1).

Same splits and protocol as the Project 2 BiGRU we compare against:

* ``train`` (549,367 pairs) - only used as the pool for few-shot demonstrations;
* ``val``   - prompt choices are tuned on a fixed random sample of the validation split;
* ``test``  - the chosen prompts are scored once on the full test split (9,824 pairs),
              the split the BiGRU's 84.96% was measured on.

Rows with label -1 are dropped, as in ``src.dataset.convert_to_dataframe``. Item ids are
``snli_<split>_<row index in the original split>``, the same as the ``source_id`` of the
robustness sets (``src/robustness``), so predictions can be paired with them.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.dataset import LABEL_NAMES, load_snli_dataset  # noqa: E402

HF_SPLIT = {"train": "train", "val": "validation", "test": "test"}
ROBUSTNESS_DIR = REPO_ROOT / "data" / "robustness"  # where src/robustness writes its JSONL files


@lru_cache(maxsize=None)
def load_split(split: str) -> tuple:
    """All labelled pairs of an SNLI split ("train", "val" or "test")."""
    ds = load_snli_dataset()[HF_SPLIT[split]]
    name = "validation" if split == "val" else split
    return tuple(
        {"id": f"snli_{name}_{i:05d}", "premise": ex["premise"], "hypothesis": ex["hypothesis"],
         "label": int(ex["label"])}
        for i, ex in enumerate(ds)
        if ex["label"] != -1
    )


def sample(items, n: int = None, seed: int = 0) -> list:
    """Fixed random sample of n items (all items, in order, if n is None)."""
    items = list(items)
    if n is None or n >= len(items):
        return items
    idx = np.sort(np.random.default_rng(seed).choice(len(items), size=n, replace=False))
    return [items[i] for i in idx]


def load_condition_items(condition: str) -> list:
    """Items of a robustness/OOD condition built by ``src/robustness`` (p3-robustness branch).

    ``condition`` is a condition name (e.g. ``xnli_de``, ``attack_typo``), looked up as
    ``data/robustness/<name>.jsonl``, or a path to such a JSONL file. Rows are read
    directly, so this works without importing ``src.robustness``. String labels map to
    ints in ``LABEL_NAMES`` order, as in ``src.robustness.loader.load_condition``.
    """
    path = Path(condition)
    if path.suffix != ".jsonl":
        path = ROBUSTNESS_DIR / f"{condition}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with src/robustness (p3-robustness branch)."
        )
    to_int = {name: i for i, name in enumerate(LABEL_NAMES)}
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                items.append({
                    "id": r["id"],
                    "source_id": r.get("source_id", r["id"]),
                    "premise": r["premise"],
                    "hypothesis": r["hypothesis"],
                    "label": to_int[r["label"]] if isinstance(r["label"], str) else int(r["label"]),
                })
    return items


if __name__ == "__main__":
    for split in HF_SPLIT:
        items = load_split(split)
        dist = np.bincount([r["label"] for r in items], minlength=3)
        print(f"{split:5s} {len(items):7d} pairs | labels {dict(zip(LABEL_NAMES, dist.tolist()))}")
