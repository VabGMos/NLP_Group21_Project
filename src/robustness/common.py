"""Shared helpers for building the robustness / OOD evaluation sets."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "robustness.yaml"

# Same order and names as src.dataset.LABEL_NAMES (checked in the tests; not imported
# here so that the data stages do not pull in torch).
LABELS = ["entailment", "neutral", "contradiction"]
LABEL_TO_INT = {name: i for i, name in enumerate(LABELS)}
ROW_FIELDS = [
    "id",
    "source_id",
    "condition",
    "language",
    "premise",
    "hypothesis",
    "label",
    "meta",
]
LANGUAGES = {"en", "de", "gsw"}


def load_config(path: str | Path | None = None) -> dict:
    cfg = OmegaConf.load(path or DEFAULT_CONFIG)
    return OmegaConf.to_container(cfg, resolve=True)


def add_config_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", default=None, help="Path to robustness.yaml")
    return parser


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def out_dir(cfg: dict) -> Path:
    d = _resolve(cfg["paths"]["out_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def human_dir(cfg: dict) -> Path:
    d = _resolve(cfg["paths"]["human_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir(cfg: dict) -> Path:
    d = out_dir(cfg) / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def reports_dir(cfg: dict) -> Path:
    d = out_dir(cfg) / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def condition_path(cfg: dict, condition: str) -> Path:
    return out_dir(cfg) / f"{condition}.jsonl"


def rng_for(cfg: dict, *keys: str) -> random.Random:
    """Deterministic RNG derived from the global seed and a string key."""
    return random.Random("|".join([str(cfg["seed"]), *map(str, keys)]))


def make_row(
    condition: str,
    source_id: str,
    language: str,
    premise: str,
    hypothesis: str,
    label: str,
    meta: dict | None = None,
) -> dict:
    return {
        "id": f"{condition}:{source_id}",
        "source_id": source_id,
        "condition": condition,
        "language": language,
        "premise": premise,
        "hypothesis": hypothesis,
        "label": label,
        "meta": meta or {},
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def validate_rows(rows: list[dict]) -> None:
    """Structural checks that every written condition must satisfy."""
    seen = set()
    for row in rows:
        if list(row) != ROW_FIELDS:
            raise ValueError(f"Unexpected fields in row {row.get('id')}: {list(row)}")
        if row["id"] in seen:
            raise ValueError(f"Duplicate id {row['id']}")
        seen.add(row["id"])
        if row["label"] not in LABEL_TO_INT:
            raise ValueError(f"Invalid label {row['label']!r} in {row['id']}")
        if row["language"] not in LANGUAGES:
            raise ValueError(f"Invalid language {row['language']!r} in {row['id']}")
        for field in ("premise", "hypothesis"):
            if not row[field].strip():
                raise ValueError(f"Empty {field} in {row['id']}")


def save_condition(cfg: dict, condition: str, rows: list[dict], provenance: dict) -> Path:
    """Validate and write a condition plus its provenance for the manifest."""
    validate_rows(rows)
    path = condition_path(cfg, condition)
    write_jsonl(path, rows)
    parts = out_dir(cfg) / "manifest_parts"
    parts.mkdir(exist_ok=True)
    info = {"condition": condition, "seed": cfg["seed"], **provenance}
    (parts / f"{condition}.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[{condition}] wrote {len(rows)} rows -> {path}")
    return path


def read_condition(cfg: dict, condition: str) -> list[dict]:
    path = condition_path(cfg, condition)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist; run the stage that builds '{condition}' first."
        )
    return read_jsonl(path)


def balanced_interleaved_sample(
    items: list, labels: list[str], n: int, rng: random.Random
) -> list:
    """Class-balanced sample of n items where every prefix of 3k rows is balanced."""
    if n % len(LABELS):
        raise ValueError(f"n must be a multiple of {len(LABELS)}")
    per_class = n // len(LABELS)
    groups = {name: [] for name in LABELS}
    for item, label in zip(items, labels):
        groups[label].append(item)
    picked = {}
    for name in LABELS:
        if len(groups[name]) < per_class:
            raise ValueError(f"Only {len(groups[name])} '{name}' items; need {per_class}")
        picked[name] = rng.sample(groups[name], per_class)
    ordered = []
    for k in range(per_class):
        triple = [picked[name][k] for name in LABELS]
        rng.shuffle(triple)
        ordered.extend(triple)
    return ordered


def class_label_names(feature) -> list[str]:
    """Label names from a HF ClassLabel feature, checked against our label set."""
    names = list(feature.names)
    if sorted(names) != sorted(LABELS):
        raise ValueError(f"Dataset labels {names} differ from our labels {LABELS}")
    return names


def hf_dataset_revision(repo_id: str) -> str | None:
    """Commit hash of a HF dataset repo, or None if it cannot be determined."""
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(repo_id).sha
    except Exception:  # noqa: BLE001 - revision is best-effort metadata
        return None
