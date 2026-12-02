"""Config loading and file layout shared by the predict and summarise stages."""

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "robustness_eval.yaml"


def resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path=None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def output_dir(cfg: dict) -> Path:
    return resolve(cfg["output_dir"])


def predictions_path(cfg: dict, model: str, condition: str) -> Path:
    return output_dir(cfg) / "predictions" / model / f"{condition}.jsonl"


def condition_file(cfg: dict, condition: str) -> Path:
    return resolve(cfg["data_dir"]) / f"{condition}.jsonl"


def read_jsonl(path: Path) -> list:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
