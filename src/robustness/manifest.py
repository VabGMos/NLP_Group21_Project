"""Stage: manifest.json -- row counts, label distributions, seed, source and version."""

from __future__ import annotations

import argparse
import json
from collections import Counter

from src.robustness.common import (
    LABELS,
    add_config_arg,
    load_config,
    out_dir,
    read_jsonl,
)


def build(cfg: dict) -> dict:
    root = out_dir(cfg)
    conditions = {}
    for path in sorted(root.glob("*.jsonl")):
        name = path.stem
        rows = read_jsonl(path)
        counts = Counter(r["label"] for r in rows)
        part_path = root / "manifest_parts" / f"{name}.json"
        part = json.loads(part_path.read_text(encoding="utf-8")) if part_path.exists() else {}
        conditions[name] = {
            "rows": len(rows),
            "label_distribution": {label: counts.get(label, 0) for label in LABELS},
            "languages": sorted({r["language"] for r in rows}),
            "seed": part.get("seed", cfg["seed"]),
            "data_source": part.get("data_source"),
            "data_version": part.get("data_version"),
            "compared_against": part.get("compared_against"),
            **({"paraphraser": part["paraphraser"]} if "paraphraser" in part else {}),
        }
    manifest = {"seed": cfg["seed"], "conditions": conditions}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {path}")
    for name, info in conditions.items():
        print(f"  {name:28s} {info['rows']:6d}  {info['label_distribution']}")
    return manifest


def main(argv=None) -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(argv)
    build(load_config(args.config))


if __name__ == "__main__":
    main()
