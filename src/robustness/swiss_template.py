"""Stage: Swiss German template. Writes the blank CSV and a separate gold-label key.

No Swiss German text is generated here; the *_gsw columns are left empty for a human.
"""

from __future__ import annotations

import argparse
import csv

from src.robustness.common import (
    add_config_arg,
    balanced_interleaved_sample,
    human_dir,
    load_config,
    read_condition,
    rng_for,
)

TEMPLATE_COLUMNS = [
    "source_id",
    "premise_de",
    "hypothesis_de",
    "premise_en",
    "hypothesis_en",
    "premise_gsw",
    "hypothesis_gsw",
    "dialect",
    "notes",
]
KEY_COLUMNS = ["source_id", "label"]
TEMPLATE_NAME = "swiss_template.csv"
KEY_NAME = "swiss_key.csv"


def build(cfg: dict, force: bool = False) -> None:
    template_path = human_dir(cfg) / TEMPLATE_NAME
    key_path = human_dir(cfg) / KEY_NAME
    if template_path.exists() and not force:
        raise SystemExit(
            f"{template_path} already exists and may contain translations; "
            "pass --force to overwrite it."
        )
    en = {r["source_id"]: r for r in read_condition(cfg, "xnli_en")}
    de = {r["source_id"]: r for r in read_condition(cfg, "xnli_de")}
    ids = sorted(en)
    picked = balanced_interleaved_sample(
        ids, [en[i]["label"] for i in ids], cfg["swiss"]["n_items"], rng_for(cfg, "swiss")
    )
    with open(template_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TEMPLATE_COLUMNS)
        writer.writeheader()
        for sid in picked:
            writer.writerow(
                {
                    "source_id": sid,
                    "premise_de": de[sid]["premise"],
                    "hypothesis_de": de[sid]["hypothesis"],
                    "premise_en": en[sid]["premise"],
                    "hypothesis_en": en[sid]["hypothesis"],
                }
            )
    with open(key_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=KEY_COLUMNS)
        writer.writeheader()
        for sid in picked:
            writer.writerow({"source_id": sid, "label": en[sid]["label"]})
    print(f"Wrote {len(picked)} rows to {template_path} (gold labels in {key_path})")


def main(argv=None) -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--force", action="store_true", help="Overwrite an existing template")
    args = parser.parse_args(argv)
    build(load_config(args.config), force=args.force)


if __name__ == "__main__":
    main()
