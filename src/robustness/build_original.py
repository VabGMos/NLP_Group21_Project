"""Stage: original_en -- the untouched English (SNLI) eval set with stable IDs."""

from __future__ import annotations

import argparse

import datasets
from datasets import load_dataset

from src.robustness.common import (
    add_config_arg,
    class_label_names,
    condition_path,
    hf_dataset_revision,
    load_config,
    make_row,
    save_condition,
)

CONDITION = "original_en"


def build(cfg: dict) -> list[dict]:
    spec = cfg["eval"]
    ds = load_dataset(spec["dataset"], split=spec["split"])
    names = class_label_names(ds.features["label"])
    rows = []
    for idx, ex in enumerate(ds):
        if ex["label"] == -1:  # no gold consensus, same filter as src.dataset
            continue
        rows.append(
            make_row(
                CONDITION,
                f"snli_{spec['split']}_{idx:05d}",
                "en",
                ex["premise"].strip(),
                ex["hypothesis"].strip(),
                names[ex["label"]],
                {"split": spec["split"], "row_index": idx},
            )
        )
    save_condition(
        cfg,
        CONDITION,
        rows,
        {
            "data_source": f"{spec['dataset']} ({spec['split']} split)",
            "data_version": {
                "hf_revision": hf_dataset_revision(spec["dataset"]),
                "datasets_lib": datasets.__version__,
            },
            "compared_against": None,
        },
    )
    return rows


def ensure_original(cfg: dict) -> None:
    """Build original_en if it is missing (used by the dependent stages)."""
    if not condition_path(cfg, CONDITION).exists():
        build(cfg)


def main(argv=None) -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(argv)
    build(load_config(args.config))


if __name__ == "__main__":
    main()
