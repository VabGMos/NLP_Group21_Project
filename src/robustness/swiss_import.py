"""Stage: import the filled Swiss German CSV.

Validates the file and writes swiss_gsw plus swiss_matched_de / swiss_matched_en,
which contain exactly the same completed source IDs. Rows with both Swiss German
cells empty are treated as not done yet; they are not errors.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from src.robustness.common import (
    add_config_arg,
    human_dir,
    load_config,
    make_row,
    read_condition,
    reports_dir,
    save_condition,
)
from src.robustness.swiss_template import (
    KEY_COLUMNS,
    KEY_NAME,
    TEMPLATE_COLUMNS,
    TEMPLATE_NAME,
)


def _norm(s: str) -> str:
    return " ".join(s.split()).casefold()


def read_csv(path) -> tuple[list[str], list[dict]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def validate(
    csv_rows: list[dict],
    key: dict[str, str],
    de: dict[str, dict],
    en: dict[str, dict],
    keep_identical: bool = False,
) -> dict:
    """Pure validation. Returns completed ids (in key order), pending ids and issues."""
    errors: list[dict] = []
    warnings: list[dict] = []
    counts = Counter(r["source_id"].strip() for r in csv_rows)
    done: dict[str, dict] = {}
    pending = []

    for row in csv_rows:
        sid = row["source_id"].strip()
        if counts[sid] > 1:
            errors.append({"source_id": sid, "error": "duplicate_id"})
            continue
        if sid not in key:
            errors.append({"source_id": sid, "error": "unknown_id"})
            continue
        p = (row.get("premise_gsw") or "").strip()
        h = (row.get("hypothesis_gsw") or "").strip()
        if not p and not h:
            pending.append(sid)
            continue
        if not p or not h:
            missing = "premise_gsw" if not p else "hypothesis_gsw"
            errors.append({"source_id": sid, "error": f"missing_half:{missing}"})
            continue
        if not keep_identical:
            same = [
                name
                for name, text, ref in (
                    ("premise", p, de[sid]["premise"]),
                    ("hypothesis", h, de[sid]["hypothesis"]),
                )
                if _norm(text) == _norm(ref)
            ]
            if same:
                errors.append({"source_id": sid, "error": f"unchanged_copy_of_german:{','.join(same)}"})
                continue
        for col, ref in (
            ("premise_de", de[sid]["premise"]),
            ("hypothesis_de", de[sid]["hypothesis"]),
            ("premise_en", en[sid]["premise"]),
            ("hypothesis_en", en[sid]["hypothesis"]),
        ):
            if _norm(row.get(col) or "") != _norm(ref):
                warnings.append({"source_id": sid, "warning": f"{col}_edited_in_csv_ignored"})
        done[sid] = {
            "premise": p,
            "hypothesis": h,
            "dialect": (row.get("dialect") or "").strip(),
            "notes": (row.get("notes") or "").strip(),
        }

    completed = [sid for sid in key if sid in done]
    return {
        "completed": completed,
        "texts": done,
        "pending": pending,
        "errors": errors,
        "warnings": warnings,
    }


def run(cfg: dict, input_path=None, keep_identical: bool = False) -> dict:
    hdir = human_dir(cfg)
    input_path = input_path or hdir / TEMPLATE_NAME
    header, csv_rows = read_csv(input_path)
    if header != TEMPLATE_COLUMNS:
        raise SystemExit(f"Unexpected CSV columns {header}; expected {TEMPLATE_COLUMNS}")
    _, key_rows = read_csv(hdir / KEY_NAME)
    if list(key_rows[0]) != KEY_COLUMNS:
        raise SystemExit(f"Unexpected key columns {list(key_rows[0])}")
    key = {r["source_id"]: r["label"] for r in key_rows}
    en = {r["source_id"]: r for r in read_condition(cfg, "xnli_en")}
    de = {r["source_id"]: r for r in read_condition(cfg, "xnli_de")}

    result = validate(csv_rows, key, de, en, keep_identical)
    completed = result["completed"]
    gsw_rows, de_rows, en_rows = [], [], []
    for sid in completed:
        t = result["texts"][sid]
        meta = {
            "genre": en[sid]["meta"]["genre"],
            "dialect": t["dialect"],
            "notes": t["notes"],
        }
        gsw_rows.append(make_row("swiss_gsw", sid, "gsw", t["premise"], t["hypothesis"], key[sid], meta))
        de_rows.append(make_row("swiss_matched_de", sid, "de", de[sid]["premise"], de[sid]["hypothesis"], key[sid], dict(en[sid]["meta"])))
        en_rows.append(make_row("swiss_matched_en", sid, "en", en[sid]["premise"], en[sid]["hypothesis"], key[sid], dict(en[sid]["meta"])))

    summary = {
        "template_rows": len(csv_rows),
        "completed": len(completed),
        "pending": len(result["pending"]),
        "errors": result["errors"],
        "warnings": result["warnings"],
        "completed_label_distribution": dict(Counter(key[s] for s in completed)),
    }
    (reports_dir(cfg) / "swiss_import_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not completed:
        print("No completed rows yet; nothing written.")
        return summary

    provenance = {
        "data_source": "XNLI test sample; Swiss German written by hand",
        "data_version": {"template": str(input_path.name)},
    }
    save_condition(cfg, "swiss_gsw", gsw_rows, {**provenance, "compared_against": "swiss_matched_de / swiss_matched_en"})
    save_condition(cfg, "swiss_matched_de", de_rows, {**provenance, "compared_against": "swiss_gsw"})
    save_condition(cfg, "swiss_matched_en", en_rows, {**provenance, "compared_against": "swiss_gsw"})
    print(
        f"Completed {summary['completed']}/{summary['template_rows']} "
        f"({summary['pending']} pending, {len(summary['errors'])} errors, "
        f"{len(summary['warnings'])} warnings)"
    )
    for err in summary["errors"][:20]:
        print("  ERROR", err)
    return summary


def main(argv=None) -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--input", default=None, help="Filled CSV (default: human/swiss_template.csv)")
    parser.add_argument(
        "--keep-identical",
        action="store_true",
        help="Accept rows whose Swiss German equals the German (e.g. names, short replies)",
    )
    args = parser.parse_args(argv)
    summary = run(load_config(args.config), Path(args.input) if args.input else None, args.keep_identical)
    sys.exit(2 if summary["errors"] else 0)


if __name__ == "__main__":
    main()
