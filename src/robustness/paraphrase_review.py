"""Stage: summarise the manual paraphrase review and write filtered sets.

The unfiltered paraphrase_* files are kept. Filtering uses only the human judgments
(and, optionally, the rule-based flags); no NLI model is involved. An item is removed from
all three filtered sets if either of its rewrites was judged to break the meaning or the
label, so the filtered sets stay paired over the same source_ids.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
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
from src.robustness.paraphrase_gen import REVIEW_COLUMNS, REVIEW_NAME

CRITERIA = ("meaning_preserved", "fluent", "label_still_holds")
YES = {"y", "yes", "1", "true", "ja", "j"}
NO = {"n", "no", "0", "false", "nein"}
CONDITIONS = ("paraphrase_premise", "paraphrase_hypothesis")


def parse_judgment(value: str) -> bool | None:
    v = (value or "").strip().lower()
    if not v:
        return None
    if v in YES:
        return True
    if v in NO:
        return False
    raise ValueError(f"Unrecognised judgment {value!r} (use yes/no)")


def summarise(review_rows: list[dict]) -> tuple[dict, list[dict], dict[tuple[str, str], list[str]]]:
    """Return (per-condition summary, errors, failed criteria per (condition, source_id))."""
    errors = []
    stats = defaultdict(lambda: {"reviewed": 0, "pending": 0, **{c: Counter() for c in CRITERIA}})
    failed: dict[tuple[str, str], list[str]] = {}
    for row in review_rows:
        cond = row["condition"]
        try:
            judged = {c: parse_judgment(row.get(c, "")) for c in CRITERIA}
        except ValueError as exc:
            errors.append({"review_id": row["review_id"], "error": str(exc)})
            continue
        s = stats[cond]
        if all(v is None for v in judged.values()):
            s["pending"] += 1
            continue
        s["reviewed"] += 1
        for c, v in judged.items():
            if v is not None:
                s[c]["yes" if v else "no"] += 1
        bad = [c for c, v in judged.items() if v is False]
        if bad:
            failed[(cond, row["source_id"])] = bad
    summary = {}
    for cond, s in stats.items():
        entry = {"reviewed": s["reviewed"], "pending": s["pending"]}
        for c in CRITERIA:
            yes, no = s[c]["yes"], s[c]["no"]
            entry[c] = {"yes": yes, "no": no, "rate_yes": round(yes / (yes + no), 4) if yes + no else None}
        summary[cond] = entry
    return summary, errors, failed


def run(cfg: dict, input_path=None, drop_auto_flagged: bool = False, require_fluent: bool = False) -> int:
    path = input_path or human_dir(cfg) / REVIEW_NAME
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != REVIEW_COLUMNS:
            raise SystemExit(f"Unexpected review columns {reader.fieldnames}")
        review_rows = list(reader)

    sets = {c: {r["source_id"]: r for r in read_condition(cfg, c)} for c in CONDITIONS}
    errors = []
    for row in review_rows:
        r = sets.get(row["condition"], {}).get(row["source_id"])
        if r is None:
            errors.append({"review_id": row["review_id"], "error": "unknown condition/source_id"})
        elif r[r["meta"]["edited_field"]] != row["rewritten_sentence"]:
            errors.append({"review_id": row["review_id"], "error": "rewritten sentence differs from data"})

    summary, parse_errors, failed = summarise(review_rows)
    errors += parse_errors
    if not require_fluent:
        failed = {k: [c for c in v if c != "fluent"] for k, v in failed.items()}
        failed = {k: v for k, v in failed.items() if v}

    removed: dict[str, list[str]] = defaultdict(list)
    for (_, sid), crit in failed.items():
        removed[sid] += [f"review:{c}" for c in crit]
    if drop_auto_flagged:
        for cond in CONDITIONS:
            for sid, r in sets[cond].items():
                if r["meta"]["flags"]:
                    removed[sid] += [f"flag:{f}" for f in r["meta"]["flags"]]

    originals = read_condition(cfg, "paraphrase_original")
    kept_ids = {r["source_id"] for r in originals} - set(removed)
    provenance = {
        "data_source": "unfiltered paraphrase set minus manually rejected items",
        "data_version": {
            "removed_items": len(removed),
            "kept_items": len(kept_ids),
            "drop_auto_flagged": drop_auto_flagged,
            "require_fluent": require_fluent,
        },
    }
    for cond, source_rows in (
        ("paraphrase_original", originals),
        ("paraphrase_premise", list(sets["paraphrase_premise"].values())),
        ("paraphrase_hypothesis", list(sets["paraphrase_hypothesis"].values())),
    ):
        name = f"{cond}_filtered"
        rows = [
            make_row(name, r["source_id"], r["language"], r["premise"], r["hypothesis"], r["label"], {**r["meta"], "filtered_from": cond})
            for r in source_rows
            if r["source_id"] in kept_ids
        ]
        save_condition(cfg, name, rows, {**provenance, "compared_against": "paraphrase_original_filtered"})

    report = {"summary": summary, "removed": dict(removed), "errors": errors}
    (reports_dir(cfg) / "paraphrase_review_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"Removed {len(removed)} items, kept {len(kept_ids)}; {len(errors)} review errors")
    for e in errors[:20]:
        print("  ERROR", e)
    return len(errors)


def main(argv=None) -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--input", default=None, help="Filled review CSV")
    parser.add_argument("--drop-auto-flagged", action="store_true", help="Also remove items with rule-based flags")
    parser.add_argument("--require-fluent", action="store_true", help="Also remove items judged not fluent")
    args = parser.parse_args(argv)
    n_errors = run(
        load_config(args.config),
        Path(args.input) if args.input else None,
        args.drop_auto_flagged,
        args.require_fluent,
    )
    sys.exit(2 if n_errors else 0)


if __name__ == "__main__":
    main()
