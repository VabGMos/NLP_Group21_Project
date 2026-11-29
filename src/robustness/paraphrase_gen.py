"""Stage: paraphrase_original / paraphrase_premise / paraphrase_hypothesis.

Samples a class-balanced subset of original_en, rewrites only the premise or only the
hypothesis with a non-Qwen local model, caches raw outputs, computes rule-based quality
flags and writes a hand-review CSV. Flagged items are kept (never dropped or regenerated).
The paraphraser only ever sees the single sentence it rewrites.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter

from src.robustness.build_original import ensure_original
from src.robustness.common import (
    add_config_arg,
    balanced_interleaved_sample,
    cache_dir,
    human_dir,
    load_config,
    make_row,
    read_condition,
    reports_dir,
    rng_for,
    save_condition,
)
from src.robustness.paraphrase_backends import RawCache, make_backend
from src.robustness.paraphrase_metrics import quality

FIELDS = ("premise", "hypothesis")
REVIEW_NAME = "paraphrase_review.csv"
REVIEW_COLUMNS = [
    "review_id",
    "condition",
    "source_id",
    "rewritten_field",
    "original_premise",
    "original_hypothesis",
    "rewritten_sentence",
    "gold_label",
    "meaning_preserved",
    "fluent",
    "label_still_holds",
    "notes",
]
QUALITY_COLUMNS = [
    "condition", "source_id", "field", "original", "rewritten", "jaccard",
    "length_ratio", "unchanged", "numbers_changed", "negation_changed",
]


def clean_output(raw: str) -> str:
    return " ".join(raw.split())


def select_items(cfg: dict) -> list[dict]:
    ensure_original(cfg)
    original = read_condition(cfg, "original_en")
    picked = balanced_interleaved_sample(
        original,
        [r["label"] for r in original],
        cfg["paraphrase"]["n_items"],
        rng_for(cfg, "paraphrase_sample"),
    )
    rows = [
        make_row(
            "paraphrase_original",
            r["source_id"],
            "en",
            r["premise"],
            r["hypothesis"],
            r["label"],
            {"original_condition": "original_en"},
        )
        for r in picked
    ]
    save_condition(
        cfg,
        "paraphrase_original",
        rows,
        {
            "data_source": "class-balanced subset of original_en",
            "data_version": {"n_items": len(rows)},
            "compared_against": "paraphrase_premise, paraphrase_hypothesis",
        },
    )
    return rows


def rewrite(cfg: dict, backend, cache: RawCache, sentence: str) -> tuple[str, str]:
    """Return (raw_output, cleaned) for one sentence, using the cache when possible."""
    key = RawCache.key(backend.info, sentence)
    entry = cache.get(key)
    if entry is None:
        seed = rng_for(cfg, "paraphrase_sampling", key).getrandbits(32)
        raw = backend.generate(sentence, seed)
        cache.put(key, sentence, raw, backend.info)
        entry = cache.get(key)
    raw = entry["raw_output"]
    return raw, clean_output(raw)


def generate_sets(cfg: dict, originals: list[dict], backend, cache: RawCache) -> dict[str, list[dict]]:
    sets = {f"paraphrase_{f}": [] for f in FIELDS}
    for i, src in enumerate(originals, 1):
        for field in FIELDS:
            condition = f"paraphrase_{field}"
            raw, text = rewrite(cfg, backend, cache, src[field])
            if not text:
                raise RuntimeError(
                    f"Empty paraphrase for {src['source_id']} ({field}); raw output {raw!r}. "
                    "Stopping; the raw output is cached."
                )
            q = quality(src[field], text)
            fields = {"premise": src["premise"], "hypothesis": src["hypothesis"]}
            fields[field] = text
            sets[condition].append(
                make_row(
                    condition,
                    src["source_id"],
                    "en",
                    fields["premise"],
                    fields["hypothesis"],
                    src["label"],
                    {
                        "edited_field": field,
                        "original_text": src[field],
                        "raw_output": raw,
                        "paraphraser": backend.info["model"],
                        **q,
                    },
                )
            )
        if i % 25 == 0:
            print(f"  rewrote {i}/{len(originals)} items")
    return sets


def write_quality_report(cfg: dict, sets: dict[str, list[dict]]) -> dict:
    rows = []
    for condition, items in sets.items():
        for r in items:
            m = r["meta"]
            field = m["edited_field"]
            rows.append(
                {
                    "condition": condition,
                    "source_id": r["source_id"],
                    "field": field,
                    "original": m["original_text"],
                    "rewritten": r[field],
                    "jaccard": m["jaccard"],
                    "length_ratio": m["length_ratio"],
                    "unchanged": m["unchanged"],
                    "numbers_changed": m["numbers_changed"],
                    "negation_changed": m["negation_changed"],
                }
            )
    path = reports_dir(cfg) / "paraphrase_quality.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=QUALITY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for condition in sets:
        sub = [r for r in rows if r["condition"] == condition]
        n = len(sub)
        summary[condition] = {
            "items": n,
            "mean_jaccard": round(sum(r["jaccard"] for r in sub) / n, 4),
            "mean_length_ratio": round(sum(r["length_ratio"] for r in sub) / n, 4),
            "unchanged": sum(r["unchanged"] for r in sub),
            "numbers_changed": sum(r["numbers_changed"] for r in sub),
            "negation_changed": sum(r["negation_changed"] for r in sub),
        }
    (reports_dir(cfg) / "paraphrase_quality_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Quality report -> {path}")
    for condition, s in summary.items():
        print(f"  {condition}: {s}")
    return summary


def write_review_csv(cfg: dict, sets: dict[str, list[dict]], force: bool = False) -> None:
    path = human_dir(cfg) / REVIEW_NAME
    if path.exists() and not force:
        print(f"{path} already exists (may contain reviews); not overwritten. Use --force-review.")
        return
    per = cfg["paraphrase"]["review_per_condition"]
    rng = rng_for(cfg, "paraphrase_review")
    picked = []
    for condition, items in sets.items():
        picked.extend((condition, r) for r in rng.sample(items, per))
    rng.shuffle(picked)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for n, (condition, r) in enumerate(picked, 1):
            field = r["meta"]["edited_field"]
            original = {"premise": r["premise"], "hypothesis": r["hypothesis"]}
            original[field] = r["meta"]["original_text"]
            writer.writerow(
                {
                    "review_id": f"rev_{n:03d}",
                    "condition": condition,
                    "source_id": r["source_id"],
                    "rewritten_field": field,
                    "original_premise": original["premise"],
                    "original_hypothesis": original["hypothesis"],
                    "rewritten_sentence": r[field],
                    "gold_label": r["label"],
                }
            )
    print(f"Review CSV with {len(picked)} pairs -> {path}")


def run(cfg: dict, select_only: bool = False, force_review: bool = False) -> None:
    originals = select_items(cfg)
    if select_only:
        return
    backend = make_backend(cfg)
    cache = RawCache(cache_dir(cfg) / "paraphrase_cache.jsonl")
    sets = generate_sets(cfg, originals, backend, cache)
    provenance = {
        "data_source": "paraphrase_original with one sentence rewritten by an LLM",
        "data_version": {"n_items": len(originals)},
        "compared_against": "paraphrase_original",
        "paraphraser": backend.info,
    }
    for condition, rows in sets.items():
        save_condition(cfg, condition, rows, provenance)
    write_quality_report(cfg, sets)
    write_review_csv(cfg, sets, force_review)
    flagged = Counter(f for rows in sets.values() for r in rows for f in r["meta"]["flags"])
    print(f"Flag counts (kept in the data): {dict(flagged)}")


def main(argv=None) -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--select-only", action="store_true", help="Only write paraphrase_original")
    parser.add_argument("--force-review", action="store_true", help="Overwrite an existing review CSV")
    args = parser.parse_args(argv)
    run(load_config(args.config), args.select_only, args.force_review)


if __name__ == "__main__":
    main()
