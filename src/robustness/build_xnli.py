"""Stage: xnli_en / xnli_de -- official human-translated XNLI test split.

Source: the official XNLI-1.0 release (has pairID, genre and string gold labels),
cross-checked against the Hugging Face ``facebook/xnli`` test split. Machine-translated
XNLI training data is never used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile

import datasets
from datasets import load_dataset

from src.robustness.common import (
    LABELS,
    add_config_arg,
    cache_dir,
    class_label_names,
    hf_dataset_revision,
    load_config,
    make_row,
    reports_dir,
    save_condition,
)

LANGS = ("en", "de")


def download_xnli(cfg: dict):
    spec = cfg["xnli"]
    path = cache_dir(cfg) / "XNLI-1.0.zip"
    if not path.exists():
        print(f"Downloading {spec['url']}")
        urllib.request.urlretrieve(spec["url"], path)
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest != spec["md5"]:
        raise RuntimeError(f"XNLI zip checksum mismatch: {digest} != {spec['md5']}")
    return path


def read_official(cfg: dict) -> dict[str, list[dict]]:
    spec = cfg["xnli"]
    with zipfile.ZipFile(download_xnli(cfg)) as z:
        text = z.read(spec["member"]).decode("utf-8")
    by_lang: dict[str, list[dict]] = {lang: [] for lang in LANGS}
    for line in text.splitlines():
        rec = json.loads(line)
        if rec["language"] in by_lang:
            by_lang[rec["language"]].append(rec)
    return by_lang


def _norm(s: str) -> str:
    return " ".join(s.split())


def crosscheck_hf(cfg: dict, official: dict[str, list[dict]]) -> dict:
    """Compare the official file with facebook/xnli row by row (text and label)."""
    report = {}
    for lang in LANGS:
        ds = load_dataset(cfg["xnli"]["crosscheck_dataset"], lang, split="test")
        names = class_label_names(ds.features["label"])
        rows = official[lang]
        if len(ds) != len(rows):
            raise RuntimeError(f"{lang}: HF has {len(ds)} rows, official {len(rows)}")
        mismatches = [
            i
            for i, (hf, off) in enumerate(zip(ds, rows))
            if _norm(hf["premise"]) != _norm(off["sentence1"])
            or _norm(hf["hypothesis"]) != _norm(off["sentence2"])
            or names[hf["label"]] != off["gold_label"]
        ]
        report[lang] = {"rows": len(rows), "mismatches_vs_hf": len(mismatches)}
        if mismatches:
            raise RuntimeError(
                f"{lang}: {len(mismatches)} rows differ between official XNLI and "
                f"{cfg['xnli']['crosscheck_dataset']}, e.g. row {mismatches[0]}"
            )
    return report


def align(official: dict[str, list[dict]]) -> list[str]:
    """Check en/de are the same items by pairID; returns the sorted pairIDs."""
    index = {}
    for lang in LANGS:
        index[lang] = {r["pairID"]: r for r in official[lang]}
        if len(index[lang]) != len(official[lang]):
            raise RuntimeError(f"{lang}: duplicate pairIDs")
    if set(index["en"]) != set(index["de"]):
        raise RuntimeError("en and de contain different pairIDs")
    for pid in index["en"]:
        en, de = index["en"][pid], index["de"][pid]
        for key in ("gold_label", "genre", "promptID"):
            if en[key] != de[key]:
                raise RuntimeError(f"pairID {pid}: {key} differs ({en[key]} vs {de[key]})")
        if en["gold_label"] not in LABELS:
            raise RuntimeError(f"pairID {pid}: unknown label {en['gold_label']!r}")
    return sorted(index["en"], key=int)


def snli_train_overlap(cfg: dict, xnli_en_rows: list[dict]) -> dict:
    spec = cfg["xnli"]
    train = load_dataset(spec["train_dataset"], split="train")
    exact = {
        (ex["premise"], ex["hypothesis"]) for ex in train if ex["label"] != -1
    }
    norm = {(_norm(p).lower(), _norm(h).lower()) for p, h in exact}
    n_exact = sum((r["premise"], r["hypothesis"]) in exact for r in xnli_en_rows)
    n_norm = sum(
        (_norm(r["premise"]).lower(), _norm(r["hypothesis"]).lower()) in norm
        for r in xnli_en_rows
    )
    return {
        "train_dataset": spec["train_dataset"],
        "xnli_en_rows": len(xnli_en_rows),
        "exact_duplicate_pairs": n_exact,
        "whitespace_case_normalised_duplicate_pairs": n_norm,
    }


def build(cfg: dict) -> None:
    official = read_official(cfg)
    hf_report = crosscheck_hf(cfg, official)
    pair_ids = align(official)
    by_pid = {lang: {r["pairID"]: r for r in official[lang]} for lang in LANGS}

    rows = {lang: [] for lang in LANGS}
    for pid in pair_ids:
        source_id = f"xnli_test_{int(pid):04d}"
        for lang in LANGS:
            rec = by_pid[lang][pid]
            rows[lang].append(
                make_row(
                    f"xnli_{lang}",
                    source_id,
                    lang,
                    rec["sentence1"].strip(),
                    rec["sentence2"].strip(),
                    rec["gold_label"],
                    {"genre": rec["genre"], "pair_id": pid, "prompt_id": rec["promptID"]},
                )
            )

    overlap = snli_train_overlap(cfg, rows["en"])
    provenance = {
        "data_source": "Official XNLI-1.0 test split (human-translated), "
        f"cross-checked with {cfg['xnli']['crosscheck_dataset']}",
        "data_version": {
            "xnli_zip_md5": cfg["xnli"]["md5"],
            "crosscheck_hf_revision": hf_dataset_revision(cfg["xnli"]["crosscheck_dataset"]),
            "datasets_lib": datasets.__version__,
        },
    }
    save_condition(cfg, "xnli_en", rows["en"], {**provenance, "compared_against": "original_en (SNLI test; different domain)"})
    save_condition(cfg, "xnli_de", rows["de"], {**provenance, "compared_against": "xnli_en"})

    examples = [
        {"en": rows["en"][i], "de": rows["de"][i]} for i in (0, len(pair_ids) // 2, -1)
    ]
    report = {
        "aligned_items": len(pair_ids),
        "hf_crosscheck": hf_report,
        "train_overlap": overlap,
        "paired_examples": examples,
    }
    (reports_dir(cfg) / "xnli_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Aligned {len(pair_ids)} items by pairID; labels, genre and promptID agree.")
    print(f"HF cross-check: {hf_report}")
    print(f"Train overlap: {overlap}")
    for ex in examples:
        print("-" * 60, ex["en"]["source_id"], ex["en"]["label"], ex["en"]["meta"]["genre"])
        print("EN P:", ex["en"]["premise"], "\nEN H:", ex["en"]["hypothesis"])
        print("DE P:", ex["de"]["premise"], "\nDE H:", ex["de"]["hypothesis"])


def main(argv=None) -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(argv)
    build(load_config(args.config))


if __name__ == "__main__":
    main()
