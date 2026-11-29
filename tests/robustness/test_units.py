import csv

from src.robustness import paraphrase_gen, paraphrase_review, swiss_import
from src.robustness.common import cache_dir, make_row, read_jsonl, save_condition
from src.robustness.paraphrase_backends import RawCache
from src.robustness.paraphrase_metrics import quality

KEY = {"s1": "entailment", "s2": "neutral", "s3": "contradiction", "s4": "neutral", "s5": "entailment"}
DE = {k: {"premise": f"Prämisse {k}", "hypothesis": f"Hypothese {k}"} for k in KEY}
EN = {k: {"premise": f"Premise {k}", "hypothesis": f"Hypothesis {k}"} for k in KEY}


def _row(sid, p="", h="", **extra):
    base = {
        "source_id": sid, "premise_de": DE[sid]["premise"], "hypothesis_de": DE[sid]["hypothesis"],
        "premise_en": EN[sid]["premise"], "hypothesis_en": EN[sid]["hypothesis"],
        "premise_gsw": p, "hypothesis_gsw": h, "dialect": "", "notes": "",
    }
    return {**base, **extra}


def test_swiss_validation():
    rows = [
        _row("s1", "Prämisse gsw", "Hypothese gsw"),  # ok
        _row("s2", "nur Prämisse", ""),  # missing half
        _row("s3", DE["s3"]["premise"], "Hypothese gsw"),  # unchanged copy of German
        _row("s4"),  # pending
        _row("s5", "a", "b"),
        _row("s5", "c", "d"),  # duplicate id (both rows dropped)
        _row("s1", "a", "b", source_id="zzz"),  # unknown id
    ]
    out = swiss_import.validate(rows, KEY, DE, EN)
    assert out["completed"] == ["s1"]
    assert out["pending"] == ["s4"]
    errs = {(e["source_id"], e["error"].split(":")[0]) for e in out["errors"]}
    assert errs == {
        ("s2", "missing_half"),
        ("s3", "unchanged_copy_of_german"),
        ("s5", "duplicate_id"),
        ("zzz", "unknown_id"),
    }
    kept = swiss_import.validate(rows, KEY, DE, EN, keep_identical=True)["completed"]
    assert kept == ["s1", "s3"]


def test_swiss_import_writes_matched_sets(cfg):
    for lang, data in (("en", EN), ("de", DE)):
        rows = [
            make_row(f"xnli_{lang}", s, lang, d["premise"], d["hypothesis"], KEY[s], {"genre": "g"})
            for s, d in data.items()
        ]
        save_condition(cfg, f"xnli_{lang}", rows, {})
    from src.robustness.common import human_dir
    from src.robustness.swiss_template import KEY_NAME, TEMPLATE_COLUMNS, TEMPLATE_NAME

    hd = human_dir(cfg)
    with open(hd / KEY_NAME, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_id", "label"])
        w.writerows(KEY.items())
    with open(hd / TEMPLATE_NAME, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TEMPLATE_COLUMNS)
        w.writeheader()
        w.writerow(_row("s1", "Prämisse gsw", "Hypothese gsw", dialect="Bern"))
        w.writerow(_row("s2"))
        w.writerow(_row("s3", "x gsw", "y gsw"))
        w.writerow(_row("s4"))
        w.writerow(_row("s5"))
    summary = swiss_import.run(cfg)
    assert summary["completed"] == 2 and summary["pending"] == 3 and not summary["errors"]
    out = {n: read_jsonl(cfg_path(cfg, n)) for n in ("swiss_gsw", "swiss_matched_de", "swiss_matched_en")}
    ids = [[r["source_id"] for r in rows] for rows in out.values()]
    assert ids[0] == ids[1] == ids[2] == ["s1", "s3"]
    assert [r["language"] for r in out["swiss_gsw"]] == ["gsw", "gsw"]
    assert out["swiss_gsw"][0]["meta"]["dialect"] == "Bern"
    assert [r["label"] for r in out["swiss_gsw"]] == ["entailment", "contradiction"]


def cfg_path(cfg, name):
    from src.robustness.common import condition_path

    return condition_path(cfg, name)


def test_quality_flags():
    q = quality("Two men are not walking in 1999.", "Two men are walking in 1999.")
    assert q["negation_changed"] and not q["numbers_changed"] and not q["unchanged"]
    q = quality("He bought 3 apples.", "He purchased three apples.")
    assert not q["numbers_changed"]  # number words are normalised
    q = quality("He bought 3 apples.", "He bought 4 apples.")
    assert q["numbers_changed"]
    assert quality("The dog runs.", "the dog runs")["unchanged"]
    assert quality("a b c d", "a b x y")["jaccard"] == 0.3333


class FakeBackend:
    """Test double: records every input it is shown."""

    def __init__(self):
        self.info = {"backend": "fake", "model": "fake-model", "prompt": "p", "prompt_used": False, "settings": {}}
        self.seen = []

    def generate(self, sentence, seed):
        self.seen.append(sentence)
        return "  Rewritten: " + sentence + " "


def _originals(cfg, n=6):
    labels = ["entailment", "neutral", "contradiction"]
    return [
        make_row("paraphrase_original", f"o{i}", "en", f"Premise number {i}.", f"Hypothesis number {i}.", labels[i % 3])
        for i in range(n)
    ]


def test_paraphrase_generation_is_single_sentence_cached_and_edits_one_field(cfg, tmp_path):
    originals = _originals(cfg)
    backend = FakeBackend()
    cache = RawCache(tmp_path / "cache.jsonl")
    sets = paraphrase_gen.generate_sets(cfg, originals, backend, cache)
    allowed = {o[f] for o in originals for f in ("premise", "hypothesis")}
    assert set(backend.seen) == allowed  # only single sentences, never label or the other field
    for o, p, h in zip(originals, sets["paraphrase_premise"], sets["paraphrase_hypothesis"]):
        assert p["hypothesis"] == o["hypothesis"] and p["premise"] != o["premise"]
        assert h["premise"] == o["premise"] and h["hypothesis"] != o["hypothesis"]
        assert p["label"] == h["label"] == o["label"]
        assert p["meta"]["raw_output"].startswith("  Rewritten")  # raw output kept
    calls = len(backend.seen)
    paraphrase_gen.generate_sets(cfg, originals, backend, RawCache(tmp_path / "cache.jsonl"))
    assert len(backend.seen) == calls  # served from the on-disk cache


def test_review_csv_and_filtering(cfg):
    originals = _originals(cfg)
    save_condition(cfg, "paraphrase_original", originals, {})
    sets = paraphrase_gen.generate_sets(cfg, originals, FakeBackend(), RawCache(cache_dir(cfg) / "c.jsonl"))
    cfg["paraphrase"]["review_per_condition"] = 3
    for name, rows in sets.items():
        save_condition(cfg, name, rows, {})
    paraphrase_gen.write_review_csv(cfg, sets)
    from src.robustness.common import human_dir

    path = human_dir(cfg) / paraphrase_gen.REVIEW_NAME
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and {r["condition"] for r in rows} == set(sets)
    for r in rows:
        r["meaning_preserved"], r["label_still_holds"] = "yes", "yes"
    rows[0]["meaning_preserved"] = "no"
    rejected = rows[0]["source_id"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=paraphrase_gen.REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    assert paraphrase_review.run(cfg) == 0
    for name in ("paraphrase_original", "paraphrase_premise", "paraphrase_hypothesis"):
        filtered = read_jsonl(cfg_path(cfg, f"{name}_filtered"))
        assert rejected not in {r["source_id"] for r in filtered}
        assert len(filtered) == 5
        assert len(read_jsonl(cfg_path(cfg, name))) == 6  # unfiltered files untouched
