"""Checks on the generated data files (skipped for conditions that are not built yet)."""

import filecmp
import shutil

import pytest

from src.robustness import attacks
from src.robustness.common import LABELS, ROW_FIELDS, condition_path, validate_rows

ATTACKS = {
    "attack_negation": "hypothesis",
    "attack_control": "hypothesis",
    "attack_long_premise": "premise",
    "attack_typo": "hypothesis",
}
PARAPHRASES = {"paraphrase_premise": "premise", "paraphrase_hypothesis": "hypothesis"}
ALL = [
    "original_en", "xnli_en", "xnli_de", "swiss_gsw", "swiss_matched_de",
    "swiss_matched_en", "paraphrase_original", "paraphrase_premise",
    "paraphrase_hypothesis", *ATTACKS,
]


def test_label_set_matches_existing_code():
    from src.dataset import LABEL_NAMES

    assert LABELS == LABEL_NAMES


@pytest.mark.parametrize("name", ALL)
def test_rows_are_valid(real, name):
    rows = real(name)
    assert rows
    validate_rows(rows)  # fields, unique ids, valid labels/languages, no empty text
    assert all(list(r) == ROW_FIELDS for r in rows)
    assert all(r["condition"] == name for r in rows)


def test_original_ids_unique_and_xnli_paired(real):
    original = real("original_en")
    assert len({r["source_id"] for r in original}) == len(original)
    en, de = real("xnli_en"), real("xnli_de")
    assert [r["source_id"] for r in en] == [r["source_id"] for r in de]
    assert [r["label"] for r in en] == [r["label"] for r in de]


@pytest.mark.parametrize("name,field", {**ATTACKS, **PARAPHRASES}.items())
def test_edits_touch_only_intended_field_and_keep_label(real, name, field):
    original = {r["source_id"]: r for r in real("original_en")}
    other = "premise" if field == "hypothesis" else "hypothesis"
    for r in real(name):
        src = original[r["source_id"]]  # every source_id matches an original item
        assert r[other] == src[other]
        assert r["label"] == src["label"]
        assert r[field] != src[field] or name.startswith("paraphrase")


@pytest.mark.parametrize("name", ["swiss_matched_de", "swiss_matched_en"])
def test_swiss_matched_ids_equal_gsw(real, name):
    assert [r["source_id"] for r in real(name)] == [r["source_id"] for r in real("swiss_gsw")]


def test_paraphrase_sets_share_balanced_items(real):
    orig = real("paraphrase_original")
    ids = [r["source_id"] for r in orig]
    for name in PARAPHRASES:
        assert [r["source_id"] for r in real(name)] == ids
    for n in range(3, len(orig) + 1, 3):
        assert {r["label"] for r in orig[:n]} == set(LABELS)
        counts = [sum(r["label"] == l for r in orig[:n]) for l in LABELS]
        assert counts == [n // 3] * 3


def test_attacks_are_deterministic(real_cfg, cfg, real):
    real("original_en")
    shutil.copy(condition_path(real_cfg, "original_en"), condition_path(cfg, "original_en"))
    attacks.build(cfg)
    for name in ATTACKS:
        assert filecmp.cmp(condition_path(real_cfg, name), condition_path(cfg, name), shallow=False)
