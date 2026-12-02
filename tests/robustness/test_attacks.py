import random

import pytest

from src.robustness.attacks import (
    STOPWORDS,
    append_before_final_punct,
    swap_positions,
    typo_edit,
)
from src.robustness.common import LABELS, balanced_interleaved_sample


def test_append_inserts_before_final_punctuation():
    suffix = " and false is not true"
    assert append_before_final_punct("A man sleeps.", suffix) == "A man sleeps and false is not true."
    assert append_before_final_punct("Really?!", suffix) == "Really and false is not true?!"
    assert append_before_final_punct("No punctuation", suffix) == "No punctuation and false is not true"
    assert append_before_final_punct("Ends here. ", suffix) == "Ends here and false is not true. "


def test_swap_positions_only_inner_and_changing():
    assert swap_positions("tree") == [1]
    assert swap_positions("aabb") == [1]  # the (a,a) and (b,b) pairs would not change the word
    assert swap_positions("ssss") == []
    assert swap_positions("cat") == []


def test_typo_edit_properties():
    text = "The children were playing outside in the garden."
    for seed in range(50):
        edit = typo_edit(text, random.Random(seed))
        assert edit is not None
        o, e = edit["original_word"], edit["edited_word"]
        assert o != e and len(o) == len(e) and len(o) >= 4
        assert o.lower() not in STOPWORDS
        assert o[0] == e[0] and o[-1] == e[-1]
        assert sorted(o) == sorted(e)
        assert edit["text"] == text.replace(o, e, 1)


def test_typo_is_deterministic_and_skips_when_no_word_qualifies():
    text = "A man is at the park."
    assert typo_edit(text, random.Random("x")) == typo_edit(text, random.Random("x"))
    assert typo_edit("He is in a bed.", random.Random(0)) is None
    assert typo_edit("It's 1999 o'clock", random.Random(0)) is None


def test_balanced_prefixes():
    items = list(range(300))
    labels = [LABELS[i % 3] for i in items]
    picked = balanced_interleaved_sample(items, labels, 30, random.Random(1))
    assert len(set(picked)) == 30
    for n in range(3, 31, 3):
        assert sorted(labels[i] for i in picked[:n]) == sorted(LABELS * (n // 3))
    assert picked == balanced_interleaved_sample(items, labels, 30, random.Random(1))
    with pytest.raises(ValueError):
        balanced_interleaved_sample(items, labels, 31, random.Random(1))
