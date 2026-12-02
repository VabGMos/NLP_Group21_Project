"""Stage: rule-based adversarial stress tests on the full English eval set.

All conditions keep the gold label of the original item.
"""

from __future__ import annotations

import argparse
import json
import re

from src.robustness.build_original import ensure_original
from src.robustness.common import (
    add_config_arg,
    load_config,
    make_row,
    read_condition,
    reports_dir,
    rng_for,
    save_condition,
)

FINAL_PUNCT = re.compile(r"[.!?]+\s*$")
# Letters only; not part of a hyphenated word, contraction or alphanumeric token.
WORD_RE = re.compile(r"(?<![\w'\u2019-])[A-Za-z]+(?![\w'\u2019-])")

STOPWORDS = frozenset(
    ["a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves", "also", "just", "will", "shall", "may", "might", "must", "many", "much", "even", "still", "yet", "however"]
)


def append_before_final_punct(text: str, suffix: str) -> str:
    """Insert suffix before the trailing run of . ! ? (or at the end if there is none)."""
    m = FINAL_PUNCT.search(text)
    if m:
        return text[: m.start()] + suffix + text[m.start():]
    return text + suffix


def swap_positions(word: str) -> list[int]:
    """Indices i where swapping word[i], word[i+1] touches only inner letters and changes the word."""
    return [i for i in range(1, len(word) - 2) if word[i] != word[i + 1]]


def typo_edit(text: str, rng) -> dict | None:
    """Swap two adjacent inner letters of one content word; None if no word qualifies."""
    candidates = [
        m
        for m in WORD_RE.finditer(text)
        if len(m.group()) >= 4
        and m.group().lower() not in STOPWORDS
        and swap_positions(m.group())
    ]
    if not candidates:
        return None
    m = rng.choice(candidates)
    word = m.group()
    i = rng.choice(swap_positions(word))
    new = word[:i] + word[i + 1] + word[i] + word[i + 2:]
    return {
        "text": text[: m.start()] + new + text[m.end():],
        "original_word": word,
        "edited_word": new,
        "char_index": i,
    }


def build(cfg: dict) -> None:
    ensure_original(cfg)
    original = read_condition(cfg, "original_en")
    spec = cfg["attacks"]
    long_suffix = spec["control_suffix"] * spec["long_premise_repeats"]
    provenance = {
        "data_source": "original_en with rule-based edits",
        "data_version": {"attack_spec": spec},
        "compared_against": "original_en",
    }

    def attacked(condition, field, fn):
        rows, skipped = [], []
        for src in original:
            new_text = fn(src)
            if new_text is None:
                skipped.append(src["source_id"])
                continue
            text, extra = new_text if isinstance(new_text, tuple) else (new_text, {})
            fields = {"premise": src["premise"], "hypothesis": src["hypothesis"]}
            fields[field] = text
            rows.append(
                make_row(
                    condition,
                    src["source_id"],
                    "en",
                    fields["premise"],
                    fields["hypothesis"],
                    src["label"],
                    {"attack": condition, "edited_field": field, **extra},
                )
            )
        return rows, skipped

    stages = {
        "attack_negation": ("hypothesis", lambda r: (append_before_final_punct(r["hypothesis"], spec["negation_suffix"]), {"suffix": spec["negation_suffix"]})),
        "attack_control": ("hypothesis", lambda r: (append_before_final_punct(r["hypothesis"], spec["control_suffix"]), {"suffix": spec["control_suffix"]})),
        "attack_long_premise": ("premise", lambda r: (append_before_final_punct(r["premise"], long_suffix), {"suffix": long_suffix})),
    }
    for condition, (field, fn) in stages.items():
        rows, _ = attacked(condition, field, fn)
        save_condition(cfg, condition, rows, provenance)

    def typo(src):
        edit = typo_edit(src["hypothesis"], rng_for(cfg, "typo", src["source_id"]))
        if edit is None:
            return None
        return edit["text"], {k: edit[k] for k in ("original_word", "edited_word", "char_index")}

    rows, skipped = attacked("attack_typo", "hypothesis", typo)
    save_condition(cfg, "attack_typo", rows, provenance)
    (reports_dir(cfg) / "attack_typo_skipped.json").write_text(
        json.dumps({"skipped_count": len(skipped), "skipped_source_ids": skipped}, indent=2),
        encoding="utf-8",
    )
    print(f"[attack_typo] skipped {len(skipped)} items without a qualifying word (logged)")


def main(argv=None) -> None:
    parser = add_config_arg(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args(argv)
    build(load_config(args.config))


if __name__ == "__main__":
    main()
