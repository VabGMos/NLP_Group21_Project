"""Rule-based quality metrics for paraphrases (no NLI model involved)."""

from __future__ import annotations

import re
from collections import Counter

WORD_RE = re.compile(r"\w+(?:['\u2019]\w+)*")
NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
    "seventy": "70", "eighty": "80", "ninety": "90", "hundred": "100",
    "thousand": "1000", "million": "1000000", "billion": "1000000000", "dozen": "12",
}
NEGATION_WORDS = {
    "no", "not", "never", "none", "nobody", "nothing", "nowhere", "neither", "nor",
    "without", "cannot",
}


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def jaccard(a: str, b: str) -> float:
    sa, sb = set(words(a)), set(words(b))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def length_ratio(original: str, rewritten: str) -> float:
    n = len(words(original))
    return len(words(rewritten)) / n if n else float("inf")


def is_unchanged(original: str, rewritten: str) -> bool:
    return words(original) == words(rewritten)


def numbers(text: str) -> Counter:
    """Digit strings and number words (mapped to digits) found in the text."""
    found = Counter()
    for tok in re.findall(r"\d[\d.,]*\d|\d", text):
        found[re.sub(r"[.,]+$", "", tok.replace(",", ""))] += 1
    for w in words(text):
        if w in NUMBER_WORDS:
            found[NUMBER_WORDS[w]] += 1
    return found


def negations(text: str) -> int:
    return sum(1 for w in words(text) if w in NEGATION_WORDS or w.endswith(("n't", "n\u2019t")))


def quality(original: str, rewritten: str) -> dict:
    flags = []
    unchanged = is_unchanged(original, rewritten)
    if unchanged:
        flags.append("unchanged")
    if numbers(original) != numbers(rewritten):
        flags.append("numbers_changed")
    if negations(original) != negations(rewritten):
        flags.append("negation_changed")
    return {
        "jaccard": round(jaccard(original, rewritten), 4),
        "length_ratio": round(length_ratio(original, rewritten), 4),
        "unchanged": unchanged,
        "numbers_changed": "numbers_changed" in flags,
        "negation_changed": "negation_changed" in flags,
        "flags": flags,
    }
