"""Prompt construction for NLI-as-prompting (Project 3, topic 1).

A prompt is a chat (list of messages) built from four independent choices,
so each can be varied on its own in the experiments:

* framing      - what the model must answer with (letters / label words / yes-maybe-no)
* instruction  - how the task is described (minimal / definitions / course-style)
* demonstrations - how many solved examples per class, which ones, in which order
* placement    - demonstrations inside the system message (course style) or as
                 previous user/assistant chat turns
"""

import random
import re

LABELS = [0, 1, 2]  # SNLI: 0 entailment, 1 neutral, 2 contradiction

# ---------------------------------------------------------------- framings
FRAMINGS = {
    # multiple-choice question, answer with a letter (as in the course tutorial)
    "letters": {
        "answers": ["A", "B", "C"],
        "options": "(A) entailment, (B) neutral, (C) contradiction",
        "reply": "Just respond with the letter of the answer (A/B/C).",
    },
    # generate the label name itself
    "words": {
        "answers": ["entailment", "neutral", "contradiction"],
        "options": "entailment, neutral, contradiction",
        "reply": "Just respond with one word: entailment, neutral or contradiction.",
    },
    # everyday wording: is the hypothesis true given the premise?
    "yes_maybe_no": {
        "answers": ["yes", "maybe", "no"],
        "options": "yes (it is definitely true), maybe (it might be true), "
        "no (it is definitely false)",
        "reply": "Just respond with one word: yes, maybe or no.",
    },
}

# ---------------------------------------------------------------- instructions
INSTRUCTIONS = {
    "minimal": (
        "Decide the relation between the premise and the hypothesis. "
        "The options are: {options}. {reply}"
    ),
    "definitions": (
        "You are given a premise and a hypothesis. Decide whether the hypothesis "
        "is entailed by the premise.\n"
        "- entailment: if the premise is true, the hypothesis must also be true.\n"
        "- neutral: the premise neither confirms nor rules out the hypothesis.\n"
        "- contradiction: if the premise is true, the hypothesis must be false.\n"
        "The options are: {options}. {reply}"
    ),
    "course": (
        "You are a bot that predicts whether a hypothesis follows from a premise "
        "(natural language inference). The options are: {options}. {reply}"
    ),
    # follows the SNLI annotation guideline (premise = photo caption, same scene) and
    # counters the tendency of reasoning models to answer neutral for any unmentioned detail
    "snli": (
        "You are given a premise, the caption of a photo, and a hypothesis. Decide how they relate, "
        "assuming both sentences describe the same scene, the same people and the same objects.\n"
        "- entailment: the hypothesis is definitely true given the premise, or very likely true "
        "(a natural paraphrase, a generalisation, an obvious inference).\n"
        "- contradiction: the hypothesis is definitely false given the premise. It describes "
        "something that cannot hold in that scene (a different activity, place, object, number "
        "of people or clashing attribute), even if the premise does not literally deny it.\n"
        "- neutral: the hypothesis could be true or false because it adds a specific detail "
        "that the premise neither supports nor excludes.\n"
        "Do not answer neutral just because a detail is not mentioned: if the hypothesis fits "
        "the scene choose entailment, and if it clashes with the scene choose contradiction. "
        "Think briefly. The options are: {options}. {reply}"
    ),
}


def instruction_text(framing: str, instruction: str) -> str:
    f = FRAMINGS[framing]
    return INSTRUCTIONS[instruction].format(options=f["options"], reply=f["reply"])


def user_text(item: dict) -> str:
    return f"Premise: {item['premise']}\nHypothesis: {item['hypothesis']}\nAnswer:"


# ---------------------------------------------------------------- demonstrations
def sample_demonstrations(pool: list, shots: int, seed: int, order: str) -> list:
    """`shots` examples per class from the training pool (SNLI train).

    order: "grouped"  - all entailment, then neutral, then contradiction examples
           "shuffled" - random order
           "reversed" - grouped but contradiction first (checks recency effects)
    """
    if shots == 0:
        return []
    rng = random.Random(seed)
    by_label = {y: [r for r in pool if r["label"] == y] for y in LABELS}
    chosen = {y: rng.sample(by_label[y], shots) for y in LABELS}
    if order == "grouped":
        demos = [d for y in LABELS for d in chosen[y]]
    elif order == "reversed":
        demos = [d for y in reversed(LABELS) for d in chosen[y]]
    elif order == "shuffled":
        demos = [d for y in LABELS for d in chosen[y]]
        rng.shuffle(demos)
    else:
        raise ValueError(f"unknown order {order}")
    return demos


def build_messages(
    item: dict,
    framing: str,
    instruction: str,
    demos: list = (),
    placement: str = "system",
) -> list:
    answers = FRAMINGS[framing]["answers"]
    system = instruction_text(framing, instruction)
    messages = []
    if demos and placement == "system":
        examples = "\n\n".join(
            f"{user_text(d)} {answers[d['label']]}" for d in demos
        )
        system += "\n\nHere are some examples of inputs and outputs:\n\n" + examples
    messages.append({"role": "system", "content": system})
    if demos and placement == "chat":
        for d in demos:
            messages.append({"role": "user", "content": user_text(d)})
            messages.append({"role": "assistant", "content": answers[d["label"]]})
    elif demos and placement != "system":
        raise ValueError(f"unknown placement {placement}")
    messages.append({"role": "user", "content": user_text(item)})
    return messages


# ---------------------------------------------------------------- parsing
_WORD_STEMS = {"entail": 0, "neutral": 1, "contradict": 2}
_YMN = {"yes": 0, "maybe": 1, "no": 2}


def parse_answer(text: str, framing: str) -> int:
    """Map a generated string to a label id, or -1 if it is not a valid answer.

    Fixes the course parser, which returned A whenever the string contained any
    capital "A" anywhere (e.g. "A man is ...").
    """
    t = text.strip()
    if framing == "letters":
        # answer starts with a standalone letter: "A", "B.", "(C)", "A: ...", "B neutral";
        # but not the article in "A man is ..."
        m = re.match(
            r"^\(?([ABC])\)?(?=\s*$|[.:,)\n]|\s+(?:\(|-|–|(?i:entail|neutral|contradict)))", t
        )
        if not m:
            m = re.search(r"\(([ABC])\)", t)  # "(B)" somewhere
        if m:
            return "ABC".index(m.group(1))
        return _earliest(t.lower(), _WORD_STEMS)  # model wrote the label name
    if framing == "words":
        return _earliest(t.lower(), _WORD_STEMS)
    if framing == "yes_maybe_no":
        m = re.match(r"^\W*(yes|maybe|no)\b", t.lower())
        if m:
            return _YMN[m.group(1)]
        return _earliest(t.lower(), {r"\byes\b": 0, r"\bmaybe\b": 1, r"\bno\b": 2}, regex=True)
    raise ValueError(f"unknown framing {framing}")


def _earliest(t: str, table: dict, regex: bool = False) -> int:
    best, label = None, -1
    for key, y in table.items():
        m = re.search(key if regex else re.escape(key), t)
        if m and (best is None or m.start() < best):
            best, label = m.start(), y
    return label
