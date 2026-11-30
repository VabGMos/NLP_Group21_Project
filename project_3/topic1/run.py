"""Run one prompting configuration on one evaluation set and save the results.

Evaluation sets (``--eval_set``):

* ``val`` (default): fixed random sample of the SNLI validation split (``--n``, default
  2000), used to choose prompts;
* ``test``: the full SNLI test split (9,824 pairs), the split the Project 2 BiGRU
  (84.96%) was scored on; use it only for the prompts chosen on ``val``;
* a robustness condition built by ``src/robustness`` (e.g. ``xnli_de``) or a path to such
  a JSONL file.

Few-shot demonstrations always come from the SNLI train split.

Examples:

    project_3/.venv/bin/python -m project_3.topic1.run --name smoke --n 50
    project_3/.venv/bin/python -m project_3.topic1.run --name words_k0_test --framing words --eval_set test

Results go to project_3/topic1/results/<name>.json: the config, metrics (accuracy with a
95% bootstrap interval, macro-F1, invalid rate, predicted-label distribution), timing,
prompt length, the demonstration ids, and every prediction.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from project_3.topic1.data import load_condition_items, load_split, sample
from project_3.topic1.model import MODEL_ID, PromptClassifier
from project_3.topic1.prompts import FRAMINGS, build_messages, parse_answer, sample_demonstrations

RESULTS_DIR = Path(__file__).resolve().parent / "results"
VAL_SIZE = 2000  # pairs of the validation split used to choose prompts


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--name", required=True, help="results file name")
    a.add_argument("--eval_set", default="val", help="'val', 'test', or a robustness condition name / JSONL path")
    a.add_argument("--n", type=int, default=None,
                   help=f"number of pairs (default: {VAL_SIZE} for val, all otherwise)")
    a.add_argument("--framing", default="letters", choices=list(FRAMINGS))
    a.add_argument("--instruction", default="minimal", choices=["minimal", "definitions", "course"])
    a.add_argument("--shots", type=int, default=0, help="demonstrations per class")
    a.add_argument("--order", default="grouped", choices=["grouped", "shuffled", "reversed"])
    a.add_argument("--demo_seed", type=int, default=0)
    a.add_argument("--placement", default="system", choices=["system", "chat"])
    a.add_argument("--decision", default="score", choices=["score", "greedy", "sample"])
    a.add_argument("--temperature", type=float, default=1.0)
    a.add_argument("--top_p", type=float, default=1.0)
    a.add_argument("--sample_seed", type=int, default=0)
    a.add_argument("--max_new_tokens", type=int, default=8)
    a.add_argument("--batch_size", type=int, default=16)
    a.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    a.add_argument("--model_id", default=MODEL_ID)
    return a.parse_args(argv)


def bootstrap_ci(correct, n_boot: int = 2000, seed: int = 0) -> list:
    """95% percentile bootstrap interval of the accuracy."""
    correct = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    means = correct[rng.integers(0, len(correct), size=(n_boot, len(correct)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def metrics(gold, pred) -> dict:
    gold, pred = np.asarray(gold), np.asarray(pred)
    return {
        "n": int(len(gold)),
        "accuracy": float(accuracy_score(gold, pred)),
        "accuracy_95ci": bootstrap_ci(gold == pred),
        "macro_f1": float(f1_score(gold, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "invalid_rate": float(np.mean(pred == -1)),
        "pred_distribution": [float(np.mean(pred == y)) for y in (0, 1, 2)],
    }


def eval_items(eval_set: str, n: int = None) -> list:
    if eval_set == "val":
        return sample(load_split("val"), n or VAL_SIZE, seed=0)
    items = load_split("test") if eval_set == "test" else load_condition_items(eval_set)
    return sample(items, n, seed=0)


def run(args, clf: PromptClassifier = None) -> dict:
    clf = clf or PromptClassifier(args.model_id, dtype=args.dtype)
    answers = FRAMINGS[args.framing]["answers"]
    items = eval_items(args.eval_set, args.n)
    demos = sample_demonstrations(load_split("train"), args.shots, args.demo_seed, args.order)
    prompts = [clf.prompt_ids(build_messages(it, args.framing, args.instruction, demos, args.placement))
               for it in items]

    preds, t0 = [], time.time()
    for s in tqdm(range(0, len(items), args.batch_size), desc=args.name, leave=False):
        batch, batch_items = prompts[s:s + args.batch_size], items[s:s + args.batch_size]
        recs = [{"id": it["id"], "source_id": it.get("source_id", it["id"]), "gold": it["label"]}
                for it in batch_items]
        if args.decision == "score":
            for rec, row in zip(recs, clf.score(batch, answers)):
                rec.update(pred=int(row.argmax()), answer_logprobs=row.tolist(),
                           answer_mass=float(np.exp(row.numpy()).sum()))
        else:
            texts = clf.generate(batch, args.max_new_tokens, do_sample=args.decision == "sample",
                                 temperature=args.temperature, top_p=args.top_p, seed=args.sample_seed + s)
            for rec, text in zip(recs, texts):
                rec.update(pred=parse_answer(text, args.framing), text=text)
        preds.extend(recs)
    seconds = time.time() - t0

    m = metrics([p["gold"] for p in preds], [p["pred"] for p in preds])
    m.update(seconds=seconds, sec_per_1k=1000 * seconds / len(items),
             mean_prompt_tokens=float(np.mean([len(p) for p in prompts])),
             demo_ids=[d["id"] for d in demos])
    out = {"config": vars(args), "device": clf.device, "metrics": m, "predictions": preds}
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"{args.name}.json", "w") as fh:
        json.dump(out, fh, indent=1)
    lo, hi = m["accuracy_95ci"]
    print(f"{args.name}: acc {m['accuracy']:.4f} [{lo:.4f}, {hi:.4f}] | F1 {m['macro_f1']:.4f} | "
          f"invalid {m['invalid_rate']:.3f} | pred dist {np.round(m['pred_distribution'], 2).tolist()} | "
          f"{seconds:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    run(parse_args())
