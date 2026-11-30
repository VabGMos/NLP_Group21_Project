"""Stage 1 (GPU): predict every model on every robustness condition.

Writes one file per model and condition, ``<output_dir>/predictions/<model>/<condition>.jsonl``,
with ``id, source_id, gold, pred, probs`` per row. Existing prediction files are skipped, so an
interrupted job can simply be resubmitted.

The models are used exactly as their owners trained/tuned them:

* ``type: prompt`` - project_3/topic1 (PromptClassifier, build_messages, sample_demonstrations;
  restricted-choice scoring of the answer words);
* ``type: lora``   - project_3/2_fine_tuning (lora_snli.load_finetuned / predict; letter scoring).

Run from the repository root:

    python -m project_3.robustness_eval.predict                       # everything in the config
    python -m project_3.robustness_eval.predict --models zero_shot    # one model
    python -m project_3.robustness_eval.predict --limit 20            # smoke test (not saved as final)
"""

import argparse
import json
import sys
import time

import numpy as np

from project_3.robustness_eval.common import (
    REPO_ROOT,
    condition_file,
    load_config,
    output_dir,
    predictions_path,
    resolve,
)

FINE_TUNING_DIR = REPO_ROOT / "project_3" / "2_fine_tuning"  # not a package name (starts with a digit)


def softmax(rows) -> np.ndarray:
    rows = np.asarray(rows, dtype=float)
    rows = rows - rows.max(axis=1, keepdims=True)
    e = np.exp(rows)
    return e / e.sum(axis=1, keepdims=True)


class PromptPredictor:
    """Zero-/few-shot Qwen from project_3/topic1, scored over the three answer strings."""

    def __init__(self, spec: dict, batch_size: int):
        from project_3.topic1.data import load_split
        from project_3.topic1.model import PromptClassifier
        from project_3.topic1.prompts import FRAMINGS, sample_demonstrations

        p = spec["prompt"]
        self.p, self.batch_size, self.framings = p, batch_size, FRAMINGS
        self.clf = PromptClassifier(spec["base_model"], dtype=spec.get("dtype", "float16"))
        self.device = self.clf.device
        pool = load_split("train") if p["shots"] else ()
        self.demos = sample_demonstrations(pool, p["shots"], p["demo_seed"], p["order"])

    def predict(self, items: list) -> list:
        from project_3.topic1.prompts import build_messages

        p = self.p
        answers = self.framings[p["framing"]]["answers"]
        prompts = [self.clf.prompt_ids(build_messages(it, p["framing"], p["instruction"], self.demos, p["placement"]))
                   for it in items]
        out = []
        for s in range(0, len(items), self.batch_size):
            probs = softmax(self.clf.score(prompts[s:s + self.batch_size], answers).numpy())
            for it, row in zip(items[s:s + self.batch_size], probs):
                out.append({"id": it["id"], "source_id": it["source_id"], "gold": it["label"],
                            "pred": int(row.argmax()), "probs": [round(float(x), 5) for x in row]})
        return out


class LoraPredictor:
    """Fine-tuned adapter from project_3/2_fine_tuning, scored over the letters A/B/C."""

    def __init__(self, spec: dict, batch_size: int):
        sys.path.insert(0, str(FINE_TUNING_DIR))
        import lora_snli

        self.lora, self.batch_size = lora_snli, batch_size
        self.device = lora_snli.pick_device()
        self.model, self.tokenizer = lora_snli.load_finetuned(str(resolve(spec["run_dir"])), self.device)

    def predict(self, items: list) -> list:
        data = [{"id": it["id"], "premise": it["premise"], "hypothesis": it["hypothesis"], "label": it["label"]}
                for it in items]
        raw = self.lora.predict(self.model, self.tokenizer, data, self.device, self.batch_size)
        return [{"id": it["id"], "source_id": it["source_id"], "gold": r["gold"], "pred": r["pred"],
                 "probs": r["probs"]} for it, r in zip(items, raw)]


PREDICTORS = {"prompt": PromptPredictor, "lora": LoraPredictor}


def write_predictions(path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    tmp.replace(path)  # a partially written file is never mistaken for a finished one


def preflight(cfg: dict, models: list, conditions: list) -> None:
    """Fail before loading any model if inputs are missing (no silent substitution)."""
    problems = [f"condition file missing: {condition_file(cfg, c)}" for c in conditions
                if not condition_file(cfg, c).exists()]
    for m in models:
        spec = cfg["models"][m]
        if spec["type"] == "lora" and not (resolve(spec["run_dir"]) / "adapter").exists():
            problems.append(f"adapter missing for {m}: {resolve(spec['run_dir']) / 'adapter'}")
    if problems:
        sys.exit("Cannot start:\n  " + "\n  ".join(problems))


def run(cfg: dict, models: list, conditions: list, limit: int | None = None, overwrite: bool = False) -> None:
    from project_3.topic1.data import load_condition_items

    preflight(cfg, models, conditions)
    for m in models:
        spec = cfg["models"][m]
        todo = [c for c in conditions if overwrite or not predictions_path(cfg, m, c).exists()]
        if not todo:
            print(f"[{m}] all conditions already predicted", flush=True)
            continue
        print(f"[{m}] loading ({spec['type']})", flush=True)
        predictor = PREDICTORS[spec["type"]](spec, cfg["batch_size"])
        timings = {}
        for c in todo:
            items = load_condition_items(str(condition_file(cfg, c)))
            if limit:
                items = items[:limit]
            t0 = time.time()
            rows = predictor.predict(items)
            seconds = time.time() - t0
            timings[c] = round(seconds, 1)
            acc = float(np.mean([r["gold"] == r["pred"] for r in rows]))
            print(f"[{m}] {c}: n={len(rows)} acc={acc:.4f} ({seconds:.0f}s)", flush=True)
            expected = spec.get("expected_test_accuracy")
            if c == "original_en" and not limit and expected is not None and abs(acc - expected) > 0.01:
                print(f"[{m}] WARNING: original_en accuracy {acc:.4f} differs from the stored SNLI test "
                      f"accuracy {expected:.4f}; check the prompt/model setup.", flush=True)
            if limit:
                continue  # smoke runs never leave prediction files behind
            write_predictions(predictions_path(cfg, m, c), rows)
        if not limit:
            info = predictions_path(cfg, m, "x").parent / "run_info.json"
            old = json.loads(info.read_text()) if info.exists() else {}
            info.write_text(json.dumps({"spec": spec, "device": predictor.device,
                                        "seconds": {**old.get("seconds", {}), **timings}}, indent=1))
        del predictor
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass


def main(argv=None) -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--config", default=None)
    a.add_argument("--models", nargs="*", default=None, help="subset of the models in the config")
    a.add_argument("--conditions", nargs="*", default=None, help="subset of the conditions in the config")
    a.add_argument("--limit", type=int, default=None, help="only the first N rows per condition; saves nothing")
    a.add_argument("--overwrite", action="store_true", help="recompute existing prediction files")
    args = a.parse_args(argv)
    cfg = load_config(args.config)
    models = args.models or list(cfg["models"])
    conditions = args.conditions or cfg["conditions"]
    unknown = [m for m in models if m not in cfg["models"]] + [c for c in conditions if c not in cfg["conditions"]]
    if unknown:
        sys.exit(f"Not in the config: {unknown}")
    output_dir(cfg).mkdir(parents=True, exist_ok=True)
    run(cfg, models, conditions, args.limit, args.overwrite)


if __name__ == "__main__":
    main()
