"""Parameter and FLOP estimates for the evaluated models (feeds the cost plots).

Per model it writes ``figures/model_costs.json``:

* ``params_total`` / ``params_trained`` - Qwen2.5-0.5B-Instruct from its config (tied embeddings counted
  once); trained parameters are the LoRA matrices (r * (d_in + d_out) per targeted linear layer), 0 for the
  prompted models;
* ``flops_per_example`` - inference cost of scoring one pair, 2 * non-embedding parameters per token
  (plus the output projection for one position per forward pass; the adapter's own matmuls for LoRA).
  The prompted models score the three answer words with one forward pass each (prompt + answer tokens,
  as in project_3/topic1/model.py), the LoRA model reads the letter scores in one pass;
* ``train_flops`` - one-off fine-tuning cost, about 4 * parameters * training tokens (forward plus the
  activation-gradient pass; the frozen weights get no weight gradients), 0 for the prompted models.

Token counts come from the real prompts on ``original_en`` and the SNLI training pairs. The numbers are
estimates (attention score matmuls and padding are ignored), good for comparing models, not for billing.

    python -m project_3.robustness_eval.costs
"""

import json
import sys

import numpy as np

from project_3.robustness_eval.common import (
    REPO_ROOT,
    condition_file,
    load_config,
)

FIGURES_DIR = REPO_ROOT / "project_3" / "robustness_eval" / "figures"
COSTS_PATH = FIGURES_DIR / "model_costs.json"
TRAIN_SAMPLE = 20000  # training pairs tokenised to estimate the mean training sequence length


def token_ids(out) -> list:
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if len(out) and isinstance(out[0], list):
        out = out[0]
    return list(out)


def architecture(base_model: str, lora_targets: set) -> dict:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(base_model)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    total = sum(p.numel() for p in model.parameters())
    embedding = model.get_input_embeddings().weight.numel()
    linears = {name: (m.in_features, m.out_features) for name, m in model.named_modules()
               if isinstance(m, torch.nn.Linear) and name.split(".")[-1] in lora_targets}
    return {"total": total, "non_embedding": total - embedding, "head_per_position": 2 * config.hidden_size * config.vocab_size,
            "linears": linears}


def lora_params(linears: dict, r: int) -> int:
    return sum(r * (i + o) for i, o in linears.values())


def mean_tokens(cfg: dict, tokenizer) -> dict:
    """Mean prompt length per model type on original_en, plus the mean LoRA training sequence length."""
    sys.path.insert(0, str(REPO_ROOT / "project_3" / "2_fine_tuning"))
    import lora_snli

    from project_3.topic1.data import load_condition_items, load_split, sample
    from project_3.topic1.prompts import FRAMINGS, build_messages, sample_demonstrations

    items = load_condition_items(str(condition_file(cfg, "original_en")))
    out = {}
    for name, spec in cfg["models"].items():
        if spec["type"] == "prompt":
            p = spec["prompt"]
            pool = load_split("train") if p["shots"] else ()
            demos = sample_demonstrations(pool, p["shots"], p["demo_seed"], p["order"])
            lens = [len(token_ids(tokenizer.apply_chat_template(
                build_messages(it, p["framing"], p["instruction"], demos, p["placement"]),
                add_generation_prompt=True, tokenize=True))) for it in items]
            answers = FRAMINGS[p["framing"]]["answers"]
            out[name] = {"prompt_tokens": float(np.mean(lens)),
                         "answer_tokens": [len(tokenizer.encode(a, add_special_tokens=False)) for a in answers]}
        else:
            lens = [len(lora_snli.encode_prompt(tokenizer, it)) for it in items]
            out[name] = {"prompt_tokens": float(np.mean(lens)), "answer_tokens": [1]}
    train = sample(load_split("train"), TRAIN_SAMPLE, seed=0)
    out["_train_sequence_tokens"] = float(np.mean([len(lora_snli.encode_for_training(tokenizer, t)["input_ids"]) for t in train]))
    return out


def compute(cfg: dict) -> dict:
    from transformers import AutoTokenizer

    base = next(s["base_model"] for s in cfg["models"].values() if s["type"] == "prompt")
    targets = {t for s in cfg["models"].values() if s["type"] == "lora" for t in s["lora"]["target_modules"]}
    arch = architecture(base, targets)
    tokens = mean_tokens(cfg, AutoTokenizer.from_pretrained(base))
    costs = {"base_model": base, "params_base_total": arch["total"], "params_base_non_embedding": arch["non_embedding"],
             "models": {}}
    for name, spec in cfg["models"].items():
        t = tokens[name]
        trained = lora_params(arch["linears"], spec["lora"]["r"]) if spec["type"] == "lora" else 0
        passes = [t["prompt_tokens"] + a for a in t["answer_tokens"]]
        per_token = 2 * (arch["non_embedding"] + trained)
        flops = sum(per_token * n + arch["head_per_position"] for n in passes)
        train_flops = 0.0
        if spec["type"] == "lora":
            lora = spec["lora"]
            train_flops = 4 * (arch["non_embedding"] + trained) * tokens["_train_sequence_tokens"] \
                * lora["train_pairs"] * lora["epochs"]
        costs["models"][name] = {
            "params_total": arch["total"] + trained, "params_trained": trained,
            "prompt_tokens": t["prompt_tokens"], "forward_passes": len(passes),
            "flops_per_example": flops, "train_flops": train_flops,
        }
    return costs


def load_costs(cfg: dict | None = None) -> dict:
    if COSTS_PATH.exists():
        return json.loads(COSTS_PATH.read_text())
    costs = compute(cfg or load_config())
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    COSTS_PATH.write_text(json.dumps(costs, indent=1))
    return costs


def main() -> None:
    cfg = load_config()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    costs = compute(cfg)
    COSTS_PATH.write_text(json.dumps(costs, indent=1))
    print(f"base model {costs['base_model']}: {costs['params_base_total'] / 1e6:.1f}M parameters "
          f"({costs['params_base_non_embedding'] / 1e6:.1f}M without embeddings)")
    for name, c in costs["models"].items():
        print(f"{name:10s} trained {c['params_trained'] / 1e6:6.2f}M | {c['prompt_tokens']:6.1f} prompt tokens x "
              f"{c['forward_passes']} pass(es) | {c['flops_per_example'] / 1e9:7.1f} GFLOPs/example | "
              f"training {c['train_flops'] / 1e15:7.2f} PFLOPs")
    print(f"Wrote {COSTS_PATH}")


if __name__ == "__main__":
    main()
