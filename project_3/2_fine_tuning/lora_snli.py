"""
LoRA fine-tuning of Qwen2.5-0.5B-Instruct on SNLI  (Project 3, part 2)

Read this file top to bottom. Each numbered section is one step:

    1. Settings        every hyperparameter in one place
    2. Data            SNLI with the same splits as Projects 1 and 2
    3. Prompt          how a (premise, hypothesis) pair becomes a chat
    4. Tokenisation    the prompt is masked, so the loss is only on the answer
    5. LoRA            freeze Qwen, attach small trainable A·B matrices
    6. Training loop   plain PyTorch: forward -> loss -> backward -> step
    7. Prediction      read the model's probability for A / B / C
    8. Evaluation      accuracy, macro-F1, confusion matrix
    9. Run             train, evaluate, save everything for one configuration

Run one configuration (from this folder):
    python lora_snli.py --r 8 --lora_alpha 16 --modules attn

Every run writes to runs/<run_name>/:
    adapter/                 the trained LoRA weights (A and B matrices only, a few MB)
    results.json             settings, metrics, resource use, training curve
    test_predictions.jsonl   one line per test pair (shared team format)
"""

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup


# =============================================================================
# 1. Settings
# =============================================================================
# The sweep only changes the LoRA settings. Everything under "training" stays
# fixed, so any difference between runs comes from LoRA itself.

MODULE_PRESETS = {
    # which weight matrices get a LoRA adapter
    "qv": ["q_proj", "v_proj"],                                  # original LoRA paper
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],            # tutorial default
    "attn_mlp": ["q_proj", "k_proj", "v_proj", "o_proj",         # + the feed-forward block
                 "gate_proj", "up_proj", "down_proj"],
}


@dataclass
class Config:
    # --- model ---
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"

    # --- LoRA (what we sweep) ---
    r: int = 8                    # rank of the update  dW = A·B
    lora_alpha: int = 16          # scale: the update is multiplied by alpha / r
    lora_dropout: float = 0.05    # dropout on the adapter's input (training only)
    modules: str = "attn"         # a key of MODULE_PRESETS, or "q_proj,v_proj,..."

    # --- training (kept fixed across the sweep) ---
    n_train: int = 0              # training pairs: 0 = full SNLI train (~549k); e.g. 20000 for a quick run
    n_val: int = 2000             # validation pairs (subset of SNLI validation)
    n_test: int = 0               # 0 = full SNLI test set (9,824 pairs)
    epochs: int = 1
    batch_size: int = 32
    lr: float = 2e-4
    warmup_ratio: float = 0.03    # first 3% of steps: learning rate ramps up from 0
    max_grad_norm: float = 1.0    # gradient clipping
    seed: int = 0                 # LoRA initialisation + batch order
    data_seed: int = 0            # which training/validation subset (keep fixed across runs)

    # --- bookkeeping ---
    eval_every: int = 2000        # steps between validation checks (0 = only at the end)
    log_every: int = 100          # steps between training-loss prints
    eval_batch_size: int = 64
    output_dir: str = "runs"
    run_name: str = ""            # empty = built from the LoRA settings
    eval_before: bool = True      # also score the untouched model on validation


def parse_args() -> Config:
    """Turns every field of Config into a command-line flag (--r 32, --modules qv, ...)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        if f.type is bool or f.type == "bool":
            parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=f.default)
        else:
            parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return Config(**vars(parser.parse_args()))


def target_modules(cfg: Config) -> list[str]:
    if cfg.modules in MODULE_PRESETS:
        return MODULE_PRESETS[cfg.modules]
    return [m.strip() for m in cfg.modules.split(",") if m.strip()]


def default_run_name(cfg: Config) -> str:
    return f"r{cfg.r}_a{cfg.lora_alpha}_{cfg.modules.replace(',', '+')}_d{cfg.lora_dropout}_n{cfg.n_train or 'full'}_s{cfg.seed}"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# =============================================================================
# 2. Data
# =============================================================================
# Official SNLI splits with the unlabelled pairs (label -1) removed, exactly as
# in Projects 1 and 2 (src/dataset.py). "id" is the row index in the original
# Hugging Face split, so predictions can be matched across all our models.

LABELS = ["entailment", "neutral", "contradiction"]   # SNLI label ids 0, 1, 2
LETTERS = ["A", "B", "C"]                             # what the model answers


def load_snli(n_train: int, n_val: int, n_test: int, seed: int) -> dict[str, list[dict]]:
    from datasets import load_dataset

    raw = load_dataset("stanfordnlp/snli")
    sizes = {"train": n_train, "validation": n_val, "test": n_test}
    data = {}
    for split, n in sizes.items():
        ds = raw[split].map(lambda ex, i: {"id": i}, with_indices=True)   # remember original row
        ds = ds.filter(lambda ex: ex["label"] != -1)
        if n and n < len(ds):
            ds = ds.shuffle(seed=seed).select(range(n))                    # fixed random subset
        data[split] = [
            {"id": ex["id"], "premise": ex["premise"], "hypothesis": ex["hypothesis"], "label": ex["label"]}
            for ex in ds
        ]
    return data


# =============================================================================
# 3. Prompt
# =============================================================================
# Classification as a multiple-choice question: the model must answer with one
# letter. Agree this template with the part 1 (prompting) person, so the
# fine-tuned and prompted models are evaluated on the same prompt.

INSTRUCTION = (
    "You are given a premise and a hypothesis. Decide whether the premise "
    "entails the hypothesis, is neutral towards it, or contradicts it.\n"
    "Options: (A) entailment, (B) neutral, (C) contradiction.\n"
    "Answer with a single letter: A, B or C."
)


def prompt_messages(premise: str, hypothesis: str) -> list[dict]:
    return [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": f"Premise: {premise}\nHypothesis: {hypothesis}\nAnswer:"},
    ]


# =============================================================================
# 4. Tokenisation
# =============================================================================
# One training example = prompt + answer, e.g.
#
#   <|im_start|>system ... <|im_start|>user Premise: ... Answer:<|im_start|>assistant\n  B <|im_end|>
#   |------------------------------ prompt (label -100) -------------------------------| |-answer-|
#
# Positions whose label is -100 are ignored by the loss. So the model is only
# trained to produce the answer given the prompt: the conditional LM loss from
# the tutorial slides (and SLP3 8.1: "train only on the response").
# The tutorial's script trained on every token, including the premise text.

IGNORE = -100


def _token_ids(out) -> list[int]:
    """apply_chat_template returns a list in transformers 4.x and a BatchEncoding in 5.x."""
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if hasattr(out, "tolist"):
        out = out.tolist()
    if out and isinstance(out[0], list):
        out = out[0]
    return list(out)


def encode_prompt(tokenizer, ex: dict) -> list[int]:
    messages = prompt_messages(ex["premise"], ex["hypothesis"])
    return _token_ids(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True))


def encode_for_training(tokenizer, ex: dict) -> dict:
    prompt_ids = encode_prompt(tokenizer, ex)
    messages = prompt_messages(ex["premise"], ex["hypothesis"])
    messages.append({"role": "assistant", "content": LETTERS[ex["label"]]})
    full_ids = _token_ids(tokenizer.apply_chat_template(messages, tokenize=True))

    assert full_ids[: len(prompt_ids)] == prompt_ids, "prompt must be a prefix of prompt+answer"
    labels = [IGNORE] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


def collate_train(batch: list[dict], pad_id: int) -> dict:
    """Pads a batch on the right. Padding gets label -100 and attention 0."""
    width = max(len(b["input_ids"]) for b in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), IGNORE, dtype=torch.long)
    attention = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        input_ids[i, :n] = torch.tensor(b["input_ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        attention[i, :n] = 1
    return {"input_ids": input_ids, "attention_mask": attention, "labels": labels}


# =============================================================================
# 5. LoRA
# =============================================================================
# For every targeted weight matrix W (size d_in x d_out) the forward pass becomes
#
#     h = x·W  +  (alpha / r) · dropout(x)·A·B        A: d_in x r,  B: r x d_out
#
# W is frozen; only A and B are trained. B starts at zero, so at step 0 the
# model is exactly the original Qwen. The peft library does this wrapping.

def load_model_and_tokenizer(model_id: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # fp32 weights; on a GPU the forward pass runs in bf16 via autocast (section 6).
    # LoRA weights then stay in fp32, which keeps training stable.
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    return model, tokenizer


def add_lora(model, cfg: Config):
    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=cfg.r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_modules(cfg),
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)   # freezes everything except A and B


def count_parameters(model) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total, "trainable_pct": 100 * trainable / total}


def lora_parameter_count(model, r: int, modules: list[str]) -> int:
    """How many parameters LoRA would add, without building it: r·(d_in + d_out) per matrix."""
    count = 0
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.Linear) and name.split(".")[-1] in modules:
            count += r * (layer.in_features + layer.out_features)
    return count


# =============================================================================
# 6. Training loop
# =============================================================================

def autocast(device: str):
    """bf16 mixed precision on a GPU; plain fp32 elsewhere."""
    enabled = device == "cuda"
    return torch.autocast(device_type="cuda" if enabled else "cpu", dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def validation_loss(model, loader, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast(device):
            loss = model(**batch).loss
        total += loss.item() * len(batch["input_ids"])
        n += len(batch["input_ids"])
    model.train()
    return total / n


def train(model, tokenizer, train_data, val_data, cfg: Config, device: str) -> list[dict]:
    pad_id = tokenizer.pad_token_id
    collate = lambda b: collate_train(b, pad_id)
    train_set = [encode_for_training(tokenizer, ex) for ex in train_data]
    val_set = [encode_for_training(tokenizer, ex) for ex in val_data]

    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate, generator=generator)
    val_loader = DataLoader(val_set, batch_size=cfg.eval_batch_size, collate_fn=collate)

    # Only parameters with requires_grad (the A and B matrices) go to the optimizer.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    total_steps = cfg.epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(cfg.warmup_ratio * total_steps), total_steps)

    history, running, step = [], [], 0
    model.train()
    for epoch in range(cfg.epochs):
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            with autocast(device):
                loss = model(**batch).loss          # cross-entropy on the answer tokens only
            loss.backward()                          # gradients reach A and B only
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            step += 1
            running.append(loss.item())
            if step % cfg.log_every == 0 or step == total_steps:
                print(f"epoch {epoch + 1} step {step}/{total_steps}  train loss {np.mean(running):.4f}  "
                      f"lr {scheduler.get_last_lr()[0]:.2e}", flush=True)
                history.append({"step": step, "train_loss": float(np.mean(running))})
                running = []
            if (cfg.eval_every and step % cfg.eval_every == 0) or step == total_steps:
                v = validation_loss(model, val_loader, device)
                print(f"  validation loss {v:.4f}", flush=True)
                history.append({"step": step, "val_loss": v})
    return history


# =============================================================================
# 7. Prediction
# =============================================================================
# Instead of generating text and parsing it, we run the prompt once and read the
# next-token scores of "A", "B" and "C". The prediction is the letter with the
# highest score. This is greedy decoding restricted to the three valid answers
# (a constrained decoder, tutorial slide 10). It never produces an invalid
# answer, and it gives a probability for every class.
#
# We also record whether the model's overall top token was a valid letter
# ("format_ok"): how often unconstrained greedy decoding would have worked.

def letter_token_ids(tokenizer) -> list[int]:
    ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    assert all(len(i) == 1 for i in ids), f"each answer letter must be a single token, got {ids}"
    return [i[0] for i in ids]


@torch.no_grad()
def predict(model, tokenizer, data: list[dict], device: str, batch_size: int = 64) -> list[dict]:
    model.eval()
    letters = torch.tensor(letter_token_ids(tokenizer), device=device)
    pad_id = tokenizer.pad_token_id
    out = []
    for start in range(0, len(data), batch_size):
        chunk = data[start:start + batch_size]
        prompts = [encode_prompt(tokenizer, ex) for ex in chunk]

        # Pad on the LEFT, so the last position of every row is the end of its prompt.
        width = max(len(p) for p in prompts)
        input_ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
        attention = torch.zeros((len(prompts), width), dtype=torch.long)
        for i, p in enumerate(prompts):
            input_ids[i, width - len(p):] = torch.tensor(p)
            attention[i, width - len(p):] = 1
        positions = (attention.cumsum(1) - 1).clamp(min=0)      # real tokens start at position 0

        with autocast(device):
            logits = model(input_ids=input_ids.to(device), attention_mask=attention.to(device),
                           position_ids=positions.to(device)).logits[:, -1, :].float()

        letter_probs = torch.softmax(logits[:, letters], dim=-1)    # renormalised over A, B, C
        top_token = logits.argmax(-1)
        for i, ex in enumerate(chunk):
            probs = letter_probs[i].tolist()
            out.append({
                "id": ex["id"],
                "gold": ex["label"],
                "pred": int(np.argmax(probs)),
                "probs": [round(p, 5) for p in probs],
                "format_ok": bool((top_token[i] == letters).any()),
            })
    model.train()
    return out


# =============================================================================
# 8. Evaluation
# =============================================================================

def evaluate(predictions: list[dict]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    gold = [p["gold"] for p in predictions]
    pred = [p["pred"] for p in predictions]
    return {
        "n": len(predictions),
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, average="macro"),
        "f1_per_class": dict(zip(LABELS, f1_score(gold, pred, average=None, labels=[0, 1, 2]).tolist())),
        "confusion_matrix": confusion_matrix(gold, pred, labels=[0, 1, 2]).tolist(),   # rows = gold
        "format_ok_rate": float(np.mean([p["format_ok"] for p in predictions])),
        "mean_confidence": float(np.mean([max(p["probs"]) for p in predictions])),
    }


# =============================================================================
# 9. Run
# =============================================================================

def run(cfg: Config, model=None, tokenizer=None, data=None) -> dict:
    """Trains and evaluates one configuration. model/tokenizer/data can be passed in (e.g. for tests)."""
    set_seed(cfg.seed)
    cfg.run_name = cfg.run_name or default_run_name(cfg)
    run_dir = os.path.join(cfg.output_dir, cfg.run_name)
    os.makedirs(run_dir, exist_ok=True)
    device = pick_device() if model is None else next(model.parameters()).device.type
    print(f"run {cfg.run_name} on {device}", flush=True)

    if model is None:
        model, tokenizer = load_model_and_tokenizer(cfg.model_id, device)
    if data is None:
        data = load_snli(cfg.n_train, cfg.n_val, cfg.n_test, cfg.data_seed)
    print({split: len(rows) for split, rows in data.items()}, flush=True)

    results = {"config": asdict(cfg), "target_modules": target_modules(cfg)}

    # Before training: the untouched model with the same prompt (a zero-shot reference point).
    if cfg.eval_before:
        results["val_before"] = evaluate(predict(model, tokenizer, data["validation"], device, cfg.eval_batch_size))
        print(f"before training: val accuracy {results['val_before']['accuracy']:.4f}", flush=True)

    model = add_lora(model, cfg)
    results["parameters"] = count_parameters(model)
    print(f"trainable parameters {results['parameters']['trainable']:,} "
          f"of {results['parameters']['total']:,} ({results['parameters']['trainable_pct']:.3f}%)", flush=True)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    results["history"] = train(model, tokenizer, data["train"], data["validation"], cfg, device)
    results["resources"] = {
        "train_seconds": round(time.time() - start, 1),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
    }

    results["val"] = evaluate(predict(model, tokenizer, data["validation"], device, cfg.eval_batch_size))
    test_predictions = predict(model, tokenizer, data["test"], device, cfg.eval_batch_size)
    results["test"] = evaluate(test_predictions)
    print(f"after training: val accuracy {results['val']['accuracy']:.4f}  "
          f"test accuracy {results['test']['accuracy']:.4f}  test macro-F1 {results['test']['macro_f1']:.4f}", flush=True)

    # Save: adapter weights, metrics, and per-pair predictions in the shared team format.
    model.save_pretrained(os.path.join(run_dir, "adapter"))
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(run_dir, "test_predictions.jsonl"), "w") as f:
        for p in test_predictions:
            f.write(json.dumps({**p, "model": f"lora_{cfg.run_name}", "condition": "snli_test"}) + "\n")
    print(f"saved to {run_dir}", flush=True)
    return results


def load_finetuned(run_dir: str, device: str | None = None):
    """For part 4: reload a trained run (base model + adapter) to predict on new data with predict()."""
    from peft import PeftModel

    device = device or pick_device()
    with open(os.path.join(run_dir, "results.json")) as f:
        model_id = json.load(f)["config"]["model_id"]
    model, tokenizer = load_model_and_tokenizer(model_id, device)
    model = PeftModel.from_pretrained(model, os.path.join(run_dir, "adapter")).to(device)
    return model, tokenizer


if __name__ == "__main__":
    run(parse_args())
