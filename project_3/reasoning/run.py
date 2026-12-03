"""Evaluate a Qwen reasoning model (thinking mode) on SNLI.

The model thinks freely (``<think> ... </think>``), then gives its final one-word label,
which is parsed with the Topic 1 parser. Prompts, data splits, sampling and metrics are
shared with ``project_3/topic1`` so the numbers are directly comparable to the prompting,
BiGRU and LoRA results.

Models (``--model_id``): the default Qwen/Qwen3-0.6B is small enough to smoke-test on a
CPU; for the real run use a bigger one on the GPU cluster, e.g. Qwen/Qwen3-4B or
Qwen/Qwen3-8B. Any Hugging Face chat model that writes its reasoning before a ``</think>``
tag works (e.g. deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B).

Evaluation sets (``--eval_set``) are the same as topic1: ``val`` (fixed 2,000-pair sample,
``--n`` to change), ``test`` (full SNLI test, 9,824 pairs) or a robustness condition.

Examples (from the repository root):

    python -m project_3.reasoning.run --name smoke --n 8 --max_new_tokens 256
    python -m project_3.reasoning.run --name smoke_nt --n 8 --no_thinking   # restricted scoring, never invalid
    python -m project_3.reasoning.run --name q3_4b_test --model_id Qwen/Qwen3-4B --eval_set test

Every finished batch is appended to results/<name>.partial.jsonl (full generations, including
the reasoning), so a job that hits its time limit resumes where it stopped when rerun with the
same arguments. The final results/<name>.json has the config, metrics (accuracy with a 95%
bootstrap interval, macro-F1, invalid and truncated rates, token counts) and every prediction.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from project_3.topic1.model import pick_device
from project_3.topic1.prompts import FRAMINGS, INSTRUCTIONS, build_messages, parse_answer
from project_3.topic1.run import eval_items, metrics

RESULTS_DIR = Path(__file__).resolve().parent / "results"
THINK_END = "</think>"
MODEL_ID = "Qwen/Qwen3-0.6B"


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--name", required=True, help="results file name")
    a.add_argument("--model_id", default=MODEL_ID)
    a.add_argument("--eval_set", default="val", help="'val', 'test', or a robustness condition name / JSONL path")
    a.add_argument("--n", type=int, default=None, help="number of pairs (default: 2000 for val, all otherwise)")
    a.add_argument("--framing", default="words", choices=list(FRAMINGS))
    a.add_argument("--instruction", default="snli", choices=list(INSTRUCTIONS))
    a.add_argument("--no_thinking", action="store_true",
                   help="thinking off: no text is generated; the model's template gets an empty think block "
                        "and the best of the three allowed answers is picked by log-probability")
    a.add_argument("--max_new_tokens", type=int, default=1000, help="budget for reasoning + answer")
    a.add_argument("--greedy", action="store_true",
                   help="greedy decoding; Qwen3 advises against it for thinking, so sampling is the default")
    a.add_argument("--temperature", type=float, default=0.6)
    a.add_argument("--top_p", type=float, default=0.95)
    a.add_argument("--top_k", type=int, default=20)
    a.add_argument("--sample_seed", type=int, default=0)
    a.add_argument("--batch_size", type=int, default=32, help="raise on a big GPU (e.g. 128 for a 4B model on an A100)")
    a.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    a.add_argument("--device", default=None)
    return a.parse_args(argv)


def load_model(model_id: str, dtype: str, device: str = None):
    device = device or pick_device()
    torch_dtype = torch.float32 if device == "cpu" else getattr(torch, dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # batched decoder-only generation
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype).to(device).eval()
    return tokenizer, model, device


def split_reasoning(text: str, finished: bool = True) -> tuple:
    """(reasoning, final answer).

    Text without a ``</think>`` is the answer itself if the model finished (it answered
    directly, e.g. thinking off); if it ran out of tokens while thinking there is no answer.
    """
    if THINK_END in text:
        reasoning, answer = text.rsplit(THINK_END, 1)
        return reasoning, answer.strip()
    return ("", text.strip()) if finished else (text, "")


def parse_generation(text: str, finished: bool, framing: str) -> tuple:
    """(answer text, label id or -1) of one generation."""
    answer = split_reasoning(text, finished)[1]
    return answer, parse_answer(answer, framing) if answer else -1


def generate_batch(tokenizer, model, device, items, args, seed: int) -> list:
    prompts = [
        tokenizer.apply_chat_template(
            build_messages(it, args.framing, args.instruction),
            add_generation_prompt=True, tokenize=False, enable_thinking=not args.no_thinking,
        )
        for it in items
    ]
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    kwargs = dict(max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.pad_token_id)
    if args.greedy:
        kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    else:
        set_seed(seed)
        kwargs.update(do_sample=True, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)
    with torch.inference_mode():
        out = model.generate(**enc, **kwargs)
    new = out[:, enc["input_ids"].shape[1]:].cpu()

    eos = model.generation_config.eos_token_id
    eos = torch.tensor([eos] if isinstance(eos, int) else list(eos))
    texts = tokenizer.batch_decode(new, skip_special_tokens=True)
    recs = []
    for it, ids, text, n_prompt in zip(items, new, texts, enc["attention_mask"].sum(-1).tolist()):
        finished = bool(torch.isin(ids, eos).any())
        answer, pred = parse_generation(text, finished, args.framing)
        recs.append({
            "id": it["id"], "source_id": it.get("source_id", it["id"]), "gold": it["label"],
            "pred": pred, "answer": answer, "finished": finished,
            "prompt_tokens": n_prompt, "new_tokens": int((ids != tokenizer.pad_token_id).sum()),
            "text": text,
        })
    return recs


def score_batch(tokenizer, model, device, items, args) -> list:
    """Restricted choice, no free text: pick the allowed answer with the highest log-probability.

    Used when thinking is off. Each allowed answer is teacher-forced after the prompt (which
    ends in the template's empty think block) and its token log-probs are summed, so the
    prediction is always one of the three labels and nothing else is generated.
    """
    answers = FRAMINGS[args.framing]["answers"]
    prompts = [
        tokenizer(
            tokenizer.apply_chat_template(
                build_messages(it, args.framing, args.instruction),
                add_generation_prompt=True, tokenize=False, enable_thinking=False,
            ),
            add_special_tokens=False,
        )["input_ids"]
        for it in items
    ]
    answer_ids = [tokenizer.encode(a, add_special_tokens=False) for a in answers]
    scores = torch.zeros(len(items), len(answers))
    for j, a in enumerate(answer_ids):
        n = len(a)
        seqs = [p + a for p in prompts]
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, width - len(s):] = torch.tensor(s)
            mask[i, width - len(s):] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                           position_ids=pos.to(device), logits_to_keep=n + 1).logits
        # with left padding the answer is the last n tokens; token t is predicted one position earlier
        logp = torch.log_softmax(logits.float(), dim=-1)[:, :n, :]
        target = torch.tensor(a, device=logp.device).view(1, n, 1).expand(len(items), n, 1)
        scores[:, j] = logp.gather(-1, target).squeeze(-1).sum(-1).cpu()

    recs = []
    for it, row, p in zip(items, scores, prompts):
        pred = int(row.argmax())
        recs.append({
            "id": it["id"], "source_id": it.get("source_id", it["id"]), "gold": it["label"],
            "pred": pred, "answer": answers[pred], "finished": True,
            "prompt_tokens": len(p), "new_tokens": len(answer_ids[pred]),
            "answer_logprobs": row.tolist(), "answer_mass": float(row.exp().sum()),
        })
    return recs


def load_partial(path: Path, framing: str) -> list:
    """Earlier generations of this run; re-parsed with the current parser, so parser fixes apply."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        recs = [json.loads(line) for line in fh if line.strip()]
    for r in recs:
        if "text" in r:
            r["answer"], r["pred"] = parse_generation(r["text"], r["finished"], framing)
    return recs


def summarise(recs: list) -> dict:
    m = metrics([r["gold"] for r in recs], [r["pred"] for r in recs])
    fin = [r for r in recs if r["finished"]]
    # rows: gold entailment/neutral/contradiction; columns: predicted e/n/c and invalid (-1)
    confusion = [[sum(r["gold"] == g and r["pred"] == p for r in recs) for p in (0, 1, 2, -1)] for g in (0, 1, 2)]
    m.update(
        confusion=confusion,
        truncated_rate=1 - len(fin) / len(recs),
        accuracy_finished=float(np.mean([r["gold"] == r["pred"] for r in fin])) if fin else None,
        mean_new_tokens=float(np.mean([r["new_tokens"] for r in recs])),
        mean_prompt_tokens=float(np.mean([r["prompt_tokens"] for r in recs])),
    )
    return m


def run(args) -> dict:
    items = eval_items(args.eval_set, args.n)
    RESULTS_DIR.mkdir(exist_ok=True)
    partial = RESULTS_DIR / f"{args.name}.partial.jsonl"
    recs = load_partial(partial, args.framing)
    done = {r["id"] for r in recs}
    todo = [it for it in items if it["id"] not in done]
    print(f"{args.name}: {len(done)} done, {len(todo)} to go, model {args.model_id}", flush=True)

    t0 = time.time()
    if todo:
        tokenizer, model, device = load_model(args.model_id, args.dtype, args.device)
    else:
        device = "none (all generations already on disk)"
    for s in tqdm(range(0, len(todo), args.batch_size), desc=args.name):
        chunk = todo[s:s + args.batch_size]
        if args.no_thinking:
            batch = score_batch(tokenizer, model, device, chunk, args)
        else:
            batch = generate_batch(tokenizer, model, device, chunk, args, seed=args.sample_seed + len(recs))
        with open(partial, "a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in batch)
        recs.extend(batch)
    seconds = time.time() - t0

    order = {it["id"]: i for i, it in enumerate(items)}
    recs = sorted((r for r in recs if r["id"] in order), key=lambda r: order[r["id"]])
    m = summarise(recs)
    m.update(seconds_this_run=seconds)
    out = {
        "config": vars(args), "device": device, "metrics": m,
        "predictions": [{k: v for k, v in r.items() if k != "text"} for r in recs],
    }
    with open(RESULTS_DIR / f"{args.name}.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    lo, hi = m["accuracy_95ci"]
    print(f"{args.name}: acc {m['accuracy']:.4f} [{lo:.4f}, {hi:.4f}] | F1 {m['macro_f1']:.4f} | "
          f"invalid {m['invalid_rate']:.3f} | truncated {m['truncated_rate']:.3f} | "
          f"new tokens {m['mean_new_tokens']:.0f} | pred dist {np.round(m['pred_distribution'], 2).tolist()}",
          flush=True)
    print("confusion (rows gold e/n/c; cols pred e/n/c/invalid):", m["confusion"], flush=True)
    return out


if __name__ == "__main__":
    run(parse_args())
