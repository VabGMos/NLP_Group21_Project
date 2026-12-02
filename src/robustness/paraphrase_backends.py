"""Paraphrase backends (local Hugging Face models only, never Qwen).

Heavy imports happen lazily so the rest of the package works without torch/transformers.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _model_revision(repo_id: str) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo_id).sha
    except Exception:  # noqa: BLE001 - revision is best-effort metadata
        return None


def check_not_qwen(model: str) -> None:
    if "qwen" in model.lower():
        raise ValueError(f"The paraphraser must not be a Qwen model (got {model!r}).")


class DipperBackend:
    """DIPPER (T5-XXL, 11B) controlled by lexical/order codes; it ignores the instruction prompt."""

    name = "dipper"
    uses_prompt = False

    def __init__(self, cfg: dict):
        import torch
        import transformers
        from transformers import T5ForConditionalGeneration, T5Tokenizer

        p = cfg["paraphrase"]
        check_not_qwen(p["model"])
        if not torch.cuda.is_available():
            raise RuntimeError(
                "DIPPER-XXL needs a CUDA GPU (about 24 GB in fp16). Run this stage on a GPU "
                "machine or switch paraphrase.backend to 'hf_chat' with a smaller model."
            )
        self.torch = torch
        self.model_name = p["model"]
        self.lex = int(p["dipper"]["lex_diversity"])
        self.order = int(p["dipper"]["order_diversity"])
        self.sampling = {k: p["sampling"][k] for k in ("do_sample", "top_p", "max_new_tokens")}
        self.tokenizer = T5Tokenizer.from_pretrained(p["tokenizer"])
        self.model = T5ForConditionalGeneration.from_pretrained(
            self.model_name, device_map="auto", torch_dtype=torch.float16
        )
        self.model.eval()
        self.info = {
            "backend": self.name,
            "model": self.model_name,
            "model_revision": _model_revision(self.model_name),
            "tokenizer": p["tokenizer"],
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "prompt": p["prompt"],
            "prompt_used": False,
            "prompt_note": "DIPPER is control-code driven and cannot follow the instruction prompt.",
            "settings": {
                **self.sampling,
                "lex_diversity": self.lex,
                "order_diversity": self.order,
            },
        }

    def generate(self, sentence: str, seed: int) -> str:
        text = f"lexical = {100 - self.lex}, order = {100 - self.order} <sent> {sentence} </sent>"
        enc = self.tokenizer([text], return_tensors="pt")
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        self.torch.manual_seed(seed)
        with self.torch.inference_mode():
            out = self.model.generate(**enc, **self.sampling)
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)[0]


class HfChatBackend:
    """Any instruction-tuned local HF chat model (not Qwen); the sentence is the only input."""

    name = "hf_chat"
    uses_prompt = True

    def __init__(self, cfg: dict):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        p = cfg["paraphrase"]
        check_not_qwen(p["model"])
        self.torch = torch
        self.model_name = p["model"]
        self.prompt = p["prompt"]
        s = p["sampling"]
        self.sampling = {
            "do_sample": s["do_sample"],
            "top_p": s["top_p"],
            "temperature": s["temperature"],
            "max_new_tokens": s["max_new_tokens"],
        }
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name, device_map="auto", torch_dtype="auto"
        )
        self.model.eval()
        self.info = {
            "backend": self.name,
            "model": self.model_name,
            "model_revision": _model_revision(self.model_name),
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "prompt": self.prompt,
            "prompt_used": True,
            "settings": self.sampling,
        }

    def generate(self, sentence: str, seed: int) -> str:
        messages = [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": sentence},
        ]
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        ids = {k: v.to(self.model.device) for k, v in ids.items()}
        self.torch.manual_seed(seed)
        with self.torch.inference_mode():
            out = self.model.generate(**ids, **self.sampling)
        new_tokens = out[0][ids["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


BACKENDS = {"dipper": DipperBackend, "hf_chat": HfChatBackend}


def make_backend(cfg: dict):
    name = cfg["paraphrase"]["backend"]
    if name not in BACKENDS:
        raise ValueError(f"Unknown paraphrase backend {name!r}; choose from {list(BACKENDS)}")
    return BACKENDS[name](cfg)


class RawCache:
    """Append-only JSONL cache of raw model outputs, keyed by model, settings and sentence."""

    def __init__(self, path: Path):
        self.path = path
        self.entries: dict[str, dict] = {}
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self.entries[rec["key"]] = rec

    @staticmethod
    def key(info: dict, sentence: str) -> str:
        payload = {
            "backend": info["backend"],
            "model": info["model"],
            "settings": info["settings"],
            "prompt": info["prompt"] if info["prompt_used"] else None,
            "sentence": sentence,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict | None:
        return self.entries.get(key)

    def put(self, key: str, sentence: str, raw: str, info: dict) -> None:
        rec = {
            "key": key,
            "sentence": sentence,
            "raw_output": raw,
            "backend": info["backend"],
            "model": info["model"],
            "model_revision": info.get("model_revision"),
            "settings": info["settings"],
        }
        self.entries[key] = rec
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
