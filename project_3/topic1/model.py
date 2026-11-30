"""Qwen2.5-0.5B-Instruct as an NLI classifier, on Apple Silicon (MPS), CUDA or CPU.

Two decision rules:

* ``score``    - restricted choice: compute log p(answer | prompt) for each of the
                 three allowed answers and pick the highest. Never invalid.
* ``generate`` - free generation (greedy or sampled), then parse the text; the
                 output can be invalid (counted as wrong).
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class PromptClassifier:
    def __init__(self, model_id: str = MODEL_ID, device: str = None, dtype: str = "float16"):
        self.device = device or pick_device()
        torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
        if self.device == "cpu":
            torch_dtype = torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"  # needed for batched decoder-only generation
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype).to(self.device)
        self.model.eval()

    # ------------------------------------------------------------ prompts
    def prompt_ids(self, messages: list) -> list:
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if len(ids) and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)

    def _left_pad(self, seqs: list):
        width = max(len(s) for s in seqs)
        pad = self.tokenizer.pad_token_id
        ids = torch.full((len(seqs), width), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, width - len(s):] = torch.tensor(s)
            mask[i, width - len(s):] = 1
        return ids.to(self.device), mask.to(self.device)

    def _forward_logprobs(self, seqs: list, keep: int = 1) -> torch.Tensor:
        """Log-probs at the last `keep` positions only: (batch, keep, vocab).

        Computing the vocabulary projection (~150k entries) for every prompt position
        would cost gigabytes; we only ever need the last few positions.
        """
        ids, mask = self._left_pad(seqs)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            logits = self.model(
                input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=keep
            ).logits
        return torch.log_softmax(logits.float(), dim=-1)

    # ------------------------------------------------------------ score
    def answer_token_ids(self, answers: list) -> list:
        return [self.tokenizer.encode(a, add_special_tokens=False) for a in answers]

    def score(self, prompts: list, answers: list) -> torch.Tensor:
        """Log-probability of every answer string after every prompt: (batch, n_answers).

        Single-token answers (e.g. letters) need one forward pass; multi-token answers
        are scored by teacher forcing the full answer and summing token log-probs.
        """
        answer_ids = self.answer_token_ids(answers)
        if all(len(a) == 1 for a in answer_ids):
            logp = self._forward_logprobs(prompts, keep=1)
            return logp[:, -1, [a[0] for a in answer_ids]].cpu()
        out = torch.zeros(len(prompts), len(answers))
        for j, a in enumerate(answer_ids):
            n = len(a)
            # with left padding the answer occupies the last n positions; answer token t
            # is predicted at the position before it, so keep the last n+1 positions and
            # use the first n of them
            logp = self._forward_logprobs([p + a for p in prompts], keep=n + 1)[:, :n, :]
            target = torch.tensor(a, device=logp.device).view(1, n, 1).expand(len(prompts), n, 1)
            out[:, j] = logp.gather(-1, target).squeeze(-1).sum(-1).cpu()
        return out

    # ------------------------------------------------------------ generate
    def generate(self, prompts: list, max_new_tokens: int = 8, do_sample: bool = False,
                 temperature: float = 1.0, top_p: float = 1.0, seed: int = 0) -> list:
        ids, mask = self._left_pad(prompts)
        kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id)
        if do_sample:
            set_seed(seed)
            kwargs.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=0)
        else:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            out = self.model.generate(input_ids=ids, attention_mask=mask, **kwargs)
        return self.tokenizer.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)
