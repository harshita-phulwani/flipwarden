"""Multiple-choice answers from a Hugging Face model, read from the next-token probabilities."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .answers import Answer


@dataclass(frozen=True)
class Prompt:
    id: str
    prompt: str
    choices: tuple[str, ...]  # each one starts with a different token
    label: str | None = None
    group: str = ""


def load_prompts(path) -> list[Prompt]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [Prompt(**{**r, "choices": tuple(r["choices"])}) for r in rows]


class Runner:
    def __init__(self, model, dtype: str = "float32", attention: str = "sdpa", tokenizer=None):
        if isinstance(model, str):
            self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model)
            model = AutoModelForCausalLM.from_pretrained(
                model, dtype=getattr(torch, dtype), attn_implementation=attention
            )
        else:
            self.tokenizer = tokenizer
        self.model = model.eval()

    @torch.no_grad()
    def answer(self, prompts: list[Prompt], batch: int = 8, order: int = 0, hide_padding: bool = True) -> list[Answer]:
        """``order`` shuffles the prompts, so every run puts other neighbours in a batch.
        ``hide_padding=False`` lets the model see the filler tokens, a well-known serving bug."""
        shuffled = list(prompts)
        random.Random(order).shuffle(shuffled)
        out = {}
        for start in range(0, len(shuffled), batch):
            part = shuffled[start : start + batch]
            rows = [self.tokenizer(p.prompt)["input_ids"] for p in part]
            width = max(map(len, rows))
            ids = torch.tensor([[0] * (width - len(r)) + r for r in rows])
            mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows])
            place = (mask.cumsum(1) - 1).clamp(min=0)
            if not hide_padding:
                mask = torch.ones_like(mask)
            logits = self.model(input_ids=ids, attention_mask=mask, position_ids=place, logits_to_keep=1).logits[:, -1]
            logp = logits.float().log_softmax(-1)
            for p, scores in zip(part, logp, strict=True):
                first = [self.tokenizer(c, add_special_tokens=False)["input_ids"][0] for c in p.choices]
                if len(set(first)) != len(first):
                    raise ValueError(f"{p.id}: two choices start with the same token")
                ranked = sorted(((scores[t].item(), c) for t, c in zip(first, p.choices, strict=True)), reverse=True)
                out[p.id] = Answer(p.id, ranked[0][1], round(ranked[0][0] - ranked[1][0], 5), p.label, p.group)
        return [out[p.id] for p in prompts]
