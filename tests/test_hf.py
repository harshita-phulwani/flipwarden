"""Uses a tiny random model, nothing is downloaded. Skipped without Transformers."""

import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from flipwarden import gate  # noqa: E402
from flipwarden.hf import Prompt, Runner  # noqa: E402


class Letters:
    def __call__(self, text, **_):
        return {"input_ids": [ord(c) - 96 for c in text]}


@pytest.fixture(scope="module")
def runner():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=30,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        max_position_embeddings=64,
        initializer_range=0.3,
    )
    return Runner(LlamaForCausalLM(config), tokenizer=Letters())


@pytest.fixture(scope="module")
def prompts():
    rng = random.Random(0)
    return [
        Prompt(f"q{i}", "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=rng.randint(4, 30))), ("a", "b", "c"))
        for i in range(300)
    ]


def as_run(answers):
    return {a.id: a for a in answers}


def test_batching_correctly_passes_and_visible_padding_is_blocked(runner, prompts):
    old = [as_run(runner.answer(prompts, 8, order)) for order in (1, 2)]
    good = as_run(runner.answer(prompts, 16, 3))
    bad = as_run(runner.answer(prompts, 16, 3, hide_padding=False))
    assert gate(old, [good], budget=0.02).decision == "pass"
    assert gate(old, [bad], budget=0.02).decision == "block"


def test_order_of_the_answers_follows_the_prompts(runner, prompts):
    assert [a.id for a in runner.answer(prompts[:20], 4, 5)] == [p.id for p in prompts[:20]]


def test_choices_must_differ_in_the_first_token(runner):
    with pytest.raises(ValueError, match="same token"):
        runner.answer([Prompt("q", "abc", ("ab", "ac"))])
