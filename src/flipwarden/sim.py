"""A simulated stack: every prompt has a true gap, every run adds noise. For the demo and tests."""

from __future__ import annotations

import random

from .answers import Answer, Run


def prompts(count: int, seed: int = 0) -> list[tuple[str, float, bool, str]]:
    """Name, gap between the two answers, whether the leading answer is right, and a group."""
    rng = random.Random(seed)
    return [(f"q{i}", rng.gammavariate(1.6, 1.5), rng.random() < 0.8, rng.choice(["en", "hi"])) for i in range(count)]


def run(
    items, seed: int, noise: float = 0.06, shift: float = 0.0, bug: float = 0.0, bug_group: str | None = None
) -> Run:
    """``shift`` moves every gap a little for good, as a new number format does. ``bug`` is the share
    of prompts that lose their answer completely."""
    rng, fixed, out = random.Random(f"run{seed}"), random.Random("fixed"), {}
    for name, gap, right, group in items:
        value = gap + rng.gauss(0, noise) + fixed.gauss(0, 1) * shift
        if fixed.random() < bug and bug_group in (None, group):
            value = -abs(value)
        lead, other = "AB" if int(name[1:]) % 2 else "BA"
        out[name] = Answer(name, lead if value > 0 else other, abs(value), lead if right else other, group)
    return out
