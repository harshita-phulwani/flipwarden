"""Does the new stack disagree with the old one more than the old one disagrees with itself?"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from statistics import NormalDist, fmean

from .answers import Run

PASS, BLOCK, MORE = "pass", "block", "more prompts needed"
BEYOND_LIMIT = 3  # flips that the noise could not have caused
SAME_LIMIT = 0.98  # above this share of one single answer, the prompts cannot show a flip


@dataclass(frozen=True)
class Verdict:
    decision: str
    reason: str
    prompts: int
    noise: float  # how often two runs of the old stack disagree
    change: float  # how often a new run disagrees with an old one
    excess: float
    low: float
    high: float
    budget: float
    beyond_noise: int | None  # flips that noise cannot explain, None when no gaps were recorded
    noise_reach: float | None  # a gap above this is out of reach of the noise
    got_worse: int = 0  # right before, wrong now
    got_better: int = 0
    accuracy_change: tuple[float, float, float] | None = None  # estimate, low, high
    groups: dict[str, float] = field(default_factory=dict)  # excess per group
    examples: tuple[str, ...] = ()  # the most certain answers that flipped
    prompts_needed: int = 0


def _interval(values: Sequence[float], confidence: float) -> tuple[float, float, float]:
    """Mean and a two-sided range. One imagined flip in each direction keeps the range open when
    nothing happened in a small sample."""
    n = len(values)
    mean = fmean(values)
    variance = (sum((v - mean) ** 2 for v in values) + 2) / n
    half = NormalDist().inv_cdf(0.5 + confidence / 2) * math.sqrt(variance / n)
    return mean, mean - half, mean + half


def _majority(answers: list[str]) -> str:
    return max(sorted(set(answers)), key=answers.count)


def gate(
    old: Sequence[Run],
    new: Sequence[Run],
    budget: float = 0.01,
    confidence: float = 0.95,
    budget_only: bool = False,
) -> Verdict:
    """``old`` holds two or more runs of the current stack under everyday variation, such as another
    batch order. ``new`` holds one or more runs of the candidate. ``budget`` is the share of extra
    flips that you accept. ``budget_only`` is for a change that you make on purpose, such as another
    number format: flips beyond the noise are reported, but only the budget decides.
    """
    if len(old) < 2 or not new:
        raise ValueError("two runs of the old stack and one of the new are the minimum")
    ids = list(old[0])
    if not ids or any(set(r) != set(ids) for r in [*old, *new]):
        raise ValueError("every run needs the same, non-empty set of prompts")

    noise, change = [], []
    for i in ids:
        noise.append(fmean(a[i].answer != b[i].answer for a, b in combinations(old, 2)))
        change.append(fmean(a[i].answer != b[i].answer for a in old for b in new))
    # Both numbers use the same prompts, so hard prompts cancel out. If the stacks behave alike,
    # the difference is zero on average, however noisy they are.
    extra = [c - n for c, n in zip(change, noise, strict=True)]
    excess, low, high = _interval(extra, confidence)

    beyond, limit = None, None
    flipped = [
        i
        for i in ids
        if len({r[i].answer for r in old}) == 1 and _majority([r[i].answer for r in new]) != old[0][i].answer
    ]
    if all(r[i].gap is not None for r in old for i in ids):
        # How far does noise move a gap? An answer whose gap is well above that cannot flip by noise.
        moved = [
            abs(a[i].gap - b[i].gap) if a[i].answer == b[i].answer else a[i].gap + b[i].gap
            for a, b in combinations(old, 2)
            for i in ids
        ]
        limit = 1.5 * max(moved)
        gap = {i: min(r[i].gap for r in old) for i in ids}
        flipped.sort(key=lambda i: -gap[i])
        beyond = sum(gap[i] > limit for i in flipped)

    worse = better = 0
    accuracy = None
    labelled = [i for i in ids if old[0][i].label is not None]
    if labelled:
        steps = []
        for i in labelled:
            before = fmean(r[i].answer == old[0][i].label for r in old)
            after = fmean(r[i].answer == old[0][i].label for r in new)
            steps.append(after - before)
            worse += before > 0.5 > after
            better += before < 0.5 < after
        accuracy = _interval(steps, confidence)

    by_group = defaultdict(list)
    for i, e in zip(ids, extra, strict=True):
        by_group[old[0][i].group].append(e)
    groups = {g: fmean(v) for g, v in sorted(by_group.items())} if len(by_group) > 1 else {}

    # A model that says "A" to everything never flips. That is a bad test, not a good release.
    first = [old[0][i].answer for i in ids]
    most = max(Counter(first).values()) / len(ids)

    needed = 0
    if low > budget:
        decision, reason = BLOCK, "the answers change more than the noise and the budget allow"
    elif not budget_only and beyond is not None and beyond >= BEYOND_LIMIT:
        decision, reason = BLOCK, f"{beyond} answers flipped that the noise of the old stack cannot explain"
    elif most > SAME_LIMIT and len(ids) >= 20:
        decision = MORE
        reason = f"{most:.0%} of the old answers are the same one, so these prompts would hide a change"
    elif high <= budget:
        decision, reason = PASS, "the extra flips stay within the budget"
    else:
        decision, reason = MORE, "the range still reaches over the budget"
        room = abs(budget - excess)
        half = (high - low) / 2
        needed = math.ceil(len(ids) * (half / room) ** 2) if room > 1e-4 else 0
    return Verdict(
        decision,
        reason,
        len(ids),
        fmean(noise),
        fmean(change),
        excess,
        low,
        high,
        budget,
        beyond,
        limit,
        worse,
        better,
        accuracy,
        groups,
        tuple(flipped[:5]),
        needed,
    )
