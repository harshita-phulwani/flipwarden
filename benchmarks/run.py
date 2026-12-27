"""Real upgrades of a real model: which ones does the gate let through?

python benchmarks/run.py            needs the "hf" extra, downloads Qwen2.5-0.5B, writes results.json
python benchmarks/run.py --quick    simulated stacks for CI, writes nothing

The current stack serves the model in float32 with batches of 8 in random order. Each candidate
changes one thing. Finished runs are kept in --work, so a stopped benchmark can continue.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path
from statistics import median

from flipwarden import gate, load, save, sim

PROMPTS = 600
# name: (what an engineer would call it, does it change the model's behaviour on purpose or by mistake?)
CANDIDATES = {
    "same": "Same stack, other batches",
    "eager": "Other attention code",
    "batch16": "Batches of 16",
    "bfloat16": "bfloat16 weights",
    "int8": "8-bit weights",
    "int4": "4-bit weights",
    "padding": "Bug: padding is visible",
    "template": "Bug: chat template is missing",
    "space": "Bug: space at the end of the prompt",
}


def int_weights(model, bits: int, group: int = 32) -> None:
    """Simulated compression: every weight is rounded to a few levels per group of 32."""
    import torch

    with torch.no_grad():
        for block in model.model.layers:
            for m in block.modules():
                if isinstance(m, torch.nn.Linear):
                    w = m.weight
                    g = w.reshape(w.shape[0], -1, group)
                    scale = (g.abs().amax(-1, keepdim=True) / (2 ** (bits - 1) - 1)).clamp(min=1e-12)
                    w.copy_(((g / scale).round() * scale).reshape(w.shape))


def chat(p, tokenizer):
    turns = [
        {"role": "system", "content": "Answer with one letter."},
        {"role": "user", "content": p.prompt.removesuffix("\nAnswer:")},
    ]
    text = tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
    return replace(p, prompt=text, choices=tuple(c.strip() for c in p.choices), label=p.label.strip())


def answers(name: str, source: str, prompts):
    from flipwarden.hf import Runner

    kind, order = name.split("-") if "-" in name else (name, "9")
    runner = Runner(source, "bfloat16" if kind == "bfloat16" else "float32", "eager" if kind == "eager" else "sdpa")
    if kind in ("int8", "int4"):
        int_weights(runner.model, int(kind[3:]))
    if kind != "template":
        prompts = [chat(p, runner.tokenizer) for p in prompts]
    if kind == "space":
        prompts = [replace(p, prompt=p.prompt + " ") for p in prompts]
    out = runner.answer(prompts, 16 if kind == "batch16" else 8, int(order), hide_padding=kind != "padding")
    # Without the template the letters follow a space, which must not count as another answer.
    return [replace(a, answer=a.answer.strip(), label=a.label.strip()) for a in out]


def simulated() -> None:
    wrong = 0
    for seed in range(60):
        items = sim.prompts(1000, seed)
        old = [sim.run(items, 100 * seed + s) for s in (1, 2, 3)]
        wrong += gate(old, [sim.run(items, 100 * seed + 9)]).decision == "block"
        wrong += gate(old, [sim.run(items, 100 * seed + 9, bug=0.05)]).decision != "block"
    print(f"{wrong} wrong decisions in 120 simulated upgrades")
    assert wrong <= 3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--work", type=Path, default=Path("out/benchmark"))
    args = parser.parse_args()
    if args.quick:
        return simulated()
    import torch
    from prompts import make_prompts

    prompts = make_prompts(PROMPTS)
    args.work.mkdir(parents=True, exist_ok=True)
    for name in ["old-1", "old-2", "old-3", *CANDIDATES]:
        if not (args.work / f"{name}.jsonl").exists():
            start = time.time()
            rows = answers(name, args.model, prompts)
            save(rows, args.work / f"{name}.jsonl")
            right = sum(a.answer == a.label for a in rows) / len(rows)
            print(f"{name:10} {right:.1%} right, {time.time() - start:.0f} s", flush=True)
    old = [load(args.work / f"old-{i}.jsonl") for i in (1, 2, 3)]
    first = old[0].values()
    accuracy = {
        g: sum(a.answer == a.label for a in first if a.group == g) / sum(a.group == g for a in first)
        for g in ("en", "hi")
    }
    result = {
        "old_accuracy": accuracy,
        "model": args.model.split("/")[-1],
        "prompts": PROMPTS,
        "torch": torch.__version__,
        "candidates": {},
    }
    for name, title in CANDIDATES.items():
        new = load(args.work / f"{name}.jsonl")
        v = gate(old, [new])
        gaps = [a.gap for i, a in old[0].items() if new[i].answer != a.answer]
        result["candidates"][name] = {
            "title": title,
            "decision": v.decision,
            "change": v.change,
            "noise": v.noise,
            "beyond_noise": v.beyond_noise,
            "median_gap_of_flips": round(median(gaps), 3) if gaps else None,
            "accuracy_change": v.accuracy_change,
            "got_worse": v.got_worse,
            "got_better": v.got_better,
            "groups": v.groups,
        }
        print(
            f"{title:36}{v.decision:22}{v.change:7.2%} flips, {v.beyond_noise} beyond noise, "
            f"accuracy {v.accuracy_change[0]:+.1%}"
        )
    # How many prompts are needed? Repeat every decision on random parts of the prompts.
    sizes, rng = {}, random.Random(0)
    for n in (100, 200, 400):
        sizes[n] = {}
        for name in CANDIDATES:
            new, blocked = load(args.work / f"{name}.jsonl"), 0
            for _ in range(100):
                ids = rng.sample(list(new), n)
                blocked += gate([{i: r[i] for i in ids} for r in old], [{i: new[i] for i in ids}]).decision == "block"
            sizes[n][name] = blocked / 100
    result["blocked_with_fewer_prompts"] = sizes
    Path(__file__).with_name("results.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(sizes, indent=1))


if __name__ == "__main__":
    main()
