from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from . import sim
from .answers import load, save
from .gate import MORE, PASS, gate
from .report import markdown, text


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="flipwarden", description="Tell a harmful inference change from noise.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="three simulated upgrades")
    g = sub.add_parser("gate", help="exit with 0 to ship, 1 to block, 2 if more prompts are needed")
    g.add_argument("--old", nargs="+", required=True, help="two or more answer files of the current stack")
    g.add_argument("--new", nargs="+", required=True, help="one or more answer files of the candidate")
    g.add_argument("--budget", type=float, default=0.01, help="extra flips that you accept, 0.01 is one in a hundred")
    g.add_argument("--confidence", type=float, default=0.95)
    g.add_argument("--budget-only", action="store_true", help="for a change made on purpose: only the budget decides")
    g.add_argument("--format", choices=("text", "markdown", "json"), default="text")
    r = sub.add_parser("run", help="answer multiple-choice prompts with a Hugging Face model")
    r.add_argument("model")
    r.add_argument("prompts", help='JSON lines such as {"id": "q1", "prompt": "...", "choices": [" A", " B"]}')
    r.add_argument("out")
    r.add_argument("--dtype", default="float32")
    r.add_argument("--attention", default="sdpa")
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--order", type=int, default=0, help="seed for the order of the prompts")
    args = parser.parse_args(argv)

    if args.command == "demo":
        items = sim.prompts(1500)
        old = [sim.run(items, s) for s in (1, 2, 3)]
        for title, options in (
            ("Same stack, new machine", {}),
            ("New number format", {"shift": 0.35}),
            ("Bug that hits 1 in 100 prompts", {"bug": 0.01}),
        ):
            print(f"== {title}\n{text(gate(old, [sim.run(items, 9, **options)]))}\n")
        return 0
    if args.command == "run":
        from .hf import Runner, load_prompts

        answers = Runner(args.model, args.dtype, args.attention).answer(
            load_prompts(args.prompts), args.batch, args.order
        )
        save(answers, args.out)
        print(f"{len(answers)} answers written to {args.out}")
        return 0
    v = gate([load(p) for p in args.old], [load(p) for p in args.new], args.budget, args.confidence, args.budget_only)
    print(
        json.dumps(asdict(v), indent=1)
        if args.format == "json"
        else markdown(v)
        if args.format == "markdown"
        else text(v)
    )
    return 0 if v.decision == PASS else 2 if v.decision == MORE else 1


if __name__ == "__main__":
    raise SystemExit(main())
