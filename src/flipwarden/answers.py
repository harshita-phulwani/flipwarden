"""One line of JSON per prompt: {"id": "q1", "answer": "B", "gap": 1.7, "label": "B", "group": "hi"}"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Answer:
    id: str
    answer: str
    gap: float | None = None  # log-probability of the best answer minus the second best
    label: str | None = None
    group: str = ""


Run = dict[str, Answer]


def load(path: str | Path) -> Run:
    run: Run = {}
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            a = Answer(**{k: row[k] for k in Answer.__dataclass_fields__ if k in row})
            if a.id in run:
                raise ValueError(f"{path} line {number}: prompt {a.id} appears twice")
            run[a.id] = a
    return run


def save(answers: Iterable[Answer], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for a in answers:
            f.write(json.dumps({k: v for k, v in asdict(a).items() if v not in (None, "")}, ensure_ascii=False) + "\n")
