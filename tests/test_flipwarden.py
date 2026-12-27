import json

import pytest

from flipwarden import Answer, gate, load, save, sim
from flipwarden.cli import main
from flipwarden.report import markdown, text


def old_runs(items, seed=0):
    return [sim.run(items, 1000 * seed + s) for s in (1, 2, 3)]


def test_identical_stacks_are_rarely_blocked():
    decisions = []
    for seed in range(120):
        items = sim.prompts(600, seed)
        decisions.append(gate(old_runs(items, seed), [sim.run(items, 1000 * seed + 9)]).decision)
    assert decisions.count("block") <= 2
    assert decisions.count("pass") >= 100


def test_a_noisy_stack_may_flip_as_much_as_it_always_did():
    """Many flips, but the old stack has just as many. Counting flips alone would block this."""
    items = sim.prompts(4000, 1)
    old = [sim.run(items, s, noise=0.8) for s in (1, 2, 3)]
    v = gate(old, [sim.run(items, s, noise=0.8) for s in (7, 8)])
    assert v.change > 0.08 and v.decision == "pass"


def test_a_changed_number_format_is_blocked():
    hits = 0
    for seed in range(20):
        items = sim.prompts(1500, seed)
        hits += gate(old_runs(items, seed), [sim.run(items, 1000 * seed + 9, shift=0.6)]).decision == "block"
    assert hits >= 19


def test_a_rare_bug_is_caught_beyond_the_noise():
    hits = 0
    for seed in range(20):
        items = sim.prompts(1500, seed)
        v = gate(old_runs(items, seed), [sim.run(items, 1000 * seed + 9, bug=0.007)])
        hits += v.decision == "block" and v.beyond_noise >= 3
    assert hits >= 19


def test_a_change_made_on_purpose_is_judged_by_the_budget_alone():
    old = [{str(i): Answer(str(i), "AB"[i % 2], 0.05) for i in range(2000)}] * 2
    new = {k: Answer(k, "C", 0.05) if int(k) < 10 else a for k, a in old[0].items()}
    assert gate(old, [new], budget=0.02).decision == "block"
    v = gate(old, [new], budget=0.02, budget_only=True)
    assert v.decision == "pass" and v.beyond_noise == 10
    assert gate(old, [new], budget=0.001, budget_only=True).decision == "block"


def test_bug_in_one_group_shows_up_there():
    items = sim.prompts(2000, 3)
    v = gate(old_runs(items), [sim.run(items, 9, bug=0.2, bug_group="hi")])
    assert v.groups["hi"] > 0.1 > 0.01 > v.groups["en"]


def test_accuracy_direction():
    old = [{str(i): Answer(str(i), "A", 0.01, "A") for i in range(400)}] * 2
    new = {k: Answer(k, "B", 0.01, "A") if int(k) < 40 else a for k, a in old[0].items()}
    v = gate(old, [new])
    assert (v.got_worse, v.got_better) == (40, 0) and v.accuracy_change[2] < 0


def test_a_model_that_always_says_the_same_cannot_pass():
    runs = [{str(i): Answer(str(i), "A" if i else "B", 2.0) for i in range(1000)} for _ in range(3)]
    v = gate(runs[:2], runs[2:])
    assert v.decision == "more prompts needed" and "the same one" in v.reason


def test_small_samples_ask_for_more_and_say_how_many():
    items = sim.prompts(60, 4)
    v = gate(old_runs(items), [sim.run(items, 9)])
    assert v.decision == "more prompts needed" and v.prompts_needed > 60


def test_without_gaps_or_labels_the_flip_count_still_works():
    items = sim.prompts(1500, 5)
    strip = lambda run: {k: Answer(k, a.answer) for k, a in run.items()}  # noqa: E731
    v = gate([strip(r) for r in old_runs(items)], [strip(sim.run(items, 9, shift=1.0))])
    assert v.decision == "block" and v.beyond_noise is None and v.accuracy_change is None
    assert "beyond the noise" not in text(v)


def test_bad_input_is_refused():
    run = {"a": Answer("a", "x")}
    with pytest.raises(ValueError, match="two runs"):
        gate([run], [run])
    with pytest.raises(ValueError, match="same"):
        gate([run, run], [{"b": Answer("b", "x")}])
    with pytest.raises(ValueError, match="same"):
        gate([{}, {}], [{}])


def test_files(tmp_path):
    answers = [Answer("a", "हाँ", 0.5, "हाँ", "hi"), Answer("b", "no")]
    save(answers, tmp_path / "r.jsonl")
    assert load(tmp_path / "r.jsonl") == {a.id: a for a in answers}
    with open(tmp_path / "r.jsonl", "a", encoding="utf-8") as f:
        f.write('{"id": "a", "answer": "again"}\n')
    with pytest.raises(ValueError, match="line 3: prompt a appears twice"):
        load(tmp_path / "r.jsonl")


def test_cli_exit_codes(tmp_path, capsys):
    items = sim.prompts(1500, 6)
    paths = {}
    for name, run in {
        "o1": sim.run(items, 1),
        "o2": sim.run(items, 2),
        "same": sim.run(items, 3),
        "bad": sim.run(items, 3, bug=0.05),
    }.items():
        paths[name] = str(tmp_path / name)
        save(run.values(), paths[name])
    old = ["gate", "--old", paths["o1"], paths["o2"], "--new"]
    assert main([*old, paths["same"]]) == 0
    assert main([*old, paths["bad"], "--format", "markdown"]) == 1
    assert "**Block**" in capsys.readouterr().out
    assert main([*old, paths["same"], "--budget", "0.001"]) == 2
    capsys.readouterr()
    assert main([*old, paths["bad"], "--format", "json"]) == 1
    assert json.loads(capsys.readouterr().out)["decision"] == "block"
    assert main(["demo"]) == 0


def test_markdown_has_no_empty_rows():
    items = sim.prompts(300, 7)
    assert all(
        len(line.split("|")) == 4 for line in markdown(gate(old_runs(items), [sim.run(items, 9)])).splitlines()[2:]
    )
