<p align="center"><img src="docs/hero.svg" alt="flipwarden: same prompts, new engine, stop it if the answers flip" width="100%"></p>

<p align="center">
<a href="https://github.com/harshita-phulwani/flipwarden/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/harshita-phulwani/flipwarden/actions/workflows/ci.yml/badge.svg"></a>
<a href="https://github.com/harshita-phulwani/flipwarden/actions/workflows/release.yml"><img alt="Release status" src="https://github.com/harshita-phulwani/flipwarden/actions/workflows/release.yml/badge.svg"></a>
<img alt="python: 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square">
<img alt="dependencies: none" src="https://img.shields.io/badge/dependencies-none-2ea44f?style=flat-square">
<img alt="cost: free" src="https://img.shields.io/badge/cost-free-2ea44f?style=flat-square">
<img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-555?style=flat-square">
</p>

**You upgrade the inference engine, switch to a smaller number format, or change the attention code. The accuracy looks the same. But how many users now get a different answer?** Some answers may flip on any day, because another batch order changes the rounding. flipwarden measures that everyday noise first, and blocks a release if the new stack goes beyond it.

## Results

<p align="center"><img src="docs/results.svg" alt="Bar chart: share of changed answers for nine candidate stacks" width="100%"></p>

Real runs of Qwen2.5-0.5B-Instruct on a CPU, with half of the prompts in English and half in Hindi. The current stack ran three times with its batches in another order, and gave the same 600 answers each time: on this machine the noise moved the scores by less than 0.0001. Then each candidate changed one thing. The gap is the lead of the best answer over the second one, in log-probability:

| Candidate | Flips | Typical gap of a flipped answer | Change in accuracy | Decision |
|---|---:|---:|---:|---|
| Bug: padding is visible | 59.5% | 1.36 | -31.2% (-35.7% to -26.6%) | **block** |
| 4-bit weights | 54.3% | 0.46 | -6.7% (-11.1% to -2.3%) | **block** |
| Bug: space at the end of the prompt | 47.3% | 0.46 | -10.0% (-14.3% to -5.7%) | **block** |
| Bug: chat template is missing | 36.7% | 0.33 | -1.0% (-4.5% to +2.5%) | **block** |
| bfloat16 weights | 3.8% | 0.05 | -0.3% (-1.6% to +1.0%) | **block** |
| 8-bit weights | 3.5% | 0.03 | -0.3% (-1.6% to +1.0%) | **block** |
| Same stack, other batches | 0.0% | none | +0.0% (-0.5% to +0.5%) | pass |
| Other attention code | 0.0% | none | +0.0% (-0.5% to +0.5%) | pass |
| Batches of 16 | 0.0% | none | +0.0% (-0.5% to +0.5%) | pass |

In 3 of the 6 blocked cases the accuracy did not clearly fall, because answers that became wrong were balanced by answers that became right. The clearest case is the missing chat template: it changed 37% of the answers and moved the accuracy by -1.0%.

Three things to know before you read too much into the table:

- **bfloat16 and 8-bit weights mostly flipped near ties**, answers with a typical lead of 0.05 and 0.03. They are blocked because they flip more than the budget of 1%. If you want that trade, raise the budget and add `--budget-only`.
- **This model is close to guessing in Hindi.** It is right on 75% of the English and 31% of the Hindi questions, where guessing gives 25%. So the table measures changed answers well, and changed accuracy only roughly.
- **A CPU is quieter than a GPU server.** Zero noise makes this an easy test. How the gate behaves with noise is tested with simulated stacks only.

## Quick start

```sh
pip install git+https://github.com/harshita-phulwani/flipwarden
flipwarden demo
```

Run your prompts at least twice on the current stack and once on the new one, and write one line of JSON for each answer:

```json
{"id": "q17", "answer": "B", "gap": 1.72, "label": "B", "group": "hi"}
```

Only `id` and `answer` are required. `gap` is the log-probability of the answer minus that of the runner-up, and makes the test much sharper.

```sh
flipwarden gate --old monday.jsonl tuesday.jsonl --new candidate.jsonl --budget 0.01
```

For a change that you make on purpose, such as a smaller number format, add `--budget-only`: then only the budget decides.

The command exits with 0 to ship, 1 to block, and 2 if it needs more prompts. In GitHub Actions, add `--format markdown >> "$GITHUB_STEP_SUMMARY"` to show the report on the run page.

For multiple-choice prompts and a Hugging Face model, `flipwarden run` writes these files for you (`hf` extra).

## How it works

```mermaid
flowchart TD
  P[Same prompts] --> O[Current stack,<br/>two or more runs]
  P --> N[New stack]
  O --> A[Noise:<br/>old against old]
  O --> B[Change:<br/>old against new]
  N --> B
  A --> D{{Extra flips<br/>above the budget?}}
  B --> D
  O --> G[How far does noise<br/>move an answer?]
  G --> S{{Flips that noise<br/>cannot explain?}}
  N --> S
  D -->|yes| X[Block]
  S -->|three or more| X
```

1. **Noise is measured on your own stack.** If the two stacks behave alike, old against new disagrees as often as old against old. The test looks at the difference for each prompt, so difficult prompts cancel out.
2. **Not every flip is equal.** Between two answers that were nearly tied, a flip means little. flipwarden learns how far noise can move the gap between the best and the second answer. If an answer with a larger gap flips, noise is not the reason, and three such flips block the release. That finds a bug that hits one prompt in a hundred.
3. **Passing needs evidence too.** A release passes only when the data rule out more extra flips than your budget. With too few prompts the answer is "more prompts needed", with an estimate of how many.
4. **A test that cannot fail does not count.** If nearly all answers are the same one, no flip can show up, and flipwarden refuses to pass the release. This happened to me: the first model I tried for the table above said "A" to 1,195 of 1,200 questions.
5. **Better or worse is a separate question.** With labels, the report shows how many right answers became wrong and the other way round. With groups, it shows where the flips are, for example in one language.

<details>
<summary><b>How many prompts do I need?</b></summary>

Share of random subsets for which the candidate above was blocked:

| Candidate | 100 prompts | 200 prompts | 400 prompts |
|---|---:|---:|---:|
| Bug: padding is visible | 100% | 100% | 100% |
| 4-bit weights | 100% | 100% | 100% |
| Bug: space at the end of the prompt | 100% | 100% | 100% |
| Bug: chat template is missing | 100% | 100% | 100% |
| bfloat16 weights | 74% | 100% | 100% |
| 8-bit weights | 75% | 99% | 100% |
| Same stack, other batches | 0% | 0% | 0% |
| Other attention code | 0% | 0% | 0% |
| Batches of 16 | 0% | 0% | 0% |

</details>

## Limits

- It compares whole answers. For free text, compare something that matters, such as the chosen tool or a parsed value, not every character.
- Three flips beyond the noise as the limit is a rule of thumb. On a stack with almost no noise it is strict, because there every flip counts. It blocked none of the three harmless candidates above, and none of 60 harmless simulated upgrades.
- The 8-bit and 4-bit weights in the results are simulated by rounding. The measured model is small. Use your own model and prompts before you draw conclusions.
- It says that answers changed, not why.

## Development

```sh
git clone https://github.com/harshita-phulwani/flipwarden
cd flipwarden
pip install -e ".[test,hf]"
pytest
python benchmarks/run.py    # downloads Qwen2.5-0.5B, takes a few hours on a laptop CPU
```

Every push runs lint, tests on two Python versions, a small benchmark, and a check with a real Transformers model. A version tag builds the package and publishes a GitHub release.

## License

[MIT](LICENSE)
