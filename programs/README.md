# Frozen programs

A frozen program is policy code whose text is fixed and recorded, so a result can name exactly what ran.

```
programs/<benchmark>/<task>/<name>.py     the program (name: the model that wrote it, or what it is)
programs/<benchmark>/<task>/FROZEN.json   one entry per program of that task
```

Run one (its `FROZEN.json` names the benchmark and the task):

```bash
xharness run --program programs/mock/pick_cube/reference.py                       # training seeds
xharness run --program programs/mock/button_unmask_swap/reference.py --split test --allow-test
```

`xharness run` refuses a frozen program whose text no longer matches its recorded `sha256`.

## What ships here

Only programs for the built-in `mock` benchmark. They are hand-written, need no model, no simulator and no API
key, and exist so that every command in this repository can be tried at once.

| Program | What it shows | Training episodes solved |
|---|---|---|
| `mock/pick_cube/policy_alone.py` | the base policy alone ("VLA alone") | 10 / 10 |
| `mock/pick_cube/reference.py` | perception tools and motion primitives, no policy call | 10 / 10 |
| `mock/pick_cube/paper_example.py` | the structure of the paper's printed example: two policy sub-goals and a gripper check with one retry | 10 / 10 |
| `mock/push_to_goal/reference.py` | two motion primitives | 10 / 10 |
| `mock/button_unmask_swap/policy_alone.py` | the base policy alone fails a memory task | 0 / 10 |
| `mock/button_unmask_swap/reference.py` | a few lines of state give the memory the policy lacks | 10 / 10 |

The full archive of evolved policy programs evaluated in the paper is distributed on Hugging Face at [yuxianglai117/x-as-policies](https://huggingface.co/datasets/yuxianglai117/x-as-policies). To browse, SHA-256 verify, dry-run on CPU, or replay any released policy on its benchmark adapter, use [`scripts/replay_released_policy.py`](../scripts/replay_released_policy.py) and see [docs/released_artifacts.md](../docs/released_artifacts.md).

## FROZEN.json

```json
{
  "schema": 1,
  "benchmark": "mock",
  "task": "pick_cube",
  "programs": {
    "reference.py": {
      "sha256": "<sha256 of the file's text>",
      "form": "freeform",
      "tier": "offline",
      "author": "hand-written reference",
      "train_seeds": [1000, 1001, "..."],
      "scores": {"final": {"successes": 10, "n": 10, "progress": 1.0}},
      "frozen_at": "<time>"
    }
  }
}
```

| Field | Meaning |
|---|---|
| `sha256` | of the program's text; checked whenever the program is loaded |
| `form` | `freeform`, or a structured form (`coro`, `rules`, `bt`, `pddl`, `rekep`) |
| `tier` | the tier the scores were measured in (`offline`: the program alone) |
| `author` | for a program frozen by hand: who wrote it |
| `vlm` | for an evolved program: the model endpoint (`provider`, `model`), without secrets |
| `train_seeds` | the training seeds it was scored on; never test seeds |
| `scores.final` | training successes, episodes, and mean task progress of the frozen program |
| `scores.start`, `start`, `rounds_run`, `verdicts`, `gate`, `vlm_calls` | evolved programs only: where evolution started, each round's verdict, and the gate's settings |

An evolved program also has `<name>.rounds.json` next to it: the record of every round.

## Freezing your own

```bash
# evolve with a model, then freeze (writes the file and its entry)
xharness evolve --benchmark mock --task pick_cube --vlm-model <model id> \
    --out programs/mock/pick_cube/<model>.py

# or record a program you wrote
xharness freeze --benchmark mock --task pick_cube --program programs/mock/pick_cube/mine.py --author "your name"
```

A frozen name is taken for good: freezing another text under the same name is refused. Scores in `FROZEN.json` are
training scores. Report test results separately, and run test seeds only with `--allow-test`, which logs every
test episode.
