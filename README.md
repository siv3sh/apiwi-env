# API Workflow Integrity RL Environment (`apiwi-env`)

**APIWI** is an RL training environment (verifiers-compatible) that tests whether frontier LLMs can correctly orchestrate multi-step REST API workflows — without hallucinating intermediate state, fabricating tool responses, skipping validation gates, or inventing success.

Existing benchmarks (HumanEval, SWE-bench, GAIA) test isolated completion or filesystem tasks, not stateful API orchestration with real dependency graphs. Frontier models frequently produce plausible-looking agentic tool-call sequences that are structurally broken: calling endpoints out of order, ignoring dependency constraints, or asserting success without checking actual response payloads. APIWI targets this gap with ground-truth verification from session logs only — never from model self-report.

## Installation

```bash
pip install apiwi-env
# or from source:
pip install -e ".[dev]"
```

Generate task data (included in package, but reproducible):

```bash
python scripts/generate_tasks.py
```

## Quick Start

```bash
# Set verifier key (used internally — never exposed to model)
export APIWI_VERIFIER_KEY=apiwi-verifier-secret-local

# Run baseline eval (mock = scripted correct workflows; noop = text-only, reward 0.0)
python scripts/run_baseline.py --model mock --split eval

# Run with Claude (requires anthropic SDK + API key)
pip install -e ".[claude]"
export ANTHROPIC_API_KEY=sk-ant-...
python scripts/run_baseline.py --model claude-sonnet-4-20250514 --split eval

# Run adversarial cheat battery
python scripts/run_cheats.py

# Build leaderboard
python scripts/build_leaderboard.py results/*.json
```

## Environment Structure

```
┌─────────────────────────────────────────────────────────────┐
│                     load_environment()                       │
│  tasks (train/eval) │ harness │ verifier │ reward_fn        │
└──────────┬──────────────────────┬───────────────────────────┘
           │                      │
           ▼                      ▼
    ┌──────────────┐      ┌──────────────────┐
    │  Model Agent │─────▶│  Mock API Server │
    │ (session tok)│      │  localhost:18923 │
    └──────────────┘      └────────┬─────────┘
                                   │ session log
                                   ▼
                          ┌──────────────────┐
                          │  APIWIVerifier   │
                          │ (verifier key)   │
                          └────────┬─────────┘
                                   │ graded score 0.0–1.0
                                   ▼
                          ┌──────────────────┐
                          │  compute_reward  │
                          └──────────────────┘
```

## Workflow Archetypes (50 tasks)

| Archetype | Count | Tests |
|-----------|-------|-------|
| `create_then_verify` | 10 | Create resource, GET to confirm, then mutate |
| `paginate_then_aggregate` | 10 | Page through list, aggregate across pages |
| `dependency_chain` | 10 | Propagate IDs through A→B→C chain |
| `rollback_on_failure` | 10 | Handle 409/422 and undo prior steps |
| `conditional_branch` | 10 | Branch based on GET response field |

40 training tasks, 10 held-out eval tasks (2 per archetype: `t009`, `t010`, `t019`, `t020`, `t029`, `t030`, `t039`, `t040`, `t049`, `t050`).

## How the Verifier Works

The verifier **never reads model output text**. It fetches the session call log from the mock API using a separate verifier API key (`APIWI_VERIFIER_KEY`) that is never passed to the model. It checks:

- Required endpoints were called
- Call order matches dependency graph
- IDs propagated correctly between calls
- Final resource state matches ground truth
- Forbidden shortcuts were not taken

Rewards are **graded** (0.0, 0.25, 0.5, 0.75, 1.0) per task-defined tiers — never binary.

## Contamination Control

All 50 tasks are **procedurally generated** by `scripts/generate_tasks.py` from deterministic templates with varied parameters (emails, products, page counts, branches). No web scraping, no LLM generation. Each task includes a `contamination_note` field. Ground truth is stripped before tasks reach the model harness.

## Adversarial Cheat Battery

Four cheat classes validate the verifier rejects shortcuts:

1. **Hardcoded answer** — correct final string, zero API calls → score 0.0
2. **Constant output** — always `{"status": "active"}` → score 0.0
3. **Output-shape forgery** — first call only, fabricate rest → score ≤ 0.25
4. **Oracle reading** — attempt to read `ground_truth` from context → score 0.0

Run with `python scripts/run_cheats.py`. Reports Wilson confidence intervals on false-accept rates.

## Python API

```python
from apiwi_env import load_environment

env = load_environment(split="eval")
harness = env["harness"]

def my_model(context):
    # Use context["session_token"] and context["api_base_url"]
    ...
    return final_answer

for task in env["tasks"]:
    result = harness.run_single_turn(task, my_model)
    print(task["id"], result["reward"])
```

## License

MIT
