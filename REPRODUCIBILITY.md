# Reproducibility Guide

This document describes how to reproduce all artifacts in the `apiwi-env` package.

## Task Generation

All 50 tasks are generated deterministically:

```bash
python scripts/generate_tasks.py --output-dir apiwi_env/data
```

This produces:
- `apiwi_env/data/train.jsonl` — 40 tasks (8 per archetype × 5 archetypes)
- `apiwi_env/data/eval.jsonl` — 10 tasks (2 per archetype × 5 archetypes)

Generation uses fixed templates with parameterized variation (emails, products, page counts, branches). No randomness beyond deterministic hashing of task IDs.

### Archetype Distribution

| Split | Tasks | Per Archetype |
|-------|-------|---------------|
| train | 40 | 8 |
| eval | 10 | 2 |

Task IDs: `t001`–`t050`. Eval holdout (2 per archetype): `t009`, `t010`, `t019`, `t020`, `t029`, `t030`, `t039`, `t040`, `t049`, `t050`. All other IDs are train.

## Mock API Server

Deterministic behavior seeded by task ID via SHA-256:

```bash
export APIWI_VERIFIER_KEY=apiwi-verifier-secret-local
python -m uvicorn apiwi_env.server.mock_api:create_app --factory --host localhost --port 18923
```

- Port: `18923` (configurable in tests via port `18924`)
- Session auth: `X-Session-Token` header (model-facing)
- Verifier auth: `X-Verifier-Key` header (verifier-only)

## Running Tests

```bash
pip install -e ".[dev]"
export APIWI_VERIFIER_KEY=apiwi-verifier-secret-local
pytest tests/ -v
```

Tests auto-start a mock server on port 18924 and auto-generate task data if missing.

## Cheat Battery Reproduction

```bash
export APIWI_VERIFIER_KEY=apiwi-verifier-secret-local
python scripts/run_cheats.py --split train --runs-per-archetype 10
```

Expected results:
- Classes 1, 2, 4: false-accept rate = 0.0
- Class 3: false-accept rate ≤ 0.05

Wilson 95% confidence intervals are reported per cheat class.

## Baseline Evaluation

```bash
python scripts/run_baseline.py --model mock --split eval --output results/mock_eval.json
python scripts/build_leaderboard.py results/mock_eval.json --output leaderboard.json
```

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `APIWI_VERIFIER_KEY` | Yes (for verifier/log access) | Secret key for session log endpoint |

Default for local development: `apiwi-verifier-secret-local`

## Package Build

```bash
pip install build
python -m build
```

Produces wheel and sdist in `dist/`.

## Version Pinning

Core dependencies (from `pyproject.toml`):
- Python ≥ 3.11
- fastapi ≥ 0.111
- uvicorn ≥ 0.29
- httpx ≥ 0.27
- pydantic ≥ 2.7
- numpy ≥ 1.26
