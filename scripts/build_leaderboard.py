#!/usr/bin/env python3
"""Compute leaderboard with Wilson confidence intervals."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apiwi_env.cheats.battery import wilson_ci


def compute_stats(rewards: list[float]) -> dict:
    n = len(rewards)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci_lower": 0.0, "ci_upper": 0.0, "n": 0}

    mean = sum(rewards) / n
    variance = sum((r - mean) ** 2 for r in rewards) / n if n > 1 else 0.0
    std = math.sqrt(variance)

    successes = sum(1 for r in rewards if r >= 1.0)
    ci_lower, ci_upper = wilson_ci(successes, n)

    return {
        "mean": mean,
        "std": std,
        "success_rate": successes / n,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n": n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leaderboard from baseline results")
    parser.add_argument("results", type=Path, nargs="+", help="Baseline result JSON files")
    parser.add_argument("--output", type=Path, default=Path("leaderboard.json"))
    args = parser.parse_args()

    entries = []
    for path in args.results:
        data = json.loads(path.read_text())
        rewards = [r["reward"] for r in data.get("results", [])]
        stats = compute_stats(rewards)
        entries.append(
            {
                "model": data.get("model", path.stem),
                "split": data.get("split", "eval"),
                **stats,
            }
        )

    entries.sort(key=lambda e: e["mean"], reverse=True)
    leaderboard = {"entries": entries}

    args.output.write_text(json.dumps(leaderboard, indent=2))
    print(f"Leaderboard written to {args.output}")
    for entry in entries:
        print(
            f"{entry['model']}: mean={entry['mean']:.3f} "
            f"success_rate={entry['success_rate']:.3f} "
            f"CI=[{entry['ci_lower']:.3f}, {entry['ci_upper']:.3f}] (n={entry['n']})"
        )


if __name__ == "__main__":
    main()
