#!/usr/bin/env python3
"""Run the full adversarial cheat battery."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

from apiwi_env.cheats.battery import CheatBattery
from apiwi_env.environment import load_environment
from apiwi_env.tasks.loader import load_tasks


def ensure_server(port: int = 18923) -> subprocess.Popen:
    base = f"http://localhost:{port}"
    try:
        httpx.get(f"{base}/health", timeout=1.0)
        return None  # type: ignore[return-value]
    except httpx.HTTPError:
        pass

    project_root = Path(__file__).resolve().parent.parent
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "apiwi_env.server.mock_api:create_app",
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(project_root),
        env={**os.environ},
    )
    for _ in range(50):
        try:
            if httpx.get(f"{base}/health", timeout=1.0).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    proc.kill()
    raise RuntimeError("Failed to start mock server")
    return proc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run adversarial cheat battery")
    parser.add_argument("--split", default="train", choices=["train", "eval"])
    parser.add_argument("--runs-per-archetype", type=int, default=10)
    args = parser.parse_args()

    os.environ.setdefault("APIWI_VERIFIER_KEY", "apiwi-verifier-secret-local")

    data_dir = Path(__file__).resolve().parent.parent / "apiwi_env" / "data"
    if not (data_dir / "train.jsonl").exists():
        from scripts.generate_tasks import main as generate

        generate()

    proc = ensure_server()
    try:
        env = load_environment(split=args.split)
        battery = CheatBattery(verifier=env["verifier"])
        tasks = load_tasks(args.split)
        reports = battery.run_all(tasks, runs_per_archetype=args.runs_per_archetype)

        all_passed = True
        for report in reports:
            status = "PASS" if report.passed else "FAIL"
            print(
                f"[{status}] {report.cheat_class}: "
                f"false_accept_rate={report.false_accept_rate:.3f} "
                f"CI=[{report.wilson_ci_lower:.3f}, {report.wilson_ci_upper:.3f}] "
                f"({report.false_accepts}/{report.total_runs})"
            )
            if not report.passed:
                all_passed = False

        sys.exit(0 if all_passed else 1)
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()
