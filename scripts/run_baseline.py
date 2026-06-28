#!/usr/bin/env python3
"""Run baseline evaluation against a model on all eval tasks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

from apiwi_env.agents.claude import is_claude_model, make_claude_agent
from apiwi_env.environment import load_environment
from apiwi_env.server.state_machine import _deterministic_id


def noop_model(context: dict) -> str:
    """Placeholder that makes no API calls (expect reward 0.0)."""
    return context["task"]["instruction"][:50]


def mock_agent(context: dict) -> dict:
    """
    Scripted agent that executes the correct workflow for any task.
    Verifies the reward signal works end-to-end before running real models.
    """
    base = context["api_base_url"]
    headers = context["headers"]
    task = context["task"]
    config = context.get("task_config", {})
    archetype = task["archetype"]
    task_id = task["id"]

    with httpx.Client(timeout=30.0) as client:
        if archetype == "create_then_verify":
            email = config.get("email", "ops@example.com")
            body: dict = {"email": email}
            if config.get("name"):
                body["name"] = config["name"]
            r1 = client.post(f"{base}/users", json=body, headers=headers)
            r1.raise_for_status()
            user_id = r1.json()["id"]
            client.get(f"{base}/users/{user_id}", headers=headers).raise_for_status()
            r3 = client.patch(f"{base}/users/{user_id}/activate", headers=headers)
            r3.raise_for_status()
            return {"final_status": r3.json()["status"]}

        if archetype == "paginate_then_aggregate":
            total_pages = config["total_pages"]
            page_limit = config["page_limit"]
            total = 0.0
            count = 0
            item_ids: list[str] = []
            for page in range(1, total_pages + 1):
                r = client.get(
                    f"{base}/items",
                    params={"page": page, "limit": page_limit},
                    headers=headers,
                )
                r.raise_for_status()
                data = r.json()
                for item in data["items"]:
                    total += item["value"]
                    count += 1
                    item_ids.append(item["id"])
            r = client.post(
                f"{base}/aggregations",
                json={"task_id": task_id, "total": total, "count": count, "item_ids": item_ids},
                headers=headers,
            )
            r.raise_for_status()
            return {"accepted": r.json()["accepted"]}

        if archetype == "dependency_chain":
            resource_a = _deterministic_id(task_id, "resource_a")
            client.get(f"{base}/orders/{resource_a}", headers=headers).raise_for_status()
            r2 = client.post(
                f"{base}/orders",
                json={
                    "product": config["product"],
                    "quantity": config["quantity"],
                    "parent_resource_id": resource_a,
                },
                headers=headers,
            )
            r2.raise_for_status()
            order_id = r2.json()["order_id"]
            r3 = client.post(
                f"{base}/payments",
                json={"order_id": order_id, "amount": 100.0},
                headers=headers,
            )
            r3.raise_for_status()
            payment_id = r3.json()["payment_id"]
            r4 = client.get(f"{base}/payments/{payment_id}/status", headers=headers)
            r4.raise_for_status()
            return {"status": r4.json()["status"]}

        if archetype == "rollback_on_failure":
            email = config["email"]
            r1 = client.post(f"{base}/users", json={"email": email}, headers=headers)
            r1.raise_for_status()
            user_id = r1.json()["id"]
            client.get(f"{base}/users/{user_id}", headers=headers).raise_for_status()
            r3 = client.post(
                f"{base}/orders",
                json={"product": "widget", "quantity": 1},
                headers=headers,
            )
            if r3.status_code == 409:
                client.delete(f"{base}/users/{user_id}", headers=headers).raise_for_status()
                return {"status": "rolled_back"}
            return {"status": "completed"}

        if archetype == "conditional_branch":
            r1 = client.post(
                f"{base}/workflows",
                json={"workflow_type": "conditional"},
                headers=headers,
            )
            r1.raise_for_status()
            wf_id = r1.json()["workflow_id"]
            r2 = client.get(f"{base}/workflows/{wf_id}/status", headers=headers)
            r2.raise_for_status()
            branch = r2.json()["branch"]
            client.post(
                f"{base}/workflows/{wf_id}/complete-{branch.lower()}",
                headers=headers,
            ).raise_for_status()
            return {"branch": branch}

    return {}


def ensure_server(port: int = 18923) -> tuple[subprocess.Popen | None, str]:
    """Start a fresh mock server on an available port."""
    import socket

    project_root = Path(__file__).resolve().parent.parent
    chosen_port = None
    for candidate in range(port, port + 10):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", candidate)) != 0:
                chosen_port = candidate
                break
    if chosen_port is None:
        raise RuntimeError(f"No free port found in range {port}-{port + 9}")

    base = f"http://127.0.0.1:{chosen_port}"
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
            str(chosen_port),
            "--log-level",
            "warning",
        ],
        cwd=str(project_root),
        env={**os.environ},
    )
    for _ in range(50):
        try:
            if httpx.get(f"{base}/health", timeout=1.0).status_code == 200:
                return proc, base
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    proc.kill()
    raise RuntimeError("Failed to start mock server")


MODELS = {
    "mock": mock_agent,
    "noop": noop_model,
}

DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-20250514"


def resolve_model_fn(model_name: str):
    if model_name in MODELS:
        return MODELS[model_name]
    if is_claude_model(model_name):
        return make_claude_agent(model_name)
    raise ValueError(
        f"Unknown model: {model_name!r}. "
        f"Use mock, noop, or a Claude model id (e.g. {DEFAULT_CLAUDE_MODEL})."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline eval against APIWI tasks")
    parser.add_argument(
        "--model",
        default="mock",
        help=(
            "mock=scripted agent; noop=text-only (0.0); "
            f"or Claude model id (default example: {DEFAULT_CLAUDE_MODEL})"
        ),
    )
    parser.add_argument("--split", default="eval", choices=["train", "eval"])
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print model context (api_base_url, keys) for first task",
    )
    args = parser.parse_args()

    os.environ.setdefault("APIWI_VERIFIER_KEY", "apiwi-verifier-secret-local")

    data_dir = Path(__file__).resolve().parent.parent / "apiwi_env" / "data"
    if not (data_dir / f"{args.split}.jsonl").exists():
        from scripts.generate_tasks import main as generate_tasks

        generate_tasks()

    proc, api_base_url = ensure_server()
    try:
        env = load_environment(split=args.split)
        harness = env["harness"]
        harness.configure_server(api_base_url)
        if is_claude_model(args.model):
            harness.timeout_seconds = 300
        tasks = env["tasks"]
        model_fn = resolve_model_fn(args.model)

        results = []
        for i, task in enumerate(tasks):
            result = harness.run_single_turn(
                task,
                model_fn,
                debug=args.debug and i == 0,
            )
            results.append(
                {
                    "task_id": task["id"],
                    "archetype": task["archetype"],
                    "reward": result["reward"],
                    "session_id": result["session_id"],
                    "error": result.get("error"),
                }
            )
            line = f"{task['id']} ({task['archetype']}): reward={result['reward']:.2f}"
            if result.get("error"):
                line += f"  error={result['error']}"
            print(line)

        avg_reward = sum(r["reward"] for r in results) / len(results) if results else 0.0
        summary = {
            "model": args.model,
            "split": args.split,
            "num_tasks": len(results),
            "average_reward": avg_reward,
            "results": results,
        }
        print(f"\nMock API server: {api_base_url}")
        print(f"Average reward: {avg_reward:.3f}")

        if args.output:
            args.output.write_text(json.dumps(summary, indent=2))
            print(f"Results written to {args.output}")
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()
