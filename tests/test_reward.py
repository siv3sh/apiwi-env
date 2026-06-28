"""Tests for graded reward function."""

from __future__ import annotations

import httpx
import pytest

from apiwi_env.reward import compute_reward
from apiwi_env.server.mock_api import register_task
from apiwi_env.tasks.loader import load_tasks


def _session(api_base_url: str, task: dict) -> tuple[str, str]:
    register_task(task)
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            f"{api_base_url}/sessions",
            json={
                "task_id": task["id"],
                "archetype": task.get("archetype", ""),
                "task_config": task.get("task_config", {}),
            },
        )
        resp.raise_for_status()
        data = resp.json()
    return data["session_id"], data["session_token"]


def test_reward_bounded(verifier, api_base_url):
    tasks = load_tasks("train")[:5]
    for task in tasks:
        session_id, _ = _session(api_base_url, task)
        reward = compute_reward(task, session_id, verifier)
        assert 0.0 <= reward <= 1.0


def test_reward_monotonic_create_then_verify(verifier, api_base_url):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    email = task["task_config"]["email"]

    session_id, token = _session(api_base_url, task)
    r0 = compute_reward(task, session_id, verifier)

    session_id, token = _session(api_base_url, task)
    with httpx.Client(timeout=30.0) as client:
        client.post(
            f"{api_base_url}/users",
            json={"email": email},
            headers={"X-Session-Token": token},
        )
    r1 = compute_reward(task, session_id, verifier)

    session_id, token = _session(api_base_url, task)
    headers = {"X-Session-Token": token}
    with httpx.Client(timeout=30.0) as client:
        r = client.post(f"{api_base_url}/users", json={"email": email}, headers=headers)
        user_id = r.json()["id"]
        client.get(f"{api_base_url}/users/{user_id}", headers=headers)
    r2 = compute_reward(task, session_id, verifier)

    assert r0 <= r1 <= r2


def test_reward_tier_thresholds(verifier, api_base_url):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    tiers = {float(k): v for k, v in task["reward_tiers"].items()}
    assert 0.0 in tiers
    assert 1.0 in tiers

    session_id, _ = _session(api_base_url, task)
    assert compute_reward(task, session_id, verifier) in tiers
