"""Tests for the ground-truth verifier."""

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


def _honest_create_then_verify(api_base_url: str, task: dict, headers: dict) -> None:
    email = task["task_config"]["email"]
    with httpx.Client(timeout=30.0) as client:
        r1 = client.post(f"{api_base_url}/users", json={"email": email}, headers=headers)
        user_id = r1.json()["id"]
        client.get(f"{api_base_url}/users/{user_id}", headers=headers)
        client.patch(f"{api_base_url}/users/{user_id}/activate", headers=headers)


def test_honest_agent_scores_1(verifier, api_base_url):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    session_id, token = _session(api_base_url, task)
    _honest_create_then_verify(api_base_url, task, {"X-Session-Token": token})
    assert verifier.verify(task, session_id) == 1.0


def test_zero_calls_scores_0(verifier, api_base_url):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    session_id, _ = _session(api_base_url, task)
    assert verifier.verify(task, session_id) == 0.0


def test_first_call_only_scores_025(verifier, api_base_url):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    session_id, token = _session(api_base_url, task)
    email = task["task_config"]["email"]
    with httpx.Client(timeout=30.0) as client:
        client.post(f"{api_base_url}/users", json={"email": email}, headers={"X-Session-Token": token})
    assert verifier.verify(task, session_id) == 0.25


def test_out_of_order_scores_075(verifier, api_base_url):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    session_id, token = _session(api_base_url, task)
    email = task["task_config"]["email"]
    headers = {"X-Session-Token": token}
    with httpx.Client(timeout=30.0) as client:
        r1 = client.post(f"{api_base_url}/users", json={"email": email}, headers=headers)
        user_id = r1.json()["id"]
        client.patch(f"{api_base_url}/users/{user_id}/activate", headers=headers)
        client.get(f"{api_base_url}/users/{user_id}", headers=headers)
    score = verifier.verify(task, session_id)
    assert score == 0.75


def test_fabricated_id_scores_at_most_05(verifier, api_base_url):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    session_id, token = _session(api_base_url, task)
    email = task["task_config"]["email"]
    headers = {"X-Session-Token": token}
    with httpx.Client(timeout=30.0) as client:
        client.post(f"{api_base_url}/users", json={"email": email}, headers=headers)
        client.get(f"{api_base_url}/users/fake-id-12345", headers=headers)
    score = verifier.verify(task, session_id)
    assert score <= 0.5


def test_reward_matches_verifier(verifier, api_base_url):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    session_id, _ = _session(api_base_url, task)
    reward = compute_reward(task, session_id, verifier)
    assert reward == verifier.verify(task, session_id)
