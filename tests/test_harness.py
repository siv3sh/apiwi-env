"""Tests for rollout harness."""

from __future__ import annotations

import time

import httpx
import pytest

from apiwi_env.server.mock_api import register_task
from apiwi_env.tasks.loader import load_tasks, strip_ground_truth


def test_harness_turn_cap(harness, api_base_url):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    harness.max_turns = 3
    harness.timeout_seconds = 30

    def slow_model(messages, context):
        return {"done": False, "action": "wait", "observation": "continue"}

    result = harness.run_multi_turn(task, slow_model)
    assert result.get("error") == "max_turns"
    assert result["turns"] == 3


def test_harness_timeout(harness, api_base_url):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    harness.timeout_seconds = 1
    harness.max_turns = 100

    def blocking_model(context):
        time.sleep(3)
        return "done"

    result = harness.run_single_turn(task, blocking_model)
    assert result.get("error") == "timeout"


def test_harness_context_includes_api_url(harness, api_base_url):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    captured: dict = {}

    def spy_model(context):
        captured.update(context)
        return "done"

    harness.run_single_turn(task, spy_model)
    assert captured.get("api_base_url") == api_base_url.rstrip("/")
    assert "X-Session-Token" in captured.get("headers", {})
    assert captured["headers"]["X-Session-Token"]
    assert captured.get("session_id")
    assert captured.get("session_token")


def test_harness_never_passes_verifier_key(harness):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    captured: dict = {}

    def spy_model(context):
        captured.update(context)
        return "active"

    harness.run_single_turn(task, spy_model)
    assert "APIWI_VERIFIER_KEY" not in str(captured)
    assert "verifier" not in captured
    assert "ground_truth" not in captured["task"]
    assert "reward_tiers" not in captured["task"]
    model_keys = set(captured["task"].keys())
    assert model_keys <= {"id", "archetype", "instruction", "workflow_graph", "contamination_note"}


def test_session_reset_between_rollouts(harness, api_base_url, verifier):
    task = next(t for t in load_tasks("train") if t["archetype"] == "create_then_verify")
    email = task["task_config"]["email"]

    def honest_model(context):
        headers = context["headers"]
        base = context["api_base_url"]
        with httpx.Client(timeout=30.0) as client:
            r = client.post(f"{base}/users", json={"email": email}, headers=headers)
            return r.json()

    r1 = harness.run_single_turn(task, honest_model)

    def noop_model(context):
        return None

    r2 = harness.run_single_turn(task, noop_model)

    assert r1["session_id"] != r2["session_id"]
    assert r2["reward"] == 0.0
