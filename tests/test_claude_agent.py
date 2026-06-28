"""Tests for Claude agent HTTP execution (no live Anthropic API)."""

from __future__ import annotations

import subprocess
import sys
import time

import httpx
import pytest

from apiwi_env.agents.claude import CALL_API_TOOL, execute_call_api, is_claude_model
from apiwi_env.server.mock_api import register_task
from apiwi_env.tasks.loader import load_tasks


@pytest.fixture(scope="module")
def live_api():
    """Module-scoped server for call_api execution tests."""
    import socket

    port = 18928
    for candidate in range(18928, 18935):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", candidate)) != 0:
                port = candidate
                break

    project_root = __import__("pathlib").Path(__file__).resolve().parent.parent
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
            "error",
        ],
        cwd=str(project_root),
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            if httpx.get(f"{base}/health", timeout=1.0).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    yield base
    proc.terminate()
    proc.wait(timeout=5)


def test_call_api_tool_schema():
    assert CALL_API_TOOL["name"] == "call_api"
    assert "method" in CALL_API_TOOL["input_schema"]["properties"]
    assert "path" in CALL_API_TOOL["input_schema"]["properties"]
    assert "body" in CALL_API_TOOL["input_schema"]["properties"]


def test_is_claude_model():
    assert is_claude_model("claude-sonnet-4-20250514")
    assert not is_claude_model("mock")


def test_execute_call_api_creates_user(live_api):
    task = next(t for t in load_tasks("eval") if t["archetype"] == "create_then_verify")
    register_task(task)
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            f"{live_api}/sessions",
            json={
                "task_id": task["id"],
                "archetype": task["archetype"],
                "task_config": task.get("task_config", {}),
            },
        )
        data = resp.json()
    headers = {"X-Session-Token": data["session_token"]}
    email = task["task_config"]["email"]
    result = execute_call_api(
        live_api,
        headers,
        method="POST",
        path="/users",
        body={"email": email},
    )
    assert result["status_code"] == 200
    assert result["body"]["status"] == "pending"
