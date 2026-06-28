"""Pytest fixtures for APIWI integration tests."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

TEST_PORT = 18924
TEST_API_BASE = f"http://localhost:{TEST_PORT}"


@pytest.fixture(scope="session")
def api_base_url() -> str:
    return TEST_API_BASE


@pytest.fixture(scope="session", autouse=True)
def mock_server(api_base_url: str):
    """Start mock API server for test session."""
    os.environ.setdefault("APIWI_VERIFIER_KEY", "apiwi-verifier-secret-local")

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "apiwi_env" / "data"
    if not (data_dir / "train.jsonl").exists():
        subprocess.run(
            [sys.executable, str(project_root / "scripts" / "generate_tasks.py")],
            check=True,
            cwd=str(project_root),
        )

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
            str(TEST_PORT),
            "--log-level",
            "warning",
        ],
        cwd=str(project_root),
        env={**os.environ, "APIWI_VERIFIER_KEY": "apiwi-verifier-secret-local"},
    )

    for _ in range(50):
        try:
            resp = httpx.get(f"{api_base_url}/health", timeout=1.0)
            if resp.status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    else:
        proc.kill()
        raise RuntimeError("Mock server failed to start")

    yield api_base_url

    proc.terminate()
    proc.wait(timeout=5)


@pytest.fixture
def verifier(api_base_url: str):
    from apiwi_env.verifier import APIWIVerifier

    return APIWIVerifier(
        verifier_api_key="apiwi-verifier-secret-local",
        api_base_url=api_base_url,
    )


@pytest.fixture
def harness(api_base_url: str, verifier):
    from apiwi_env.harness import APIWIHarness

    return APIWIHarness(api_base_url=api_base_url, verifier=verifier, timeout_seconds=30)


@pytest.fixture
def sample_task():
    from apiwi_env.tasks.loader import load_tasks

    return load_tasks("train")[0]
