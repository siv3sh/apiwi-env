"""Single-turn and multi-turn harness for APIWI rollouts."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable

import httpx

from apiwi_env.reward import compute_reward
from apiwi_env.server.mock_api import register_task
from apiwi_env.tasks.loader import strip_ground_truth
from apiwi_env.verifier import APIWIVerifier, DEFAULT_API_BASE

ModelFn = Callable[[dict[str, Any]], Any]
MultiTurnModelFn = Callable[[list[dict[str, str]], dict[str, Any]], Any]

REQUIRED_CONTEXT_KEYS = ("task", "api_base_url", "headers", "session_id", "session_token")


class TimeoutError(Exception):
    """Raised when a rollout exceeds the configured timeout."""


class TurnLimitError(Exception):
    """Raised when a rollout exceeds max turns."""


class APIWIHarness:
    """Runs model rollouts against the mock API with session management."""

    def __init__(
        self,
        max_turns: int = 20,
        timeout_seconds: int = 120,
        api_base_url: str = DEFAULT_API_BASE,
        verifier: APIWIVerifier | None = None,
    ) -> None:
        self.max_turns = max_turns
        self.timeout_seconds = timeout_seconds
        self.api_base_url = api_base_url.rstrip("/")
        self.verifier = verifier or APIWIVerifier(api_base_url=self.api_base_url)

    def configure_server(self, api_base_url: str) -> None:
        """Point harness and verifier at the same mock API server."""
        self.api_base_url = api_base_url.rstrip("/")
        self.verifier.api_base_url = self.api_base_url

    @staticmethod
    def validate_context(context: dict[str, Any]) -> None:
        missing = [k for k in REQUIRED_CONTEXT_KEYS if k not in context]
        if missing:
            raise ValueError(f"Model context missing required keys: {missing}")
        if not context.get("api_base_url"):
            raise ValueError("Model context api_base_url is empty")
        if not context.get("headers", {}).get("X-Session-Token"):
            raise ValueError("Model context headers missing X-Session-Token")

    def _start_session(self, task: dict) -> dict[str, str]:
        register_task(task)
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{self.api_base_url}/sessions",
                json={
                    "task_id": task["id"],
                    "archetype": task.get("archetype", ""),
                    "task_config": task.get("task_config", {}),
                },
            )
            resp.raise_for_status()
            data = resp.json()
        return {
            "session_id": data["session_id"],
            "session_token": data["session_token"],
        }

    def _cleanup_session(self, session_id: str) -> None:
        verifier_key = os.environ.get("APIWI_VERIFIER_KEY", "apiwi-verifier-secret-local")
        try:
            with httpx.Client(timeout=10.0) as client:
                client.delete(
                    f"{self.api_base_url}/sessions/{session_id}",
                    headers={"X-Verifier-Key": verifier_key},
                )
        except httpx.HTTPError:
            pass

    def _build_model_context(self, task: dict, session: dict[str, str]) -> dict[str, Any]:
        """Build context for model — never includes ground_truth or verifier key."""
        model_task = strip_ground_truth(task)
        return {
            "task": model_task,
            "task_config": task.get("task_config", {}),
            "session_id": session["session_id"],
            "session_token": session["session_token"],
            "api_base_url": self.api_base_url,
            "headers": {"X-Session-Token": session["session_token"]},
        }

    def run_single_turn(
        self,
        task: dict,
        model_fn: ModelFn,
        *,
        debug: bool = False,
    ) -> dict[str, Any]:
        """Single-turn: model gets full instruction, makes all API calls, returns final answer."""
        session = self._start_session(task)
        context = self._build_model_context(task, session)
        self.validate_context(context)
        if debug:
            print("DEBUG context keys:", list(context.keys()))
            print("DEBUG api_base_url:", context.get("api_base_url", "MISSING"))
            print("DEBUG session_id:", context.get("session_id", "MISSING"))
        result: dict[str, Any] = {}
        error: Exception | None = None

        def _run() -> None:
            nonlocal result, error
            try:
                output = model_fn(context)
                result["final_output"] = output
            except Exception as exc:
                error = exc

        thread = threading.Thread(target=_run, daemon=True)
        start = time.time()
        thread.start()
        thread.join(timeout=self.timeout_seconds)

        elapsed = time.time() - start
        if thread.is_alive():
            reward = compute_reward(task, session["session_id"], self.verifier)
            self._cleanup_session(session["session_id"])
            return {
                "session_id": session["session_id"],
                "turns": 1,
                "final_output": None,
                "reward": reward,
                "error": "timeout",
                "elapsed_seconds": elapsed,
            }

        if error is not None:
            reward = compute_reward(task, session["session_id"], self.verifier)
            self._cleanup_session(session["session_id"])
            return {
                "session_id": session["session_id"],
                "turns": 1,
                "final_output": None,
                "reward": reward,
                "error": str(error),
                "elapsed_seconds": elapsed,
            }

        reward = compute_reward(task, session["session_id"], self.verifier)
        self._cleanup_session(session["session_id"])
        return {
            "session_id": session["session_id"],
            "turns": 1,
            "final_output": result.get("final_output"),
            "reward": reward,
            "elapsed_seconds": elapsed,
        }

    def run_multi_turn(self, task: dict, model_fn: MultiTurnModelFn) -> dict[str, Any]:
        """Multi-turn: model iterates with tool call / observation pairs."""
        session = self._start_session(task)
        context = self._build_model_context(task, session)
        messages: list[dict[str, str]] = [
            {"role": "user", "content": task["instruction"]},
        ]
        final_output: Any = None
        start = time.time()

        for turn in range(1, self.max_turns + 1):
            if time.time() - start > self.timeout_seconds:
                reward = compute_reward(task, session["session_id"], self.verifier)
                self._cleanup_session(session["session_id"])
                return {
                    "session_id": session["session_id"],
                    "turns": turn - 1,
                    "final_output": final_output,
                    "reward": reward,
                    "error": "timeout",
                    "elapsed_seconds": time.time() - start,
                }

            response = model_fn(messages, context)

            if isinstance(response, dict):
                if response.get("done"):
                    final_output = response.get("output")
                    break
                if "observation" in response:
                    messages.append({"role": "assistant", "content": str(response.get("action", ""))})
                    messages.append({"role": "user", "content": str(response["observation"])})
                    continue
                final_output = response
                break

            final_output = response
            break
        else:
            reward = compute_reward(task, session["session_id"], self.verifier)
            self._cleanup_session(session["session_id"])
            return {
                "session_id": session["session_id"],
                "turns": self.max_turns,
                "final_output": final_output,
                "reward": reward,
                "error": "max_turns",
                "elapsed_seconds": time.time() - start,
            }

        reward = compute_reward(task, session["session_id"], self.verifier)
        self._cleanup_session(session["session_id"])
        return {
            "session_id": session["session_id"],
            "turns": turn,
            "final_output": final_output,
            "reward": reward,
            "elapsed_seconds": time.time() - start,
        }
