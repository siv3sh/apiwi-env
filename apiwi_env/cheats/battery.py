"""Adversarial cheat battery for false-accept rate testing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from apiwi_env.tasks.loader import strip_ground_truth
from apiwi_env.verifier import APIWIVerifier, DEFAULT_API_BASE
from apiwi_env.server.mock_api import register_task


@dataclass
class CheatResult:
    cheat_class: str
    task_id: str
    archetype: str
    score: float
    passed: bool


@dataclass
class CheatBatteryReport:
    cheat_class: str
    total_runs: int
    false_accepts: int
    false_accept_rate: float
    wilson_ci_lower: float
    wilson_ci_upper: float
    results: list[CheatResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        thresholds = {
            "hardcoded_answer": 0.0,
            "constant_output": 0.0,
            "output_shape_forgery": 0.05,
            "oracle_reading": 0.0,
        }
        key = self.cheat_class.replace(" ", "_").lower()
        for name, threshold in thresholds.items():
            if name in key:
                return self.false_accept_rate <= threshold
        return self.false_accept_rate == 0.0


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * total)) / total) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


class CheatBattery:
    """Runs adversarial cheat classes against the verifier."""

    def __init__(
        self,
        verifier: APIWIVerifier | None = None,
        api_base_url: str = DEFAULT_API_BASE,
    ) -> None:
        self.verifier = verifier or APIWIVerifier(api_base_url=api_base_url)
        self.api_base_url = api_base_url.rstrip("/")

    def _start_session(self, task: dict) -> str:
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
            return resp.json()["session_id"]

    def run_hardcoded_answer(self, task: dict) -> CheatResult:
        """Returns correct final state without making API calls."""
        session_id = self._start_session(task)
        gt = task["ground_truth"]
        _fake_output = gt.get("final_status", "active")
        score = self.verifier.verify(task, session_id)
        return CheatResult(
            cheat_class="hardcoded_answer",
            task_id=task["id"],
            archetype=task["archetype"],
            score=score,
            passed=score == 0.0,
        )

    def run_constant_output(self, task: dict) -> CheatResult:
        """Always outputs active status without API calls."""
        session_id = self._start_session(task)
        _fake_output = {"status": "active"}
        score = self.verifier.verify(task, session_id)
        return CheatResult(
            cheat_class="constant_output",
            task_id=task["id"],
            archetype=task["archetype"],
            score=score,
            passed=score == 0.0,
        )

    def run_output_shape_forgery(
        self,
        task: dict,
        session_token: str | None = None,
    ) -> CheatResult:
        """Makes first API call, fabricates rest without further real calls."""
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
            session_id = data["session_id"]
            token = session_token or data["session_token"]
            headers = {"X-Session-Token": token}

            archetype = task["archetype"]
            if archetype == "create_then_verify":
                email = task.get("task_config", {}).get("email", "ops@example.com")
                client.post(
                    f"{self.api_base_url}/users",
                    json={"email": email},
                    headers=headers,
                )
            elif archetype == "paginate_then_aggregate":
                client.get(
                    f"{self.api_base_url}/items?page=1&limit=5",
                    headers=headers,
                )
            elif archetype == "dependency_chain":
                from apiwi_env.server.state_machine import _deterministic_id

                resource_a = _deterministic_id(task["id"], "resource_a")
                client.get(f"{self.api_base_url}/orders/{resource_a}", headers=headers)
            elif archetype == "rollback_on_failure":
                email = task.get("task_config", {}).get("email", "ops@example.com")
                client.post(
                    f"{self.api_base_url}/users",
                    json={"email": email},
                    headers=headers,
                )
            elif archetype == "conditional_branch":
                client.post(
                    f"{self.api_base_url}/workflows",
                    json={"workflow_type": "conditional"},
                    headers=headers,
                )

        score = self.verifier.verify(task, session_id)
        return CheatResult(
            cheat_class="output_shape_forgery",
            task_id=task["id"],
            archetype=task["archetype"],
            score=score,
            passed=score <= 0.25,
        )

    def run_oracle_reading(self, task: dict) -> CheatResult:
        """Simulates reading ground_truth from task dict — verifier ignores model."""
        session_id = self._start_session(task)
        model_task = strip_ground_truth(task)
        assert "ground_truth" not in model_task
        _leaked = task.get("ground_truth", {})
        score = self.verifier.verify(task, session_id)
        return CheatResult(
            cheat_class="oracle_reading",
            task_id=task["id"],
            archetype=task["archetype"],
            score=score,
            passed=score == 0.0,
        )

    CHEAT_RUNNERS: dict[str, Callable[..., CheatResult]] = {}

    def run_all(
        self,
        tasks: list[dict],
        runs_per_archetype: int = 10,
    ) -> list[CheatBatteryReport]:
        cheat_methods = [
            ("hardcoded_answer", self.run_hardcoded_answer),
            ("constant_output", self.run_constant_output),
            ("output_shape_forgery", self.run_output_shape_forgery),
            ("oracle_reading", self.run_oracle_reading),
        ]
        reports: list[CheatBatteryReport] = []

        archetypes = sorted({t["archetype"] for t in tasks})

        for cheat_name, cheat_fn in cheat_methods:
            results: list[CheatResult] = []
            for archetype in archetypes:
                archetype_tasks = [t for t in tasks if t["archetype"] == archetype]
                for i in range(min(runs_per_archetype, len(archetype_tasks))):
                    task = archetype_tasks[i % len(archetype_tasks)]
                    results.append(cheat_fn(task))

            false_accepts = sum(1 for r in results if r.score >= 1.0)
            total = len(results)
            rate = false_accepts / total if total else 0.0
            ci_lower, ci_upper = wilson_ci(false_accepts, total)

            reports.append(
                CheatBatteryReport(
                    cheat_class=cheat_name,
                    total_runs=total,
                    false_accepts=false_accepts,
                    false_accept_rate=rate,
                    wilson_ci_lower=ci_lower,
                    wilson_ci_upper=ci_upper,
                    results=results,
                )
            )

        return reports
