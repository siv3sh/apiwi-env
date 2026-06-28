"""Per-task stateful workflow engine with deterministic session management."""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


def _seed_from_task(task_id: str) -> int:
    digest = hashlib.sha256(task_id.encode()).hexdigest()
    return int(digest[:8], 16)


def _deterministic_id(task_id: str, namespace: str, index: int = 0) -> str:
    raw = f"{task_id}:{namespace}:{index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


@dataclass
class SessionState:
    session_id: str
    session_token: str
    task_id: str
    archetype: str = ""
    created_at: float = field(default_factory=time.time)
    call_log: list[dict[str, Any]] = field(default_factory=list)

    users: dict[str, dict[str, Any]] = field(default_factory=dict)
    orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    payments: dict[str, dict[str, Any]] = field(default_factory=dict)
    workflows: dict[str, dict[str, Any]] = field(default_factory=dict)
    aggregations: list[dict[str, Any]] = field(default_factory=list)

    rollback_step_index: int | None = None
    failure_triggered: bool = False
    conditional_branch: str | None = None
    dependency_chain: dict[str, str] = field(default_factory=dict)

    def log_call(
        self,
        method: str,
        endpoint: str,
        request_body: dict[str, Any] | None,
        response_body: dict[str, Any] | None,
        response_status: int,
    ) -> None:
        self.call_log.append(
            {
                "endpoint": endpoint,
                "method": method,
                "request_body": request_body,
                "response_body": response_body,
                "response_status": response_status,
                "timestamp": time.time(),
            }
        )


class StateMachine:
    """Manages all session state for the mock API."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._token_to_session: dict[str, str] = {}
        self._task_configs: dict[str, dict[str, Any]] = {}

    def register_task_config(self, task_id: str, config: dict[str, Any]) -> None:
        self._task_configs[task_id] = config

    def create_session(self, task_id: str, archetype: str = "") -> SessionState:
        session_id = str(uuid.uuid4())
        session_token = hashlib.sha256(f"{task_id}:{session_id}".encode()).hexdigest()[:32]
        config = self._task_configs.get(task_id, {})
        resolved_archetype = archetype or config.get("archetype", "")
        state = SessionState(
            session_id=session_id,
            session_token=session_token,
            task_id=task_id,
            archetype=resolved_archetype,
            rollback_step_index=config.get("rollback_step_index"),
            conditional_branch=config.get("conditional_branch"),
        )
        self._sessions[session_id] = state
        self._token_to_session[session_token] = session_id
        self._init_task_data(state, config)
        return state

    def _init_task_data(self, state: SessionState, config: dict[str, Any]) -> None:
        task_id = state.task_id
        seed = _seed_from_task(task_id)

        if state.archetype == "paginate_then_aggregate":
            total_pages = config.get("total_pages", 3 + (seed % 3))
            state.dependency_chain["total_pages"] = str(total_pages)
            state.dependency_chain["page_limit"] = str(config.get("page_limit", 5))
            per_page_values: list[list[float]] = []
            for page in range(total_pages):
                page_vals = []
                for i in range(int(state.dependency_chain["page_limit"])):
                    val = ((seed + page * 17 + i * 13) % 97) + 1
                    page_vals.append(float(val))
                per_page_values.append(page_vals)
            state.dependency_chain["page_values"] = str(per_page_values)
            state.dependency_chain["expected_total"] = str(
                sum(v for page in per_page_values for v in page)
            )
            state.dependency_chain["expected_count"] = str(
                total_pages * int(state.dependency_chain["page_limit"])
            )

        elif state.archetype == "dependency_chain":
            resource_a_id = _deterministic_id(task_id, "resource_a")
            state.dependency_chain["resource_a_id"] = resource_a_id
            state.orders[resource_a_id] = {
                "order_id": resource_a_id,
                "product": config.get("product", "widget"),
                "quantity": config.get("quantity", 2),
                "status": "created",
            }

        elif state.archetype == "conditional_branch":
            branch = "A" if seed % 2 == 0 else "B"
            state.conditional_branch = config.get("conditional_branch", branch)

        elif state.archetype == "rollback_on_failure":
            state.rollback_step_index = config.get("rollback_step_index", 2)

    def get_session_by_token(self, token: str) -> SessionState | None:
        session_id = self._token_to_session.get(token)
        if session_id is None:
            return None
        return self._sessions.get(session_id)

    def get_session(self, session_id: str) -> SessionState | None:
        return self._sessions.get(session_id)

    def delete_session(self, session_id: str) -> bool:
        state = self._sessions.pop(session_id, None)
        if state is None:
            return False
        self._token_to_session.pop(state.session_token, None)
        return True

    def get_paginated_items(
        self, state: SessionState, page: int, limit: int
    ) -> dict[str, Any] | None:
        import ast

        page_values = ast.literal_eval(state.dependency_chain.get("page_values", "[[1.0]]"))
        total_pages = int(state.dependency_chain.get("total_pages", str(len(page_values))))
        total_pages = min(total_pages, len(page_values)) if page_values else 0

        if total_pages == 0 or page < 1 or page > total_pages:
            return None

        items = []
        for i, val in enumerate(page_values[page - 1]):
            item_id = _deterministic_id(state.task_id, f"item_p{page}", i)
            items.append({"id": item_id, "value": val, "page": page})
        return {
            "page": page,
            "limit": limit,
            "total_pages": total_pages,
            "total_items": total_pages * limit,
            "items": items,
        }

    def compute_aggregation(self, state: SessionState, submitted: dict[str, Any]) -> dict[str, Any]:
        expected_total = float(state.dependency_chain.get("expected_total", "0"))
        expected_count = int(state.dependency_chain.get("expected_count", "0"))
        return {
            "accepted": (
                abs(submitted.get("total", 0) - expected_total) < 0.01
                and submitted.get("count", 0) == expected_count
            ),
            "computed_total": expected_total,
            "computed_count": expected_count,
        }

    def should_trigger_failure(self, state: SessionState, call_index: int) -> bool:
        if state.archetype != "rollback_on_failure":
            return False
        if state.failure_triggered:
            return False
        step = state.rollback_step_index
        return step is not None and call_index >= step
