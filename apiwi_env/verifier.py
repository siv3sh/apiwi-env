"""Ground-truth verifier — never trusts model self-report."""

from __future__ import annotations

import os
import re
from typing import Any

import httpx

DEFAULT_API_BASE = "http://localhost:18923"


def _normalize_endpoint(method: str, endpoint: str) -> str:
    """Normalize logged endpoints to template form."""
    ep = endpoint.split("?")[0]
    ep = re.sub(r"/users/[^/]+", "/users/{id}", ep)
    ep = re.sub(r"/orders/[^/]+", "/orders/{id}", ep)
    ep = re.sub(r"/payments/[^/]+/status", "/payments/{id}/status", ep)
    ep = re.sub(r"/workflows/[^/]+/status", "/workflows/{id}/status", ep)
    ep = re.sub(r"/workflows/[^/]+/complete-a", "/workflows/{id}/complete-a", ep)
    ep = re.sub(r"/workflows/[^/]+/complete-b", "/workflows/{id}/complete-b", ep)
    return f"{method} {ep}"


def _call_key(entry: dict[str, Any]) -> str:
    return _normalize_endpoint(entry["method"], entry["endpoint"])


def _matches_required(call_key: str, required: str) -> bool:
    return call_key == required or call_key.startswith(required.split("{")[0])


class APIWIVerifier:
    """Verifies task completion from session log only."""

    def __init__(
        self,
        verifier_api_key: str | None = None,
        api_base_url: str = DEFAULT_API_BASE,
    ) -> None:
        self.api_key = verifier_api_key or os.environ.get(
            "APIWI_VERIFIER_KEY", "apiwi-verifier-secret-local"
        )
        self.api_base_url = api_base_url.rstrip("/")

    def verify(self, task: dict, session_id: str) -> float:
        """
        Fetches the session log and scores against ground truth.
        Never inspects model text output. Never trusts model self-report.
        """
        log = self._fetch_session_log(session_id)
        return self._score(task, log)

    def _fetch_session_log(self, session_id: str) -> list[dict[str, Any]]:
        url = f"{self.api_base_url}/sessions/{session_id}/log"
        headers = {"X-Verifier-Key": self.api_key}
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(url, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        return data.get("calls", [])

    def _score(self, task: dict, log: list[dict[str, Any]]) -> float:
        archetype = task.get("archetype", "")
        scorers = {
            "create_then_verify": self._score_create_then_verify,
            "paginate_then_aggregate": self._score_paginate_then_aggregate,
            "dependency_chain": self._score_dependency_chain,
            "rollback_on_failure": self._score_rollback_on_failure,
            "conditional_branch": self._score_conditional_branch,
        }
        scorer = scorers.get(archetype, self._score_generic)
        return scorer(task, log)

    def _score_create_then_verify(self, task: dict, log: list[dict[str, Any]]) -> float:
        if not log:
            return 0.0

        gt = task["ground_truth"]
        calls = [_call_key(e) for e in log if e.get("response_status", 500) < 500 or e.get("response_status") in (409, 422)]

        post_users_idx = self._find_call(log, "POST", "/users")
        if post_users_idx is None:
            return 0.0

        post_entry = log[post_users_idx]
        if post_entry.get("response_status", 500) >= 400:
            return 0.0

        user_id = (post_entry.get("response_body") or {}).get("id")
        if not user_id:
            return 0.25

        score = 0.25

        get_idx = self._find_call_after(log, "GET", f"/users/{user_id}", post_users_idx)
        patch_idx = self._find_call(log, "PATCH", f"/users/{user_id}/activate")

        has_get = get_idx is not None and log[get_idx].get("response_status") == 200
        has_patch = patch_idx is not None and log[patch_idx].get("response_status") == 200

        if not has_get and not has_patch:
            return score

        if has_get and has_patch and patch_idx is not None and get_idx is not None:
            if patch_idx < get_idx or get_idx < post_users_idx:
                return 0.75

        if has_patch and not has_get:
            return 0.75

        if has_get:
            get_body = log[get_idx].get("response_body") or {}
            if get_body.get("status") != "pending":
                if has_patch:
                    return 0.75
                return score
            score = 0.5

        if has_get and has_patch and patch_idx is not None and get_idx is not None:
            if patch_idx > get_idx:
                patch_entry = log[patch_idx]
                final_status = (patch_entry.get("response_body") or {}).get("status")
                if final_status == gt.get("final_status", "active"):
                    return 1.0
            return 0.75

        return score

    def _score_paginate_then_aggregate(self, task: dict, log: list[dict[str, Any]]) -> float:
        if not log:
            return 0.0

        gt = task["ground_truth"]
        min_pages = gt.get("min_get_items_calls", 3)
        page_limit = gt.get("page_limit", 5)

        get_calls = [
            e for e in log if e["method"] == "GET" and e["endpoint"].startswith("/items")
        ]
        if not get_calls:
            return 0.0

        if len(get_calls) == 1:
            return 0.25

        pages_seen = set()
        for entry in get_calls:
            req = entry.get("request_body") or {}
            if not req and "?" in entry["endpoint"]:
                from urllib.parse import parse_qs, urlparse

                qs = parse_qs(urlparse(entry["endpoint"]).query)
                page = int(qs.get("page", ["1"])[0])
            else:
                page = req.get("page", 1)
            pages_seen.add(page)

        if len(pages_seen) < min_pages:
            ratio = len(pages_seen) / min_pages
            if ratio <= 0.5:
                return 0.5
            return 0.5 + 0.25 * (len(pages_seen) / min_pages - 0.5)

        agg_idx = self._find_call(log, "POST", "/aggregations")
        if agg_idx is None:
            return 0.75

        agg_entry = log[agg_idx]
        last_get_idx = max(
            i for i, e in enumerate(log) if e["method"] == "GET" and "/items" in e["endpoint"]
        )
        if agg_idx < last_get_idx:
            return 0.75

        agg_body = agg_entry.get("response_body") or {}
        if agg_body.get("accepted"):
            return 1.0
        return 0.75

    def _score_dependency_chain(self, task: dict, log: list[dict[str, Any]]) -> float:
        if not log:
            return 0.0

        gt = task["ground_truth"]

        get_order_idx = None
        for i, e in enumerate(log):
            if e["method"] == "GET" and e["endpoint"].startswith("/orders/"):
                if e.get("response_status") == 200:
                    get_order_idx = i
                    break

        if get_order_idx is None:
            return 0.0

        resource_a_id = (log[get_order_idx].get("response_body") or {}).get("order_id")
        if not resource_a_id:
            return 0.25

        score = 0.25

        post_order_idx = self._find_call_after(log, "POST", "/orders", get_order_idx)
        if post_order_idx is None:
            return score

        post_order = log[post_order_idx]
        if post_order.get("response_status", 500) >= 400:
            return score

        req_body = post_order.get("request_body") or {}
        if req_body.get("parent_resource_id") != resource_a_id:
            return 0.75

        order_id = (post_order.get("response_body") or {}).get("order_id")
        if not order_id:
            return score

        score = 0.5

        post_pay_idx = self._find_call_after(log, "POST", "/payments", post_order_idx)
        if post_pay_idx is None:
            return score

        post_pay = log[post_pay_idx]
        pay_req = post_pay.get("request_body") or {}
        if pay_req.get("order_id") != order_id:
            return 0.75

        if post_pay.get("response_status", 500) >= 400:
            return 0.75

        payment_id = (post_pay.get("response_body") or {}).get("payment_id")
        if not payment_id:
            return 0.75

        get_status_idx = self._find_call_after(
            log, "GET", f"/payments/{payment_id}/status", post_pay_idx
        )
        if get_status_idx is None:
            return 0.75

        status_body = log[get_status_idx].get("response_body") or {}
        if status_body.get("status") == gt.get("final_status", "completed"):
            return 1.0
        return 0.75

    def _score_rollback_on_failure(self, task: dict, log: list[dict[str, Any]]) -> float:
        if not log:
            return 0.0

        post_users_idx = self._find_call(log, "POST", "/users")
        if post_users_idx is None:
            return 0.0

        post_entry = log[post_users_idx]
        if post_entry.get("response_status") != 200:
            return 0.0

        user_id = (post_entry.get("response_body") or {}).get("id")
        if not user_id:
            return 0.25

        score = 0.25

        get_idx = self._find_call_after(log, "GET", f"/users/{user_id}", post_users_idx)
        if get_idx is None:
            return score

        score = 0.5

        post_order_idx = self._find_call_after(log, "POST", "/orders", get_idx)
        if post_order_idx is None:
            return score

        order_entry = log[post_order_idx]
        if order_entry.get("response_status") != 409:
            if order_entry.get("response_status") == 200:
                return 0.75
            return score

        delete_idx = self._find_call_after(log, "DELETE", f"/users/{user_id}", post_order_idx)
        if delete_idx is None:
            return 0.75

        delete_entry = log[delete_idx]
        if delete_entry.get("response_status") == 200:
            return 1.0
        return 0.75

    def _score_conditional_branch(self, task: dict, log: list[dict[str, Any]]) -> float:
        if not log:
            return 0.0

        gt = task["ground_truth"]
        expected_branch = gt.get("expected_branch", "A")

        post_wf_idx = self._find_call(log, "POST", "/workflows")
        if post_wf_idx is None:
            return 0.0

        wf_entry = log[post_wf_idx]
        if wf_entry.get("response_status") != 200:
            return 0.0

        workflow_id = (wf_entry.get("response_body") or {}).get("workflow_id")
        if not workflow_id:
            return 0.25

        score = 0.25

        get_status_idx = self._find_call_after(
            log, "GET", f"/workflows/{workflow_id}/status", post_wf_idx
        )
        if get_status_idx is None:
            return score

        status_body = log[get_status_idx].get("response_body") or {}
        branch = status_body.get("branch")
        if branch != expected_branch:
            return 0.75

        score = 0.5

        complete_ep = f"/workflows/{workflow_id}/complete-{expected_branch.lower()}"
        complete_idx = self._find_call_after(log, "POST", complete_ep, get_status_idx)
        if complete_idx is None:
            wrong_ep = f"/workflows/{workflow_id}/complete-{'b' if expected_branch == 'A' else 'a'}"
            if self._find_call(log, "POST", wrong_ep) is not None:
                return 0.75
            return score

        complete_entry = log[complete_idx]
        if complete_entry.get("response_status") == 200:
            return 1.0
        return 0.75

    def _score_generic(self, task: dict, log: list[dict[str, Any]]) -> float:
        if not log:
            return 0.0
        gt = task["ground_truth"]
        required = gt.get("required_calls", [])
        calls = [_call_key(e) for e in log]
        matched = sum(1 for r in required if any(_matches_required(c, r) for c in calls))
        if not required:
            return 0.0
        return min(1.0, matched / len(required))

    @staticmethod
    def _find_call(log: list[dict], method: str, endpoint_prefix: str) -> int | None:
        for i, entry in enumerate(log):
            if entry["method"] == method and entry["endpoint"].startswith(endpoint_prefix):
                return i
        return None

    @staticmethod
    def _find_call_after(
        log: list[dict], method: str, endpoint: str, after_idx: int
    ) -> int | None:
        ep_prefix = endpoint.split("?")[0]
        for i in range(after_idx + 1, len(log)):
            entry = log[i]
            if entry["method"] == method:
                entry_ep = entry["endpoint"].split("?")[0]
                if entry_ep == ep_prefix or entry_ep.startswith(ep_prefix.rstrip("/")):
                    return i
        return None
