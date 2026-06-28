"""Tests for paginated items edge cases."""

from __future__ import annotations

import httpx

from apiwi_env.server.mock_api import register_task
from apiwi_env.tasks.loader import load_tasks


def test_items_out_of_range_page_returns_empty(api_base_url):
    task = next(t for t in load_tasks("eval") if t["id"] == "t019")
    register_task(task)
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            f"{api_base_url}/sessions",
            json={
                "task_id": task["id"],
                "archetype": task["archetype"],
                "task_config": task.get("task_config", {}),
            },
        )
        resp.raise_for_status()
        data = resp.json()
        headers = {"X-Session-Token": data["session_token"]}
        total_pages = task["task_config"]["total_pages"]
        r = client.get(
            f"{api_base_url}/items",
            params={"page": total_pages + 10, "limit": 5},
            headers=headers,
        )
    assert r.status_code == 200
    body = r.json()
    assert body["items"] == []
    assert body["total_pages"] == total_pages
