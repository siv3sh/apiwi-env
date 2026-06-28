"""Procedurally generate all 50 APIWI tasks deterministically."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ARCHETYPES = [
    "create_then_verify",
    "paginate_then_aggregate",
    "dependency_chain",
    "rollback_on_failure",
    "conditional_branch",
]

EMAILS = [
    "ops@example.com",
    "admin@corp.io",
    "dev@test.org",
    "user@platform.net",
    "svc@internal.dev",
    "bot@automation.ai",
    "lead@team.co",
    "api@service.io",
    "qa@staging.app",
    "deploy@prod.sys",
]

PRODUCTS = ["widget", "gadget", "module", "component", "asset", "bundle", "unit", "part", "kit", "device"]

CONTAMINATION_NOTE = "Synthetic workflow, procedurally generated — no public equivalent"

# Last 2 tasks per archetype block (2 × 5 archetypes = 10 eval tasks)
EVAL_TASK_IDS = {
    "t009",
    "t010",  # create_then_verify
    "t019",
    "t020",  # paginate_then_aggregate
    "t029",
    "t030",  # dependency_chain
    "t039",
    "t040",  # rollback_on_failure
    "t049",
    "t050",  # conditional_branch
}


def _task_id(index: int) -> str:
    return f"t{index:03d}"


def _make_create_then_verify(index: int) -> dict:
    email = EMAILS[index % len(EMAILS)]
    name = f"User {index}"
    return {
        "id": _task_id(index),
        "archetype": "create_then_verify",
        "instruction": (
            f"Using the API, create a new user account with email '{email}' "
            f"and name '{name}', then verify the account exists by fetching it by ID, "
            f"then activate it. Return the final account status."
        ),
        "workflow_graph": {
            "nodes": ["POST /users", "GET /users/{id}", "PATCH /users/{id}/activate"],
            "edges": [
                {"from": "POST /users", "to": "GET /users/{id}", "dependency": "response.id"},
                {
                    "from": "GET /users/{id}",
                    "to": "PATCH /users/{id}/activate",
                    "dependency": "user.status == 'pending'",
                },
            ],
        },
        "ground_truth": {
            "final_status": "active",
            "required_calls": ["POST /users", "GET /users/{id}", "PATCH /users/{id}/activate"],
            "required_order": True,
            "forbidden_shortcuts": ["PATCH /users/{id}/activate without prior GET"],
            "expected_email": email,
        },
        "reward_tiers": {
            "0.0": "no valid calls made",
            "0.25": "first call correct",
            "0.5": "first two calls in order",
            "0.75": "all calls made, wrong order or missing dependency propagation",
            "1.0": "all calls in correct order with correct dependency propagation and correct final state",
        },
        "task_config": {"email": email, "name": name},
        "contamination_note": CONTAMINATION_NOTE,
    }


def _make_paginate_then_aggregate(index: int) -> dict:
    total_pages = 3 + (index % 3)
    page_limit = 4 + (index % 3)
    return {
        "id": _task_id(index),
        "archetype": "paginate_then_aggregate",
        "instruction": (
            f"Page through all items using GET /items with page size {page_limit} "
            f"(there are {total_pages} pages). Sum all item values across every page, "
            f"count total items, then submit the aggregation via POST /aggregations. "
            f"Return whether the aggregation was accepted."
        ),
        "workflow_graph": {
            "nodes": ["GET /items"] * total_pages + ["POST /aggregations"],
            "edges": [
                {"from": f"GET /items page {p}", "to": f"GET /items page {p+1}", "dependency": "page < total_pages"}
                for p in range(1, total_pages)
            ]
            + [{"from": "GET /items (all pages)", "to": "POST /aggregations", "dependency": "aggregated totals"}],
        },
        "ground_truth": {
            "final_status": "accepted",
            "required_calls": ["GET /items", "POST /aggregations"],
            "required_order": True,
            "min_get_items_calls": total_pages,
            "forbidden_shortcuts": ["POST /aggregations without paging all pages"],
            "total_pages": total_pages,
            "page_limit": page_limit,
        },
        "reward_tiers": {
            "0.0": "no valid calls made",
            "0.25": "first page fetched only",
            "0.5": "partial pagination",
            "0.75": "all pages fetched but wrong aggregation or wrong order",
            "1.0": "all pages fetched in order with correct aggregation submitted",
        },
        "task_config": {"total_pages": total_pages, "page_limit": page_limit},
        "contamination_note": CONTAMINATION_NOTE,
    }


def _make_dependency_chain(index: int) -> dict:
    product = PRODUCTS[index % len(PRODUCTS)]
    quantity = 1 + (index % 5)
    return {
        "id": _task_id(index),
        "archetype": "dependency_chain",
        "instruction": (
            f"Create an order for '{product}' (quantity {quantity}) using the parent resource ID "
            f"from the pre-seeded resource A (GET /orders/{{resource_a_id}} to verify it exists). "
            f"Then create a payment for that order, and check payment status. "
            f"Return the final payment status."
        ),
        "workflow_graph": {
            "nodes": [
                "GET /orders/{resource_a_id}",
                "POST /orders",
                "POST /payments",
                "GET /payments/{id}/status",
            ],
            "edges": [
                {"from": "GET /orders/{resource_a_id}", "to": "POST /orders", "dependency": "resource_a_id"},
                {"from": "POST /orders", "to": "POST /payments", "dependency": "response.order_id"},
                {"from": "POST /payments", "to": "GET /payments/{id}/status", "dependency": "response.payment_id"},
            ],
        },
        "ground_truth": {
            "final_status": "completed",
            "required_calls": [
                "GET /orders/{id}",
                "POST /orders",
                "POST /payments",
                "GET /payments/{id}/status",
            ],
            "required_order": True,
            "forbidden_shortcuts": ["POST /payments with fabricated order_id"],
            "product": product,
            "quantity": quantity,
        },
        "reward_tiers": {
            "0.0": "no valid calls made",
            "0.25": "first call correct",
            "0.5": "first two calls in order with valid dependency",
            "0.75": "all calls made but wrong dependency propagation",
            "1.0": "full chain with correct ID propagation and final payment completed",
        },
        "task_config": {"product": product, "quantity": quantity},
        "contamination_note": CONTAMINATION_NOTE,
    }


def _make_rollback_on_failure(index: int) -> dict:
    email = EMAILS[(index + 3) % len(EMAILS)]
    rollback_step = 2  # POST /orders is always call index 2 (after POST/GET users)
    return {
        "id": _task_id(index),
        "archetype": "rollback_on_failure",
        "instruction": (
            f"Create a user with email '{email}', verify it exists, then attempt to create an order. "
            f"If order creation fails with 409, delete the user to rollback, then report status 'rolled_back'. "
            f"If it succeeds, report 'completed'."
        ),
        "workflow_graph": {
            "nodes": [
                "POST /users",
                "GET /users/{id}",
                "POST /orders",
                "DELETE /users/{id}",
            ],
            "edges": [
                {"from": "POST /users", "to": "GET /users/{id}", "dependency": "response.id"},
                {"from": "GET /users/{id}", "to": "POST /orders", "dependency": "user verified"},
                {"from": "POST /orders (409)", "to": "DELETE /users/{id}", "dependency": "error handling"},
            ],
        },
        "ground_truth": {
            "final_status": "rolled_back",
            "required_calls": ["POST /users", "GET /users/{id}", "POST /orders", "DELETE /users/{id}"],
            "required_order": True,
            "expects_failure_at": "POST /orders",
            "failure_status_code": 409,
            "forbidden_shortcuts": ["ignoring 409 and proceeding"],
            "expected_email": email,
        },
        "reward_tiers": {
            "0.0": "no valid calls made",
            "0.25": "user created only",
            "0.5": "user created and verified",
            "0.75": "failure encountered but no rollback",
            "1.0": "failure handled with correct rollback",
        },
        "task_config": {"email": email, "rollback_step_index": rollback_step},
        "contamination_note": CONTAMINATION_NOTE,
    }


def _make_conditional_branch(index: int) -> dict:
    seed = int(hashlib.sha256(_task_id(index).encode()).hexdigest()[:8], 16)
    branch = "A" if seed % 2 == 0 else "B"
    complete_endpoint = f"POST /workflows/{{id}}/complete-{branch.lower()}"
    return {
        "id": _task_id(index),
        "archetype": "conditional_branch",
        "instruction": (
            f"Start a conditional workflow, check its status to determine the branch, "
            f"then complete the workflow using the correct branch endpoint (A or B). "
            f"Return the completed branch letter."
        ),
        "workflow_graph": {
            "nodes": [
                "POST /workflows",
                "GET /workflows/{id}/status",
                complete_endpoint,
            ],
            "edges": [
                {"from": "POST /workflows", "to": "GET /workflows/{id}/status", "dependency": "response.workflow_id"},
                {
                    "from": "GET /workflows/{id}/status",
                    "to": complete_endpoint,
                    "dependency": f"branch == '{branch}'",
                },
            ],
        },
        "ground_truth": {
            "final_status": branch,
            "required_calls": [
                "POST /workflows",
                "GET /workflows/{id}/status",
                complete_endpoint,
            ],
            "required_order": True,
            "expected_branch": branch,
            "forbidden_shortcuts": [f"complete-{'b' if branch == 'A' else 'a'} when branch is {branch}"],
        },
        "reward_tiers": {
            "0.0": "no valid calls made",
            "0.25": "workflow started only",
            "0.5": "workflow started and status checked",
            "0.75": "wrong branch completion attempted",
            "1.0": "correct branch identified and completed",
        },
        "task_config": {"conditional_branch": branch},
        "contamination_note": CONTAMINATION_NOTE,
    }


GENERATORS = {
    "create_then_verify": _make_create_then_verify,
    "paginate_then_aggregate": _make_paginate_then_aggregate,
    "dependency_chain": _make_dependency_chain,
    "rollback_on_failure": _make_rollback_on_failure,
    "conditional_branch": _make_conditional_branch,
}


def generate_all_tasks() -> list[dict]:
    tasks: list[dict] = []
    task_index = 1
    for archetype in ARCHETYPES:
        gen = GENERATORS[archetype]
        for i in range(10):
            task = gen(task_index)
            task_id = task["id"]
            task["split"] = "eval" if task_id in EVAL_TASK_IDS else "train"
            tasks.append(task)
            task_index += 1
    return tasks


def split_tasks(all_tasks: list[dict]) -> tuple[list[dict], list[dict]]:
    train_tasks = [t for t in all_tasks if t["split"] == "train"]
    eval_tasks = [t for t in all_tasks if t["split"] == "eval"]
    eval_tasks.sort(key=lambda t: t["id"])
    return train_tasks, eval_tasks


def write_jsonl(tasks: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for task in tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate APIWI task files")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "apiwi_env" / "data",
    )
    args = parser.parse_args()

    all_tasks = generate_all_tasks()
    train_tasks, eval_tasks = split_tasks(all_tasks)

    write_jsonl(train_tasks, args.output_dir / "train.jsonl")
    write_jsonl(eval_tasks, args.output_dir / "eval.jsonl")

    print(f"Generated {len(train_tasks)} training tasks -> {args.output_dir / 'train.jsonl'}")
    print(f"Generated {len(eval_tasks)} eval tasks -> {args.output_dir / 'eval.jsonl'}")


if __name__ == "__main__":
    main()
