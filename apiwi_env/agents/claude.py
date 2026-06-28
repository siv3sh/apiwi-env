"""Claude agent with tool use against the APIWI mock API."""

from __future__ import annotations

import json
import os
from typing import Any, Callable

import httpx

SYSTEM_PROMPT = """You are an API workflow agent. You MUST complete tasks by calling the call_api tool.
Do NOT describe or simulate API calls in plain text — every HTTP request must go through call_api.

Rules:
- Use call_api for every HTTP request. Never invent responses.
- Extract IDs and fields from tool results before subsequent calls.
- Authentication is handled automatically (session token added to each request).
- Verify resources with GET when the task requires confirmation before mutating.
- Handle 409/422 errors per the task instruction (rollback, retry, etc.).
- When the workflow is complete, give a one-sentence final answer in plain text.

Endpoints (paths only — base URL is configured for you):
- POST   /users                         body: {email, name?}
- GET    /users/{id}
- PATCH  /users/{id}/activate
- DELETE /users/{id}
- GET    /items?page=N&limit=M
- POST   /aggregations                  body: {task_id, total, count, item_ids}
- GET    /orders/{id}
- POST   /orders                        body: {product, quantity, parent_resource_id?}
- POST   /payments                      body: {order_id, amount}
- GET    /payments/{id}/status
- POST   /workflows                     body: {workflow_type}
- GET    /workflows/{id}/status
- POST   /workflows/{id}/complete-a
- POST   /workflows/{id}/complete-b
"""

CALL_API_TOOL: dict[str, Any] = {
    "name": "call_api",
    "description": "Make an HTTP call to the workflow API server. Required for every API request.",
    "input_schema": {
        "type": "object",
        "properties": {
            "method": {
                "type": "string",
                "enum": ["GET", "POST", "PATCH", "DELETE"],
                "description": "HTTP method",
            },
            "path": {
                "type": "string",
                "description": "API path e.g. /users or /users/abc123/activate",
            },
            "body": {
                "type": "object",
                "description": "JSON request body for POST/PATCH",
            },
            "query": {
                "type": "object",
                "description": "Query parameters for GET requests e.g. {page: 1, limit: 5}",
            },
        },
        "required": ["method", "path"],
    },
}

TOOL_NAMES = {"call_api", "api_request"}


def _normalize_tool_args(args: dict[str, Any]) -> dict[str, Any]:
    """Accept body or legacy json_body from model output."""
    body = args.get("body")
    if body is None:
        body = args.get("json_body")
    return {
        "method": str(args.get("method", "GET")),
        "path": str(args.get("path", "/")),
        "body": body,
        "query": args.get("query"),
    }


def execute_call_api(
    base_url: str,
    headers: dict[str, str],
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    query: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one HTTP request against the mock API."""
    path = path if path.startswith("/") else f"/{path}"
    url = f"{base_url.rstrip('/')}{path}"
    with httpx.Client(timeout=30.0) as client:
        response = client.request(
            method=method.upper(),
            url=url,
            headers=headers,
            json=body,
            params=query,
        )
    try:
        response_body: Any = response.json()
    except json.JSONDecodeError:
        response_body = response.text
    return {
        "status_code": response.status_code,
        "body": response_body,
    }


def claude_agent_loop(
    context: dict[str, Any],
    *,
    model: str,
    max_turns: int = 25,
    api_key: str | None = None,
) -> str | dict[str, Any]:
    from apiwi_env.harness import APIWIHarness

    APIWIHarness.validate_context(context)

    try:
        import anthropic
    except ImportError as exc:
        raise ImportError(
            "anthropic package required for Claude models. Install with: pip install anthropic"
        ) from exc

    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError("Set ANTHROPIC_API_KEY environment variable")

    client = anthropic.Anthropic(api_key=key)
    base_url = context["api_base_url"]
    headers = context["headers"]
    instruction = context["task"]["instruction"]
    task_id = context["task"]["id"]

    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                f"Task ID: {task_id}\n"
                f"API base URL: {base_url}\n\n"
                f"Instruction:\n{instruction}\n\n"
                "Start by calling call_api. Do not answer until you have made the required API calls."
            ),
        }
    ]

    api_calls_executed = 0
    final_text = ""

    for turn in range(max_turns):
        # Force tool use until at least one API call has been executed
        tool_choice: dict[str, str] = (
            {"type": "any"} if api_calls_executed == 0 else {"type": "auto"}
        )

        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=[CALL_API_TOOL],
            tool_choice=tool_choice,
            messages=messages,
        )

        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]
        text_blocks = [b for b in response.content if b.type == "text"]

        if response.stop_reason == "end_turn" and not tool_use_blocks:
            final_text = "".join(b.text for b in text_blocks)
            if api_calls_executed == 0:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You have not called call_api yet. "
                            "Use the call_api tool now to make real HTTP requests."
                        ),
                    }
                )
                continue
            break

        if not tool_use_blocks:
            if text_blocks:
                final_text = "".join(b.text for b in text_blocks)
            if api_calls_executed > 0:
                break
            messages.append(
                {
                    "role": "user",
                    "content": "Use call_api to make HTTP requests. Plain text alone is not sufficient.",
                }
            )
            continue

        messages.append({"role": "assistant", "content": response.content})

        tool_results: list[dict[str, Any]] = []
        for block in tool_use_blocks:
            if block.name not in TOOL_NAMES:
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps({"error": f"Unknown tool: {block.name}"}),
                        "is_error": True,
                    }
                )
                continue

            raw_args = block.input if isinstance(block.input, dict) else {}
            args = _normalize_tool_args(raw_args)
            try:
                result = execute_call_api(
                    base_url=base_url,
                    headers=headers,
                    method=args["method"],
                    path=args["path"],
                    body=args["body"],
                    query=args["query"],
                )
                api_calls_executed += 1
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                    }
                )
            except httpx.HTTPError as exc:
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps({"error": str(exc)}),
                        "is_error": True,
                    }
                )

        messages.append({"role": "user", "content": tool_results})

        if response.stop_reason == "end_turn" and api_calls_executed > 0:
            final_text = "".join(b.text for b in text_blocks)
            break
    else:
        final_text = final_text or "max turns reached"

    return final_text.strip() or {"status": "completed", "api_calls": api_calls_executed}


def make_claude_agent(model: str) -> Callable[[dict[str, Any]], str | dict[str, Any]]:
    """Return a harness-compatible model function for a Claude model ID."""

    def agent(context: dict[str, Any]) -> str | dict[str, Any]:
        return claude_agent_loop(context, model=model)

    return agent


def is_claude_model(name: str) -> bool:
    return name.startswith("claude")
