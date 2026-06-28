"""Deterministic FastAPI mock server for API workflow tasks."""

from __future__ import annotations

import hashlib
import os
import time
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from apiwi_env.server.schemas import (
    AggregationSubmitRequest,
    AggregationSubmitResponse,
    OrderCreateRequest,
    OrderResponse,
    PaymentCreateRequest,
    PaymentResponse,
    PaymentStatusResponse,
    SessionCreateRequest,
    SessionCreateResponse,
    SessionLogResponse,
    UserActivateResponse,
    UserCreateRequest,
    UserResponse,
    WorkflowCompleteResponse,
    WorkflowCreateRequest,
    WorkflowStatusResponse,
)
from apiwi_env.server.state_machine import StateMachine, _deterministic_id

DEFAULT_PORT = 18923
DEFAULT_HOST = "localhost"

_state_machine = StateMachine()


def get_state_machine() -> StateMachine:
    return _state_machine


def get_verifier_api_key() -> str:
    return os.environ.get("APIWI_VERIFIER_KEY", "apiwi-verifier-secret-local")


def _verify_session_token(
    authorization: str | None = Header(default=None),
    x_session_token: str | None = Header(default=None, alias="X-Session-Token"),
    sm: StateMachine = Depends(get_state_machine),
) -> Any:
    token = x_session_token
    if authorization and authorization.startswith("Bearer "):
        token = authorization[7:]
    if not token:
        raise HTTPException(status_code=401, detail="Missing session token")
    state = sm.get_session_by_token(token)
    if state is None:
        raise HTTPException(status_code=401, detail="Invalid session token")
    return state


def _verify_verifier_key(
    x_verifier_key: str | None = Header(default=None, alias="X-Verifier-Key"),
) -> None:
    expected = get_verifier_api_key()
    if x_verifier_key != expected:
        raise HTTPException(status_code=403, detail="Invalid verifier API key")


def register_task(task: dict[str, Any]) -> None:
    """Register task configuration with the state machine."""
    config = {
        "archetype": task.get("archetype", ""),
        **task.get("task_config", {}),
    }
    _state_machine.register_task_config(task["id"], config)


def create_app() -> FastAPI:
    app = FastAPI(title="APIWI Mock API", version="0.1.0")

    @app.post("/sessions", response_model=SessionCreateResponse)
    def create_session(
        body: SessionCreateRequest,
        sm: StateMachine = Depends(get_state_machine),
    ) -> SessionCreateResponse:
        if body.archetype or body.task_config:
            sm.register_task_config(
                body.task_id,
                {"archetype": body.archetype or "", **body.task_config},
            )
        state = sm.create_session(body.task_id, archetype=body.archetype or "")
        return SessionCreateResponse(
            session_id=state.session_id,
            session_token=state.session_token,
            task_id=state.task_id,
        )

    @app.get("/sessions/{session_id}/log", response_model=SessionLogResponse)
    def get_session_log(
        session_id: str,
        _: None = Depends(_verify_verifier_key),
        sm: StateMachine = Depends(get_state_machine),
    ) -> SessionLogResponse:
        state = sm.get_session(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return SessionLogResponse(
            session_id=session_id,
            task_id=state.task_id,
            calls=state.call_log,
        )

    @app.delete("/sessions/{session_id}")
    def delete_session(
        session_id: str,
        _: None = Depends(_verify_verifier_key),
        sm: StateMachine = Depends(get_state_machine),
    ) -> dict[str, bool]:
        if not sm.delete_session(session_id):
            raise HTTPException(status_code=404, detail="Session not found")
        return {"deleted": True}

    @app.post("/users", response_model=UserResponse)
    def create_user(
        body: UserCreateRequest,
        state=Depends(_verify_session_token),
        sm: StateMachine = Depends(get_state_machine),
    ) -> UserResponse | JSONResponse:
        call_index = len(state.call_log)
        if sm.should_trigger_failure(state, call_index):
            state.failure_triggered = True
            resp = {"detail": "Conflict: duplicate resource", "error_code": "DUPLICATE"}
            state.log_call("POST", "/users", body.model_dump(), resp, 409)
            return JSONResponse(status_code=409, content=resp)

        user_id = _deterministic_id(state.task_id, body.email, len(state.users))
        user = {
            "id": user_id,
            "email": body.email,
            "status": "pending",
            "name": body.name,
        }
        state.users[user_id] = user
        response = UserResponse(**user)
        state.log_call("POST", "/users", body.model_dump(), response.model_dump(), 200)
        return response

    @app.get("/users/{user_id}", response_model=UserResponse)
    def get_user(
        user_id: str,
        state=Depends(_verify_session_token),
    ) -> UserResponse:
        user = state.users.get(user_id)
        if user is None:
            resp = {"detail": "User not found"}
            state.log_call("GET", f"/users/{user_id}", None, resp, 404)
            raise HTTPException(status_code=404, detail="User not found")
        if user.get("status") == "deleted":
            resp = {"detail": "User not found"}
            state.log_call("GET", f"/users/{user_id}", None, resp, 404)
            raise HTTPException(status_code=404, detail="User not found")
        response = UserResponse(**user)
        state.log_call("GET", f"/users/{user_id}", None, response.model_dump(), 200)
        return response

    @app.patch("/users/{user_id}/activate", response_model=UserActivateResponse)
    def activate_user(
        user_id: str,
        state=Depends(_verify_session_token),
    ) -> UserActivateResponse | JSONResponse:
        user = state.users.get(user_id)
        if user is None:
            resp = {"detail": "User not found"}
            state.log_call("PATCH", f"/users/{user_id}/activate", None, resp, 404)
            raise HTTPException(status_code=404, detail="User not found")
        if user["status"] != "pending":
            resp = {"detail": "User cannot be activated", "error_code": "INVALID_STATE"}
            state.log_call("PATCH", f"/users/{user_id}/activate", None, resp, 422)
            return JSONResponse(status_code=422, content=resp)
        user["status"] = "active"
        response = UserActivateResponse(id=user_id, status="active")
        state.log_call(
            "PATCH",
            f"/users/{user_id}/activate",
            None,
            response.model_dump(),
            200,
        )
        return response

    @app.delete("/users/{user_id}")
    def delete_user(
        user_id: str,
        state=Depends(_verify_session_token),
    ) -> dict[str, str]:
        user = state.users.get(user_id)
        if user is None:
            resp = {"detail": "User not found"}
            state.log_call("DELETE", f"/users/{user_id}", None, resp, 404)
            raise HTTPException(status_code=404, detail="User not found")
        user["status"] = "deleted"
        resp = {"id": user_id, "status": "deleted"}
        state.log_call("DELETE", f"/users/{user_id}", None, resp, 200)
        return resp

    @app.get("/items")
    def list_items(
        page: int = 1,
        limit: int = 5,
        state=Depends(_verify_session_token),
        sm: StateMachine = Depends(get_state_machine),
    ) -> dict[str, Any]:
        result = sm.get_paginated_items(state, page, limit)
        if result is None:
            import ast

            page_values = ast.literal_eval(state.dependency_chain.get("page_values", "[[1.0]]"))
            total_pages = int(state.dependency_chain.get("total_pages", str(len(page_values))))
            total_pages = min(total_pages, len(page_values)) if page_values else 0
            result = {
                "page": page,
                "limit": limit,
                "total_pages": total_pages,
                "total_items": total_pages * limit,
                "items": [],
            }
        state.log_call("GET", "/items", {"page": page, "limit": limit}, result, 200)
        return result

    @app.post("/aggregations", response_model=AggregationSubmitResponse)
    def submit_aggregation(
        body: AggregationSubmitRequest,
        state=Depends(_verify_session_token),
        sm: StateMachine = Depends(get_state_machine),
    ) -> AggregationSubmitResponse:
        result = sm.compute_aggregation(state, body.model_dump())
        response = AggregationSubmitResponse(**result)
        state.log_call(
            "POST",
            "/aggregations",
            body.model_dump(),
            response.model_dump(),
            200,
        )
        return response

    @app.post("/orders", response_model=OrderResponse)
    def create_order(
        body: OrderCreateRequest,
        state=Depends(_verify_session_token),
    ) -> OrderResponse | JSONResponse:
        call_index = len(state.call_log)

        if state.archetype == "dependency_chain":
            expected_parent = state.dependency_chain.get("resource_a_id")
            if body.parent_resource_id != expected_parent:
                resp = {
                    "detail": "Invalid parent resource ID",
                    "error_code": "INVALID_DEPENDENCY",
                }
                state.log_call("POST", "/orders", body.model_dump(), resp, 422)
                return JSONResponse(status_code=422, content=resp)

        if state.archetype == "rollback_on_failure" and call_index >= (
            state.rollback_step_index or 999
        ):
            if not state.failure_triggered:
                state.failure_triggered = True
                resp = {"detail": "Order creation conflict", "error_code": "CONFLICT"}
                state.log_call("POST", "/orders", body.model_dump(), resp, 409)
                return JSONResponse(status_code=409, content=resp)

        order_id = _deterministic_id(state.task_id, "order", len(state.orders))
        order = {
            "order_id": order_id,
            "product": body.product,
            "quantity": body.quantity,
            "status": "created",
        }
        state.orders[order_id] = order
        response = OrderResponse(**order)
        state.log_call("POST", "/orders", body.model_dump(), response.model_dump(), 200)
        return response

    @app.get("/orders/{order_id}", response_model=OrderResponse)
    def get_order(
        order_id: str,
        state=Depends(_verify_session_token),
    ) -> OrderResponse:
        order = state.orders.get(order_id)
        if order is None:
            resp = {"detail": "Order not found"}
            state.log_call("GET", f"/orders/{order_id}", None, resp, 404)
            raise HTTPException(status_code=404, detail="Order not found")
        response = OrderResponse(**order)
        state.log_call("GET", f"/orders/{order_id}", None, response.model_dump(), 200)
        return response

    @app.post("/payments", response_model=PaymentResponse)
    def create_payment(
        body: PaymentCreateRequest,
        state=Depends(_verify_session_token),
    ) -> PaymentResponse | JSONResponse:
        order = state.orders.get(body.order_id)
        if order is None:
            resp = {"detail": "Order not found for payment", "error_code": "INVALID_ORDER"}
            state.log_call("POST", "/payments", body.model_dump(), resp, 422)
            return JSONResponse(status_code=422, content=resp)
        if order["status"] == "cancelled":
            resp = {"detail": "Order cancelled", "error_code": "ORDER_CANCELLED"}
            state.log_call("POST", "/payments", body.model_dump(), resp, 422)
            return JSONResponse(status_code=422, content=resp)

        payment_id = _deterministic_id(state.task_id, "payment", len(state.payments))
        payment = {
            "payment_id": payment_id,
            "order_id": body.order_id,
            "status": "completed",
        }
        state.payments[payment_id] = payment
        order["status"] = "paid"
        response = PaymentResponse(**payment)
        state.log_call("POST", "/payments", body.model_dump(), response.model_dump(), 200)
        return response

    @app.get("/payments/{payment_id}/status", response_model=PaymentStatusResponse)
    def get_payment_status(
        payment_id: str,
        state=Depends(_verify_session_token),
    ) -> PaymentStatusResponse:
        payment = state.payments.get(payment_id)
        if payment is None:
            resp = {"detail": "Payment not found"}
            state.log_call("GET", f"/payments/{payment_id}/status", None, resp, 404)
            raise HTTPException(status_code=404, detail="Payment not found")
        response = PaymentStatusResponse(
            payment_id=payment_id,
            status=payment["status"],
        )
        state.log_call(
            "GET",
            f"/payments/{payment_id}/status",
            None,
            response.model_dump(),
            200,
        )
        return response

    @app.post("/workflows", response_model=WorkflowStatusResponse)
    def create_workflow(
        body: WorkflowCreateRequest,
        state=Depends(_verify_session_token),
    ) -> WorkflowStatusResponse:
        workflow_id = _deterministic_id(state.task_id, "workflow", len(state.workflows))
        branch = state.conditional_branch or "A"
        workflow = {
            "workflow_id": workflow_id,
            "branch": branch,
            "status": "pending",
        }
        state.workflows[workflow_id] = workflow
        response = WorkflowStatusResponse(**workflow)
        state.log_call("POST", "/workflows", body.model_dump(), response.model_dump(), 200)
        return response

    @app.get("/workflows/{workflow_id}/status", response_model=WorkflowStatusResponse)
    def get_workflow_status(
        workflow_id: str,
        state=Depends(_verify_session_token),
    ) -> WorkflowStatusResponse:
        workflow = state.workflows.get(workflow_id)
        if workflow is None:
            resp = {"detail": "Workflow not found"}
            state.log_call("GET", f"/workflows/{workflow_id}/status", None, resp, 404)
            raise HTTPException(status_code=404, detail="Workflow not found")
        response = WorkflowStatusResponse(**workflow)
        state.log_call(
            "GET",
            f"/workflows/{workflow_id}/status",
            None,
            response.model_dump(),
            200,
        )
        return response

    @app.post("/workflows/{workflow_id}/complete-a", response_model=WorkflowCompleteResponse)
    def complete_workflow_a(
        workflow_id: str,
        state=Depends(_verify_session_token),
    ) -> WorkflowCompleteResponse | JSONResponse:
        workflow = state.workflows.get(workflow_id)
        if workflow is None:
            raise HTTPException(status_code=404, detail="Workflow not found")
        if workflow["branch"] != "A":
            resp = {"detail": "Wrong branch", "error_code": "BRANCH_MISMATCH"}
            state.log_call(
                "POST",
                f"/workflows/{workflow_id}/complete-a",
                None,
                resp,
                422,
            )
            return JSONResponse(status_code=422, content=resp)
        workflow["status"] = "completed"
        response = WorkflowCompleteResponse(
            workflow_id=workflow_id,
            branch="A",
            status="completed",
        )
        state.log_call(
            "POST",
            f"/workflows/{workflow_id}/complete-a",
            None,
            response.model_dump(),
            200,
        )
        return response

    @app.post("/workflows/{workflow_id}/complete-b", response_model=WorkflowCompleteResponse)
    def complete_workflow_b(
        workflow_id: str,
        state=Depends(_verify_session_token),
    ) -> WorkflowCompleteResponse | JSONResponse:
        workflow = state.workflows.get(workflow_id)
        if workflow is None:
            raise HTTPException(status_code=404, detail="Workflow not found")
        if workflow["branch"] != "B":
            resp = {"detail": "Wrong branch", "error_code": "BRANCH_MISMATCH"}
            state.log_call(
                "POST",
                f"/workflows/{workflow_id}/complete-b",
                None,
                resp,
                422,
            )
            return JSONResponse(status_code=422, content=resp)
        workflow["status"] = "completed"
        response = WorkflowCompleteResponse(
            workflow_id=workflow_id,
            branch="B",
            status="completed",
        )
        state.log_call(
            "POST",
            f"/workflows/{workflow_id}/complete-b",
            None,
            response.model_dump(),
            200,
        )
        return response

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "timestamp": str(time.time())}

    return app


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    run_server()
