"""Pydantic request/response models for the mock API server."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SessionCreateRequest(BaseModel):
    task_id: str
    archetype: str | None = None
    task_config: dict[str, Any] = Field(default_factory=dict)


class SessionCreateResponse(BaseModel):
    session_id: str
    session_token: str
    task_id: str
    api_base_url: str = "http://localhost:18923"


class UserCreateRequest(BaseModel):
    email: str
    name: str | None = None


class UserResponse(BaseModel):
    id: str
    email: str
    status: Literal["pending", "active", "deleted"] = "pending"
    name: str | None = None


class UserActivateResponse(BaseModel):
    id: str
    status: Literal["active"] = "active"


class PaginatedItemsResponse(BaseModel):
    page: int
    limit: int
    total_pages: int
    total_items: int
    items: list[dict[str, Any]]


class AggregationSubmitRequest(BaseModel):
    task_id: str
    total: float
    count: int
    item_ids: list[str] = Field(default_factory=list)


class AggregationSubmitResponse(BaseModel):
    accepted: bool
    computed_total: float
    computed_count: int


class OrderCreateRequest(BaseModel):
    product: str
    quantity: int = 1
    parent_resource_id: str | None = None


class OrderResponse(BaseModel):
    order_id: str
    product: str
    quantity: int
    status: Literal["created", "paid", "cancelled"] = "created"


class PaymentCreateRequest(BaseModel):
    order_id: str
    amount: float


class PaymentResponse(BaseModel):
    payment_id: str
    order_id: str
    status: Literal["pending", "completed", "failed"] = "pending"


class PaymentStatusResponse(BaseModel):
    payment_id: str
    status: Literal["pending", "completed", "failed"]


class WorkflowCreateRequest(BaseModel):
    workflow_type: str = "conditional"


class WorkflowStatusResponse(BaseModel):
    workflow_id: str
    branch: Literal["A", "B"]
    status: Literal["pending", "completed"] = "pending"


class WorkflowCompleteResponse(BaseModel):
    workflow_id: str
    branch: Literal["A", "B"]
    status: Literal["completed"] = "completed"


class CallLogEntry(BaseModel):
    endpoint: str
    method: str
    request_body: dict[str, Any] | None = None
    response_body: dict[str, Any] | None = None
    response_status: int = 200
    timestamp: float


class SessionLogResponse(BaseModel):
    session_id: str
    task_id: str
    calls: list[CallLogEntry]


class ErrorResponse(BaseModel):
    detail: str
    error_code: str | None = None
