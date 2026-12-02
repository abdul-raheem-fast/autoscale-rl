"""Pydantic schemas for the policy-serving API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Observation(BaseModel):
    """Raw service signals a caller (load balancer, monitoring agent, demo UI)
    sends for one decision. The API converts them to the policy's 7-d state."""

    request_rate: float = Field(ge=0, le=1_000_000, description="Requests per minute")
    p95_latency_ms: float = Field(ge=0, le=60_000, description="Current p95 latency")
    utilization: float = Field(ge=0, le=2.0, description="Per-instance utilisation (0-1 nominal)")
    queue_length: float = Field(ge=0, description="Backlog of unserved requests")
    active_instances: int = Field(ge=1, le=1000, description="Currently active containers")
    minute_of_day: int = Field(ge=0, le=1439, description="Minute of day, 0-1439")


class ModelInfo(BaseModel):
    source: str
    run_id: str | None = None
    loaded_at: str
    path: str | None = None


class Prediction(BaseModel):
    action: int
    action_name: str
    q_values: list[float]
    inference_latency_ms: float
    model: ModelInfo


class RetrainRequest(BaseModel):
    reason: str = "manual"


class RetrainResponse(BaseModel):
    status: str
    mode: str
    detail: str
