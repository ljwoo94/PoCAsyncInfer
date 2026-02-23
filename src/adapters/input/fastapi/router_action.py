from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException

from src.domain.entities import ActionRequest
from src.domain.errors import FeatureUnavailableError, StaleFeatureError, ValidationError


class ActionChunkRequestModel(BaseModel):
    robot_id: str
    state: list[float]
    num_steps: int = Field(default=10, ge=1, le=64)
    max_feature_age_ms: int | None = Field(default=None, ge=1)
    timeout_ms: int = Field(default=150, ge=1, le=5000)


class ActionChunkResponseModel(BaseModel):
    robot_id: str
    action: list[list[float]] | list[float]
    feature_version: int
    feature_age_ms: float
    generated_at_ns: int
    metadata: dict[str, Any]


class HealthModel(BaseModel):
    ok: bool


def build_action_router(
    *,
    action_service: Any,
    response_mapper: Any,
    metrics: Any,
    default_max_feature_age_ms: int = 250,
) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/action/chunk", response_model=ActionChunkResponseModel)
    def infer_action(req: ActionChunkRequestModel) -> dict[str, Any]:
        try:
            request = ActionRequest(
                robot_id=req.robot_id,
                state=np.asarray(req.state, dtype=np.float32),
                num_steps=req.num_steps,
                max_feature_age_ms=req.max_feature_age_ms or default_max_feature_age_ms,
                timeout_ms=req.timeout_ms,
            )
            chunk = action_service.infer(request)
            metrics.inc("api.action.requests")
            return response_mapper.to_response(chunk)
        except (FeatureUnavailableError, StaleFeatureError, ValidationError) as exc:
            metrics.inc("api.action.rejected")
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except TimeoutError as exc:
            metrics.inc("api.action.timeout")
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except Exception as exc:
            metrics.inc("api.action.errors")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.get("/v1/health", response_model=HealthModel)
    def health() -> dict[str, bool]:
        return {"ok": True}

    @router.get("/v1/metrics")
    def metrics_snapshot() -> dict[str, Any]:
        return metrics.snapshot()

    return router
