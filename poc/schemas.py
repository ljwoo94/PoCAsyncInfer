from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ActRequest(BaseModel):
    """Request schema compatible with X-VLA-style /act calls."""

    session_id: str = Field(default="default")
    request_id: str | None = Field(default=None)

    proprio: Any
    language_instruction: str
    image0: Any
    image1: Any | None = None

    domain_id: int | None = Field(default=3)
    steps: int = Field(default=10, ge=1, le=128)


class ActResponse(BaseModel):
    action: list[list[float]]
    request_id: str
    session_id: str
    timings_ms: dict[str, float]

