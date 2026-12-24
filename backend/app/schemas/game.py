"""Pydantic schemas for parked rest-break Snake game endpoints."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class StartSnakeGameRequest(BaseModel):
    driver_identifier: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    parked_confirmed: bool
    related_session_id: str | None = Field(default=None, max_length=64)

    @field_validator("driver_identifier", mode="before")
    @classmethod
    def _strip_driver_identifier(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class FinishSnakeGameRequest(BaseModel):
    score: int = Field(ge=0, le=20)
    completion_status: Literal["completed", "cancelled", "abandoned"]


class SnakeGameActivityResponse(BaseModel):
    id: str
    driver_identifier: str
    display_name: str
    monitoring_session_id: str | None = None
    rest_recommendation_id: int | None = None
    parked_confirmed: bool
    verification_note: str
    started_at: datetime
    ended_at: datetime | None = None
    duration_seconds: float
    score: int
    target_score: int
    completion_status: str
    disclaimer: str = (
        "Optional parked rest-break activity only; does not assess alertness, "
        "clear fatigue incidents, or certify fitness to drive."
    )


class SnakeGameRuntimeStatusResponse(BaseModel):
    runtime_mode: str
    active: bool
    activity_id: str | None = None
    driver_identifier: str | None = None
    latest_pose: dict[str, Any] | None = None
