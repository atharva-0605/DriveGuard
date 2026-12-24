"""Real-time monitoring session control and status schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from backend.app.schemas.game import SnakeGameActivityResponse


class StartMonitoringRequest(BaseModel):
    driver_identifier: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    mute_alerts: bool = False

    @field_validator("driver_identifier", mode="before")
    @classmethod
    def _strip_driver_identifier(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class AudioPreferenceRequest(BaseModel):
    muted: bool


class MonitoringActionResponse(BaseModel):
    success: bool
    message: str
    data: dict[str, Any] | None = None


class MonitoringSessionStatusResponse(BaseModel):
    runtime_mode: str
    active: bool
    session_id: str | None = None
    driver_identifier: str | None = None
    started_at: datetime | None = None
    duration_seconds: float = 0.0
    audio_muted: bool = False
    preview_fps: float = 0.0
    monitoring_hz: float = 0.0
    yolo_hz: float = 0.0
    latest_telemetry: dict[str, Any] | None = None


class PersistenceSummarySchema(BaseModel):
    write_batches: int
    snapshots_written: int
    incidents_written: int
    alert_events_written: int
    rest_records_written: int
    coalesced_snapshots: int
    coalesced_incidents: int = 0
    failed_batches: int
    last_error: str | None = None
    unflushed_critical_items: int
    unflushed_snapshots: int
    worker_running: bool


class MonitoringStopResponse(BaseModel):
    session_id: str
    driver_identifier: str
    final_status: str
    termination_reason: str
    started_at: datetime
    ended_at: datetime
    duration_seconds: float
    total_incidents: int = 0
    total_alerts: int = 0
    rest_recommendation_count: int = 0
    persistence_metrics: PersistenceSummarySchema
    unflushed_warnings: list[str]


class LaunchSnakeFromMonitoringRequest(BaseModel):
    parked_confirmed: bool


class LaunchSnakeFromMonitoringResponse(BaseModel):
    monitoring_stop: MonitoringStopResponse
    snake_activity: SnakeGameActivityResponse
