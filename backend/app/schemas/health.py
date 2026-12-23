"""Health and readiness response schemas."""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str


class ReadinessResponse(BaseModel):
    ready: bool
    database_connected: bool
    foreign_keys_enabled: bool
    journal_mode: str
    runtime_mode: str
    camera_status: str
