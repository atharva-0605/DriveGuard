"""Driver profile, biometric enrollment, liveness authentication, and calibration schemas."""

from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class CreateDriverRequest(BaseModel):
    driver_identifier: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    display_name: str = Field(min_length=1, max_length=120)

    @field_validator("driver_identifier", "display_name", mode="before")
    @classmethod
    def _strip_text(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value


class DeleteDriverRequest(BaseModel):
    confirm: bool
    delete_local_files: bool = False


class StartEnrollmentRequest(BaseModel):
    consent_confirmed: bool
    overwrite: bool = False
    target_samples: int | None = Field(default=None, ge=3, le=20)


class DriverProfileResponse(BaseModel):
    id: int
    user_id: int
    driver_identifier: str
    display_name: str
    biometric_enrollment_status: str
    biometric_consent_at: datetime | None = None
    fatigue_calibration_status: str
    attention_calibration_status: str
    local_biometric_present: bool
    local_fatigue_calibrated: bool
    local_attention_calibrated: bool
    is_active: bool
    created_at: datetime
    updated_at: datetime


class DriverDeletionResponse(BaseModel):
    driver_identifier: str
    database_deleted: bool
    deleted_files: list[str]
    partial_failures: list[str]
    fully_deleted: bool


class WorkflowActionResponse(BaseModel):
    runtime_mode: str
    driver_identifier: str
    started: bool
    message: str


class EnrollmentStatusResponse(BaseModel):
    runtime_mode: str
    driver_identifier: str | None = None
    active: bool
    completed: bool
    captured_samples: int = 0
    target_samples: int = 0
    quality_passed: bool | None = None
    message: str


class BiometricAuthStatusResponse(BaseModel):
    runtime_mode: str
    driver_identifier: str | None = None
    state: str
    authenticated: bool
    similarity: float | None = None
    challenge: str | None = None
    challenge_index: int | None = None
    total_challenges: int | None = None
    remaining_sec: float | None = None
    proof_ready: bool = False
    message: str


class CalibrationStatusResponse(BaseModel):
    driver_identifier: str
    fatigue_calibrated: bool
    attention_calibrated: bool
    active_calibration: str | None = None
    sample_count: int = 0
    target_samples: int = 0
    valid_duration_sec: float = 0.0
    target_duration_sec: float = 0.0
    completed: bool = False
    failed: bool = False
    message: str
