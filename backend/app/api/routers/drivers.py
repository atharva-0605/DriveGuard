"""Account-owned driver profiles, biometric enrollment/auth, and calibration endpoints."""

from fastapi import APIRouter, Depends, status

from backend.app.api.deps import AuthContext, get_current_auth, get_driver_service, get_runtime
from backend.app.schemas.driver import (
    BiometricAuthStatusResponse,
    CalibrationStatusResponse,
    CreateDriverRequest,
    DeleteDriverRequest,
    DriverDeletionResponse,
    DriverProfileResponse,
    EnrollmentStatusResponse,
    StartEnrollmentRequest,
    WorkflowActionResponse,
)
from backend.app.services import RuntimeCoordinator
from backend.services import DriverProfileManagementService, DriverProfileView

router = APIRouter(prefix="/api/v1/drivers", tags=["Drivers & Biometrics"])


def _to_driver_response(v: DriverProfileView) -> DriverProfileResponse:
    return DriverProfileResponse(
        id=v.id,
        user_id=v.user_id,
        driver_identifier=v.driver_identifier,
        display_name=v.display_name,
        biometric_enrollment_status=v.biometric_enrollment_status,
        biometric_consent_at=v.biometric_consent_at,
        fatigue_calibration_status=v.fatigue_calibration_status,
        attention_calibration_status=v.attention_calibration_status,
        local_biometric_present=v.local_biometric_present,
        local_fatigue_calibrated=v.local_fatigue_calibrated,
        local_attention_calibrated=v.local_attention_calibrated,
        is_active=v.is_active,
        created_at=v.created_at,
        updated_at=v.updated_at,
    )


@router.get("", response_model=list[DriverProfileResponse])
def list_drivers(
    auth_ctx: AuthContext = Depends(get_current_auth),
    driver_service: DriverProfileManagementService = Depends(get_driver_service),
) -> list[DriverProfileResponse]:
    """List driver profiles owned by the authenticated account."""
    return [
        _to_driver_response(p)
        for p in driver_service.list_profiles(user_id=auth_ctx.user.id)
    ]


@router.post("", response_model=DriverProfileResponse, status_code=status.HTTP_201_CREATED)
def create_driver(
    payload: CreateDriverRequest,
    auth_ctx: AuthContext = Depends(get_current_auth),
    driver_service: DriverProfileManagementService = Depends(get_driver_service),
) -> DriverProfileResponse:
    """Create a new unlinked driver profile owned by the authenticated account."""
    view = driver_service.create_profile(
        user_id=auth_ctx.user.id,
        driver_identifier=payload.driver_identifier,
        display_name=payload.display_name,
    )
    return _to_driver_response(view)


@router.get("/{driver_id}", response_model=DriverProfileResponse)
def get_driver(
    driver_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    driver_service: DriverProfileManagementService = Depends(get_driver_service),
) -> DriverProfileResponse:
    """Retrieve details for an account-owned driver profile."""
    view = driver_service.get_owned_profile(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
    )
    return _to_driver_response(view)


@router.delete("/{driver_id}", response_model=DriverDeletionResponse)
def delete_driver(
    driver_id: str,
    payload: DeleteDriverRequest,
    auth_ctx: AuthContext = Depends(get_current_auth),
    driver_service: DriverProfileManagementService = Depends(get_driver_service),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> DriverDeletionResponse:
    """Delete an account-owned driver profile with explicit confirmation."""
    snap = runtime.get_runtime_snapshot(user_id=auth_ctx.user.id)
    if snap.driver_identifier == driver_id and snap.mode.value != "idle":
        runtime.cancel_workflow(user_id=auth_ctx.user.id)

    report = driver_service.delete_profile(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
        confirm=payload.confirm,
        delete_local_files=payload.delete_local_files,
    )
    return DriverDeletionResponse(
        driver_identifier=report.driver_identifier,
        database_deleted=report.database_deleted,
        deleted_files=list(report.deleted_files),
        partial_failures=list(report.partial_failures),
        fully_deleted=report.fully_deleted,
    )


@router.post("/{driver_id}/enroll/start", response_model=WorkflowActionResponse)
def start_enrollment(
    driver_id: str,
    payload: StartEnrollmentRequest,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> WorkflowActionResponse:
    """Start live webcam YuNet + SFace facial biometric enrollment."""
    msg = runtime.start_enrollment(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
        consent_confirmed=payload.consent_confirmed,
        overwrite=payload.overwrite,
        target_samples=payload.target_samples,
    )
    return WorkflowActionResponse(
        runtime_mode="biometric_enrollment",
        driver_identifier=driver_id,
        started=True,
        message=msg,
    )


@router.get("/{driver_id}/enroll/status", response_model=EnrollmentStatusResponse)
def get_enrollment_status(
    driver_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> EnrollmentStatusResponse:
    """Inspect real-time biometric enrollment progress."""
    return EnrollmentStatusResponse(
        **runtime.get_enrollment_status(
            user_id=auth_ctx.user.id, driver_identifier=driver_id
        )
    )


@router.post("/{driver_id}/enroll/cancel", response_model=WorkflowActionResponse)
def cancel_enrollment(
    driver_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> WorkflowActionResponse:
    msg = runtime.cancel_workflow(user_id=auth_ctx.user.id)
    return WorkflowActionResponse(
        runtime_mode=runtime.get_runtime_snapshot().mode.value,
        driver_identifier=driver_id,
        started=False,
        message=msg,
    )


@router.post("/{driver_id}/authenticate/start", response_model=WorkflowActionResponse)
def start_biometric_authentication(
    driver_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> WorkflowActionResponse:
    """Start real-camera YuNet+SFace recognition + randomized liveness verification."""
    msg = runtime.start_biometric_authentication(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
    )
    return WorkflowActionResponse(
        runtime_mode="biometric_auth",
        driver_identifier=driver_id,
        started=True,
        message=msg,
    )


@router.get("/{driver_id}/authenticate/status", response_model=BiometricAuthStatusResponse)
def get_biometric_authentication_status(
    driver_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> BiometricAuthStatusResponse:
    """Retrieve live biometric authentication and liveness challenge status."""
    return BiometricAuthStatusResponse(
        **runtime.get_biometric_auth_status(
            user_id=auth_ctx.user.id, driver_identifier=driver_id
        )
    )


@router.post("/{driver_id}/authenticate/cancel", response_model=WorkflowActionResponse)
def cancel_biometric_authentication(
    driver_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> WorkflowActionResponse:
    msg = runtime.cancel_workflow(user_id=auth_ctx.user.id)
    return WorkflowActionResponse(
        runtime_mode=runtime.get_runtime_snapshot().mode.value,
        driver_identifier=driver_id,
        started=False,
        message=msg,
    )


@router.get("/{driver_id}/calibration/status", response_model=CalibrationStatusResponse)
def get_calibration_status(
    driver_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> CalibrationStatusResponse:
    """Retrieve fatigue and attention calibration status and active calibration progress."""
    return CalibrationStatusResponse(
        **runtime.get_calibration_status(
            user_id=auth_ctx.user.id, driver_identifier=driver_id
        )
    )


@router.post("/{driver_id}/calibration/fatigue/start", response_model=WorkflowActionResponse)
def start_fatigue_calibration(
    driver_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> WorkflowActionResponse:
    msg = runtime.start_calibration(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
        kind="fatigue",
    )
    return WorkflowActionResponse(
        runtime_mode="calibrating_fatigue",
        driver_identifier=driver_id,
        started=True,
        message=msg,
    )


@router.post("/{driver_id}/calibration/attention/start", response_model=WorkflowActionResponse)
def start_attention_calibration(
    driver_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> WorkflowActionResponse:
    msg = runtime.start_calibration(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
        kind="attention",
    )
    return WorkflowActionResponse(
        runtime_mode="calibrating_attention",
        driver_identifier=driver_id,
        started=True,
        message=msg,
    )


@router.post("/{driver_id}/calibration/cancel", response_model=WorkflowActionResponse)
def cancel_calibration(
    driver_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> WorkflowActionResponse:
    msg = runtime.cancel_workflow(user_id=auth_ctx.user.id)
    return WorkflowActionResponse(
        runtime_mode=runtime.get_runtime_snapshot().mode.value,
        driver_identifier=driver_id,
        started=False,
        message=msg,
    )
