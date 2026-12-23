"""Authenticated monitoring session lifecycle and alert interaction endpoints."""

from fastapi import APIRouter, Depends

from backend.app.api.deps import AuthContext, get_analytics_service, get_current_auth, get_runtime
from backend.app.schemas.analytics import SessionSummaryResponse
from backend.app.schemas.game import SnakeGameActivityResponse
from backend.app.schemas.monitoring import (
    AudioPreferenceRequest,
    LaunchSnakeFromMonitoringRequest,
    LaunchSnakeFromMonitoringResponse,
    MonitoringActionResponse,
    MonitoringSessionStatusResponse,
    MonitoringStopResponse,
    PersistenceSummarySchema,
    StartMonitoringRequest,
)
from backend.app.services import RuntimeCoordinator
from backend.database import SessionStatus
from backend.services import HistoricalAnalyticsService, SessionTerminationReport

router = APIRouter(prefix="/api/v1/monitoring", tags=["Monitoring Control"])


@router.post("/start", response_model=MonitoringActionResponse)
def start_monitoring_session(
    payload: StartMonitoringRequest,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> MonitoringActionResponse:
    """Start authenticated monitoring using a fresh backend-issued biometric proof."""
    started = runtime.start_monitoring(
        user_id=auth_ctx.user.id,
        driver_identifier=payload.driver_identifier,
        mute_alerts=payload.mute_alerts,
    )
    return MonitoringActionResponse(
        success=True,
        message="Authenticated monitoring session started.",
        data={
            "session_id": started["session_id"],
            "driver_identifier": started["driver_identifier"],
            "started_at": started["started_at"].isoformat(),
            "auth_status": started["auth_status"],
        },
    )


@router.get("/status", response_model=MonitoringSessionStatusResponse)
def get_monitoring_status(
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> MonitoringSessionStatusResponse:
    """Inspect active runtime mode, performance metrics, and latest telemetry."""
    snap = runtime.get_runtime_snapshot(user_id=auth_ctx.user.id)
    active = snap.mode.value == "monitoring" and snap.owner_user_id == auth_ctx.user.id
    return MonitoringSessionStatusResponse(
        runtime_mode=snap.mode.value,
        active=active,
        session_id=snap.session_id if active else None,
        driver_identifier=snap.driver_identifier if active else None,
        started_at=snap.started_at if active else None,
        duration_seconds=snap.duration_seconds if active else 0.0,
        audio_muted=snap.audio_muted if active else False,
        preview_fps=snap.preview_fps,
        monitoring_hz=snap.monitoring_hz,
        yolo_hz=snap.yolo_hz,
        latest_telemetry=snap.latest_telemetry if active else None,
    )


def _to_stop_response(report: SessionTerminationReport) -> MonitoringStopResponse:
    pm = report.persistence_metrics
    return MonitoringStopResponse(
        session_id=report.session_id,
        driver_identifier=report.driver_identifier,
        final_status=report.final_status.value,
        termination_reason=report.termination_reason,
        started_at=report.started_at,
        ended_at=report.ended_at,
        duration_seconds=report.duration_seconds,
        total_incidents=report.total_incidents,
        total_alerts=report.total_alerts,
        rest_recommendation_count=report.rest_recommendation_count,
        persistence_metrics=PersistenceSummarySchema(
            write_batches=pm.write_batches,
            snapshots_written=pm.snapshots_written,
            incidents_written=pm.incidents_written,
            alert_events_written=pm.alert_events_written,
            rest_records_written=pm.rest_records_written,
            coalesced_snapshots=pm.coalesced_snapshots,
            coalesced_incidents=pm.coalesced_incidents,
            failed_batches=pm.failed_batches,
            last_error=pm.last_error,
            unflushed_critical_items=pm.unflushed_critical_items,
            unflushed_snapshots=pm.unflushed_snapshots,
            worker_running=pm.worker_running,
        ),
        unflushed_warnings=list(report.unflushed_warnings),
    )


@router.post("/stop", response_model=MonitoringStopResponse)
def stop_monitoring_session(
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> MonitoringStopResponse:
    """End active monitoring cleanly, flush persistence, and release shared resources."""
    report = runtime.stop_monitoring(
        user_id=auth_ctx.user.id,
        status=SessionStatus.COMPLETED,
        termination_reason="SESSION_ENDED",
    )
    return _to_stop_response(report)


@router.post("/rest-break/launch-snake", response_model=LaunchSnakeFromMonitoringResponse)
def launch_snake_from_rest_intervention(
    payload: LaunchSnakeFromMonitoringRequest,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> LaunchSnakeFromMonitoringResponse:
    """Stop and persist monitoring after explicit parked confirmation and launch Snake break."""
    result = runtime.launch_snake_from_monitoring(
        user_id=auth_ctx.user.id,
        parked_confirmed=payload.parked_confirmed,
    )
    report = result["monitoring_stop"]
    view = result["snake_activity"]
    return LaunchSnakeFromMonitoringResponse(
        monitoring_stop=_to_stop_response(report),
        snake_activity=SnakeGameActivityResponse(
            id=view.id,
            driver_identifier=view.driver_identifier,
            display_name=view.display_name,
            monitoring_session_id=view.monitoring_session_id,
            rest_recommendation_id=view.rest_recommendation_id,
            parked_confirmed=view.parked_confirmed,
            verification_note=view.verification_note,
            started_at=view.started_at,
            ended_at=view.ended_at,
            duration_seconds=view.duration_seconds,
            score=view.score,
            target_score=view.target_score,
            completion_status=view.completion_status,
        ),
    )


@router.post("/alerts/acknowledge", response_model=MonitoringActionResponse)
def acknowledge_primary_alert(
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> MonitoringActionResponse:
    """Acknowledge the active primary alert without clearing risk."""
    data = runtime.acknowledge_alert(user_id=auth_ctx.user.id)
    return MonitoringActionResponse(
        success=True,
        message="Acknowledgement processed without clearing underlying risk.",
        data=data,
    )


@router.post("/rest/report-break", response_model=MonitoringActionResponse)
def report_break_taken(
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> MonitoringActionResponse:
    """Log a self-reported rest break without certifying fitness to drive."""
    data = runtime.report_break_taken(user_id=auth_ctx.user.id)
    return MonitoringActionResponse(
        success=True,
        message=data["message"],
        data=data,
    )


@router.post("/rest-break/dismiss", response_model=MonitoringActionResponse)
def dismiss_rest_intervention(
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> MonitoringActionResponse:
    """Dismiss the active rest-break intervention notification without clearing risk."""
    data = runtime.dismiss_rest_intervention(user_id=auth_ctx.user.id)
    return MonitoringActionResponse(
        success=True,
        message="Rest-break intervention notification dismissed.",
        data=data,
    )


@router.post("/audio", response_model=MonitoringActionResponse)
def set_audio_preference(
    payload: AudioPreferenceRequest,
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> MonitoringActionResponse:
    """Mute or unmute audible alerts for the active monitoring session."""
    muted = runtime.set_audio_muted(user_id=auth_ctx.user.id, muted=payload.muted)
    return MonitoringActionResponse(
        success=True,
        message=f"Alert audio {'muted' if muted else 'enabled'}.",
        data={"muted": muted},
    )


@router.get("/summary", response_model=SessionSummaryResponse | None)
def get_active_or_latest_summary(
    auth_ctx: AuthContext = Depends(get_current_auth),
    runtime: RuntimeCoordinator = Depends(get_runtime),
    analytics: HistoricalAnalyticsService = Depends(get_analytics_service),
) -> SessionSummaryResponse | None:
    """Return persisted summary for the active session or most recent owned session."""
    snap = runtime.get_runtime_snapshot(user_id=auth_ctx.user.id)
    if snap.session_id is not None:
        detail = analytics.get_session_detail(user_id=auth_ctx.user.id, session_id=snap.session_id)
        if detail is not None:
            s = detail.session
            return SessionSummaryResponse(**{
                "id": s.id,
                "driver_pk": s.driver_pk,
                "started_at": s.started_at,
                "ended_at": s.ended_at,
                "duration_seconds": s.duration_seconds,
                "session_status": s.session_status,
                "termination_reason": s.termination_reason,
                "driver_authentication_status": s.driver_authentication_status,
                "average_risk_score": s.average_risk_score,
                "maximum_risk_score": s.maximum_risk_score,
                "valid_risk_observation_count": s.valid_risk_observation_count,
                "partial_risk_observation_count": s.partial_risk_observation_count,
                "low_risk_duration": s.low_risk_duration,
                "moderate_risk_duration": s.moderate_risk_duration,
                "high_risk_duration": s.high_risk_duration,
                "critical_risk_duration": s.critical_risk_duration,
                "partial_monitoring_duration": s.partial_monitoring_duration,
                "unavailable_monitoring_duration": s.unavailable_monitoring_duration,
                "total_incidents": s.total_incidents,
                "total_alerts": s.total_alerts,
                "rest_recommendation_count": s.rest_recommendation_count,
            })

    recent = analytics.list_sessions(user_id=auth_ctx.user.id, limit=1, offset=0)
    if not recent:
        return None
    s = recent[0]
    return SessionSummaryResponse(
        id=s.id,
        driver_pk=s.driver_pk,
        started_at=s.started_at,
        ended_at=s.ended_at,
        duration_seconds=s.duration_seconds,
        session_status=s.session_status,
        termination_reason=s.termination_reason,
        driver_authentication_status=s.driver_authentication_status,
        average_risk_score=s.average_risk_score,
        maximum_risk_score=s.maximum_risk_score,
        valid_risk_observation_count=s.valid_risk_observation_count,
        partial_risk_observation_count=s.partial_risk_observation_count,
        low_risk_duration=s.low_risk_duration,
        moderate_risk_duration=s.moderate_risk_duration,
        high_risk_duration=s.high_risk_duration,
        critical_risk_duration=s.critical_risk_duration,
        partial_monitoring_duration=s.partial_monitoring_duration,
        unavailable_monitoring_duration=s.unavailable_monitoring_duration,
        total_incidents=s.total_incidents,
        total_alerts=s.total_alerts,
        rest_recommendation_count=s.rest_recommendation_count,
    )
