"""Account-scoped historical sessions, incidents, risk history, and analytics APIs."""

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.api.deps import AuthContext, get_analytics_service, get_current_auth, get_runtime
from backend.app.schemas.analytics import (
    AlertEventResponse,
    IncidentResponse,
    PaginatedIncidentsResponse,
    PaginatedSessionsResponse,
    RestRecommendationResponse,
    RiskSnapshotResponse,
    SafetyAnalyticsOverviewResponse,
    SessionDeletionResponse,
    SessionDetailResponse,
    SessionSummaryResponse,
)
from backend.app.services import RuntimeCoordinator
from backend.services import HistoricalAnalyticsService, IncidentView, SessionSummaryView

router = APIRouter(prefix="/api/v1/analytics", tags=["Historical Analytics"])


def _to_session_schema(s: SessionSummaryView) -> SessionSummaryResponse:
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


def _to_incident_schema(i: IncidentView) -> IncidentResponse:
    return IncidentResponse(
        incident_identifier=i.incident_identifier,
        monitoring_session_id=i.monitoring_session_id,
        driver_pk=i.driver_pk,
        category=i.category,
        initial_severity=i.initial_severity,
        max_severity=i.max_severity,
        started_at=i.started_at,
        ended_at=i.ended_at,
        duration_seconds=i.duration_seconds,
        initial_risk_score=i.initial_risk_score,
        peak_risk_score=i.peak_risk_score,
        supporting_risk_factors=list(i.supporting_risk_factors),
        monitoring_availability=i.monitoring_availability,
        escalation_count=i.escalation_count,
        notification_count=i.notification_count,
        acknowledged=i.acknowledged,
        resolution_status=i.resolution_status,
        resolution_reason=i.resolution_reason,
        recommendation=i.recommendation,
        is_integrity_incident=i.is_integrity_incident,
    )


@router.get("/overview", response_model=SafetyAnalyticsOverviewResponse)
def get_analytics_overview(
    driver_id: str | None = Query(default=None),
    start_from: datetime | None = Query(default=None),
    start_to: datetime | None = Query(default=None),
    auth_ctx: AuthContext = Depends(get_current_auth),
    analytics: HistoricalAnalyticsService = Depends(get_analytics_service),
) -> SafetyAnalyticsOverviewResponse:
    """Return aggregated durations, risk metrics, and incident counts for the account."""
    summary = analytics.get_summary_analytics(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
        start_from=start_from,
        start_to=start_to,
    )
    return SafetyAnalyticsOverviewResponse(
        total_sessions=summary.total_sessions,
        total_monitoring_duration_sec=summary.total_monitoring_duration_sec,
        low_risk_duration_sec=summary.low_risk_duration_sec,
        moderate_risk_duration_sec=summary.moderate_risk_duration_sec,
        high_risk_duration_sec=summary.high_risk_duration_sec,
        critical_risk_duration_sec=summary.critical_risk_duration_sec,
        partial_monitoring_duration_sec=summary.partial_monitoring_duration_sec,
        unavailable_monitoring_duration_sec=summary.unavailable_monitoring_duration_sec,
        valid_risk_observation_count=summary.valid_risk_observation_count,
        partial_risk_observation_count=summary.partial_risk_observation_count,
        average_valid_risk_score=summary.average_valid_risk_score,
        maximum_valid_risk_score=summary.maximum_valid_risk_score,
        incident_counts_by_category=summary.incident_counts_by_category,
    )


@router.get("/sessions", response_model=PaginatedSessionsResponse)
def list_monitoring_sessions(
    driver_id: str | None = Query(default=None),
    start_from: datetime | None = Query(default=None),
    start_to: datetime | None = Query(default=None),
    session_status: str | None = Query(default=None),
    search: str | None = Query(default=None, max_length=120),
    sort_by: str = Query(
        default="started_at",
        pattern="^(started_at|duration_seconds|average_risk_score|maximum_risk_score|total_incidents)$",
    ),
    sort_dir: str = Query(default="desc", pattern="^(asc|desc)$"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    auth_ctx: AuthContext = Depends(get_current_auth),
    analytics: HistoricalAnalyticsService = Depends(get_analytics_service),
) -> PaginatedSessionsResponse:
    """List authorized monitoring sessions with driver, date, status, search, sort, and pagination."""
    rows, total = analytics.list_sessions_page(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
        start_from=start_from,
        start_to=start_to,
        session_status=session_status,
        search=search,
        sort_by=sort_by,
        sort_dir=sort_dir,
        limit=limit,
        offset=offset,
    )
    items = [_to_session_schema(r) for r in rows]
    return PaginatedSessionsResponse(
        items=items, limit=limit, offset=offset, count=len(items), total=total
    )


@router.get("/sessions/{session_id}", response_model=SessionDetailResponse)
def get_session_detail(
    session_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    analytics: HistoricalAnalyticsService = Depends(get_analytics_service),
) -> SessionDetailResponse:
    """Retrieve complete session details distinguishing unique incidents vs alert events."""
    detail = analytics.get_session_detail(user_id=auth_ctx.user.id, session_id=session_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Monitoring session not found.",
        )
    return SessionDetailResponse(
        session=_to_session_schema(detail.session),
        incidents=[_to_incident_schema(i) for i in detail.incidents],
        alert_events=[
            AlertEventResponse(
                alert_identifier=e.alert_identifier,
                monitoring_session_id=e.monitoring_session_id,
                category=e.category,
                severity=e.severity,
                event_type=e.event_type,
                sequence_number=e.sequence_number,
                message=e.message,
                recommendation=e.recommendation,
                observed_risk_score=e.observed_risk_score,
                notification_status=e.notification_status,
                occurred_at=e.occurred_at,
            )
            for e in detail.alert_events
        ],
        risk_snapshots=[
            RiskSnapshotResponse(
                observed_at=s.observed_at,
                risk_score=s.risk_score,
                risk_level=s.risk_level,
                monitoring_availability=s.monitoring_availability,
                is_partial_score=s.is_partial_score,
                fatigue_component_score=s.fatigue_component_score,
                attention_component_score=s.attention_component_score,
                phone_activity_component_score=s.phone_activity_component_score,
                risk_trend=s.risk_trend,
                dominant_risk_factors=list(s.dominant_risk_factors),
            )
            for s in detail.risk_snapshots
        ],
        rest_recommendations=[
            RestRecommendationResponse(
                monitoring_session_id=r.monitoring_session_id,
                driver_pk=r.driver_pk,
                recommendation_reason=r.recommendation_reason,
                recommendation_status=r.recommendation_status,
                recommended_at=r.recommended_at,
                break_reported_at=r.break_reported_at,
                reassessment_required_at=r.reassessment_required_at,
            )
            for r in detail.rest_recommendations
        ],
    )


@router.delete("/sessions/{session_id}", response_model=SessionDeletionResponse)
def delete_monitoring_session(
    session_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    analytics: HistoricalAnalyticsService = Depends(get_analytics_service),
    runtime: RuntimeCoordinator = Depends(get_runtime),
) -> SessionDeletionResponse:
    """Delete a non-active owned monitoring session and its cascaded history."""
    snap = runtime.get_runtime_snapshot(user_id=auth_ctx.user.id)
    if snap.session_id == session_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Stop the active monitoring session before deleting it.",
        )
    deleted = analytics.delete_monitoring_session(user_id=auth_ctx.user.id, session_id=session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Monitoring session not found.",
        )
    return SessionDeletionResponse(session_id=session_id, deleted=True)


@router.get("/incidents", response_model=PaginatedIncidentsResponse)
def list_incidents(
    driver_id: str | None = Query(default=None),
    category: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    resolution_status: str | None = Query(default=None),
    start_from: datetime | None = Query(default=None),
    start_to: datetime | None = Query(default=None),
    search: str | None = Query(default=None, max_length=120),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    auth_ctx: AuthContext = Depends(get_current_auth),
    analytics: HistoricalAnalyticsService = Depends(get_analytics_service),
) -> PaginatedIncidentsResponse:
    """List persisted safety incidents filtered by driver, category, severity, status, or date."""
    rows, total = analytics.list_incidents_page(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
        category=category,
        severity=severity,
        resolution_status=resolution_status,
        start_from=start_from,
        start_to=start_to,
        search=search,
        limit=limit,
        offset=offset,
    )
    items = [_to_incident_schema(r) for r in rows]
    return PaginatedIncidentsResponse(
        items=items, limit=limit, offset=offset, count=len(items), total=total
    )


@router.get("/incidents/categories", response_model=dict[str, int])
def get_incident_category_breakdown(
    driver_id: str | None = Query(default=None),
    start_from: datetime | None = Query(default=None),
    start_to: datetime | None = Query(default=None),
    auth_ctx: AuthContext = Depends(get_current_auth),
    analytics: HistoricalAnalyticsService = Depends(get_analytics_service),
) -> dict[str, int]:
    """Return unique persisted incident counts grouped by category."""
    return analytics.get_summary_analytics(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
        start_from=start_from,
        start_to=start_to,
    ).incident_counts_by_category


@router.get("/sessions/{session_id}/risk-history", response_model=list[RiskSnapshotResponse])
def get_session_risk_history(
    session_id: str,
    limit: int = Query(default=500, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    auth_ctx: AuthContext = Depends(get_current_auth),
    analytics: HistoricalAnalyticsService = Depends(get_analytics_service),
) -> list[RiskSnapshotResponse]:
    """Retrieve persisted periodic and transition risk snapshots for one owned session."""
    detail = analytics.get_session_detail(user_id=auth_ctx.user.id, session_id=session_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Monitoring session not found.",
        )
    snaps = analytics.list_risk_history(
        user_id=auth_ctx.user.id,
        session_id=session_id,
        limit=limit,
        offset=offset,
    )
    return [
        RiskSnapshotResponse(
            observed_at=s.observed_at,
            risk_score=s.risk_score,
            risk_level=s.risk_level,
            monitoring_availability=s.monitoring_availability,
            is_partial_score=s.is_partial_score,
            fatigue_component_score=s.fatigue_component_score,
            attention_component_score=s.attention_component_score,
            phone_activity_component_score=s.phone_activity_component_score,
            risk_trend=s.risk_trend,
            dominant_risk_factors=list(s.dominant_risk_factors),
        )
        for s in snaps
    ]


@router.get("/sessions/{session_id}/alert-events", response_model=list[AlertEventResponse])
def get_session_alert_events(
    session_id: str,
    auth_ctx: AuthContext = Depends(get_current_auth),
    analytics: HistoricalAnalyticsService = Depends(get_analytics_service),
) -> list[AlertEventResponse]:
    """Retrieve persisted alert lifecycle events for one owned session."""
    detail = analytics.get_session_detail(user_id=auth_ctx.user.id, session_id=session_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Monitoring session not found.",
        )
    return [
        AlertEventResponse(
            alert_identifier=e.alert_identifier,
            monitoring_session_id=e.monitoring_session_id,
            category=e.category,
            severity=e.severity,
            event_type=e.event_type,
            sequence_number=e.sequence_number,
            message=e.message,
            recommendation=e.recommendation,
            observed_risk_score=e.observed_risk_score,
            notification_status=e.notification_status,
            occurred_at=e.occurred_at,
        )
        for e in detail.alert_events
    ]


@router.get("/rest-history", response_model=list[RestRecommendationResponse])
def get_rest_history(
    driver_id: str | None = Query(default=None),
    start_from: datetime | None = Query(default=None),
    start_to: datetime | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    auth_ctx: AuthContext = Depends(get_current_auth),
    analytics: HistoricalAnalyticsService = Depends(get_analytics_service),
) -> list[RestRecommendationResponse]:
    """Retrieve rest recommendation and self-reported break history."""
    rows = analytics.list_rest_history(
        user_id=auth_ctx.user.id,
        driver_identifier=driver_id,
        start_from=start_from,
        start_to=start_to,
        limit=limit,
        offset=offset,
    )
    return [
        RestRecommendationResponse(
            monitoring_session_id=r.monitoring_session_id,
            driver_pk=r.driver_pk,
            recommendation_reason=r.recommendation_reason,
            recommendation_status=r.recommendation_status,
            recommended_at=r.recommended_at,
            break_reported_at=r.break_reported_at,
            reassessment_required_at=r.reassessment_required_at,
        )
        for r in rows
    ]
