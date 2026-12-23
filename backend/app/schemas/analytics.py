"""Historical session, incident, alert, risk snapshot, and analytics schemas."""

from datetime import datetime

from pydantic import BaseModel


class SessionSummaryResponse(BaseModel):
    id: str
    driver_pk: int
    started_at: datetime
    ended_at: datetime | None = None
    duration_seconds: float
    session_status: str
    termination_reason: str
    driver_authentication_status: str
    average_risk_score: float | None = None
    maximum_risk_score: float | None = None
    valid_risk_observation_count: int
    partial_risk_observation_count: int
    low_risk_duration: float
    moderate_risk_duration: float
    high_risk_duration: float
    critical_risk_duration: float
    partial_monitoring_duration: float
    unavailable_monitoring_duration: float
    total_incidents: int
    total_alerts: int
    rest_recommendation_count: int


class IncidentResponse(BaseModel):
    incident_identifier: str
    monitoring_session_id: str
    driver_pk: int
    category: str
    initial_severity: str
    max_severity: str
    started_at: datetime
    ended_at: datetime | None = None
    duration_seconds: float
    initial_risk_score: float | None = None
    peak_risk_score: float | None = None
    supporting_risk_factors: list[str]
    monitoring_availability: str
    escalation_count: int
    notification_count: int
    acknowledged: bool
    resolution_status: str
    resolution_reason: str
    recommendation: str
    is_integrity_incident: bool


class AlertEventResponse(BaseModel):
    alert_identifier: str
    monitoring_session_id: str
    category: str
    severity: str
    event_type: str
    sequence_number: int
    message: str
    recommendation: str
    observed_risk_score: float | None = None
    notification_status: str
    occurred_at: datetime


class RiskSnapshotResponse(BaseModel):
    observed_at: datetime
    risk_score: float | None = None
    risk_level: str | None = None
    monitoring_availability: str
    is_partial_score: bool
    fatigue_component_score: float | None = None
    attention_component_score: float | None = None
    phone_activity_component_score: float | None = None
    risk_trend: str
    dominant_risk_factors: list[str]


class RestRecommendationResponse(BaseModel):
    monitoring_session_id: str
    driver_pk: int
    recommendation_reason: str
    recommendation_status: str
    recommended_at: datetime
    break_reported_at: datetime | None = None
    reassessment_required_at: datetime | None = None


class SessionDetailResponse(BaseModel):
    session: SessionSummaryResponse
    incidents: list[IncidentResponse]
    alert_events: list[AlertEventResponse]
    risk_snapshots: list[RiskSnapshotResponse]
    rest_recommendations: list[RestRecommendationResponse]


class SafetyAnalyticsOverviewResponse(BaseModel):
    total_sessions: int
    total_monitoring_duration_sec: float
    low_risk_duration_sec: float
    moderate_risk_duration_sec: float
    high_risk_duration_sec: float
    critical_risk_duration_sec: float
    partial_monitoring_duration_sec: float
    unavailable_monitoring_duration_sec: float
    valid_risk_observation_count: int
    partial_risk_observation_count: int
    average_valid_risk_score: float | None = None
    maximum_valid_risk_score: float | None = None
    incident_counts_by_category: dict[str, int]


class PaginatedSessionsResponse(BaseModel):
    items: list[SessionSummaryResponse]
    limit: int
    offset: int
    count: int
    total: int = 0


class PaginatedIncidentsResponse(BaseModel):
    items: list[IncidentResponse]
    limit: int
    offset: int
    count: int
    total: int = 0


class SessionDeletionResponse(BaseModel):
    session_id: str
    deleted: bool
