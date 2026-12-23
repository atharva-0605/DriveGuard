"""Ownership-enforced historical monitoring queries and safety analytics."""

from dataclasses import dataclass
from datetime import datetime
import json

from backend.database.base import ensure_utc
from backend.database.engine import DatabaseManager
from backend.database.repositories.driver_repo import DriverRepository
from backend.database.repositories.monitoring_repo import MonitoringRepository


@dataclass(frozen=True, slots=True)
class SessionSummaryView:
    """Persistent monitoring session summary record."""

    id: str
    driver_pk: int
    started_at: datetime
    ended_at: datetime | None
    duration_seconds: float
    session_status: str
    termination_reason: str
    driver_authentication_status: str
    average_risk_score: float | None
    maximum_risk_score: float | None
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


@dataclass(frozen=True, slots=True)
class IncidentView:
    """Persisted safety incident record."""

    incident_identifier: str
    monitoring_session_id: str
    driver_pk: int
    category: str
    initial_severity: str
    max_severity: str
    started_at: datetime
    ended_at: datetime | None
    duration_seconds: float
    initial_risk_score: float | None
    peak_risk_score: float | None
    supporting_risk_factors: tuple[str, ...]
    monitoring_availability: str
    escalation_count: int
    notification_count: int
    acknowledged: bool
    resolution_status: str
    resolution_reason: str
    recommendation: str
    is_integrity_incident: bool


@dataclass(frozen=True, slots=True)
class AlertEventView:
    """Persisted alert lifecycle event record."""

    alert_identifier: str
    monitoring_session_id: str
    category: str
    severity: str
    event_type: str
    sequence_number: int
    message: str
    recommendation: str
    observed_risk_score: float | None
    notification_status: str
    occurred_at: datetime


@dataclass(frozen=True, slots=True)
class RiskSnapshotView:
    """Persisted periodic or transition risk snapshot."""

    observed_at: datetime
    risk_score: float | None
    risk_level: str | None
    monitoring_availability: str
    is_partial_score: bool
    fatigue_component_score: float | None
    attention_component_score: float | None
    phone_activity_component_score: float | None
    risk_trend: str
    dominant_risk_factors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RestRecommendationView:
    """Persisted rest recommendation record."""

    monitoring_session_id: str
    driver_pk: int
    recommendation_reason: str
    recommendation_status: str
    recommended_at: datetime
    break_reported_at: datetime | None
    reassessment_required_at: datetime | None


@dataclass(frozen=True, slots=True)
class SessionDetailView:
    """Complete authorized view of one session and its persisted child records."""

    session: SessionSummaryView
    incidents: tuple[IncidentView, ...]
    alert_events: tuple[AlertEventView, ...]
    risk_snapshots: tuple[RiskSnapshotView, ...]
    rest_recommendations: tuple[RestRecommendationView, ...]


@dataclass(frozen=True, slots=True)
class SafetyAnalyticsSummary:
    """Aggregated historical statistics distinguishing valid, partial, and unavailable periods."""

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
    average_valid_risk_score: float | None
    maximum_valid_risk_score: float | None
    incident_counts_by_category: dict[str, int]


def _parse_str_tuple(raw: str) -> tuple[str, ...]:
    try:
        items = json.loads(raw)
        if isinstance(items, list):
            return tuple(str(x) for x in items)
    except Exception:
        pass
    return ()


def _to_session_view(rec) -> SessionSummaryView:
    return SessionSummaryView(
        id=rec.id,
        driver_pk=rec.driver_id,
        started_at=ensure_utc(rec.started_at) or rec.started_at,
        ended_at=ensure_utc(rec.ended_at),
        duration_seconds=rec.duration_seconds,
        session_status=rec.session_status,
        termination_reason=rec.termination_reason,
        driver_authentication_status=rec.driver_authentication_status,
        average_risk_score=rec.average_risk_score,
        maximum_risk_score=rec.maximum_risk_score,
        valid_risk_observation_count=rec.valid_risk_observation_count,
        partial_risk_observation_count=rec.partial_risk_observation_count,
        low_risk_duration=rec.low_risk_duration,
        moderate_risk_duration=rec.moderate_risk_duration,
        high_risk_duration=rec.high_risk_duration,
        critical_risk_duration=rec.critical_risk_duration,
        partial_monitoring_duration=rec.partial_monitoring_duration,
        unavailable_monitoring_duration=rec.unavailable_monitoring_duration,
        total_incidents=rec.total_incidents,
        total_alerts=rec.total_alerts,
        rest_recommendation_count=rec.rest_recommendation_count,
    )


def _to_incident_view(rec) -> IncidentView:
    return IncidentView(
        incident_identifier=rec.incident_identifier,
        monitoring_session_id=rec.monitoring_session_id,
        driver_pk=rec.driver_id,
        category=rec.category,
        initial_severity=rec.initial_severity,
        max_severity=rec.max_severity,
        started_at=ensure_utc(rec.started_at) or rec.started_at,
        ended_at=ensure_utc(rec.ended_at),
        duration_seconds=rec.duration_seconds,
        initial_risk_score=rec.initial_risk_score,
        peak_risk_score=rec.peak_risk_score,
        supporting_risk_factors=_parse_str_tuple(rec.supporting_risk_factors),
        monitoring_availability=rec.monitoring_availability,
        escalation_count=rec.escalation_count,
        notification_count=rec.notification_count,
        acknowledged=rec.acknowledged,
        resolution_status=rec.resolution_status,
        resolution_reason=rec.resolution_reason,
        recommendation=rec.recommendation,
        is_integrity_incident=rec.is_integrity_incident,
    )


class HistoricalAnalyticsService:
    """Reusable account-scoped query and aggregation service for Phase 6.2 & Stage 7."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        driver_repo: DriverRepository | None = None,
        monitoring_repo: MonitoringRepository | None = None,
    ) -> None:
        self._db = db
        self._driver_repo = driver_repo or DriverRepository()
        self._repo = monitoring_repo or MonitoringRepository()

    def _resolve_owned_driver_pk(
        self, db, *, user_id: int, driver_identifier: str | None
    ) -> int | None:
        if driver_identifier is None:
            return None
        drv = self._driver_repo.get_owned_by_identifier(
            db, user_id=user_id, driver_identifier=driver_identifier
        )
        return drv.id if drv is not None else -1

    def list_sessions(
        self,
        *,
        user_id: int,
        driver_identifier: str | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        session_status: str | None = None,
        search: str | None = None,
        sort_by: str = "started_at",
        sort_dir: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> list[SessionSummaryView]:
        """List authorized monitoring sessions filtered optionally by driver, UTC range, or status."""
        rows, _ = self.list_sessions_page(
            user_id=user_id,
            driver_identifier=driver_identifier,
            start_from=start_from,
            start_to=start_to,
            session_status=session_status,
            search=search,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )
        return rows

    def list_sessions_page(
        self,
        *,
        user_id: int,
        driver_identifier: str | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        session_status: str | None = None,
        search: str | None = None,
        sort_by: str = "started_at",
        sort_dir: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[SessionSummaryView], int]:
        """List authorized monitoring sessions along with total matching record count."""
        utc_from = ensure_utc(start_from)
        utc_to = ensure_utc(start_to)
        with self._db.session_scope() as db:
            driver_pk = self._resolve_owned_driver_pk(
                db, user_id=user_id, driver_identifier=driver_identifier
            )
            if driver_pk == -1:
                return ([], 0)
            total = self._repo.count_sessions_for_user(
                db,
                user_id=user_id,
                driver_pk=driver_pk,
                start_from=utc_from,
                start_to=utc_to,
                session_status=session_status,
                search=search,
            )
            rows = self._repo.list_sessions_for_user(
                db,
                user_id=user_id,
                driver_pk=driver_pk,
                start_from=utc_from,
                start_to=utc_to,
                session_status=session_status,
                search=search,
                sort_by=sort_by,
                sort_dir=sort_dir,
                limit=limit,
                offset=offset,
            )
            return ([_to_session_view(r) for r in rows], total)

    def get_session_detail(
        self, *, user_id: int, session_id: str
    ) -> SessionDetailView | None:
        """Retrieve a session and all persisted child artifacts if owned by user_id."""
        with self._db.session_scope() as db:
            sess = self._repo.get_owned_session(db, user_id=user_id, session_id=session_id)
            if sess is None:
                return None
            incidents = self._repo.list_incidents_for_user(
                db, user_id=user_id, session_id=session_id, limit=500
            )
            events = self._repo.list_alert_events(db, session_id=session_id, limit=1000)
            snaps = self._repo.list_risk_snapshots(db, session_id=session_id, limit=2000)
            rests = self._repo.list_rest_recommendations_for_user(
                db, user_id=user_id, session_id=session_id, limit=100
            )
            return SessionDetailView(
                session=_to_session_view(sess),
                incidents=tuple(_to_incident_view(i) for i in incidents),
                alert_events=tuple(
                    AlertEventView(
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
                        occurred_at=ensure_utc(e.occurred_at) or e.occurred_at,
                    )
                    for e in events
                ),
                risk_snapshots=tuple(
                    RiskSnapshotView(
                        observed_at=ensure_utc(s.observed_at) or s.observed_at,
                        risk_score=s.risk_score,
                        risk_level=s.risk_level,
                        monitoring_availability=s.monitoring_availability,
                        is_partial_score=s.is_partial_score,
                        fatigue_component_score=s.fatigue_component_score,
                        attention_component_score=s.attention_component_score,
                        phone_activity_component_score=s.phone_activity_component_score,
                        risk_trend=s.risk_trend,
                        dominant_risk_factors=_parse_str_tuple(s.dominant_risk_factors),
                    )
                    for s in snaps
                ),
                rest_recommendations=tuple(
                    RestRecommendationView(
                        monitoring_session_id=r.monitoring_session_id,
                        driver_pk=r.driver_id,
                        recommendation_reason=r.recommendation_reason,
                        recommendation_status=r.recommendation_status,
                        recommended_at=ensure_utc(r.recommended_at) or r.recommended_at,
                        break_reported_at=ensure_utc(r.break_reported_at),
                        reassessment_required_at=ensure_utc(r.reassessment_required_at),
                    )
                    for r in rests
                ),
            )

    def list_incidents(
        self,
        *,
        user_id: int,
        driver_identifier: str | None = None,
        category: str | None = None,
        severity: str | None = None,
        resolution_status: str | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[IncidentView]:
        """List authorized incidents filtered by driver, category, severity, state, or date."""
        rows, _ = self.list_incidents_page(
            user_id=user_id,
            driver_identifier=driver_identifier,
            category=category,
            severity=severity,
            resolution_status=resolution_status,
            start_from=start_from,
            start_to=start_to,
            search=search,
            limit=limit,
            offset=offset,
        )
        return rows

    def list_incidents_page(
        self,
        *,
        user_id: int,
        driver_identifier: str | None = None,
        category: str | None = None,
        severity: str | None = None,
        resolution_status: str | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[IncidentView], int]:
        """List authorized incidents along with total matching count."""
        utc_from = ensure_utc(start_from)
        utc_to = ensure_utc(start_to)
        with self._db.session_scope() as db:
            driver_pk = self._resolve_owned_driver_pk(
                db, user_id=user_id, driver_identifier=driver_identifier
            )
            if driver_pk == -1:
                return ([], 0)
            total = self._repo.count_incidents_for_user(
                db,
                user_id=user_id,
                driver_pk=driver_pk,
                category=category,
                severity=severity,
                resolution_status=resolution_status,
                start_from=utc_from,
                start_to=utc_to,
                search=search,
            )
            rows = self._repo.list_incidents_for_user(
                db,
                user_id=user_id,
                driver_pk=driver_pk,
                category=category,
                severity=severity,
                resolution_status=resolution_status,
                start_from=utc_from,
                start_to=utc_to,
                search=search,
                limit=limit,
                offset=offset,
            )
            return ([_to_incident_view(r) for r in rows], total)

    def list_risk_history(
        self, *, user_id: int, session_id: str, limit: int = 500, offset: int = 0
    ) -> list[RiskSnapshotView]:
        """Retrieve risk snapshots for a single owned session."""
        with self._db.session_scope() as db:
            if self._repo.get_owned_session(db, user_id=user_id, session_id=session_id) is None:
                return []
            snaps = self._repo.list_risk_snapshots(
                db, session_id=session_id, limit=limit, offset=offset
            )
            return [
                RiskSnapshotView(
                    observed_at=ensure_utc(s.observed_at) or s.observed_at,
                    risk_score=s.risk_score,
                    risk_level=s.risk_level,
                    monitoring_availability=s.monitoring_availability,
                    is_partial_score=s.is_partial_score,
                    fatigue_component_score=s.fatigue_component_score,
                    attention_component_score=s.attention_component_score,
                    phone_activity_component_score=s.phone_activity_component_score,
                    risk_trend=s.risk_trend,
                    dominant_risk_factors=_parse_str_tuple(s.dominant_risk_factors),
                )
                for s in snaps
            ]

    def list_rest_history(
        self,
        *,
        user_id: int,
        driver_identifier: str | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[RestRecommendationView]:
        """Retrieve rest recommendation history owned by user_id."""
        utc_from = ensure_utc(start_from)
        utc_to = ensure_utc(start_to)
        with self._db.session_scope() as db:
            driver_pk = self._resolve_owned_driver_pk(
                db, user_id=user_id, driver_identifier=driver_identifier
            )
            if driver_pk == -1:
                return []
            rows = self._repo.list_rest_recommendations_for_user(
                db,
                user_id=user_id,
                driver_pk=driver_pk,
                start_from=utc_from,
                start_to=utc_to,
                limit=limit,
                offset=offset,
            )
            return [
                RestRecommendationView(
                    monitoring_session_id=r.monitoring_session_id,
                    driver_pk=r.driver_id,
                    recommendation_reason=r.recommendation_reason,
                    recommendation_status=r.recommendation_status,
                    recommended_at=ensure_utc(r.recommended_at) or r.recommended_at,
                    break_reported_at=ensure_utc(r.break_reported_at),
                    reassessment_required_at=ensure_utc(r.reassessment_required_at),
                )
                for r in rows
            ]

    def get_summary_analytics(
        self,
        *,
        user_id: int,
        driver_identifier: str | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
    ) -> SafetyAnalyticsSummary:
        """Compute aggregate monitoring durations, valid risk stats, and incident breakdowns."""
        utc_from = ensure_utc(start_from)
        utc_to = ensure_utc(start_to)
        with self._db.session_scope() as db:
            driver_pk = self._resolve_owned_driver_pk(
                db, user_id=user_id, driver_identifier=driver_identifier
            )
            if driver_pk == -1:
                return SafetyAnalyticsSummary(
                    total_sessions=0,
                    total_monitoring_duration_sec=0.0,
                    low_risk_duration_sec=0.0,
                    moderate_risk_duration_sec=0.0,
                    high_risk_duration_sec=0.0,
                    critical_risk_duration_sec=0.0,
                    partial_monitoring_duration_sec=0.0,
                    unavailable_monitoring_duration_sec=0.0,
                    valid_risk_observation_count=0,
                    partial_risk_observation_count=0,
                    average_valid_risk_score=None,
                    maximum_valid_risk_score=None,
                    incident_counts_by_category={},
                )

            sessions = self._repo.list_sessions_for_user(
                db,
                user_id=user_id,
                driver_pk=driver_pk,
                start_from=utc_from,
                start_to=utc_to,
                limit=5000,
                offset=0,
            )
            cat_counts = self._repo.count_incidents_by_category(
                db,
                user_id=user_id,
                driver_pk=driver_pk,
                start_from=utc_from,
                start_to=utc_to,
            )

        total_dur = 0.0
        low_d = mod_d = high_d = crit_d = part_d = unavail_d = 0.0
        valid_obs = 0
        partial_obs = 0
        weighted_score_sum = 0.0
        max_score: float | None = None

        for s in sessions:
            total_dur += s.duration_seconds
            low_d += s.low_risk_duration
            mod_d += s.moderate_risk_duration
            high_d += s.high_risk_duration
            crit_d += s.critical_risk_duration
            part_d += s.partial_monitoring_duration
            unavail_d += s.unavailable_monitoring_duration
            valid_obs += s.valid_risk_observation_count
            partial_obs += s.partial_risk_observation_count
            if s.average_risk_score is not None and s.valid_risk_observation_count > 0:
                weighted_score_sum += s.average_risk_score * s.valid_risk_observation_count
            if s.maximum_risk_score is not None:
                if max_score is None or s.maximum_risk_score > max_score:
                    max_score = s.maximum_risk_score

        avg_score = round(weighted_score_sum / valid_obs, 2) if valid_obs > 0 else None
        return SafetyAnalyticsSummary(
            total_sessions=len(sessions),
            total_monitoring_duration_sec=round(total_dur, 3),
            low_risk_duration_sec=round(low_d, 3),
            moderate_risk_duration_sec=round(mod_d, 3),
            high_risk_duration_sec=round(high_d, 3),
            critical_risk_duration_sec=round(crit_d, 3),
            partial_monitoring_duration_sec=round(part_d, 3),
            unavailable_monitoring_duration_sec=round(unavail_d, 3),
            valid_risk_observation_count=valid_obs,
            partial_risk_observation_count=partial_obs,
            average_valid_risk_score=avg_score,
            maximum_valid_risk_score=round(max_score, 2) if max_score is not None else None,
            incident_counts_by_category=cat_counts,
        )

    def delete_monitoring_session(self, *, user_id: int, session_id: str) -> bool:
        """Delete an owned monitoring session and its cascaded incidents/events/snapshots."""
        with self._db.session_scope() as db:
            return self._repo.delete_owned_session(db, user_id=user_id, session_id=session_id)
