"""Repository methods for monitoring sessions, incidents, alerts, snapshots, and rest."""

from datetime import datetime
import json

from sqlalchemy import func, or_, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from backend.database.base import utc_now
from backend.database.models.driver import DriverProfileRecord
from backend.database.models.monitoring import (
    AlertEventRecord,
    MonitoringSessionRecord,
    RestRecommendationRecord,
    RiskSnapshotRecord,
    SafetyIncidentRecord,
    SessionStatus,
)


class MonitoringRepository:
    """Data-access and analytical queries for monitoring sessions and safety history."""

    def create_session(
        self,
        db: Session,
        *,
        session_id: str,
        driver_pk: int,
        started_at: datetime,
        driver_authentication_status: str,
    ) -> MonitoringSessionRecord:
        now = utc_now()
        record = MonitoringSessionRecord(
            id=session_id,
            driver_id=driver_pk,
            started_at=started_at,
            ended_at=None,
            duration_seconds=0.0,
            session_status=SessionStatus.ACTIVE.value,
            termination_reason="",
            driver_authentication_status=driver_authentication_status,
            created_at=now,
            updated_at=now,
        )
        db.add(record)
        db.flush()
        db.refresh(record)
        return record

    def get_active_sessions(self, db: Session) -> list[MonitoringSessionRecord]:
        stmt = select(MonitoringSessionRecord).where(
            MonitoringSessionRecord.session_status == SessionStatus.ACTIVE.value
        )
        return list(db.scalars(stmt).all())

    def get_owned_session(
        self, db: Session, *, user_id: int, session_id: str
    ) -> MonitoringSessionRecord | None:
        stmt = (
            select(MonitoringSessionRecord)
            .join(DriverProfileRecord, MonitoringSessionRecord.driver_id == DriverProfileRecord.id)
            .where(
                MonitoringSessionRecord.id == session_id,
                DriverProfileRecord.user_id == user_id,
            )
        )
        return db.scalar(stmt)

    def _build_session_filter_stmt(
        self,
        *,
        user_id: int,
        driver_pk: int | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        session_status: str | None = None,
        search: str | None = None,
    ):
        stmt = (
            select(MonitoringSessionRecord)
            .join(DriverProfileRecord, MonitoringSessionRecord.driver_id == DriverProfileRecord.id)
            .where(DriverProfileRecord.user_id == user_id)
        )
        if driver_pk is not None:
            stmt = stmt.where(MonitoringSessionRecord.driver_id == driver_pk)
        if start_from is not None:
            stmt = stmt.where(MonitoringSessionRecord.started_at >= start_from)
        if start_to is not None:
            stmt = stmt.where(MonitoringSessionRecord.started_at <= start_to)
        if session_status:
            stmt = stmt.where(
                func.lower(MonitoringSessionRecord.session_status) == session_status.strip().lower()
            )
        if search and search.strip():
            pattern = f"%{search.strip()}%"
            stmt = stmt.where(
                or_(
                    MonitoringSessionRecord.id.ilike(pattern),
                    DriverProfileRecord.driver_identifier.ilike(pattern),
                    DriverProfileRecord.display_name.ilike(pattern),
                )
            )
        return stmt

    def count_sessions_for_user(
        self,
        db: Session,
        *,
        user_id: int,
        driver_pk: int | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        session_status: str | None = None,
        search: str | None = None,
    ) -> int:
        sub = self._build_session_filter_stmt(
            user_id=user_id,
            driver_pk=driver_pk,
            start_from=start_from,
            start_to=start_to,
            session_status=session_status,
            search=search,
        ).subquery()
        return int(db.scalar(select(func.count()).select_from(sub)) or 0)

    def list_sessions_for_user(
        self,
        db: Session,
        *,
        user_id: int,
        driver_pk: int | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        session_status: str | None = None,
        search: str | None = None,
        sort_by: str = "started_at",
        sort_dir: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> list[MonitoringSessionRecord]:
        stmt = self._build_session_filter_stmt(
            user_id=user_id,
            driver_pk=driver_pk,
            start_from=start_from,
            start_to=start_to,
            session_status=session_status,
            search=search,
        )
        sort_columns = {
            "started_at": MonitoringSessionRecord.started_at,
            "duration_seconds": MonitoringSessionRecord.duration_seconds,
            "average_risk_score": MonitoringSessionRecord.average_risk_score,
            "maximum_risk_score": MonitoringSessionRecord.maximum_risk_score,
            "total_incidents": MonitoringSessionRecord.total_incidents,
        }
        col = sort_columns.get(sort_by, MonitoringSessionRecord.started_at)
        order_expr = col.asc() if sort_dir.lower() == "asc" else col.desc()
        stmt = (
            stmt.order_by(order_expr, MonitoringSessionRecord.started_at.desc())
            .limit(max(1, limit))
            .offset(max(0, offset))
        )
        return list(db.scalars(stmt).all())

    def delete_owned_session(self, db: Session, *, user_id: int, session_id: str) -> bool:
        record = self.get_owned_session(db, user_id=user_id, session_id=session_id)
        if record is None:
            return False
        db.delete(record)
        db.flush()
        return True

    def upsert_incident(
        self,
        db: Session,
        *,
        incident_identifier: str,
        session_id: str,
        driver_pk: int,
        category: str,
        initial_severity: str,
        max_severity: str,
        started_at: datetime,
        ended_at: datetime | None,
        duration_seconds: float,
        initial_risk_score: float | None,
        peak_risk_score: float | None,
        supporting_risk_factors: list[str] | tuple[str, ...],
        monitoring_availability: str,
        escalation_count: int,
        notification_count: int,
        acknowledged: bool,
        resolution_status: str,
        resolution_reason: str,
        recommendation: str,
        is_integrity_incident: bool,
    ) -> int:
        existing = db.scalar(
            select(SafetyIncidentRecord).where(
                SafetyIncidentRecord.incident_identifier == incident_identifier
            )
        )
        factors_json = json.dumps(list(supporting_risk_factors))
        now = utc_now()
        if existing is None:
            rec = SafetyIncidentRecord(
                incident_identifier=incident_identifier,
                monitoring_session_id=session_id,
                driver_id=driver_pk,
                category=category,
                initial_severity=initial_severity,
                max_severity=max_severity,
                started_at=started_at,
                ended_at=ended_at,
                duration_seconds=duration_seconds,
                initial_risk_score=initial_risk_score,
                peak_risk_score=peak_risk_score,
                supporting_risk_factors=factors_json,
                monitoring_availability=monitoring_availability,
                escalation_count=escalation_count,
                notification_count=notification_count,
                acknowledged=acknowledged,
                resolution_status=resolution_status,
                resolution_reason=resolution_reason,
                recommendation=recommendation,
                is_integrity_incident=is_integrity_incident,
                updated_at=now,
            )
            db.add(rec)
            db.flush()
            return rec.id

        existing.max_severity = max_severity
        existing.ended_at = ended_at
        existing.duration_seconds = duration_seconds
        existing.peak_risk_score = peak_risk_score
        existing.supporting_risk_factors = factors_json
        existing.monitoring_availability = monitoring_availability
        existing.escalation_count = escalation_count
        existing.notification_count = notification_count
        existing.acknowledged = acknowledged
        existing.resolution_status = resolution_status
        existing.resolution_reason = resolution_reason
        existing.recommendation = recommendation
        existing.updated_at = now
        db.flush()
        return existing.id

    def insert_alert_event_if_absent(
        self,
        db: Session,
        *,
        alert_identifier: str,
        session_id: str,
        incident_pk: int | None,
        category: str,
        severity: str,
        event_type: str,
        sequence_number: int,
        message: str,
        recommendation: str,
        observed_risk_score: float | None,
        notification_status: str,
        occurred_at: datetime,
    ) -> bool:
        """Insert a deduplicated alert lifecycle event; returns True if inserted."""
        stmt = (
            sqlite_insert(AlertEventRecord)
            .values(
                alert_identifier=alert_identifier,
                monitoring_session_id=session_id,
                incident_id=incident_pk,
                category=category,
                severity=severity,
                event_type=event_type,
                sequence_number=sequence_number,
                message=message,
                recommendation=recommendation,
                observed_risk_score=observed_risk_score,
                notification_status=notification_status,
                occurred_at=occurred_at,
            )
            .on_conflict_do_nothing(
                index_elements=[
                    "monitoring_session_id",
                    "alert_identifier",
                    "event_type",
                    "sequence_number",
                ]
            )
        )
        res = db.execute(stmt)
        return int(res.rowcount or 0) > 0

    def _build_incident_filter_stmt(
        self,
        *,
        user_id: int,
        driver_pk: int | None = None,
        session_id: str | None = None,
        category: str | None = None,
        severity: str | None = None,
        resolution_status: str | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        search: str | None = None,
    ):
        stmt = (
            select(SafetyIncidentRecord)
            .join(DriverProfileRecord, SafetyIncidentRecord.driver_id == DriverProfileRecord.id)
            .where(DriverProfileRecord.user_id == user_id)
        )
        if driver_pk is not None:
            stmt = stmt.where(SafetyIncidentRecord.driver_id == driver_pk)
        if session_id is not None:
            stmt = stmt.where(SafetyIncidentRecord.monitoring_session_id == session_id)
        if category:
            stmt = stmt.where(
                func.lower(SafetyIncidentRecord.category) == category.strip().lower()
            )
        if severity:
            stmt = stmt.where(
                func.lower(SafetyIncidentRecord.max_severity) == severity.strip().lower()
            )
        if resolution_status:
            stmt = stmt.where(
                func.lower(SafetyIncidentRecord.resolution_status)
                == resolution_status.strip().lower()
            )
        if start_from is not None:
            stmt = stmt.where(SafetyIncidentRecord.started_at >= start_from)
        if start_to is not None:
            stmt = stmt.where(SafetyIncidentRecord.started_at <= start_to)
        if search and search.strip():
            pattern = f"%{search.strip()}%"
            stmt = stmt.where(
                or_(
                    SafetyIncidentRecord.category.ilike(pattern),
                    SafetyIncidentRecord.monitoring_session_id.ilike(pattern),
                    SafetyIncidentRecord.recommendation.ilike(pattern),
                    DriverProfileRecord.driver_identifier.ilike(pattern),
                    DriverProfileRecord.display_name.ilike(pattern),
                )
            )
        return stmt

    def count_incidents_for_user(
        self,
        db: Session,
        *,
        user_id: int,
        driver_pk: int | None = None,
        session_id: str | None = None,
        category: str | None = None,
        severity: str | None = None,
        resolution_status: str | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        search: str | None = None,
    ) -> int:
        sub = self._build_incident_filter_stmt(
            user_id=user_id,
            driver_pk=driver_pk,
            session_id=session_id,
            category=category,
            severity=severity,
            resolution_status=resolution_status,
            start_from=start_from,
            start_to=start_to,
            search=search,
        ).subquery()
        return int(db.scalar(select(func.count()).select_from(sub)) or 0)

    def list_incidents_for_user(
        self,
        db: Session,
        *,
        user_id: int,
        driver_pk: int | None = None,
        session_id: str | None = None,
        category: str | None = None,
        severity: str | None = None,
        resolution_status: str | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[SafetyIncidentRecord]:
        stmt = self._build_incident_filter_stmt(
            user_id=user_id,
            driver_pk=driver_pk,
            session_id=session_id,
            category=category,
            severity=severity,
            resolution_status=resolution_status,
            start_from=start_from,
            start_to=start_to,
            search=search,
        )
        stmt = (
            stmt.order_by(SafetyIncidentRecord.started_at.desc())
            .limit(max(1, limit))
            .offset(max(0, offset))
        )
        return list(db.scalars(stmt).all())

    def list_risk_snapshots(
        self,
        db: Session,
        *,
        session_id: str,
        limit: int = 500,
        offset: int = 0,
    ) -> list[RiskSnapshotRecord]:
        stmt = (
            select(RiskSnapshotRecord)
            .where(RiskSnapshotRecord.monitoring_session_id == session_id)
            .order_by(RiskSnapshotRecord.observed_at.asc())
            .limit(max(1, limit))
            .offset(max(0, offset))
        )
        return list(db.scalars(stmt).all())

    def list_alert_events(
        self,
        db: Session,
        *,
        session_id: str,
        limit: int = 500,
        offset: int = 0,
    ) -> list[AlertEventRecord]:
        stmt = (
            select(AlertEventRecord)
            .where(AlertEventRecord.monitoring_session_id == session_id)
            .order_by(AlertEventRecord.occurred_at.asc(), AlertEventRecord.id.asc())
            .limit(max(1, limit))
            .offset(max(0, offset))
        )
        return list(db.scalars(stmt).all())

    def list_rest_recommendations_for_user(
        self,
        db: Session,
        *,
        user_id: int,
        driver_pk: int | None = None,
        session_id: str | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[RestRecommendationRecord]:
        stmt = (
            select(RestRecommendationRecord)
            .join(DriverProfileRecord, RestRecommendationRecord.driver_id == DriverProfileRecord.id)
            .where(DriverProfileRecord.user_id == user_id)
        )
        if driver_pk is not None:
            stmt = stmt.where(RestRecommendationRecord.driver_id == driver_pk)
        if session_id is not None:
            stmt = stmt.where(RestRecommendationRecord.monitoring_session_id == session_id)
        if start_from is not None:
            stmt = stmt.where(RestRecommendationRecord.recommended_at >= start_from)
        if start_to is not None:
            stmt = stmt.where(RestRecommendationRecord.recommended_at <= start_to)
        stmt = (
            stmt.order_by(RestRecommendationRecord.recommended_at.desc())
            .limit(max(1, limit))
            .offset(max(0, offset))
        )
        return list(db.scalars(stmt).all())

    def count_incidents_by_category(
        self,
        db: Session,
        *,
        user_id: int,
        driver_pk: int | None = None,
        start_from: datetime | None = None,
        start_to: datetime | None = None,
    ) -> dict[str, int]:
        stmt = (
            select(SafetyIncidentRecord.category, func.count(SafetyIncidentRecord.id))
            .join(DriverProfileRecord, SafetyIncidentRecord.driver_id == DriverProfileRecord.id)
            .join(
                MonitoringSessionRecord,
                SafetyIncidentRecord.monitoring_session_id == MonitoringSessionRecord.id,
            )
            .where(DriverProfileRecord.user_id == user_id)
        )
        if driver_pk is not None:
            stmt = stmt.where(SafetyIncidentRecord.driver_id == driver_pk)
        if start_from is not None:
            stmt = stmt.where(MonitoringSessionRecord.started_at >= start_from)
        if start_to is not None:
            stmt = stmt.where(MonitoringSessionRecord.started_at <= start_to)
        stmt = stmt.group_by(SafetyIncidentRecord.category)
        return {str(cat): int(cnt) for cat, cnt in db.execute(stmt).all()}
