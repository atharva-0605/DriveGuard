"""Monitoring session, safety incident, alert event, risk snapshot, and rest ORM models."""

from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base, utc_now

if TYPE_CHECKING:
    from backend.database.models.driver import DriverProfileRecord


class SessionStatus(StrEnum):
    """Lifecycle states of a persistent monitoring session."""

    ACTIVE = "ACTIVE"
    COMPLETED = "COMPLETED"
    INTERRUPTED = "INTERRUPTED"
    FAILED = "FAILED"


class AlertEventType(StrEnum):
    """Meaningful persisted alert lifecycle event types."""

    CREATED = "CREATED"
    ESCALATED = "ESCALATED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    NOTIFICATION_PLAYED = "NOTIFICATION_PLAYED"
    RESOLVED = "RESOLVED"
    EXPIRED = "EXPIRED"


class MonitoringSessionRecord(Base):
    """Persistent driver monitoring session with duration, risk, and alert statistics."""

    __tablename__ = "monitoring_sessions"
    __table_args__ = (
        Index("ix_monitoring_sessions_driver_started", "driver_id", "started_at"),
        Index("ix_monitoring_sessions_status", "session_status"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    driver_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("driver_profiles.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    session_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=SessionStatus.ACTIVE.value
    )
    termination_reason: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    driver_authentication_status: Mapped[str] = mapped_column(String(64), nullable=False)
    average_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    maximum_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    valid_risk_observation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    partial_risk_observation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    low_risk_duration: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    moderate_risk_duration: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    high_risk_duration: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    critical_risk_duration: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    partial_monitoring_duration: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    unavailable_monitoring_duration: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    total_incidents: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_alerts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rest_recommendation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    driver: Mapped["DriverProfileRecord"] = relationship(back_populates="monitoring_sessions")
    incidents: Mapped[list["SafetyIncidentRecord"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    alert_events: Mapped[list["AlertEventRecord"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    risk_snapshots: Mapped[list["RiskSnapshotRecord"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    rest_records: Mapped[list["RestRecommendationRecord"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class SafetyIncidentRecord(Base):
    """Persisted safety or monitoring-integrity episode derived from SafetyIncident."""

    __tablename__ = "safety_incidents"
    __table_args__ = (
        Index("ix_safety_incidents_session_started", "monitoring_session_id", "started_at"),
        Index("ix_safety_incidents_driver_cat_sev", "driver_id", "category", "max_severity"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    incident_identifier: Mapped[str] = mapped_column(
        String(128), nullable=False, unique=True, index=True
    )
    monitoring_session_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("monitoring_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    driver_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("driver_profiles.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    initial_severity: Mapped[str] = mapped_column(String(32), nullable=False)
    max_severity: Mapped[str] = mapped_column(String(32), nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    initial_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    peak_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    supporting_risk_factors: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    monitoring_availability: Mapped[str] = mapped_column(String(48), nullable=False)
    escalation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    notification_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    resolution_status: Mapped[str] = mapped_column(String(32), nullable=False)
    resolution_reason: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    recommendation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    is_integrity_incident: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    session: Mapped[MonitoringSessionRecord] = relationship(back_populates="incidents")
    alert_events: Mapped[list["AlertEventRecord"]] = relationship(
        back_populates="incident",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class AlertEventRecord(Base):
    """Deduplicated alert lifecycle audit trail (CREATED/ESCALATED/ACK/RESOLVED/EXPIRED)."""

    __tablename__ = "alert_events"
    __table_args__ = (
        UniqueConstraint(
            "monitoring_session_id",
            "alert_identifier",
            "event_type",
            "sequence_number",
            name="uq_alert_event_dedup",
        ),
        Index("ix_alert_events_session_occurred", "monitoring_session_id", "occurred_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_identifier: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    monitoring_session_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("monitoring_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    incident_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("safety_incidents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    severity: Mapped[str] = mapped_column(String(32), nullable=False)
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    sequence_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    recommendation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    observed_risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    notification_status: Mapped[str] = mapped_column(String(64), nullable=False, default="visual")
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    session: Mapped[MonitoringSessionRecord] = relationship(back_populates="alert_events")
    incident: Mapped[SafetyIncidentRecord | None] = relationship(back_populates="alert_events")


class RiskSnapshotRecord(Base):
    """Lightweight periodic or transition-triggered risk assessment snapshot."""

    __tablename__ = "risk_snapshots"
    __table_args__ = (
        Index("ix_risk_snapshots_session_observed", "monitoring_session_id", "observed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    monitoring_session_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("monitoring_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    risk_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    risk_level: Mapped[str | None] = mapped_column(String(32), nullable=True)
    monitoring_availability: Mapped[str] = mapped_column(String(48), nullable=False)
    is_partial_score: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    fatigue_component_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    attention_component_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    phone_activity_component_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    risk_trend: Mapped[str] = mapped_column(String(32), nullable=False)
    dominant_risk_factors: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    session: Mapped[MonitoringSessionRecord] = relationship(back_populates="risk_snapshots")


class RestRecommendationRecord(Base):
    """Advisory rest recommendation and self-reported break record."""

    __tablename__ = "rest_recommendations"
    __table_args__ = (
        Index("ix_rest_rec_session_driver", "monitoring_session_id", "driver_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    monitoring_session_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("monitoring_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    driver_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("driver_profiles.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    recommendation_reason: Mapped[str] = mapped_column(Text, nullable=False)
    recommendation_status: Mapped[str] = mapped_column(String(48), nullable=False)
    recommended_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    break_reported_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    reassessment_required_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    session: Mapped[MonitoringSessionRecord] = relationship(back_populates="rest_records")


class SnakeGameActivityRecord(Base):
    """Persistent log of optional parked rest-break Snake game activities."""

    __tablename__ = "snake_game_activities"
    __table_args__ = (
        Index("ix_snake_games_user_started", "user_id", "started_at"),
        Index("ix_snake_games_driver_started", "driver_id", "started_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("user_accounts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    driver_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("driver_profiles.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    monitoring_session_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("monitoring_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    rest_recommendation_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("rest_recommendations.id", ondelete="SET NULL"),
        nullable=True,
    )
    parked_confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    verification_note: Mapped[str] = mapped_column(
        String(120), nullable=False, default="user_confirmed_parked"
    )
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    score: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    target_score: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    completion_status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )
