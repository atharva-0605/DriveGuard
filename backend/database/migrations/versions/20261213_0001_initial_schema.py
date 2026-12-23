"""Initial SafeDrive Cockpit 2.0 relational database schema.

Revision ID: 20261213_0001
Revises:
Create Date: 2026-12-13 17:12:00+00:00
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261213_0001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "user_accounts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("full_name", sa.String(length=120), nullable=False),
        sa.Column("email", sa.String(length=254), nullable=False),
        sa.Column("password_hash", sa.String(length=512), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_user_accounts")),
        sa.UniqueConstraint("email", name=op.f("uq_user_accounts_email")),
    )
    op.create_index(op.f("ix_user_accounts_email"), "user_accounts", ["email"], unique=True)

    op.create_table(
        "authentication_sessions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["user_accounts.id"],
            name=op.f("fk_authentication_sessions_user_id_user_accounts"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_authentication_sessions")),
        sa.UniqueConstraint("token_hash", name=op.f("uq_authentication_sessions_token_hash")),
    )
    op.create_index(
        "ix_auth_sessions_user_active",
        "authentication_sessions",
        ["user_id", "revoked_at", "expires_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_authentication_sessions_token_hash"),
        "authentication_sessions",
        ["token_hash"],
        unique=True,
    )
    op.create_index(
        op.f("ix_authentication_sessions_user_id"),
        "authentication_sessions",
        ["user_id"],
        unique=False,
    )

    op.create_table(
        "driver_profiles",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("driver_identifier", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=120), nullable=False),
        sa.Column("biometric_enrollment_status", sa.String(length=32), nullable=False),
        sa.Column("biometric_consent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("fatigue_calibration_status", sa.String(length=32), nullable=False),
        sa.Column("attention_calibration_status", sa.String(length=32), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["user_accounts.id"],
            name=op.f("fk_driver_profiles_user_id_user_accounts"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_driver_profiles")),
        sa.UniqueConstraint("driver_identifier", name=op.f("uq_driver_profiles_driver_identifier")),
    )
    op.create_index(
        "ix_driver_profiles_user_active", "driver_profiles", ["user_id", "is_active"], unique=False
    )
    op.create_index(
        op.f("ix_driver_profiles_driver_identifier"),
        "driver_profiles",
        ["driver_identifier"],
        unique=True,
    )
    op.create_index(
        op.f("ix_driver_profiles_user_id"), "driver_profiles", ["user_id"], unique=False
    )

    op.create_table(
        "monitoring_sessions",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("driver_id", sa.Integer(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("session_status", sa.String(length=32), nullable=False),
        sa.Column("termination_reason", sa.String(length=255), nullable=False),
        sa.Column("driver_authentication_status", sa.String(length=64), nullable=False),
        sa.Column("average_risk_score", sa.Float(), nullable=True),
        sa.Column("maximum_risk_score", sa.Float(), nullable=True),
        sa.Column("valid_risk_observation_count", sa.Integer(), nullable=False),
        sa.Column("partial_risk_observation_count", sa.Integer(), nullable=False),
        sa.Column("low_risk_duration", sa.Float(), nullable=False),
        sa.Column("moderate_risk_duration", sa.Float(), nullable=False),
        sa.Column("high_risk_duration", sa.Float(), nullable=False),
        sa.Column("critical_risk_duration", sa.Float(), nullable=False),
        sa.Column("partial_monitoring_duration", sa.Float(), nullable=False),
        sa.Column("unavailable_monitoring_duration", sa.Float(), nullable=False),
        sa.Column("total_incidents", sa.Integer(), nullable=False),
        sa.Column("total_alerts", sa.Integer(), nullable=False),
        sa.Column("rest_recommendation_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["driver_id"],
            ["driver_profiles.id"],
            name=op.f("fk_monitoring_sessions_driver_id_driver_profiles"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_monitoring_sessions")),
    )
    op.create_index(
        "ix_monitoring_sessions_driver_started",
        "monitoring_sessions",
        ["driver_id", "started_at"],
        unique=False,
    )
    op.create_index(
        "ix_monitoring_sessions_status", "monitoring_sessions", ["session_status"], unique=False
    )
    op.create_index(
        op.f("ix_monitoring_sessions_driver_id"), "monitoring_sessions", ["driver_id"], unique=False
    )

    op.create_table(
        "safety_incidents",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("incident_identifier", sa.String(length=128), nullable=False),
        sa.Column("monitoring_session_id", sa.String(length=64), nullable=False),
        sa.Column("driver_id", sa.Integer(), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("initial_severity", sa.String(length=32), nullable=False),
        sa.Column("max_severity", sa.String(length=32), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("initial_risk_score", sa.Float(), nullable=True),
        sa.Column("peak_risk_score", sa.Float(), nullable=True),
        sa.Column("supporting_risk_factors", sa.Text(), nullable=False),
        sa.Column("monitoring_availability", sa.String(length=48), nullable=False),
        sa.Column("escalation_count", sa.Integer(), nullable=False),
        sa.Column("notification_count", sa.Integer(), nullable=False),
        sa.Column("acknowledged", sa.Boolean(), nullable=False),
        sa.Column("resolution_status", sa.String(length=32), nullable=False),
        sa.Column("resolution_reason", sa.String(length=255), nullable=False),
        sa.Column("recommendation", sa.Text(), nullable=False),
        sa.Column("is_integrity_incident", sa.Boolean(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["driver_id"],
            ["driver_profiles.id"],
            name=op.f("fk_safety_incidents_driver_id_driver_profiles"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["monitoring_session_id"],
            ["monitoring_sessions.id"],
            name=op.f("fk_safety_incidents_monitoring_session_id_monitoring_sessions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_safety_incidents")),
        sa.UniqueConstraint(
            "incident_identifier", name=op.f("uq_safety_incidents_incident_identifier")
        ),
    )
    op.create_index(
        "ix_safety_incidents_driver_cat_sev",
        "safety_incidents",
        ["driver_id", "category", "max_severity"],
        unique=False,
    )
    op.create_index(
        "ix_safety_incidents_session_started",
        "safety_incidents",
        ["monitoring_session_id", "started_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_safety_incidents_driver_id"), "safety_incidents", ["driver_id"], unique=False
    )
    op.create_index(
        op.f("ix_safety_incidents_incident_identifier"),
        "safety_incidents",
        ["incident_identifier"],
        unique=True,
    )
    op.create_index(
        op.f("ix_safety_incidents_monitoring_session_id"),
        "safety_incidents",
        ["monitoring_session_id"],
        unique=False,
    )

    op.create_table(
        "alert_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("alert_identifier", sa.String(length=128), nullable=False),
        sa.Column("monitoring_session_id", sa.String(length=64), nullable=False),
        sa.Column("incident_id", sa.Integer(), nullable=True),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("severity", sa.String(length=32), nullable=False),
        sa.Column("event_type", sa.String(length=32), nullable=False),
        sa.Column("sequence_number", sa.Integer(), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("recommendation", sa.Text(), nullable=False),
        sa.Column("observed_risk_score", sa.Float(), nullable=True),
        sa.Column("notification_status", sa.String(length=64), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["incident_id"],
            ["safety_incidents.id"],
            name=op.f("fk_alert_events_incident_id_safety_incidents"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["monitoring_session_id"],
            ["monitoring_sessions.id"],
            name=op.f("fk_alert_events_monitoring_session_id_monitoring_sessions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_alert_events")),
        sa.UniqueConstraint(
            "monitoring_session_id",
            "alert_identifier",
            "event_type",
            "sequence_number",
            name="uq_alert_event_dedup",
        ),
    )
    op.create_index(
        "ix_alert_events_session_occurred",
        "alert_events",
        ["monitoring_session_id", "occurred_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_alert_events_alert_identifier"), "alert_events", ["alert_identifier"], unique=False
    )
    op.create_index(
        op.f("ix_alert_events_incident_id"), "alert_events", ["incident_id"], unique=False
    )
    op.create_index(
        op.f("ix_alert_events_monitoring_session_id"),
        "alert_events",
        ["monitoring_session_id"],
        unique=False,
    )

    op.create_table(
        "risk_snapshots",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("monitoring_session_id", sa.String(length=64), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("risk_score", sa.Float(), nullable=True),
        sa.Column("risk_level", sa.String(length=32), nullable=True),
        sa.Column("monitoring_availability", sa.String(length=48), nullable=False),
        sa.Column("is_partial_score", sa.Boolean(), nullable=False),
        sa.Column("fatigue_component_score", sa.Float(), nullable=True),
        sa.Column("attention_component_score", sa.Float(), nullable=True),
        sa.Column("phone_activity_component_score", sa.Float(), nullable=True),
        sa.Column("risk_trend", sa.String(length=32), nullable=False),
        sa.Column("dominant_risk_factors", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["monitoring_session_id"],
            ["monitoring_sessions.id"],
            name=op.f("fk_risk_snapshots_monitoring_session_id_monitoring_sessions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_risk_snapshots")),
    )
    op.create_index(
        "ix_risk_snapshots_session_observed",
        "risk_snapshots",
        ["monitoring_session_id", "observed_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_risk_snapshots_monitoring_session_id"),
        "risk_snapshots",
        ["monitoring_session_id"],
        unique=False,
    )

    op.create_table(
        "rest_recommendations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("monitoring_session_id", sa.String(length=64), nullable=False),
        sa.Column("driver_id", sa.Integer(), nullable=False),
        sa.Column("recommendation_reason", sa.Text(), nullable=False),
        sa.Column("recommendation_status", sa.String(length=48), nullable=False),
        sa.Column("recommended_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("break_reported_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("reassessment_required_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["driver_id"],
            ["driver_profiles.id"],
            name=op.f("fk_rest_recommendations_driver_id_driver_profiles"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["monitoring_session_id"],
            ["monitoring_sessions.id"],
            name=op.f("fk_rest_recommendations_monitoring_session_id_monitoring_sessions"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_rest_recommendations")),
    )
    op.create_index(
        "ix_rest_rec_session_driver",
        "rest_recommendations",
        ["monitoring_session_id", "driver_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_rest_recommendations_driver_id"),
        "rest_recommendations",
        ["driver_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_rest_recommendations_monitoring_session_id"),
        "rest_recommendations",
        ["monitoring_session_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("rest_recommendations")
    op.drop_table("risk_snapshots")
    op.drop_table("alert_events")
    op.drop_table("safety_incidents")
    op.drop_table("monitoring_sessions")
    op.drop_table("driver_profiles")
    op.drop_table("authentication_sessions")
    op.drop_table("user_accounts")
