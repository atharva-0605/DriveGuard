"""Add snake_game_activities table for parked rest-break activity logs.

Revision ID: 20261213_0002
Revises: 20261213_0001
Create Date: 2026-12-13 21:22:00+00:00
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261213_0002"
down_revision: Union[str, Sequence[str], None] = "20261213_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "snake_game_activities",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("driver_id", sa.Integer(), nullable=False),
        sa.Column("monitoring_session_id", sa.String(length=64), nullable=True),
        sa.Column("rest_recommendation_id", sa.Integer(), nullable=True),
        sa.Column("parked_confirmed", sa.Boolean(), nullable=False),
        sa.Column("verification_note", sa.String(length=120), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=False),
        sa.Column("score", sa.Integer(), nullable=False),
        sa.Column("target_score", sa.Integer(), nullable=False),
        sa.Column("completion_status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["user_accounts.id"],
            name=op.f("fk_snake_game_activities_user_id_user_accounts"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["driver_id"],
            ["driver_profiles.id"],
            name=op.f("fk_snake_game_activities_driver_id_driver_profiles"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["monitoring_session_id"],
            ["monitoring_sessions.id"],
            name=op.f("fk_snake_game_activities_monitoring_session_id_monitoring_sessions"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["rest_recommendation_id"],
            ["rest_recommendations.id"],
            name=op.f("fk_snake_game_activities_rest_recommendation_id_rest_recommendations"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_snake_game_activities")),
    )
    op.create_index(
        op.f("ix_snake_game_activities_user_id"), "snake_game_activities", ["user_id"], unique=False
    )
    op.create_index(
        op.f("ix_snake_game_activities_driver_id"), "snake_game_activities", ["driver_id"], unique=False
    )
    op.create_index(
        op.f("ix_snake_game_activities_monitoring_session_id"),
        "snake_game_activities",
        ["monitoring_session_id"],
        unique=False,
    )
    op.create_index(
        "ix_snake_games_user_started", "snake_game_activities", ["user_id", "started_at"], unique=False
    )
    op.create_index(
        "ix_snake_games_driver_started", "snake_game_activities", ["driver_id", "started_at"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_snake_games_driver_started", table_name="snake_game_activities")
    op.drop_index("ix_snake_games_user_started", table_name="snake_game_activities")
    op.drop_index(
        op.f("ix_snake_game_activities_monitoring_session_id"),
        table_name="snake_game_activities",
    )
    op.drop_index(op.f("ix_snake_game_activities_driver_id"), table_name="snake_game_activities")
    op.drop_index(op.f("ix_snake_game_activities_user_id"), table_name="snake_game_activities")
    op.drop_table("snake_game_activities")
