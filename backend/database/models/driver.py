"""Account-owned driver profile metadata linked to local biometric/calibration files."""

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.base import Base, utc_now

if TYPE_CHECKING:
    from backend.database.models.account import UserAccount
    from backend.database.models.monitoring import MonitoringSessionRecord


class DriverProfileRecord(Base):
    """Account-owned driver metadata (never duplicating biometric embeddings)."""

    __tablename__ = "driver_profiles"
    __table_args__ = (
        Index("ix_driver_profiles_user_active", "user_id", "is_active"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("user_accounts.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    driver_identifier: Mapped[str] = mapped_column(
        String(64), nullable=False, unique=True, index=True
    )
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    biometric_enrollment_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="not_enrolled"
    )
    biometric_consent_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    fatigue_calibration_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="not_calibrated"
    )
    attention_calibration_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="not_calibrated"
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )

    user: Mapped["UserAccount"] = relationship(back_populates="driver_profiles")
    monitoring_sessions: Mapped[list["MonitoringSessionRecord"]] = relationship(
        back_populates="driver",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
