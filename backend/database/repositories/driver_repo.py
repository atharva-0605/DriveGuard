"""Repository methods for account-owned DriverProfile metadata."""

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.base import utc_now
from backend.database.models.driver import DriverProfileRecord


class DriverRepository:
    """Account-scoped persistence operations for driver profile metadata."""

    def get_by_id(self, db: Session, driver_pk: int) -> DriverProfileRecord | None:
        return db.get(DriverProfileRecord, driver_pk)

    def get_owned_by_id(
        self, db: Session, *, user_id: int, driver_pk: int
    ) -> DriverProfileRecord | None:
        stmt = select(DriverProfileRecord).where(
            DriverProfileRecord.id == driver_pk,
            DriverProfileRecord.user_id == user_id,
        )
        return db.scalar(stmt)

    def get_by_identifier(
        self, db: Session, driver_identifier: str
    ) -> DriverProfileRecord | None:
        stmt = select(DriverProfileRecord).where(
            DriverProfileRecord.driver_identifier == driver_identifier
        )
        return db.scalar(stmt)

    def get_owned_by_identifier(
        self, db: Session, *, user_id: int, driver_identifier: str
    ) -> DriverProfileRecord | None:
        stmt = select(DriverProfileRecord).where(
            DriverProfileRecord.user_id == user_id,
            DriverProfileRecord.driver_identifier == driver_identifier,
        )
        return db.scalar(stmt)

    def list_for_user(
        self, db: Session, user_id: int, *, include_inactive: bool = False
    ) -> list[DriverProfileRecord]:
        stmt = select(DriverProfileRecord).where(DriverProfileRecord.user_id == user_id)
        if not include_inactive:
            stmt = stmt.where(DriverProfileRecord.is_active.is_(True))
        stmt = stmt.order_by(DriverProfileRecord.created_at.asc(), DriverProfileRecord.id.asc())
        return list(db.scalars(stmt).all())

    def create(
        self,
        db: Session,
        *,
        user_id: int,
        driver_identifier: str,
        display_name: str,
        biometric_enrollment_status: str = "not_enrolled",
        biometric_consent_at: datetime | None = None,
        fatigue_calibration_status: str = "not_calibrated",
        attention_calibration_status: str = "not_calibrated",
    ) -> DriverProfileRecord:
        now = utc_now()
        record = DriverProfileRecord(
            user_id=user_id,
            driver_identifier=driver_identifier,
            display_name=display_name,
            biometric_enrollment_status=biometric_enrollment_status,
            biometric_consent_at=biometric_consent_at,
            fatigue_calibration_status=fatigue_calibration_status,
            attention_calibration_status=attention_calibration_status,
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        db.add(record)
        db.flush()
        db.refresh(record)
        return record

    def delete_owned(self, db: Session, *, user_id: int, driver_pk: int) -> bool:
        record = self.get_owned_by_id(db, user_id=user_id, driver_pk=driver_pk)
        if record is None:
            return False
        db.delete(record)
        db.flush()
        return True
