"""Account-owned driver profile management and existing biometric/calibration linking."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from backend.app.core.config import Settings, settings as default_settings
from backend.database.base import ensure_utc, utc_now
from backend.database.engine import DatabaseManager
from backend.database.repositories.driver_repo import DriverRepository
from backend.vision.attention.calibration import (
    AttentionCalibrationStore,
    JsonAttentionCalibrationStore,
)
from backend.vision.authentication.storage import (
    DriverProfileStore,
    JsonBiometricProfileStore,
    validate_driver_id,
)
from backend.vision.authentication.types import InvalidProfileError, ProfileNotFoundError
from backend.vision.fatigue.calibration import CalibrationStore, JsonCalibrationStore


class DriverProfileServiceError(RuntimeError):
    """Base exception for account-owned driver profile operations."""


class DriverProfileConflictError(DriverProfileServiceError):
    """Raised when driver_identifier is already registered or linked."""


class DriverProfileNotFoundError(DriverProfileServiceError):
    """Raised when an owned driver profile cannot be found."""


class DriverLinkingAuthorizationError(PermissionError):
    """Raised when linking an existing local biometric profile lacks explicit authorization."""


class BiometricSourceError(DriverProfileServiceError):
    """Raised when an existing local biometric profile is missing, invalid, or unconsented."""


@dataclass(frozen=True, slots=True)
class DriverProfileView:
    """Account-owned driver metadata reconciled with live local JSON store availability."""

    id: int
    user_id: int
    driver_identifier: str
    display_name: str
    biometric_enrollment_status: str
    biometric_consent_at: datetime | None
    fatigue_calibration_status: str
    attention_calibration_status: str
    local_biometric_present: bool
    local_fatigue_calibrated: bool
    local_attention_calibrated: bool
    is_active: bool
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class DriverDeletionReport:
    """Detailed outcome reporting database and optional local biometric/calibration deletion."""

    driver_identifier: str
    database_deleted: bool
    deleted_files: tuple[str, ...]
    partial_failures: tuple[str, ...]

    @property
    def fully_deleted(self) -> bool:
        return self.database_deleted and len(self.partial_failures) == 0


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class DriverProfileManagementService:
    """Manages ownership-enforced driver metadata linked safely to local JSON stores."""

    def __init__(
        self,
        db: DatabaseManager,
        *,
        settings: Settings | None = None,
        repo: DriverRepository | None = None,
        biometric_store: DriverProfileStore | None = None,
        fatigue_calibration_store: CalibrationStore | None = None,
        attention_calibration_store: AttentionCalibrationStore | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or default_settings
        self._repo = repo or DriverRepository()
        self._bio_store = biometric_store or JsonBiometricProfileStore(
            self._settings.biometric_dir,
            settings=self._settings,
        )
        self._fat_store = fatigue_calibration_store or JsonCalibrationStore(
            self._settings.calibration_dir
        )
        self._att_store = attention_calibration_store or JsonAttentionCalibrationStore(
            self._settings.attention_calibration_dir
        )

    def _resolve_consented_timestamp(self, rec) -> datetime | None:
        existing = ensure_utc(rec.biometric_consent_at)
        if existing is not None:
            return existing
        if not self._bio_store.exists(rec.driver_identifier):
            return None
        try:
            profile = self._bio_store.get_profile(rec.driver_identifier)
        except Exception:
            return None
        if not getattr(profile, "consent_confirmed", False):
            return None
        return _parse_iso_utc(getattr(profile, "created_at", None)) or ensure_utc(rec.updated_at)

    def _to_view(self, rec) -> DriverProfileView:
        bio_present = self._bio_store.exists(rec.driver_identifier)
        fat_present = self._fat_store.exists(rec.driver_identifier)
        att_present = self._att_store.exists(rec.driver_identifier)
        consent_at = self._resolve_consented_timestamp(rec)
        return DriverProfileView(
            id=rec.id,
            user_id=rec.user_id,
            driver_identifier=rec.driver_identifier,
            display_name=rec.display_name,
            biometric_enrollment_status="enrolled" if bio_present else rec.biometric_enrollment_status,
            biometric_consent_at=consent_at,
            fatigue_calibration_status="calibrated" if fat_present else "not_calibrated",
            attention_calibration_status="calibrated" if att_present else "not_calibrated",
            local_biometric_present=bio_present,
            local_fatigue_calibrated=fat_present,
            local_attention_calibrated=att_present,
            is_active=rec.is_active,
            created_at=ensure_utc(rec.created_at) or rec.created_at,
            updated_at=ensure_utc(rec.updated_at) or rec.updated_at,
        )

    def create_profile(
        self,
        *,
        user_id: int,
        driver_identifier: str,
        display_name: str,
    ) -> DriverProfileView:
        """Create a new account-owned driver profile without duplicating embeddings."""
        safe_id = validate_driver_id(driver_identifier)
        clean_name = display_name.strip()
        if len(clean_name) < 2 or len(clean_name) > 120:
            raise DriverProfileServiceError("Display name must be between 2 and 120 characters.")

        # Refuse silently claiming an existing local biometric profile without explicit linking.
        if self._bio_store.exists(safe_id):
            raise DriverLinkingAuthorizationError(
                f"Existing local biometric data was found for '{safe_id}'. "
                "Use explicit authorized linking instead of plain profile creation."
            )

        fat_status = "calibrated" if self._fat_store.exists(safe_id) else "not_calibrated"
        att_status = "calibrated" if self._att_store.exists(safe_id) else "not_calibrated"

        with self._db.session_scope() as db:
            if self._repo.get_by_identifier(db, safe_id) is not None:
                raise DriverProfileConflictError(
                    f"Driver identifier '{safe_id}' is already registered."
                )
            rec = self._repo.create(
                db,
                user_id=user_id,
                driver_identifier=safe_id,
                display_name=clean_name,
                biometric_enrollment_status="not_enrolled",
                biometric_consent_at=None,
                fatigue_calibration_status=fat_status,
                attention_calibration_status=att_status,
            )
            return self._to_view(rec)

    def link_existing_biometric_profile(
        self,
        *,
        user_id: int,
        driver_identifier: str,
        explicit_owner_authorization: bool,
        display_name: str | None = None,
    ) -> DriverProfileView:
        """Safely link an existing validated JSON biometric profile (e.g. driver_01) to user_id."""
        if not explicit_owner_authorization:
            raise DriverLinkingAuthorizationError(
                "Explicit local user authorization is required to link an existing biometric profile."
            )

        safe_id = validate_driver_id(driver_identifier)
        try:
            bio_profile = self._bio_store.get_profile(safe_id)
        except ProfileNotFoundError as exc:
            raise BiometricSourceError(
                f"No existing local biometric profile found for '{safe_id}'."
            ) from exc
        except InvalidProfileError as exc:
            raise BiometricSourceError(
                f"Existing biometric profile '{safe_id}' is invalid: {exc}"
            ) from exc

        if not bio_profile.consent_confirmed:
            raise BiometricSourceError(
                f"Existing biometric profile '{safe_id}' does not confirm biometric consent."
            )

        consent_ts = _parse_iso_utc(bio_profile.created_at) or utc_now()
        fat_status = "calibrated" if self._fat_store.exists(safe_id) else "not_calibrated"
        att_status = "calibrated" if self._att_store.exists(safe_id) else "not_calibrated"
        final_name = (display_name.strip() if display_name and display_name.strip() else bio_profile.display_name)

        with self._db.session_scope() as db:
            if self._repo.get_by_identifier(db, safe_id) is not None:
                raise DriverProfileConflictError(
                    f"Driver profile '{safe_id}' is already linked to an account."
                )
            rec = self._repo.create(
                db,
                user_id=user_id,
                driver_identifier=safe_id,
                display_name=final_name,
                biometric_enrollment_status="enrolled",
                biometric_consent_at=consent_ts,
                fatigue_calibration_status=fat_status,
                attention_calibration_status=att_status,
            )
            return self._to_view(rec)

    def _reconcile_record(self, rec) -> DriverProfileView:
        view = self._to_view(rec)
        if (
            rec.biometric_enrollment_status != view.biometric_enrollment_status
            or (rec.biometric_consent_at is None and view.biometric_consent_at is not None)
            or rec.fatigue_calibration_status != view.fatigue_calibration_status
            or rec.attention_calibration_status != view.attention_calibration_status
        ):
            rec.biometric_enrollment_status = view.biometric_enrollment_status
            if rec.biometric_consent_at is None and view.biometric_consent_at is not None:
                rec.biometric_consent_at = view.biometric_consent_at
            rec.fatigue_calibration_status = view.fatigue_calibration_status
            rec.attention_calibration_status = view.attention_calibration_status
            rec.updated_at = utc_now()
        return view

    def record_biometric_consent(
        self,
        *,
        user_id: int,
        driver_identifier: str,
        consented_at: datetime | None = None,
    ) -> DriverProfileView:
        """Persist explicit biometric consent timestamp and enrollment state for an owned driver."""
        safe_id = validate_driver_id(driver_identifier)
        with self._db.session_scope() as db:
            rec = self._repo.get_owned_by_identifier(
                db, user_id=user_id, driver_identifier=safe_id
            )
            if rec is None:
                raise DriverProfileNotFoundError(
                    f"Driver profile '{safe_id}' was not found for this account."
                )
            rec.biometric_consent_at = ensure_utc(consented_at) or utc_now()
            if self._bio_store.exists(safe_id):
                rec.biometric_enrollment_status = "enrolled"
            rec.updated_at = utc_now()
            return self._reconcile_record(rec)

    def list_profiles(self, *, user_id: int) -> list[DriverProfileView]:
        """List all active driver profiles owned by user_id reconciled with local files."""
        with self._db.session_scope() as db:
            records = self._repo.list_for_user(db, user_id)
            return [self._reconcile_record(rec) for rec in records]

    def get_owned_profile(
        self, *, user_id: int, driver_identifier: str
    ) -> DriverProfileView:
        """Retrieve a single account-owned driver profile or fail ownership verification."""
        safe_id = validate_driver_id(driver_identifier)
        with self._db.session_scope() as db:
            rec = self._repo.get_owned_by_identifier(
                db, user_id=user_id, driver_identifier=safe_id
            )
            if rec is None:
                raise DriverProfileNotFoundError(
                    f"Driver profile '{safe_id}' was not found for this account."
                )
            return self._reconcile_record(rec)

    def delete_profile(
        self,
        *,
        user_id: int,
        driver_identifier: str,
        confirm: bool,
        delete_local_files: bool = False,
    ) -> DriverDeletionReport:
        """Delete an owned driver profile (and optionally local biometric/calibration files)."""
        if not confirm:
            raise DriverProfileServiceError(
                "Explicit confirmation is required before deleting a driver profile."
            )
        safe_id = validate_driver_id(driver_identifier)
        with self._db.session_scope() as db:
            rec = self._repo.get_owned_by_identifier(
                db, user_id=user_id, driver_identifier=safe_id
            )
            if rec is None:
                raise DriverProfileNotFoundError(
                    f"Driver profile '{safe_id}' was not found for this account."
                )
            db_deleted = self._repo.delete_owned(db, user_id=user_id, driver_pk=rec.id)

        deleted_files: list[str] = []
        failures: list[str] = []
        if delete_local_files:
            if self._bio_store.exists(safe_id):
                try:
                    self._bio_store.delete_profile(safe_id)
                    deleted_files.append(str(Path(self._settings.biometric_dir) / f"{safe_id}.json"))
                except Exception as exc:
                    failures.append(f"Biometric file deletion failed: {exc}")
            if self._fat_store.exists(safe_id):
                try:
                    if self._fat_store.delete(safe_id):
                        deleted_files.append(
                            str(Path(self._settings.calibration_dir) / f"{safe_id}.json")
                        )
                except Exception as exc:
                    failures.append(f"Fatigue calibration deletion failed: {exc}")
            if self._att_store.exists(safe_id):
                try:
                    if self._att_store.delete(safe_id):
                        deleted_files.append(
                            str(Path(self._settings.attention_calibration_dir) / f"{safe_id}.json")
                        )
                except Exception as exc:
                    failures.append(f"Attention calibration deletion failed: {exc}")

        return DriverDeletionReport(
            driver_identifier=safe_id,
            database_deleted=db_deleted,
            deleted_files=tuple(deleted_files),
            partial_failures=tuple(failures),
        )
