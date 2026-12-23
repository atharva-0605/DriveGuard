"""Modular local biometric profile storage (AES-256-GCM encrypted JSON-backed)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING, Any

import numpy as np

from backend.vision.authentication.crypto import (
    BIOMETRIC_SCHEMA_VERSION_ENCRYPTED,
    BIOMETRIC_SCHEMA_VERSION_PLAINTEXT,
    BiometricEncryptionError,
    decrypt_biometric_payload,
    encrypt_biometric_payload,
    resolve_biometric_key,
)
from backend.vision.authentication.embedder import SFACE_EMBEDDING_DIM, normalize_embedding
from backend.vision.authentication.types import (
    DriverProfile,
    DriverSummary,
    InvalidProfileError,
    ProfileExistsError,
    ProfileNotFoundError,
)

if TYPE_CHECKING:
    from backend.app.core.config import Settings

_DRIVER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{2,64}$")
_SCHEMA_VERSION_PLAINTEXT = BIOMETRIC_SCHEMA_VERSION_PLAINTEXT
_SCHEMA_VERSION_ENCRYPTED = BIOMETRIC_SCHEMA_VERSION_ENCRYPTED


def validate_driver_id(driver_id: str) -> str:
    """Validate driver identifier format to prevent invalid or unsafe filenames."""
    cleaned = driver_id.strip()
    if not _DRIVER_ID_PATTERN.fullmatch(cleaned):
        raise ValueError(
            "driver_id must be 2-64 characters using letters, digits, '_' or '-' only."
        )
    return cleaned


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _restrict_permissions(path: Path, *, is_dir: bool) -> None:
    """Apply restrictive owner-only permissions on POSIX systems."""
    if sys.platform != "win32":
        os.chmod(path, 0o700 if is_dir else 0o600)


def _profile_to_payload_dict(profile: DriverProfile) -> dict[str, Any]:
    return {
        "schema_version": _SCHEMA_VERSION_PLAINTEXT,
        "driver_id": profile.driver_id,
        "display_name": profile.display_name,
        "consent_confirmed": profile.consent_confirmed,
        "sample_count": profile.sample_count,
        "embedding_dim": SFACE_EMBEDDING_DIM,
        "created_at": profile.created_at,
        "updated_at": profile.updated_at,
        "centroid": [round(float(x), 7) for x in profile.centroid],
        "embeddings": [[round(float(x), 7) for x in vec] for vec in profile.embeddings],
    }


def _build_profile_from_payload(payload: dict[str, Any], source_name: str) -> DriverProfile:
    try:
        driver_id = validate_driver_id(str(payload["driver_id"]))
        display_name = str(payload["display_name"]).strip()
        if not display_name:
            raise ValueError("display_name cannot be empty.")
        consent = bool(payload["consent_confirmed"])
        if not consent:
            raise ValueError("consent_confirmed must be True.")
        raw_embeddings = payload["embeddings"]
        if not isinstance(raw_embeddings, list) or not raw_embeddings:
            raise ValueError("embeddings must be a non-empty list.")

        normalized_samples = tuple(
            normalize_embedding(np.asarray(vec, dtype=np.float32)) for vec in raw_embeddings
        )
        if "centroid" in payload:
            centroid = normalize_embedding(np.asarray(payload["centroid"], dtype=np.float32))
        else:
            centroid = normalize_embedding(np.mean(np.stack(normalized_samples), axis=0))

        for vec in normalized_samples:
            if vec.shape != (SFACE_EMBEDDING_DIM,):
                raise ValueError("Invalid embedding dimension.")

        return DriverProfile(
            driver_id=driver_id,
            display_name=display_name,
            embeddings=normalized_samples,
            centroid=centroid,
            created_at=str(payload["created_at"]),
            updated_at=str(payload["updated_at"]),
            sample_count=len(normalized_samples),
            consent_confirmed=consent,
        )
    except InvalidProfileError:
        raise
    except Exception as exc:
        raise InvalidProfileError(f"Invalid biometric profile {source_name}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class BiometricMigrationReport:
    """Outcome summary of idempotent plaintext-to-AES-GCM biometric storage migration."""

    biometric_dir: str
    dry_run: bool
    scanned_files: int
    migrated_files: tuple[str, ...]
    already_encrypted_files: tuple[str, ...]
    failed_files: dict[str, str]


class DriverProfileStore(ABC):
    """Abstract storage interface for persistent driver biometric profiles."""

    @abstractmethod
    def exists(self, driver_id: str) -> bool:
        """Return True if a profile exists for driver_id."""

    @abstractmethod
    def list_profiles(self) -> list[DriverSummary]:
        """Return metadata summaries for all valid stored driver profiles."""

    @abstractmethod
    def load_all_profiles(self) -> tuple[list[DriverProfile], list[str]]:
        """Load all valid profiles and return any corrupted-profile error messages."""

    @abstractmethod
    def get_profile(self, driver_id: str) -> DriverProfile:
        """Load a single driver profile by driver_id."""

    @abstractmethod
    def save_profile(self, profile: DriverProfile, *, overwrite: bool = False) -> DriverProfile:
        """Persist a driver profile safely without raw images."""

    @abstractmethod
    def delete_profile(self, driver_id: str) -> None:
        """Delete a stored driver profile by driver_id."""


class JsonBiometricProfileStore(DriverProfileStore):
    """AES-256-GCM encrypted JSON profile store under the configured biometric directory."""

    def __init__(
        self,
        biometric_dir: Path,
        *,
        encryption_key: bytes | str | None = None,
        key_path: Path | None = None,
        settings: "Settings | None" = None,
    ) -> None:
        self.biometric_dir = biometric_dir.resolve()
        self.biometric_dir.mkdir(parents=True, exist_ok=True)
        _restrict_permissions(self.biometric_dir, is_dir=True)
        self._explicit_key = encryption_key
        self._explicit_key_path = key_path
        self._settings = settings

    def _resolve_key(self) -> bytes:
        effective_path = self._explicit_key_path
        if effective_path is None and self._settings is not None:
            effective_path = self._settings.biometric_encryption_key_path
        project_root = self._settings.project_root if self._settings is not None else None
        return resolve_biometric_key(
            encryption_key=self._explicit_key,
            key_path=effective_path,
            biometric_dir=self.biometric_dir,
            project_root=project_root,
        )

    def _profile_path(self, driver_id: str) -> Path:
        safe_id = validate_driver_id(driver_id)
        return self.biometric_dir / f"{safe_id}.json"

    def exists(self, driver_id: str) -> bool:
        return self._profile_path(driver_id).is_file()

    def _parse_profile_file(self, path: Path, *, key: bytes) -> DriverProfile:
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise InvalidProfileError(f"Corrupted profile JSON in {path.name}: {exc}") from exc

        if not isinstance(envelope, dict):
            raise InvalidProfileError(f"Invalid biometric profile structure in {path.name}.")

        version = envelope.get("schema_version")
        if version == _SCHEMA_VERSION_PLAINTEXT:
            raise InvalidProfileError(
                f"Unencrypted legacy biometric profile detected in {path.name}. "
                "Run `python scripts/migrate_biometrics.py --migrate` before loading."
            )
        if version != _SCHEMA_VERSION_ENCRYPTED:
            raise InvalidProfileError(f"Unsupported or invalid profile schema in {path.name}.")

        try:
            payload = decrypt_biometric_payload(
                envelope=envelope,
                expected_driver_id=path.stem,
                key=key,
            )
        except BiometricEncryptionError as exc:
            raise InvalidProfileError(f"Failed to decrypt biometric profile {path.name}: {exc}") from exc

        return _build_profile_from_payload(payload, path.name)

    def list_profiles(self) -> list[DriverSummary]:
        profiles, _ = self.load_all_profiles()
        return [
            DriverSummary(
                driver_id=p.driver_id,
                display_name=p.display_name,
                sample_count=p.sample_count,
                created_at=p.created_at,
                updated_at=p.updated_at,
                consent_confirmed=p.consent_confirmed,
            )
            for p in profiles
        ]

    def load_all_profiles(self) -> tuple[list[DriverProfile], list[str]]:
        if not self.biometric_dir.is_dir():
            return [], []

        profile_paths = sorted(self.biometric_dir.glob("*.json"))
        if not profile_paths:
            return [], []

        # Fail loudly if the encryption key is missing/invalid rather than swallowing per file.
        key = self._resolve_key()
        profiles: list[DriverProfile] = []
        errors: list[str] = []
        for path in profile_paths:
            try:
                profiles.append(self._parse_profile_file(path, key=key))
            except InvalidProfileError as exc:
                errors.append(str(exc))
        return profiles, errors

    def get_profile(self, driver_id: str) -> DriverProfile:
        path = self._profile_path(driver_id)
        if not path.is_file():
            raise ProfileNotFoundError(f"Driver profile '{driver_id}' not found.")
        key = self._resolve_key()
        return self._parse_profile_file(path, key=key)

    def save_profile(self, profile: DriverProfile, *, overwrite: bool = False) -> DriverProfile:
        safe_id = validate_driver_id(profile.driver_id)
        display_name = profile.display_name.strip()
        if not display_name:
            raise ValueError("display_name cannot be empty.")
        if not profile.consent_confirmed:
            raise ValueError("Explicit driver consent is required before saving biometric data.")
        if not profile.embeddings:
            raise ValueError("At least one normalized facial embedding is required.")

        key = self._resolve_key()
        path = self._profile_path(safe_id)
        created_at = profile.created_at or _utc_now_iso()
        if path.is_file():
            if not overwrite:
                raise ProfileExistsError(
                    f"Driver ID '{safe_id}' already exists. Use delete or re-enrollment."
                )
            try:
                existing = self._parse_profile_file(path, key=key)
                created_at = existing.created_at
            except InvalidProfileError:
                pass

        normalized_samples = tuple(normalize_embedding(vec) for vec in profile.embeddings)
        centroid = normalize_embedding(profile.centroid)
        now_iso = _utc_now_iso()

        stored = DriverProfile(
            driver_id=safe_id,
            display_name=display_name,
            embeddings=normalized_samples,
            centroid=centroid,
            created_at=created_at,
            updated_at=now_iso,
            sample_count=len(normalized_samples),
            consent_confirmed=True,
        )

        inner_payload = _profile_to_payload_dict(stored)
        envelope = encrypt_biometric_payload(
            driver_id=stored.driver_id,
            payload=inner_payload,
            key=key,
        )

        tmp_path = path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")
            _restrict_permissions(tmp_path, is_dir=False)
            tmp_path.replace(path)
            _restrict_permissions(path, is_dir=False)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        return stored

    def delete_profile(self, driver_id: str) -> None:
        path = self._profile_path(driver_id)
        if not path.is_file():
            raise ProfileNotFoundError(f"Driver profile '{driver_id}' not found.")
        path.unlink()


def migrate_plaintext_biometric_profiles(
    biometric_dir: Path,
    *,
    encryption_key: bytes | str | None = None,
    key_path: Path | None = None,
    settings: "Settings | None" = None,
    dry_run: bool = False,
) -> BiometricMigrationReport:
    """Atomically migrate legacy schema_version=1 biometric JSON files to AES-256-GCM v2.

    Every migrated file is written to a temporary file, read back, decrypted, and verified
    for exact vector & metadata equality before atomically replacing the original file.
    Any failure leaves original plaintext records untouched.
    """
    bio_dir = biometric_dir.resolve()
    if not bio_dir.is_dir():
        return BiometricMigrationReport(
            biometric_dir=str(bio_dir),
            dry_run=dry_run,
            scanned_files=0,
            migrated_files=(),
            already_encrypted_files=(),
            failed_files={},
        )

    effective_path = key_path if key_path is not None else (settings.biometric_encryption_key_path if settings else None)
    project_root = settings.project_root if settings is not None else None
    key = resolve_biometric_key(
        encryption_key=encryption_key,
        key_path=effective_path,
        biometric_dir=bio_dir,
        project_root=project_root,
    )

    scanned = 0
    migrated: list[str] = []
    already_encrypted: list[str] = []
    failed: dict[str, str] = {}

    for path in sorted(bio_dir.glob("*.json")):
        scanned += 1
        try:
            raw_obj = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw_obj, dict):
                raise InvalidProfileError("Profile root must be a JSON object.")

            version = raw_obj.get("schema_version")
            if version == _SCHEMA_VERSION_ENCRYPTED:
                # Verify existing encrypted profile decrypts cleanly with active key.
                decrypted = decrypt_biometric_payload(
                    envelope=raw_obj,
                    expected_driver_id=path.stem,
                    key=key,
                )
                _build_profile_from_payload(decrypted, path.name)
                already_encrypted.append(path.name)
                continue

            if version != _SCHEMA_VERSION_PLAINTEXT:
                raise InvalidProfileError(f"Unsupported schema_version '{version}'.")

            legacy_profile = _build_profile_from_payload(raw_obj, path.name)
            if legacy_profile.driver_id != path.stem:
                raise InvalidProfileError(
                    f"Filename '{path.stem}' does not match driver_id '{legacy_profile.driver_id}'."
                )

            payload_dict = _profile_to_payload_dict(legacy_profile)
            envelope = encrypt_biometric_payload(
                driver_id=legacy_profile.driver_id,
                payload=payload_dict,
                key=key,
            )

            tmp_path = path.with_suffix(".json.mig.tmp")
            try:
                tmp_path.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")
                _restrict_permissions(tmp_path, is_dir=False)

                # Mandatory round-trip decryption verification before replacing plaintext.
                written_env = json.loads(tmp_path.read_text(encoding="utf-8"))
                verified_dict = decrypt_biometric_payload(
                    envelope=written_env,
                    expected_driver_id=legacy_profile.driver_id,
                    key=key,
                )
                verified_profile = _build_profile_from_payload(verified_dict, path.name)

                if verified_profile.driver_id != legacy_profile.driver_id:
                    raise InvalidProfileError("Round-trip driver_id mismatch.")
                if verified_profile.display_name != legacy_profile.display_name:
                    raise InvalidProfileError("Round-trip display_name mismatch.")
                if verified_profile.sample_count != legacy_profile.sample_count:
                    raise InvalidProfileError("Round-trip sample_count mismatch.")
                if not np.allclose(verified_profile.centroid, legacy_profile.centroid, atol=1e-6):
                    raise InvalidProfileError("Round-trip centroid mismatch.")
                for a, b in zip(verified_profile.embeddings, legacy_profile.embeddings, strict=True):
                    if not np.allclose(a, b, atol=1e-6):
                        raise InvalidProfileError("Round-trip embedding vector mismatch.")

                if not dry_run:
                    tmp_path.replace(path)
                    _restrict_permissions(path, is_dir=False)
                migrated.append(path.name)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            failed[path.name] = str(exc)

    return BiometricMigrationReport(
        biometric_dir=str(bio_dir),
        dry_run=dry_run,
        scanned_files=scanned,
        migrated_files=tuple(migrated),
        already_encrypted_files=tuple(already_encrypted),
        failed_files=failed,
    )
