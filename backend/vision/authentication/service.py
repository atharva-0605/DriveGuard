"""Driver facial enrollment and identity-matching services."""

from datetime import datetime, timezone
import time

import numpy as np

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.authentication.detector import YuNetFaceDetector
from backend.vision.authentication.embedder import (
    SFaceEmbedder,
    cosine_similarity,
    normalize_embedding,
)
from backend.vision.authentication.storage import DriverProfileStore, validate_driver_id
from backend.vision.authentication.types import (
    DriverProfile,
    DriverSummary,
    EnrollmentStepResult,
    ProfileExistsError,
    RecognitionResult,
    RecognitionStatus,
)


class EnrollmentSession:
    """Stateful sample collector for enrolling one consenting driver."""

    def __init__(
        self,
        *,
        driver_id: str,
        display_name: str,
        detector: YuNetFaceDetector,
        embedder: SFaceEmbedder,
        store: DriverProfileStore,
        target_samples: int = 7,
        min_sample_interval_sec: float = 0.25,
        overwrite: bool = False,
        consent_confirmed: bool = False,
    ) -> None:
        if not consent_confirmed:
            raise ValueError("Explicit driver consent is required for biometric enrollment.")
        self.driver_id = validate_driver_id(driver_id)
        self.display_name = display_name.strip()
        if not self.display_name:
            raise ValueError("display_name cannot be empty.")
        if target_samples < 1:
            raise ValueError(f"target_samples must be >= 1, got {target_samples}.")
        if min_sample_interval_sec < 0.0:
            raise ValueError(
                f"min_sample_interval_sec must be >= 0.0, got {min_sample_interval_sec}."
            )

        if not overwrite and store.exists(self.driver_id):
            raise ProfileExistsError(
                f"Driver ID '{self.driver_id}' already exists. Choose another ID or re-enroll."
            )

        self._detector = detector
        self._embedder = embedder
        self._store = store
        self.target_samples = target_samples
        self.min_sample_interval_sec = min_sample_interval_sec
        self.overwrite = overwrite
        self._samples: list[np.ndarray] = []
        self._last_sample_ts: float | None = None
        self._saved_profile: DriverProfile | None = None

    @property
    def saved_profile(self) -> DriverProfile | None:
        """Return the saved DriverProfile once enrollment completes."""
        return self._saved_profile

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        timestamp: float | None = None,
    ) -> EnrollmentStepResult:
        """Validate a frame, extract an embedding, and save once target samples are collected."""
        if self._saved_profile is not None:
            return EnrollmentStepResult(
                accepted=False,
                completed=True,
                captured_samples=len(self._samples),
                target_samples=self.target_samples,
                detection=None,
                quality=None,
                message=f"Enrollment already completed for {self.display_name}.",
            )

        now = time.monotonic() if timestamp is None else timestamp
        detections = self._detector.detect(frame)

        if len(detections) == 0:
            return EnrollmentStepResult(
                accepted=False,
                completed=False,
                captured_samples=len(self._samples),
                target_samples=self.target_samples,
                detection=None,
                quality=None,
                message="No face detected. Look toward the camera.",
            )

        if len(detections) > 1:
            return EnrollmentStepResult(
                accepted=False,
                completed=False,
                captured_samples=len(self._samples),
                target_samples=self.target_samples,
                detection=detections[0],
                quality=None,
                message="Multiple faces detected. Ensure only one driver is in frame.",
            )

        detection = detections[0]
        quality = self._detector.assess_quality(frame, detection)
        if not quality.passed:
            return EnrollmentStepResult(
                accepted=False,
                completed=False,
                captured_samples=len(self._samples),
                target_samples=self.target_samples,
                detection=detection,
                quality=quality,
                message=quality.reason or "Face quality check failed.",
            )

        if (
            self._last_sample_ts is not None
            and (now - self._last_sample_ts) < self.min_sample_interval_sec
        ):
            return EnrollmentStepResult(
                accepted=False,
                completed=False,
                captured_samples=len(self._samples),
                target_samples=self.target_samples,
                detection=detection,
                quality=quality,
                message="Slightly vary head angle while holding steady...",
            )

        embedding = self._embedder.extract_embedding(frame, detection)
        self._samples.append(embedding)
        self._last_sample_ts = now

        if len(self._samples) < self.target_samples:
            return EnrollmentStepResult(
                accepted=True,
                completed=False,
                captured_samples=len(self._samples),
                target_samples=self.target_samples,
                detection=detection,
                quality=quality,
                message=f"Captured sample {len(self._samples)}/{self.target_samples}.",
            )

        centroid = normalize_embedding(np.mean(np.stack(self._samples), axis=0))
        now_iso = datetime.now(timezone.utc).isoformat()
        profile = DriverProfile(
            driver_id=self.driver_id,
            display_name=self.display_name,
            embeddings=tuple(self._samples),
            centroid=centroid,
            created_at=now_iso,
            updated_at=now_iso,
            sample_count=len(self._samples),
            consent_confirmed=True,
        )
        self._saved_profile = self._store.save_profile(profile, overwrite=self.overwrite)

        return EnrollmentStepResult(
            accepted=True,
            completed=True,
            captured_samples=len(self._samples),
            target_samples=self.target_samples,
            detection=detection,
            quality=quality,
            message=f"Enrolled {self.display_name} ({self.driver_id}).",
        )


class FaceEnrollmentService:
    """High-level service for creating, listing, and deleting driver profiles."""

    def __init__(
        self,
        detector: YuNetFaceDetector,
        embedder: SFaceEmbedder,
        store: DriverProfileStore,
        settings: Settings | None = None,
    ) -> None:
        self._detector = detector
        self._embedder = embedder
        self._store = store
        self._settings = settings or default_settings

    def create_session(
        self,
        *,
        driver_id: str,
        display_name: str,
        consent_confirmed: bool,
        target_samples: int | None = None,
        min_sample_interval_sec: float = 0.25,
        overwrite: bool = False,
    ) -> EnrollmentSession:
        """Start an enrollment session for a consenting driver."""
        return EnrollmentSession(
            driver_id=driver_id,
            display_name=display_name,
            detector=self._detector,
            embedder=self._embedder,
            store=self._store,
            target_samples=(
                self._settings.face_enrollment_samples
                if target_samples is None
                else target_samples
            ),
            min_sample_interval_sec=min_sample_interval_sec,
            overwrite=overwrite,
            consent_confirmed=consent_confirmed,
        )

    def list_drivers(self) -> list[DriverSummary]:
        """List registered driver profiles."""
        return self._store.list_profiles()

    def delete_driver(self, driver_id: str) -> None:
        """Delete a registered driver profile."""
        self._store.delete_profile(driver_id)


class FaceRecognitionService:
    """CPU-efficient identity matching with multi-observation consistency."""

    def __init__(
        self,
        detector: YuNetFaceDetector,
        embedder: SFaceEmbedder,
        store: DriverProfileStore,
        settings: Settings | None = None,
        *,
        recognition_threshold: float | None = None,
        consistency_frames: int | None = None,
    ) -> None:
        app_settings = settings or default_settings
        self._detector = detector
        self._embedder = embedder
        self._store = store
        self.recognition_threshold = (
            app_settings.face_recognition_threshold
            if recognition_threshold is None
            else recognition_threshold
        )
        self.consistency_frames = (
            app_settings.face_recognition_consistency_frames
            if consistency_frames is None
            else consistency_frames
        )
        if self.consistency_frames < 1:
            raise ValueError(f"consistency_frames must be >= 1, got {self.consistency_frames}.")

        self._profiles: list[DriverProfile] = []
        self._profile_load_errors: list[str] = []
        self._candidate_driver_id: str | None = None
        self._candidate_hits: int = 0
        self.reload_profiles()

    @property
    def profile_load_errors(self) -> tuple[str, ...]:
        """Return any corrupted-profile warnings encountered while loading profiles."""
        return tuple(self._profile_load_errors)

    @property
    def has_profiles(self) -> bool:
        """Return True if at least one valid driver profile is loaded."""
        return bool(self._profiles)

    def reload_profiles(self) -> int:
        """Reload valid driver profiles from storage."""
        profiles, errors = self._store.load_all_profiles()
        self._profiles = profiles
        self._profile_load_errors = errors
        self.reset_state()
        return len(self._profiles)

    def reset_state(self) -> None:
        """Reset temporal recognition consistency state."""
        self._candidate_driver_id = None
        self._candidate_hits = 0

    def _score_profile(self, live_embedding: np.ndarray, profile: DriverProfile) -> float | None:
        """Return maximum cosine similarity across stored samples and centroid, or None if invalid."""
        best: float | None = None
        candidates = (*profile.embeddings, profile.centroid)
        for ref in candidates:
            try:
                score = cosine_similarity(live_embedding, ref)
            except ValueError:
                continue
            if best is None or score > best:
                best = score
        return best

    def _evaluate_single_frame(
        self,
        frame: np.ndarray,
        *,
        required_hits: int,
    ) -> tuple[RecognitionResult, DriverProfile | None]:
        """Run single-frame detection, quality check, and embedding matching."""
        t0 = time.monotonic()

        def _make_non_match(
            status: RecognitionStatus,
            message: str,
            *,
            detection=None,
            quality=None,
            face_count: int = 0,
            similarity: float | None = None,
        ) -> RecognitionResult:
            return RecognitionResult(
                status=status,
                driver_id=None,
                display_name=None,
                similarity=similarity,
                detection=detection,
                quality=quality,
                face_count=face_count,
                consistent_hits=0,
                required_hits=required_hits,
                inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
                message=message,
            )

        if not self._profiles:
            return _make_non_match(
                RecognitionStatus.NO_PROFILES,
                "No registered driver profiles available.",
            ), None

        detections = self._detector.detect(frame)
        if len(detections) == 0:
            return _make_non_match(RecognitionStatus.NO_FACE, "No face detected."), None

        if len(detections) > 1:
            return _make_non_match(
                RecognitionStatus.MULTIPLE_FACES,
                f"Multiple faces detected ({len(detections)}); identity matching paused.",
                detection=detections[0],
                face_count=len(detections),
            ), None

        detection = detections[0]
        quality = self._detector.assess_quality(frame, detection)
        if not quality.passed:
            return _make_non_match(
                RecognitionStatus.LOW_QUALITY,
                quality.reason or "Face quality too low for recognition.",
                detection=detection,
                quality=quality,
                face_count=1,
            ), None

        live_embedding = self._embedder.extract_embedding(frame, detection)
        best_profile: DriverProfile | None = None
        best_similarity: float | None = None
        for profile in self._profiles:
            score = self._score_profile(live_embedding, profile)
            if score is None:
                continue
            if best_similarity is None or score > best_similarity:
                best_similarity = score
                best_profile = profile

        if best_profile is None or best_similarity is None:
            return _make_non_match(
                RecognitionStatus.NO_PROFILES,
                "No valid profile embeddings available.",
                detection=detection,
                quality=quality,
                face_count=1,
            ), None

        rounded_sim = round(best_similarity, 4)
        if best_similarity < self.recognition_threshold:
            return _make_non_match(
                RecognitionStatus.UNKNOWN,
                f"Unknown person (cosine similarity {rounded_sim:.3f} < {self.recognition_threshold:.3f}).",
                detection=detection,
                quality=quality,
                face_count=1,
                similarity=rounded_sim,
            ), None

        matched = RecognitionResult(
            status=RecognitionStatus.MATCHED,
            driver_id=best_profile.driver_id,
            display_name=best_profile.display_name,
            similarity=rounded_sim,
            detection=detection,
            quality=quality,
            face_count=1,
            consistent_hits=1,
            required_hits=required_hits,
            inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
            message=f"Matched {best_profile.display_name} (cosine similarity {rounded_sim:.3f}).",
        )
        return matched, best_profile

    def verify_single_frame(self, frame: np.ndarray) -> RecognitionResult:
        """Evaluate a single frame immediately without altering the startup consistency streak."""
        result, _ = self._evaluate_single_frame(frame, required_hits=1)
        return result

    def recognize_frame(self, frame: np.ndarray) -> RecognitionResult:
        """Evaluate a single frame and return a temporally consistent identity-matching result."""
        result, best_profile = self._evaluate_single_frame(
            frame,
            required_hits=self.consistency_frames,
        )
        if best_profile is None or result.status != RecognitionStatus.MATCHED:
            self.reset_state()
            return result

        if self._candidate_driver_id == best_profile.driver_id:
            self._candidate_hits += 1
        else:
            self._candidate_driver_id = best_profile.driver_id
            self._candidate_hits = 1

        if self._candidate_hits < self.consistency_frames:
            return RecognitionResult(
                status=RecognitionStatus.CANDIDATE,
                driver_id=None,
                display_name=None,
                similarity=result.similarity,
                detection=result.detection,
                quality=result.quality,
                face_count=1,
                consistent_hits=self._candidate_hits,
                required_hits=self.consistency_frames,
                inference_ms=result.inference_ms,
                message=(
                    f"Verifying identity ({self._candidate_hits}/{self.consistency_frames})..."
                ),
            )

        return RecognitionResult(
            status=RecognitionStatus.MATCHED,
            driver_id=best_profile.driver_id,
            display_name=best_profile.display_name,
            similarity=result.similarity,
            detection=result.detection,
            quality=result.quality,
            face_count=1,
            consistent_hits=self._candidate_hits,
            required_hits=self.consistency_frames,
            inference_ms=result.inference_ms,
            message=result.message,
        )
