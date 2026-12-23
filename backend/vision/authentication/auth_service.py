"""Combined identity recognition + challenge-based liveness authentication service."""

from dataclasses import dataclass
from enum import StrEnum
import random
import time
import uuid

import numpy as np

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.authentication.liveness import (
    LivenessChallengeSession,
    LivenessStatus,
    LivenessStepResult,
)
from backend.vision.authentication.service import FaceRecognitionService
from backend.vision.authentication.types import FaceDetectionResult, RecognitionStatus
from backend.vision.landmarks import FaceLandmarkService, LandmarkStatus


class AuthenticationState(StrEnum):
    """States of the combined driver authentication session."""

    WAITING_FOR_FACE = "waiting_for_face"
    VERIFYING_IDENTITY = "verifying_identity"
    UNKNOWN_DRIVER = "unknown_driver"
    LIVENESS_IN_PROGRESS = "liveness_in_progress"
    AUTHENTICATED = "authenticated"
    AUTHENTICATION_FAILED = "authentication_failed"
    TIMEOUT = "timeout"


@dataclass(frozen=True, slots=True)
class AuthenticationResult:
    """Result emitted for each frame evaluated by DriverAuthenticationService."""

    state: AuthenticationState
    authenticated: bool
    session_id: str
    driver_id: str | None
    display_name: str | None
    similarity: float | None
    bbox: tuple[int, int, int, int] | None
    liveness: LivenessStepResult | None
    inference_ms: float
    message: str


def _bbox_from_landmarks(
    landmarks: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    xs = landmarks[:, 0] * float(frame_width)
    ys = landmarks[:, 1] * float(frame_height)
    x1 = max(0, int(np.min(xs)))
    y1 = max(0, int(np.min(ys)))
    x2 = min(frame_width, int(np.max(xs)))
    y2 = min(frame_height, int(np.max(ys)))
    return (x1, y1, max(1, x2 - x1), max(1, y2 - y1))


class DriverAuthenticationService:
    """Session-bound authentication combining YuNet+SFace identity and MediaPipe liveness."""

    def __init__(
        self,
        recognition_service: FaceRecognitionService,
        landmark_service: FaceLandmarkService,
        settings: Settings | None = None,
        *,
        identity_recheck_interval_sec: float | None = None,
        rng: random.Random | None = None,
    ) -> None:
        app_settings = settings or default_settings
        self._recognition = recognition_service
        self._landmarks = landmark_service
        self._settings = app_settings
        self.identity_recheck_interval_sec = (
            app_settings.liveness_identity_recheck_interval_sec
            if identity_recheck_interval_sec is None
            else identity_recheck_interval_sec
        )
        self._rng = rng

        self._session_id: str = ""
        self._state: AuthenticationState = AuthenticationState.WAITING_FOR_FACE
        self._matched_driver_id: str | None = None
        self._matched_display_name: str | None = None
        self._matched_similarity: float | None = None
        self._liveness_session: LivenessChallengeSession | None = None
        self._last_recheck_ts: float = 0.0
        self._terminal_result: AuthenticationResult | None = None
        self._pending_liveness_step: LivenessStepResult | None = None
        self._reconfirm_quality_failures: int = 0
        self._recheck_unknown_streak: int = 0
        self._max_reconfirm_quality_retries: int = 10
        self._max_recheck_unknown_streak: int = 8
        self._max_reconfirm_window_sec: float = min(
            5.0, float(app_settings.liveness_challenge_timeout_sec)
        )
        self._reconfirm_started_at: float | None = None
        self._last_eval_monotonic: float | None = None
        self.start_new_session()

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def state(self) -> AuthenticationState:
        return self._state

    def start_new_session(self) -> str:
        """Start a fresh authentication session and invalidate any prior liveness proof."""
        self._session_id = uuid.uuid4().hex
        self._recognition.reset_state()
        self._matched_driver_id = None
        self._matched_display_name = None
        self._matched_similarity = None
        self._liveness_session = None
        self._last_recheck_ts = 0.0
        self._terminal_result = None
        self._pending_liveness_step = None
        self._reconfirm_quality_failures = 0
        self._recheck_unknown_streak = 0
        self._reconfirm_started_at = None
        self._last_eval_monotonic = None
        self._state = AuthenticationState.WAITING_FOR_FACE
        return self._session_id

    def _finalize(
        self,
        *,
        state: AuthenticationState,
        authenticated: bool,
        driver_id: str | None,
        display_name: str | None,
        similarity: float | None,
        bbox: tuple[int, int, int, int] | None,
        liveness: LivenessStepResult | None,
        inference_ms: float,
        message: str,
    ) -> AuthenticationResult:
        self._state = state
        result = AuthenticationResult(
            state=state,
            authenticated=authenticated,
            session_id=self._session_id,
            driver_id=driver_id,
            display_name=display_name,
            similarity=similarity,
            bbox=bbox,
            liveness=liveness,
            inference_ms=inference_ms,
            message=message,
        )
        if state in (
            AuthenticationState.AUTHENTICATED,
            AuthenticationState.AUTHENTICATION_FAILED,
            AuthenticationState.TIMEOUT,
        ):
            self._terminal_result = result
        return result

    def _start_liveness(
        self,
        *,
        driver_id: str,
        display_name: str,
        similarity: float | None,
        detection: FaceDetectionResult | None,
        now: float,
        inference_ms: float,
    ) -> AuthenticationResult:
        self._matched_driver_id = driver_id
        self._matched_display_name = display_name
        self._matched_similarity = similarity
        self._last_recheck_ts = now
        self._liveness_session = LivenessChallengeSession(
            driver_id=driver_id,
            session_id=self._session_id,
            blink_ear_threshold=self._settings.liveness_blink_ear_threshold,
            ear_open_threshold=self._settings.liveness_ear_open_threshold,
            yaw_threshold=self._settings.liveness_yaw_threshold,
            yaw_neutral_threshold=self._settings.liveness_yaw_neutral_threshold,
            challenge_timeout_sec=self._settings.liveness_challenge_timeout_sec,
            max_retries=self._settings.liveness_max_retries,
            rng=self._rng,
            started_at=now,
        )
        first_ch = self._liveness_session.challenges[0]
        initial_liveness = LivenessStepResult(
            status=LivenessStatus.IN_PROGRESS,
            session_id=self._session_id,
            driver_id=driver_id,
            current_challenge=first_ch,
            challenge_index=1,
            total_challenges=len(self._liveness_session.challenges),
            remaining_sec=self._settings.liveness_challenge_timeout_sec,
            retries_used=0,
            max_retries=self._settings.liveness_max_retries,
            ear=None,
            yaw=None,
            proof=None,
            message=f"Identity matched ({display_name}). Challenge 1: {first_ch.prompt_text}",
        )
        return self._finalize(
            state=AuthenticationState.LIVENESS_IN_PROGRESS,
            authenticated=False,
            driver_id=driver_id,
            display_name=display_name,
            similarity=similarity,
            bbox=detection.bbox if detection is not None else None,
            liveness=initial_liveness,
            inference_ms=inference_ms,
            message=initial_liveness.message,
        )

    def _process_identity_phase(self, frame: np.ndarray, now: float) -> AuthenticationResult:
        rec = self._recognition.recognize_frame(frame)
        bbox = rec.detection.bbox if rec.detection is not None else None

        if rec.status == RecognitionStatus.NO_PROFILES:
            return self._finalize(
                state=AuthenticationState.AUTHENTICATION_FAILED,
                authenticated=False,
                driver_id=None,
                display_name=None,
                similarity=None,
                bbox=bbox,
                liveness=None,
                inference_ms=rec.inference_ms,
                message="Authentication failed: no registered driver profiles available.",
            )

        if rec.status in (RecognitionStatus.NO_FACE, RecognitionStatus.MULTIPLE_FACES, RecognitionStatus.LOW_QUALITY):
            return self._finalize(
                state=AuthenticationState.WAITING_FOR_FACE,
                authenticated=False,
                driver_id=None,
                display_name=None,
                similarity=None,
                bbox=bbox,
                liveness=None,
                inference_ms=rec.inference_ms,
                message=rec.message,
            )

        if rec.status == RecognitionStatus.UNKNOWN:
            return self._finalize(
                state=AuthenticationState.UNKNOWN_DRIVER,
                authenticated=False,
                driver_id=None,
                display_name=None,
                similarity=rec.similarity,
                bbox=bbox,
                liveness=None,
                inference_ms=rec.inference_ms,
                message=rec.message,
            )

        if rec.status == RecognitionStatus.CANDIDATE:
            return self._finalize(
                state=AuthenticationState.VERIFYING_IDENTITY,
                authenticated=False,
                driver_id=None,
                display_name=None,
                similarity=rec.similarity,
                bbox=bbox,
                liveness=None,
                inference_ms=rec.inference_ms,
                message=rec.message,
            )

        if rec.status == RecognitionStatus.MATCHED and rec.driver_id and rec.display_name:
            return self._start_liveness(
                driver_id=rec.driver_id,
                display_name=rec.display_name,
                similarity=rec.similarity,
                detection=rec.detection,
                now=now,
                inference_ms=rec.inference_ms,
            )

        return self._finalize(
            state=AuthenticationState.AUTHENTICATION_FAILED,
            authenticated=False,
            driver_id=None,
            display_name=None,
            similarity=None,
            bbox=bbox,
            liveness=None,
            inference_ms=rec.inference_ms,
            message="Authentication failed due to unexpected recognition state.",
        )

    def _reconfirm_identity(self, frame: np.ndarray) -> tuple[str, float | None, str, tuple[int, int, int, int] | None]:
        """Reconfirm matched driver identity with SFace without accepting invalid frames."""
        recheck = self._recognition.verify_single_frame(frame)
        recheck_bbox = recheck.detection.bbox if recheck.detection else None
        if recheck.status == RecognitionStatus.MULTIPLE_FACES:
            return (
                "mismatch",
                None,
                "Multiple faces detected during identity reconfirmation.",
                recheck_bbox,
            )
        if recheck.status == RecognitionStatus.UNKNOWN:
            return (
                "mismatch",
                recheck.similarity,
                "Identity mismatch: unknown face during liveness.",
                recheck_bbox,
            )
        if recheck.status == RecognitionStatus.MATCHED:
            if recheck.driver_id != self._matched_driver_id:
                return (
                    "mismatch",
                    recheck.similarity,
                    f"Identity changed during liveness ({recheck.driver_id} != {self._matched_driver_id}).",
                    recheck_bbox,
                )
            return ("matched", recheck.similarity, "Identity reconfirmed.", recheck_bbox)
        if recheck.status in (RecognitionStatus.LOW_QUALITY, RecognitionStatus.NO_FACE):
            return ("quality_retryable", recheck.similarity, recheck.message, recheck_bbox)
        return ("mismatch", recheck.similarity, recheck.message, recheck_bbox)

    def _complete_with_reconfirmation(
        self,
        *,
        frame: np.ndarray,
        step: LivenessStepResult,
        bbox: tuple[int, int, int, int] | None,
        now: float,
        t0: float,
    ) -> AuthenticationResult:
        """Require a fresh, sharp SFace identity match before completing authentication."""
        liveness_session = self._liveness_session
        assert liveness_session is not None and self._matched_driver_id is not None

        outcome, confirmed_sim, reason, recheck_bbox = self._reconfirm_identity(frame)
        final_bbox = bbox or recheck_bbox
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

        if outcome == "mismatch":
            return self._finalize(
                state=AuthenticationState.AUTHENTICATION_FAILED,
                authenticated=False,
                driver_id=None,
                display_name=None,
                similarity=confirmed_sim,
                bbox=final_bbox,
                liveness=step,
                inference_ms=elapsed_ms,
                message=f"Authentication failed: {reason}",
            )

        if outcome == "quality_retryable":
            if self._reconfirm_started_at is None:
                self._reconfirm_started_at = now
            self._reconfirm_quality_failures += 1
            reconfirm_elapsed = now - self._reconfirm_started_at
            # Caller may supply synthetic monotonic `now`, so track retry elapsed limit via
            # both retry count and deterministic frame monotonic clock when passed.
            if (
                self._reconfirm_quality_failures > self._max_reconfirm_quality_retries
                or reconfirm_elapsed > self._max_reconfirm_window_sec
            ):
                return self._finalize(
                    state=AuthenticationState.AUTHENTICATION_FAILED,
                    authenticated=False,
                    driver_id=None,
                    display_name=None,
                    similarity=self._matched_similarity,
                    bbox=final_bbox,
                    liveness=step,
                    inference_ms=elapsed_ms,
                    message=f"Authentication failed: {reason}",
                )
            self._pending_liveness_step = step
            return self._finalize(
                state=AuthenticationState.LIVENESS_IN_PROGRESS,
                authenticated=False,
                driver_id=self._matched_driver_id,
                display_name=self._matched_display_name,
                similarity=self._matched_similarity,
                bbox=final_bbox,
                liveness=step,
                inference_ms=elapsed_ms,
                message=f"Hold steady for sharp confirmation ({reason})",
            )

        try:
            liveness_session.consume_proof(
                expected_session_id=self._session_id,
                expected_driver_id=self._matched_driver_id,
            )
        except RuntimeError as exc:
            return self._finalize(
                state=AuthenticationState.AUTHENTICATION_FAILED,
                authenticated=False,
                driver_id=None,
                display_name=None,
                similarity=confirmed_sim,
                bbox=final_bbox,
                liveness=step,
                inference_ms=elapsed_ms,
                message=f"Authentication failed: {exc}",
            )

        self._pending_liveness_step = None
        return self._finalize(
            state=AuthenticationState.AUTHENTICATED,
            authenticated=True,
            driver_id=self._matched_driver_id,
            display_name=self._matched_display_name,
            similarity=confirmed_sim or self._matched_similarity,
            bbox=final_bbox,
            liveness=step,
            inference_ms=elapsed_ms,
            message=f"Authenticated {self._matched_display_name} ({self._matched_driver_id}).",
        )

    def _process_liveness_phase(self, frame: np.ndarray, now: float) -> AuthenticationResult:
        t0 = time.monotonic()
        liveness_session = self._liveness_session
        if liveness_session is None or self._matched_driver_id is None:
            return self._finalize(
                state=AuthenticationState.AUTHENTICATION_FAILED,
                authenticated=False,
                driver_id=None,
                display_name=None,
                similarity=None,
                bbox=None,
                liveness=None,
                inference_ms=0.0,
                message="Authentication failed: missing active liveness session.",
            )

        if self._pending_liveness_step is not None:
            if self._reconfirm_started_at is None:
                self._reconfirm_started_at = now
            elif (now - self._reconfirm_started_at) > self._max_reconfirm_window_sec:
                return self._finalize(
                    state=AuthenticationState.TIMEOUT,
                    authenticated=False,
                    driver_id=None,
                    display_name=None,
                    similarity=self._matched_similarity,
                    bbox=None,
                    liveness=self._pending_liveness_step,
                    inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    message="Authentication timed out waiting for fresh identity confirmation.",
                )
            lm_res = self._landmarks.extract(frame, timestamp=now)
            bbox = None
            if lm_res.status == LandmarkStatus.OK and lm_res.data is not None:
                frame_h, frame_w = frame.shape[:2]
                bbox = _bbox_from_landmarks(lm_res.data.landmarks, frame_w, frame_h)
            elif lm_res.status == LandmarkStatus.MULTIPLE_FACES:
                return self._finalize(
                    state=AuthenticationState.AUTHENTICATION_FAILED,
                    authenticated=False,
                    driver_id=None,
                    display_name=None,
                    similarity=None,
                    bbox=None,
                    liveness=self._pending_liveness_step,
                    inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    message="Authentication failed: Multiple faces detected.",
                )
            return self._complete_with_reconfirmation(
                frame=frame,
                step=self._pending_liveness_step,
                bbox=bbox,
                now=now,
                t0=t0,
            )

        lm_res = self._landmarks.extract(frame, timestamp=now)
        bbox: tuple[int, int, int, int] | None = None
        if lm_res.status == LandmarkStatus.OK and lm_res.data is not None:
            frame_h, frame_w = frame.shape[:2]
            bbox = _bbox_from_landmarks(lm_res.data.landmarks, frame_w, frame_h)

        if (now - self._last_recheck_ts) >= self.identity_recheck_interval_sec:
            max_unconfirmed_elapsed = (
                self.identity_recheck_interval_sec + self._max_reconfirm_window_sec
            )
            recheck = self._recognition.verify_single_frame(frame)
            if recheck.status == RecognitionStatus.MULTIPLE_FACES:
                failed = liveness_session.fail("Multiple faces detected during identity recheck.", timestamp=now)
                return self._finalize(
                    state=AuthenticationState.AUTHENTICATION_FAILED,
                    authenticated=False,
                    driver_id=None,
                    display_name=None,
                    similarity=None,
                    bbox=recheck.detection.bbox if recheck.detection else bbox,
                    liveness=failed,
                    inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    message=failed.message,
                )
            if (
                recheck.status == RecognitionStatus.MATCHED
                and recheck.driver_id != self._matched_driver_id
            ):
                failed = liveness_session.fail(
                    "Identity changed or failed recheck during liveness.",
                    timestamp=now,
                )
                return self._finalize(
                    state=AuthenticationState.AUTHENTICATION_FAILED,
                    authenticated=False,
                    driver_id=None,
                    display_name=None,
                    similarity=recheck.similarity,
                    bbox=recheck.detection.bbox if recheck.detection else bbox,
                    liveness=failed,
                    inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    message=failed.message,
                )
            if recheck.status == RecognitionStatus.UNKNOWN:
                # Head-turn challenges temporarily rotate away from SFace frontal alignment;
                # reject frontal mismatches immediately and bound off-angle misses strictly.
                is_frontal = (
                    lm_res.status == LandmarkStatus.OK
                    and lm_res.data is not None
                    and abs(lm_res.data.head_orientation.yaw) <= self._settings.liveness_yaw_neutral_threshold
                )
                self._recheck_unknown_streak += 1
                if (
                    is_frontal
                    or self._recheck_unknown_streak >= self._max_recheck_unknown_streak
                    or (now - self._last_recheck_ts) >= max_unconfirmed_elapsed
                ):
                    failed = liveness_session.fail(
                        "Identity changed or failed recheck during liveness.",
                        timestamp=now,
                    )
                    return self._finalize(
                        state=AuthenticationState.AUTHENTICATION_FAILED,
                        authenticated=False,
                        driver_id=None,
                        display_name=None,
                        similarity=recheck.similarity,
                        bbox=recheck.detection.bbox if recheck.detection else bbox,
                        liveness=failed,
                        inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
                        message=failed.message,
                    )
            elif recheck.status == RecognitionStatus.MATCHED:
                self._recheck_unknown_streak = 0
                self._matched_similarity = recheck.similarity
                self._last_recheck_ts = now
            elif (now - self._last_recheck_ts) >= max_unconfirmed_elapsed:
                failed = liveness_session.fail(
                    "Identity could not be reconfirmed within time limit.",
                    timestamp=now,
                )
                return self._finalize(
                    state=AuthenticationState.AUTHENTICATION_FAILED,
                    authenticated=False,
                    driver_id=None,
                    display_name=None,
                    similarity=None,
                    bbox=bbox,
                    liveness=failed,
                    inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    message=failed.message,
                )

        step = liveness_session.process_landmarks(lm_res, timestamp=now)

        if step.status == LivenessStatus.TIMED_OUT:
            return self._finalize(
                state=AuthenticationState.TIMEOUT,
                authenticated=False,
                driver_id=None,
                display_name=None,
                similarity=self._matched_similarity,
                bbox=bbox,
                liveness=step,
                inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
                message=step.message,
            )

        if step.status == LivenessStatus.FAILED:
            return self._finalize(
                state=AuthenticationState.AUTHENTICATION_FAILED,
                authenticated=False,
                driver_id=None,
                display_name=None,
                similarity=self._matched_similarity,
                bbox=bbox,
                liveness=step,
                inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
                message=step.message,
            )

        if step.status == LivenessStatus.PASSED:
            return self._complete_with_reconfirmation(
                frame=frame,
                step=step,
                bbox=bbox,
                now=now,
                t0=t0,
            )

        return self._finalize(
            state=AuthenticationState.LIVENESS_IN_PROGRESS,
            authenticated=False,
            driver_id=self._matched_driver_id,
            display_name=self._matched_display_name,
            similarity=self._matched_similarity,
            bbox=bbox,
            liveness=step,
            inference_ms=round((time.monotonic() - t0) * 1000.0, 2),
            message=step.message,
        )

    def process_frame(
        self,
        frame: np.ndarray,
        *,
        timestamp: float | None = None,
    ) -> AuthenticationResult:
        """Advance the authentication state machine with one sampled frame."""
        if self._terminal_result is not None:
            return self._terminal_result

        if not self._recognition.has_profiles:
            return self._finalize(
                state=AuthenticationState.AUTHENTICATION_FAILED,
                authenticated=False,
                driver_id=None,
                display_name=None,
                similarity=None,
                bbox=None,
                liveness=None,
                inference_ms=0.0,
                message="Authentication failed: no registered driver profiles available.",
            )

        now = time.monotonic() if timestamp is None else timestamp
        if self._last_eval_monotonic is not None and now <= self._last_eval_monotonic:
            return self._finalize(
                state=AuthenticationState.AUTHENTICATION_FAILED,
                authenticated=False,
                driver_id=None,
                display_name=None,
                similarity=None,
                bbox=None,
                liveness=None,
                inference_ms=0.0,
                message="Authentication failed: stale or non-monotonic observation rejected.",
            )
        self._last_eval_monotonic = now
        if self._state == AuthenticationState.LIVENESS_IN_PROGRESS:
            return self._process_liveness_phase(frame, now)
        return self._process_identity_phase(frame, now)
