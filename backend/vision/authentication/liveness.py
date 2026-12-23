"""Challenge-based active liveness verification using MediaPipe landmarks."""

from dataclasses import dataclass
from enum import StrEnum
import random
import time
import uuid

from backend.vision.landmarks import FaceLandmarkFrame, LandmarkExtractionResult, LandmarkStatus


class LivenessChallengeType(StrEnum):
    """Supported active liveness challenge prompts."""

    BLINK = "blink"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"

    @property
    def prompt_text(self) -> str:
        """Human-readable driver instruction for the challenge."""
        if self == LivenessChallengeType.BLINK:
            return "Blink naturally"
        if self == LivenessChallengeType.TURN_LEFT:
            return "Turn head slightly left, then return center"
        return "Turn head slightly right, then return center"


class LivenessStatus(StrEnum):
    """Lifecycle states of a liveness verification session."""

    IN_PROGRESS = "in_progress"
    PASSED = "passed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


@dataclass(frozen=True, slots=True)
class LivenessProof:
    """Single-use liveness verification proof bound to a session and driver ID."""

    session_id: str
    driver_id: str
    challenges: tuple[LivenessChallengeType, ...]
    completed_at: float


@dataclass(frozen=True, slots=True)
class LivenessStepResult:
    """Progress snapshot returned for each frame evaluated during liveness."""

    status: LivenessStatus
    session_id: str
    driver_id: str
    current_challenge: LivenessChallengeType | None
    challenge_index: int
    total_challenges: int
    remaining_sec: float
    retries_used: int
    max_retries: int
    ear: float | None
    yaw: float | None
    proof: LivenessProof | None
    message: str


def generate_challenge_sequence(
    count: int = 2,
    rng: random.Random | None = None,
) -> tuple[LivenessChallengeType, ...]:
    """Generate a randomized sequence of distinct liveness challenges."""
    all_challenges = list(LivenessChallengeType)
    if count < 1 or count > len(all_challenges):
        raise ValueError(f"count must be between 1 and {len(all_challenges)}, got {count}.")
    generator = rng or random.SystemRandom()
    return tuple(generator.sample(all_challenges, k=count))


class LivenessChallengeSession:
    """Stateful randomized two-challenge liveness verifier bound to one driver session."""

    def __init__(
        self,
        *,
        driver_id: str,
        session_id: str | None = None,
        blink_ear_threshold: float = 0.21,
        ear_open_threshold: float = 0.25,
        yaw_threshold: float = 0.18,
        yaw_neutral_threshold: float = 0.08,
        challenge_timeout_sec: float = 10.0,
        max_retries: int = 1,
        challenge_count: int = 2,
        rng: random.Random | None = None,
        started_at: float | None = None,
    ) -> None:
        if not driver_id.strip():
            raise ValueError("driver_id is required for liveness verification.")
        if challenge_timeout_sec <= 0.0:
            raise ValueError("challenge_timeout_sec must be > 0.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")

        self.driver_id = driver_id
        self.session_id = session_id or uuid.uuid4().hex
        self.blink_ear_threshold = blink_ear_threshold
        self.ear_open_threshold = ear_open_threshold
        self.yaw_threshold = yaw_threshold
        self.yaw_neutral_threshold = yaw_neutral_threshold
        self.challenge_timeout_sec = challenge_timeout_sec
        self.max_retries = max_retries
        self._challenge_count = challenge_count
        self._rng = rng

        self._status = LivenessStatus.IN_PROGRESS
        self._retries_used = 0
        self._last_timestamp: float | None = None
        self._proof: LivenessProof | None = None
        self._proof_consumed = False
        self._consecutive_drop_count = 0
        self._drop_started_at: float | None = None
        self._consecutive_drop_tolerance = 4
        self._max_transient_drop_sec = 0.65

        now = time.monotonic() if started_at is None else started_at
        self._challenges: tuple[LivenessChallengeType, ...] = ()
        self._challenge_index = 0
        self._challenge_started_at = now
        self._reset_challenge_sequence(now)

    @property
    def status(self) -> LivenessStatus:
        return self._status

    @property
    def challenges(self) -> tuple[LivenessChallengeType, ...]:
        return self._challenges

    def consume_proof(self, *, expected_session_id: str, expected_driver_id: str) -> LivenessProof:
        """Validate and consume the single-use liveness proof."""
        if self._status != LivenessStatus.PASSED or self._proof is None:
            raise RuntimeError("Liveness verification has not succeeded.")
        if self._proof_consumed:
            raise RuntimeError("Liveness proof has already been consumed and cannot be reused.")
        if self._proof.session_id != expected_session_id:
            raise RuntimeError("Liveness proof session mismatch.")
        if self._proof.driver_id != expected_driver_id:
            raise RuntimeError("Liveness proof driver mismatch.")
        self._proof_consumed = True
        return self._proof

    def fail(self, reason: str, *, timestamp: float | None = None) -> LivenessStepResult:
        """Immediately reject the liveness session (e.g., identity change or multiple faces)."""
        self._status = LivenessStatus.FAILED
        return self._build_result(
            timestamp=time.monotonic() if timestamp is None else timestamp,
            ear=None,
            yaw=None,
            message=reason,
        )

    def _reset_challenge_sequence(self, now: float) -> None:
        self._challenges = generate_challenge_sequence(self._challenge_count, rng=self._rng)
        self._challenge_index = 0
        self._reset_per_challenge_state(now)

    def _reset_per_challenge_state(self, now: float) -> None:
        self._challenge_started_at = now
        self._neutral_yaw: float | None = None
        self._blink_saw_open = False
        self._blink_saw_closed = False
        self._turn_peak_reached = False
        self._consecutive_drop_count = 0
        self._drop_started_at = None

    def _handle_recoverable_issue(
        self,
        now: float,
        reason: str,
        *,
        is_timeout: bool,
    ) -> LivenessStepResult:
        if self._retries_used < self.max_retries:
            self._retries_used += 1
            self._reset_challenge_sequence(now)
            current = self._challenges[self._challenge_index]
            return self._build_result(
                timestamp=now,
                ear=None,
                yaw=None,
                message=(
                    f"{reason} Restarting with new challenge ({self._retries_used}/{self.max_retries}): "
                    f"{current.prompt_text}"
                ),
            )

        self._status = LivenessStatus.TIMED_OUT if is_timeout else LivenessStatus.FAILED
        return self._build_result(timestamp=now, ear=None, yaw=None, message=reason)

    def _advance_or_complete(self, now: float, lm: FaceLandmarkFrame) -> LivenessStepResult:
        if self._challenge_index + 1 < len(self._challenges):
            self._challenge_index += 1
            self._reset_per_challenge_state(now)
            next_ch = self._challenges[self._challenge_index]
            return self._build_result(
                timestamp=now,
                ear=lm.mean_ear,
                yaw=lm.head_orientation.yaw,
                message=f"Challenge {self._challenge_index}/{len(self._challenges)} complete. Next: {next_ch.prompt_text}",
            )

        self._status = LivenessStatus.PASSED
        self._proof = LivenessProof(
            session_id=self.session_id,
            driver_id=self.driver_id,
            challenges=self._challenges,
            completed_at=now,
        )
        return self._build_result(
            timestamp=now,
            ear=lm.mean_ear,
            yaw=lm.head_orientation.yaw,
            message="Liveness challenges passed.",
        )

    def _evaluate_blink(self, lm: FaceLandmarkFrame) -> tuple[bool, str]:
        ear = lm.mean_ear
        if not self._blink_saw_closed:
            if ear >= self.ear_open_threshold:
                self._blink_saw_open = True
                return False, "Blink naturally (waiting for blink)..."
            if ear < self.blink_ear_threshold:
                if self._blink_saw_open:
                    self._blink_saw_closed = True
                    return False, "Eye closure detected; open eyes naturally..."
                return False, "Open eyes first, then blink naturally."
            return False, "Blink naturally..."

        if ear >= self.ear_open_threshold:
            return True, "Blink detected."
        return False, "Open eyes naturally to complete blink..."

    def _evaluate_head_turn(
        self,
        challenge: LivenessChallengeType,
        lm: FaceLandmarkFrame,
    ) -> tuple[bool, str]:
        yaw = lm.head_orientation.yaw
        if self._neutral_yaw is None:
            self._neutral_yaw = yaw
            return False, f"{challenge.prompt_text} (neutral baseline captured)"

        delta = yaw - self._neutral_yaw
        target_delta = delta if challenge == LivenessChallengeType.TURN_LEFT else -delta
        direction = "left" if challenge == LivenessChallengeType.TURN_LEFT else "right"

        if not self._turn_peak_reached:
            if target_delta >= self.yaw_threshold:
                self._turn_peak_reached = True
                return False, f"Turn {direction} detected; return head to center..."
            return False, f"Turn head slightly {direction}..."

        if abs(delta) <= self.yaw_neutral_threshold:
            return True, f"Head turn {direction} and return to center verified."
        return False, "Return head to center..."

    def _build_result(
        self,
        *,
        timestamp: float,
        ear: float | None,
        yaw: float | None,
        message: str,
    ) -> LivenessStepResult:
        remaining = max(0.0, round(self.challenge_timeout_sec - (timestamp - self._challenge_started_at), 2))
        current = (
            self._challenges[self._challenge_index]
            if self._status == LivenessStatus.IN_PROGRESS
            else None
        )
        return LivenessStepResult(
            status=self._status,
            session_id=self.session_id,
            driver_id=self.driver_id,
            current_challenge=current,
            challenge_index=min(self._challenge_index + 1, len(self._challenges)),
            total_challenges=len(self._challenges),
            remaining_sec=remaining if self._status == LivenessStatus.IN_PROGRESS else 0.0,
            retries_used=self._retries_used,
            max_retries=self.max_retries,
            ear=ear,
            yaw=yaw,
            proof=self._proof if self._status == LivenessStatus.PASSED else None,
            message=message,
        )

    def process_landmarks(
        self,
        extraction: LandmarkExtractionResult,
        *,
        timestamp: float | None = None,
    ) -> LivenessStepResult:
        """Evaluate fresh landmark observations against the active liveness challenge."""
        now = extraction.data.timestamp if (timestamp is None and extraction.data is not None) else (
            time.monotonic() if timestamp is None else timestamp
        )

        if self._status != LivenessStatus.IN_PROGRESS:
            return self._build_result(
                timestamp=now,
                ear=None,
                yaw=None,
                message=f"Liveness session already ended with status '{self._status.value}'.",
            )

        if self._last_timestamp is not None and now <= self._last_timestamp:
            return self.fail("Stale or non-monotonic frame timestamp rejected.", timestamp=now)
        self._last_timestamp = now

        if (now - self._challenge_started_at) > self.challenge_timeout_sec:
            current = self._challenges[self._challenge_index]
            return self._handle_recoverable_issue(
                now,
                f"Challenge '{current.prompt_text}' timed out.",
                is_timeout=True,
            )

        if extraction.status == LandmarkStatus.MULTIPLE_FACES:
            return self.fail(
                "Multiple faces detected during liveness verification.",
                timestamp=now,
            )

        if extraction.status in (LandmarkStatus.NO_FACE, LandmarkStatus.INVALID_LANDMARKS) or extraction.data is None:
            if self.max_retries > 0:
                if self._drop_started_at is None:
                    self._drop_started_at = now
                self._consecutive_drop_count += 1
                if (
                    self._consecutive_drop_count < self._consecutive_drop_tolerance
                    and (now - self._drop_started_at) < self._max_transient_drop_sec
                ):
                    return self._build_result(
                        timestamp=now,
                        ear=None,
                        yaw=None,
                        message="Keep a single clear face visible for liveness verification...",
                    )
            return self._handle_recoverable_issue(
                now,
                extraction.message or "Face lost during liveness verification.",
                is_timeout=False,
            )

        self._consecutive_drop_count = 0
        self._drop_started_at = None

        lm = extraction.data
        challenge = self._challenges[self._challenge_index]
        if challenge == LivenessChallengeType.BLINK:
            completed, msg = self._evaluate_blink(lm)
        else:
            completed, msg = self._evaluate_head_turn(challenge, lm)

        if completed:
            return self._advance_or_complete(now, lm)

        return self._build_result(
            timestamp=now,
            ear=lm.mean_ear,
            yaw=lm.head_orientation.yaw,
            message=msg,
        )
