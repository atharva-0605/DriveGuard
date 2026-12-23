"""Focused automated tests for Phase 2.2 facial landmarks, liveness, and combined authentication."""

from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import pytest

from backend.app.core.config import load_settings
from backend.vision.authentication import (
    AuthenticationState,
    DriverAuthenticationService,
    FaceDetectionResult,
    FaceEnrollmentService,
    FaceRecognitionService,
    JsonBiometricProfileStore,
    LivenessChallengeSession,
    LivenessChallengeType,
    LivenessStatus,
    SFACE_EMBEDDING_DIM,
    SFaceEmbedder,
    YuNetFaceDetector,
    generate_challenge_sequence,
    normalize_embedding,
)
from backend.vision.landmarks import (
    FaceLandmarkFrame,
    FaceLandmarkService,
    HeadOrientation,
    LEFT_EYE_INDICES,
    LandmarkExtractionResult,
    LandmarkModelLoadError,
    LandmarkStatus,
    RIGHT_EYE_INDICES,
    compute_ear,
    estimate_head_orientation,
)


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=SFACE_EMBEDDING_DIM).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _make_sharp_frame(width: int = 320, height: int = 240) -> np.ndarray:
    frame = np.full((height, width, 3), 128, dtype=np.uint8)
    for y in range(60, 180, 4):
        frame[y : y + 2, 100:220] = 210
    for x in range(100, 220, 6):
        frame[60:180, x : x + 2] = 60
    return frame


def _fake_detection(x: int = 100, y: int = 60, w: int = 120, h: int = 120, conf: float = 0.95):
    raw = np.zeros(15, dtype=np.float32)
    raw[0], raw[1], raw[2], raw[3] = x, y, w, h
    raw[14] = conf
    return FaceDetectionResult(
        bbox=(x, y, w, h),
        landmarks=((120.0, 95.0), (160.0, 95.0), (140.0, 115.0), (125.0, 140.0), (155.0, 140.0)),
        confidence=conf,
        raw_detection=raw,
    )


def _make_synthetic_landmarks(*, ear_open: bool = True, yaw_shift: float = 0.0) -> np.ndarray:
    coords = np.zeros((478, 3), dtype=np.float32)
    # Cheek & vertical bounds
    coords[234, :2] = [0.30, 0.50]
    coords[454, :2] = [0.70, 0.50]
    coords[10, :2] = [0.50, 0.20]
    coords[152, :2] = [0.50, 0.80]
    coords[1, :2] = [0.50 + yaw_shift * 0.20, 0.52]

    # Eye vertical spacing for open (~0.33 EAR) vs closed (~0.10 EAR)
    dy = 0.015 if ear_open else 0.0045
    eye_specs = (
        (RIGHT_EYE_INDICES, 0.38),
        (LEFT_EYE_INDICES, 0.56),
    )
    for indices, base_x in eye_specs:
        coords[indices[0], :2] = [base_x, 0.42]
        coords[indices[3], :2] = [base_x + 0.06, 0.42]
        coords[indices[1], :2] = [base_x + 0.02, 0.42 - dy]
        coords[indices[2], :2] = [base_x + 0.04, 0.42 - dy]
        coords[indices[5], :2] = [base_x + 0.02, 0.42 + dy]
        coords[indices[4], :2] = [base_x + 0.04, 0.42 + dy]
    return coords


def _lm_result(
    *,
    timestamp: float,
    ear: float = 0.30,
    yaw: float = 0.0,
    status: LandmarkStatus = LandmarkStatus.OK,
    face_count: int = 1,
) -> LandmarkExtractionResult:
    if status != LandmarkStatus.OK:
        return LandmarkExtractionResult(
            status=status,
            face_count=face_count,
            data=None,
            inference_ms=2.0,
            message=status.value,
        )
    coords = _make_synthetic_landmarks(ear_open=(ear >= 0.25), yaw_shift=yaw)
    return LandmarkExtractionResult(
        status=LandmarkStatus.OK,
        face_count=1,
        data=FaceLandmarkFrame(
            landmarks=coords,
            left_eye=coords[list(LEFT_EYE_INDICES), :2],
            right_eye=coords[list(RIGHT_EYE_INDICES), :2],
            left_ear=ear,
            right_ear=ear,
            mean_ear=ear,
            head_orientation=HeadOrientation(yaw=yaw, pitch=0.0, roll=0.0),
            timestamp=timestamp,
            inference_ms=2.0,
        ),
        inference_ms=2.0,
        message="ok",
    )


class _StubDetector(YuNetFaceDetector):
    def __init__(self, detections_sequence: list[list[FaceDetectionResult]], **kwargs) -> None:
        super().__init__(detector_handle=object(), **kwargs)
        self._sequence = list(detections_sequence)
        self._index = 0

    def detect(self, frame: np.ndarray) -> list[FaceDetectionResult]:
        if self._index < len(self._sequence):
            result = self._sequence[self._index]
            self._index += 1
            return result
        return self._sequence[-1] if self._sequence else []


class _StubEmbedder(SFaceEmbedder):
    def __init__(self, embeddings: list[np.ndarray]) -> None:
        super().__init__(recognizer_handle=object())
        self._embeddings = [normalize_embedding(v) for v in embeddings]
        self._index = 0

    def extract_embedding(self, frame: np.ndarray, detection: FaceDetectionResult) -> np.ndarray:
        vec = self._embeddings[min(self._index, len(self._embeddings) - 1)]
        self._index += 1
        return vec


@dataclass
class _DummyLandmarkObj:
    x: float
    y: float
    z: float = 0.0


@dataclass
class _DummyRawMPResult:
    face_landmarks: list[list[_DummyLandmarkObj]]


class _StubLandmarkService(FaceLandmarkService):
    def __init__(self, results: list[LandmarkExtractionResult]) -> None:
        super().__init__(landmarker_handle=object())
        self._results = list(results)
        self._index = 0

    def extract(self, frame: np.ndarray, *, timestamp: float | None = None) -> LandmarkExtractionResult:
        res = self._results[min(self._index, len(self._results) - 1)]
        self._index += 1
        return res


def test_landmark_model_validation_real_load_and_geometry(tmp_path: Path) -> None:
    with pytest.raises(LandmarkModelLoadError, match="not found"):
        FaceLandmarkService(model_path=tmp_path / "missing.task")

    small = tmp_path / "tiny.task"
    small.write_bytes(b"bad")
    with pytest.raises(LandmarkModelLoadError, match="too small"):
        FaceLandmarkService(model_path=small)

    app_settings = load_settings()
    if not app_settings.face_landmarker_model_path.is_file():
        pytest.skip("face_landmarker.task not downloaded in this environment.")

    with FaceLandmarkService(settings=app_settings) as svc:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        res = svc.extract(blank)
        assert res.status == LandmarkStatus.NO_FACE
        assert res.face_count == 0

    open_coords = _make_synthetic_landmarks(ear_open=True, yaw_shift=0.0)
    closed_coords = _make_synthetic_landmarks(ear_open=False, yaw_shift=0.0)
    assert compute_ear(open_coords[list(RIGHT_EYE_INDICES), :2]) > 0.25
    assert compute_ear(closed_coords[list(RIGHT_EYE_INDICES), :2]) < 0.20

    left_pose = estimate_head_orientation(_make_synthetic_landmarks(yaw_shift=0.25))
    right_pose = estimate_head_orientation(_make_synthetic_landmarks(yaw_shift=-0.25))
    assert left_pose.yaw > 0.20
    assert right_pose.yaw < -0.20


def test_randomized_challenge_generation() -> None:
    seq = generate_challenge_sequence(2, rng=random.Random(42))
    assert len(seq) == 2
    assert len(set(seq)) == 2
    assert set(seq).issubset(set(LivenessChallengeType))

    # Over multiple samples, sequence is not fixed to a single static pair.
    sequences = {generate_challenge_sequence(2) for _ in range(15)}
    assert len(sequences) >= 2


def test_blink_and_head_turn_challenge_transitions() -> None:
    # Seed 42 yields 2 challenges; inspect generated sequence directly so test drives exact prompts.
    session = LivenessChallengeSession(
        driver_id="driver_01",
        challenge_timeout_sec=10.0,
        max_retries=0,
        challenge_count=3,
        rng=random.Random(7),
        started_at=1.0,
    )

    ts = 1.0
    for ch in session.challenges:
        if ch == LivenessChallengeType.BLINK:
            # Must NOT complete on open eyes alone.
            ts += 0.1
            s1 = session.process_landmarks(_lm_result(timestamp=ts, ear=0.31), timestamp=ts)
            assert s1.status == LivenessStatus.IN_PROGRESS
            # Eye close
            ts += 0.1
            s2 = session.process_landmarks(_lm_result(timestamp=ts, ear=0.14), timestamp=ts)
            assert s2.status == LivenessStatus.IN_PROGRESS
            # Eye reopen completes blink
            ts += 0.1
            s3 = session.process_landmarks(_lm_result(timestamp=ts, ear=0.30), timestamp=ts)
        elif ch == LivenessChallengeType.TURN_LEFT:
            ts += 0.1
            session.process_landmarks(_lm_result(timestamp=ts, yaw=0.0), timestamp=ts)
            # Wrong direction must not complete
            ts += 0.1
            wrong = session.process_landmarks(_lm_result(timestamp=ts, yaw=-0.25), timestamp=ts)
            assert wrong.status == LivenessStatus.IN_PROGRESS
            # Turn left past threshold
            ts += 0.1
            turned = session.process_landmarks(_lm_result(timestamp=ts, yaw=0.26), timestamp=ts)
            assert turned.status == LivenessStatus.IN_PROGRESS
            # Return to neutral completes challenge
            ts += 0.1
            s3 = session.process_landmarks(_lm_result(timestamp=ts, yaw=0.02), timestamp=ts)
        else:  # TURN_RIGHT
            ts += 0.1
            session.process_landmarks(_lm_result(timestamp=ts, yaw=0.0), timestamp=ts)
            ts += 0.1
            turned = session.process_landmarks(_lm_result(timestamp=ts, yaw=-0.26), timestamp=ts)
            assert turned.status == LivenessStatus.IN_PROGRESS
            ts += 0.1
            s3 = session.process_landmarks(_lm_result(timestamp=ts, yaw=-0.01), timestamp=ts)

    assert s3.status == LivenessStatus.PASSED
    assert s3.proof is not None

    # Proof can only be consumed once and must match session_id + driver_id.
    with pytest.raises(RuntimeError, match="driver mismatch"):
        session.consume_proof(expected_session_id=session.session_id, expected_driver_id="other")
    proof = session.consume_proof(expected_session_id=session.session_id, expected_driver_id="driver_01")
    assert proof.driver_id == "driver_01"
    with pytest.raises(RuntimeError, match="already been consumed"):
        session.consume_proof(expected_session_id=session.session_id, expected_driver_id="driver_01")


def test_liveness_timeout_retries_no_face_multiface_and_stale_timestamp() -> None:
    session = LivenessChallengeSession(
        driver_id="driver_01",
        challenge_timeout_sec=1.0,
        max_retries=1,
        rng=random.Random(3),
        started_at=10.0,
    )
    # First timeout triggers bounded retry (1/1) instead of passing or failing immediately.
    retry_step = session.process_landmarks(_lm_result(timestamp=11.5, ear=0.30), timestamp=11.5)
    assert retry_step.status == LivenessStatus.IN_PROGRESS
    assert retry_step.retries_used == 1

    # Second timeout exhausts retries -> TIMED_OUT.
    timed_out = session.process_landmarks(_lm_result(timestamp=13.0, ear=0.30), timestamp=13.0)
    assert timed_out.status == LivenessStatus.TIMED_OUT

    # Multiple faces fails closed immediately.
    mf_session = LivenessChallengeSession(driver_id="driver_01", max_retries=1, started_at=1.0)
    mf_res = mf_session.process_landmarks(
        _lm_result(timestamp=1.2, status=LandmarkStatus.MULTIPLE_FACES, face_count=2),
        timestamp=1.2,
    )
    assert mf_res.status == LivenessStatus.FAILED

    # No-face with max_retries=0 fails immediately; non-monotonic timestamp also fails.
    nf_session = LivenessChallengeSession(driver_id="driver_01", max_retries=0, started_at=1.0)
    nf_res = nf_session.process_landmarks(
        _lm_result(timestamp=1.2, status=LandmarkStatus.NO_FACE, face_count=0),
        timestamp=1.2,
    )
    assert nf_res.status == LivenessStatus.FAILED

    stale_session = LivenessChallengeSession(driver_id="driver_01", max_retries=1, started_at=1.0)
    stale_session.process_landmarks(_lm_result(timestamp=2.0, ear=0.30), timestamp=2.0)
    stale = stale_session.process_landmarks(_lm_result(timestamp=2.0, ear=0.14), timestamp=2.0)
    assert stale.status == LivenessStatus.FAILED


def _setup_enrolled_driver(tmp_path: Path, driver_id: str, name: str, vec: np.ndarray):
    store = JsonBiometricProfileStore(tmp_path / "biometrics")
    frame = _make_sharp_frame()
    det = _fake_detection()
    enroll_det = _StubDetector([[det]] * 5, min_size_px=80, min_blur_variance=10.0)
    enroll_emb = _StubEmbedder([vec] * 5)
    enroll = FaceEnrollmentService(enroll_det, enroll_emb, store)
    sess = enroll.create_session(
        driver_id=driver_id,
        display_name=name,
        consent_confirmed=True,
        target_samples=5,
        min_sample_interval_sec=0.0,
    )
    for idx in range(5):
        sess.process_frame(frame, timestamp=float(idx))
    return store, frame, det


def _build_passing_landmark_sequence(
    challenges: tuple[LivenessChallengeType, ...],
    start_ts: float,
) -> list[LandmarkExtractionResult]:
    seq: list[LandmarkExtractionResult] = []
    ts = start_ts
    for ch in challenges:
        if ch == LivenessChallengeType.BLINK:
            for ear in (0.31, 0.14, 0.30):
                ts += 0.1
                seq.append(_lm_result(timestamp=ts, ear=ear, yaw=0.0))
        elif ch == LivenessChallengeType.TURN_LEFT:
            for yaw in (0.0, 0.26, 0.01):
                ts += 0.1
                seq.append(_lm_result(timestamp=ts, ear=0.30, yaw=yaw))
        else:
            for yaw in (0.0, -0.26, -0.01):
                ts += 0.1
                seq.append(_lm_result(timestamp=ts, ear=0.30, yaw=yaw))
    return seq


def test_combined_authentication_success_and_session_reset(tmp_path: Path) -> None:
    vec_driver = _unit_vec(21)
    store, frame, det = _setup_enrolled_driver(tmp_path, "driver_01", "Atharva Pawar", vec_driver)

    # Known 2-challenge sequence for rng=Random(11)
    expected_seq = generate_challenge_sequence(2, rng=random.Random(11))
    lm_steps = _build_passing_landmark_sequence(expected_seq, start_ts=1.0)

    # 2 consistency hits + 1 final identity reconfirmation = 3 SFace embeddings
    rec_det = _StubDetector([[det]] * 12, min_size_px=80, min_blur_variance=10.0)
    rec_emb = _StubEmbedder([vec_driver] * 6)
    rec_svc = FaceRecognitionService(rec_det, rec_emb, store, consistency_frames=2)
    lm_svc = _StubLandmarkService(lm_steps)

    auth = DriverAuthenticationService(
        rec_svc,
        lm_svc,
        identity_recheck_interval_sec=5.0,
        rng=random.Random(11),
    )

    r1 = auth.process_frame(frame, timestamp=0.1)
    assert r1.state == AuthenticationState.VERIFYING_IDENTITY
    assert r1.authenticated is False

    r2 = auth.process_frame(frame, timestamp=0.2)
    assert r2.state == AuthenticationState.LIVENESS_IN_PROGRESS
    assert r2.authenticated is False
    assert r2.driver_id == "driver_01"

    ts = 1.0
    final = r2
    for _ in lm_steps:
        ts += 0.1
        final = auth.process_frame(frame, timestamp=ts)
        if final.state == AuthenticationState.AUTHENTICATED:
            break

    assert final.state == AuthenticationState.AUTHENTICATED
    assert final.authenticated is True
    assert final.driver_id == "driver_01"
    assert final.display_name == "Atharva Pawar"

    # Terminal session cannot re-run without explicit reset.
    old_session_id = auth.session_id
    again = auth.process_frame(frame, timestamp=ts + 0.1)
    assert again.session_id == old_session_id

    new_session_id = auth.start_new_session()
    assert new_session_id != old_session_id
    assert auth.state == AuthenticationState.WAITING_FOR_FACE


def test_combined_authentication_rejects_unknown_and_identity_swap(tmp_path: Path) -> None:
    vec_driver = _unit_vec(31)
    vec_imposter = -vec_driver
    store, frame, det = _setup_enrolled_driver(tmp_path, "driver_01", "Atharva Pawar", vec_driver)

    # Case 1: Unknown driver never starts liveness.
    rec_unknown = FaceRecognitionService(
        _StubDetector([[det]], min_size_px=80, min_blur_variance=10.0),
        _StubEmbedder([vec_imposter]),
        store,
        consistency_frames=2,
    )
    auth_unknown = DriverAuthenticationService(rec_unknown, _StubLandmarkService([]))
    res_unknown = auth_unknown.process_frame(frame, timestamp=0.1)
    assert res_unknown.state == AuthenticationState.UNKNOWN_DRIVER
    assert res_unknown.authenticated is False

    # Case 2: Identity changes to imposter during liveness reconfirmation -> AUTHENTICATION_FAILED.
    expected_seq = generate_challenge_sequence(2, rng=random.Random(11))
    lm_steps = _build_passing_landmark_sequence(expected_seq, start_ts=1.0)
    rec_swap = FaceRecognitionService(
        _StubDetector([[det]] * 12, min_size_px=80, min_blur_variance=10.0),
        _StubEmbedder([vec_driver, vec_driver, vec_imposter]),
        store,
        consistency_frames=2,
    )
    auth_swap = DriverAuthenticationService(
        rec_swap,
        _StubLandmarkService(lm_steps),
        identity_recheck_interval_sec=5.0,
        rng=random.Random(11),
    )
    auth_swap.process_frame(frame, timestamp=0.1)
    auth_swap.process_frame(frame, timestamp=0.2)
    ts = 1.0
    final_swap = None
    for _ in lm_steps:
        ts += 0.1
        final_swap = auth_swap.process_frame(frame, timestamp=ts)
    assert final_swap is not None
    assert final_swap.state == AuthenticationState.AUTHENTICATION_FAILED
    assert final_swap.authenticated is False


def test_reconfirmation_recovers_from_temporary_blur_and_bounds_retries(tmp_path: Path) -> None:
    vec_driver = _unit_vec(41)
    store, sharp_frame, det = _setup_enrolled_driver(tmp_path, "driver_01", "Atharva Pawar", vec_driver)
    blurry_frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    expected_seq = generate_challenge_sequence(2, rng=random.Random(11))
    lm_steps = _build_passing_landmark_sequence(expected_seq, start_ts=1.0)
    # Extra neutral sharp observation after challenges pass for final recovery check.
    lm_steps.append(_lm_result(timestamp=lm_steps[-1].data.timestamp + 0.1, ear=0.31, yaw=0.0))

    rec_svc = FaceRecognitionService(
        _StubDetector([[det]] * 16, min_size_px=80, min_blur_variance=25.0),
        _StubEmbedder([vec_driver] * 6),
        store,
        consistency_frames=2,
    )
    auth = DriverAuthenticationService(
        rec_svc,
        _StubLandmarkService(lm_steps),
        identity_recheck_interval_sec=5.0,
        rng=random.Random(11),
    )

    auth.process_frame(sharp_frame, timestamp=0.1)
    assert auth.process_frame(sharp_frame, timestamp=0.2).state == AuthenticationState.LIVENESS_IN_PROGRESS

    ts = 1.0
    for step_lm in lm_steps[:-2]:
        ts += 0.1
        res = auth.process_frame(sharp_frame, timestamp=ts)
        assert res.state == AuthenticationState.LIVENESS_IN_PROGRESS

    # Frame that completes liveness is temporarily blurry -> MUST NOT authenticate or fail permanently.
    ts += 0.1
    blur_res = auth.process_frame(blurry_frame, timestamp=ts)
    assert blur_res.state == AuthenticationState.LIVENESS_IN_PROGRESS
    assert blur_res.authenticated is False
    assert "Hold steady" in blur_res.message

    # Next sharp frame confirms fresh identity and succeeds.
    ts += 0.1
    ok_res = auth.process_frame(sharp_frame, timestamp=ts)
    assert ok_res.state == AuthenticationState.AUTHENTICATED
    assert ok_res.authenticated is True

    # Bounded failure: continuous blurry frames exceed retry budget -> fail closed.
    auth.start_new_session()
    rec_fail = FaceRecognitionService(
        _StubDetector([[det]] * 30, min_size_px=80, min_blur_variance=25.0),
        _StubEmbedder([vec_driver] * 4),
        store,
        consistency_frames=2,
    )
    lm_fail_seq = _build_passing_landmark_sequence(expected_seq, start_ts=10.0)
    lm_fail_seq.extend(
        _lm_result(timestamp=lm_fail_seq[-1].data.timestamp + 0.1 * (k + 1), ear=0.31, yaw=0.0)
        for k in range(12)
    )
    auth_fail = DriverAuthenticationService(
        rec_fail,
        _StubLandmarkService(lm_fail_seq),
        identity_recheck_interval_sec=10.0,
        rng=random.Random(11),
    )
    auth_fail.process_frame(sharp_frame, timestamp=9.1)
    auth_fail.process_frame(sharp_frame, timestamp=9.2)
    ts = 10.0
    final_fail = None
    for idx in range(len(lm_fail_seq)):
        ts += 0.1
        frame_in = sharp_frame if idx < len(_build_passing_landmark_sequence(expected_seq, start_ts=10.0)) - 1 else blurry_frame
        final_fail = auth_fail.process_frame(frame_in, timestamp=ts)
        if final_fail.state == AuthenticationState.AUTHENTICATION_FAILED:
            break
    assert final_fail is not None
    assert final_fail.state == AuthenticationState.AUTHENTICATION_FAILED
    assert final_fail.authenticated is False


def test_liveness_recheck_handles_off_angle_vs_frontal_unknown(tmp_path: Path) -> None:
    vec_driver = _unit_vec(51)
    vec_imposter = -vec_driver
    store, sharp_frame, det = _setup_enrolled_driver(tmp_path, "driver_01", "Atharva Pawar", vec_driver)

    # Frontal UNKNOWN during mid-liveness periodic recheck MUST fail immediately.
    lm_frontal = [_lm_result(timestamp=1.5, ear=0.31, yaw=0.0)]
    rec_frontal = FaceRecognitionService(
        _StubDetector([[det]] * 6, min_size_px=80, min_blur_variance=10.0),
        _StubEmbedder([vec_driver, vec_driver, vec_imposter]),
        store,
        consistency_frames=2,
    )
    auth_frontal = DriverAuthenticationService(
        rec_frontal,
        _StubLandmarkService(lm_frontal),
        identity_recheck_interval_sec=0.5,
        rng=random.Random(11),
    )
    auth_frontal.process_frame(sharp_frame, timestamp=0.1)
    auth_frontal.process_frame(sharp_frame, timestamp=0.2)
    res_frontal = auth_frontal.process_frame(sharp_frame, timestamp=1.5)
    assert res_frontal.state == AuthenticationState.AUTHENTICATION_FAILED
    assert res_frontal.authenticated is False

    # Single off-angle frame mid-turn does not prematurely fail when next frontal frame matches.
    expected_seq = generate_challenge_sequence(2, rng=random.Random(11))
    turn_lm = [
        _lm_result(timestamp=1.5, ear=0.31, yaw=0.25),  # Turned sideways
        _lm_result(timestamp=1.6, ear=0.31, yaw=0.0),   # Returned frontal
    ]
    rec_turn = FaceRecognitionService(
        _StubDetector([[det]] * 8, min_size_px=80, min_blur_variance=10.0),
        _StubEmbedder([vec_driver, vec_driver, vec_imposter, vec_driver]),
        store,
        consistency_frames=2,
    )
    auth_turn = DriverAuthenticationService(
        rec_turn,
        _StubLandmarkService(turn_lm),
        identity_recheck_interval_sec=0.5,
        rng=random.Random(11),
    )
    auth_turn.process_frame(sharp_frame, timestamp=0.1)
    auth_turn.process_frame(sharp_frame, timestamp=0.2)
    r_side = auth_turn.process_frame(sharp_frame, timestamp=1.5)
    assert r_side.state == AuthenticationState.LIVENESS_IN_PROGRESS
    r_front = auth_turn.process_frame(sharp_frame, timestamp=1.6)
    assert r_front.state == AuthenticationState.LIVENESS_IN_PROGRESS


def test_auth_retry_monotonicity_reconfirm_timeout_and_off_angle_bound(tmp_path: Path) -> None:
    vec_driver = _unit_vec(61)
    vec_imposter = -vec_driver
    store, sharp_frame, det = _setup_enrolled_driver(tmp_path, "driver_01", "Atharva Pawar", vec_driver)
    blurry_frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    # 1. Duplicate/non-monotonic timestamp rejected fail-closed.
    rec_mono = FaceRecognitionService(
        _StubDetector([[det]] * 4, min_size_px=80, min_blur_variance=25.0),
        _StubEmbedder([vec_driver] * 4),
        store,
        consistency_frames=2,
    )
    auth_mono = DriverAuthenticationService(rec_mono, _StubLandmarkService([]))
    auth_mono.process_frame(sharp_frame, timestamp=1.0)
    stale_res = auth_mono.process_frame(sharp_frame, timestamp=1.0)
    assert stale_res.state == AuthenticationState.AUTHENTICATION_FAILED
    assert stale_res.authenticated is False

    # 2. Reconfirmation retry window timeout fails closed even if retry count < max retries.
    expected_seq = generate_challenge_sequence(2, rng=random.Random(11))
    lm_steps = _build_passing_landmark_sequence(expected_seq, start_ts=1.0)
    lm_steps.append(_lm_result(timestamp=lm_steps[-1].data.timestamp + 6.5, ear=0.31, yaw=0.0))
    rec_timeout = FaceRecognitionService(
        _StubDetector([[det]] * 16, min_size_px=80, min_blur_variance=25.0),
        _StubEmbedder([vec_driver] * 6),
        store,
        consistency_frames=2,
    )
    auth_timeout = DriverAuthenticationService(
        rec_timeout,
        _StubLandmarkService(lm_steps),
        identity_recheck_interval_sec=10.0,
        rng=random.Random(11),
    )
    auth_timeout.process_frame(sharp_frame, timestamp=0.1)
    auth_timeout.process_frame(sharp_frame, timestamp=0.2)
    ts = 1.0
    for _ in lm_steps[:-2]:
        ts += 0.1
        auth_timeout.process_frame(sharp_frame, timestamp=ts)
    ts += 0.1
    assert auth_timeout.process_frame(blurry_frame, timestamp=ts).state == AuthenticationState.LIVENESS_IN_PROGRESS
    expired = auth_timeout.process_frame(sharp_frame, timestamp=ts + 6.0)
    assert expired.state == AuthenticationState.TIMEOUT
    assert expired.authenticated is False

    # 3. Unconfirmed recheck elapsed ceiling fails closed even with off-angle/blur frames.
    rec_unconf = FaceRecognitionService(
        _StubDetector([[det]] * 6, min_size_px=80, min_blur_variance=25.0),
        _StubEmbedder([vec_driver, vec_driver, vec_imposter]),
        store,
        consistency_frames=2,
    )
    lm_off = [_lm_result(timestamp=8.0, ear=0.31, yaw=0.25)]
    auth_unconf = DriverAuthenticationService(
        rec_unconf,
        _StubLandmarkService(lm_off),
        identity_recheck_interval_sec=0.5,
        rng=random.Random(11),
    )
    auth_unconf.process_frame(sharp_frame, timestamp=0.1)
    auth_unconf.process_frame(sharp_frame, timestamp=0.2)
    unconf_res = auth_unconf.process_frame(blurry_frame, timestamp=8.0)
    assert unconf_res.state == AuthenticationState.AUTHENTICATION_FAILED
    assert unconf_res.authenticated is False

