"""Focused unit tests for Phase 2.1 facial detection, enrollment, storage, and recognition."""

from pathlib import Path

import numpy as np
import pytest

from backend.app.core.config import load_settings
from backend.vision.authentication import (
    FaceDetectionResult,
    FaceEnrollmentService,
    FaceRecognitionService,
    InvalidProfileError,
    JsonBiometricProfileStore,
    ModelLoadError,
    ProfileExistsError,
    ProfileNotFoundError,
    RecognitionStatus,
    SFACE_EMBEDDING_DIM,
    SFaceEmbedder,
    YuNetFaceDetector,
    cosine_similarity,
    normalize_embedding,
)


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=SFACE_EMBEDDING_DIM).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _make_sharp_frame(width: int = 320, height: int = 240) -> np.ndarray:
    """Create a synthetic textured frame so Laplacian blur check passes."""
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


def test_missing_and_invalid_model_files_raise(tmp_path: Path) -> None:
    missing_yunet = tmp_path / "missing_yunet.onnx"
    missing_sface = tmp_path / "missing_sface.onnx"

    with pytest.raises(ModelLoadError, match="YuNet model not found"):
        YuNetFaceDetector(model_path=missing_yunet)
    with pytest.raises(ModelLoadError, match="SFace model not found"):
        SFaceEmbedder(model_path=missing_sface)

    lfs_pointer = tmp_path / "pointer.onnx"
    lfs_pointer.write_text("version https://git-lfs.github.com/spec/v1\n", encoding="utf-8")

    with pytest.raises(ModelLoadError, match="too small"):
        YuNetFaceDetector(model_path=lfs_pointer)
    with pytest.raises(ModelLoadError, match="too small"):
        SFaceEmbedder(model_path=lfs_pointer)


def test_real_downloaded_models_load_if_present() -> None:
    app_settings = load_settings()
    if not app_settings.yunet_model_path.is_file() or not app_settings.sface_model_path.is_file():
        pytest.skip("Downloaded ONNX models not present in this environment.")

    detector = YuNetFaceDetector(settings=app_settings)
    embedder = SFaceEmbedder(settings=app_settings)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    assert detector.detect(blank) == []
    assert embedder.model_path.is_file()


def test_embedding_normalization_and_cosine_similarity() -> None:
    raw = np.arange(1, SFACE_EMBEDDING_DIM + 1, dtype=np.float32)
    normed = normalize_embedding(raw)
    assert normed.shape == (SFACE_EMBEDDING_DIM,)
    assert pytest.approx(float(np.linalg.norm(normed)), abs=1e-5) == 1.0
    assert pytest.approx(cosine_similarity(normed, normed), abs=1e-5) == 1.0
    assert pytest.approx(cosine_similarity(normed, -normed), abs=1e-5) == -1.0

    with pytest.raises(ValueError, match="128-D"):
        normalize_embedding(np.ones(64, dtype=np.float32))
    with pytest.raises(ValueError, match="zero magnitude"):
        normalize_embedding(np.zeros(SFACE_EMBEDDING_DIM, dtype=np.float32))
    bad = normed.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        normalize_embedding(bad)


def test_registration_persistence_multiple_drivers_and_deletion(tmp_path: Path) -> None:
    store = JsonBiometricProfileStore(tmp_path / "biometrics")
    frame = _make_sharp_frame()
    det = _fake_detection()

    vec_a = _unit_vec(1)
    vec_b = _unit_vec(2)
    detector = _StubDetector([[det]] * 12, min_size_px=80, min_blur_variance=10.0)
    embedder = _StubEmbedder([vec_a] * 5 + [vec_b] * 5)
    enrollment = FaceEnrollmentService(detector, embedder, store)

    # Consent is mandatory.
    with pytest.raises(ValueError, match="consent"):
        enrollment.create_session(driver_id="driver_1", display_name="Driver One", consent_confirmed=False)

    s1 = enrollment.create_session(
        driver_id="driver_1",
        display_name="Driver One",
        consent_confirmed=True,
        target_samples=5,
        min_sample_interval_sec=0.0,
    )
    for idx in range(5):
        step = s1.process_frame(frame, timestamp=float(idx))
        assert step.accepted is True

    assert step.completed is True
    assert s1.saved_profile is not None

    # Duplicate ID rejected unless overwrite=True.
    with pytest.raises(ProfileExistsError):
        enrollment.create_session(
            driver_id="driver_1",
            display_name="Duplicate",
            consent_confirmed=True,
        )

    # Second driver does not overwrite first.
    s2 = enrollment.create_session(
        driver_id="driver_2",
        display_name="Driver Two",
        consent_confirmed=True,
        target_samples=5,
        min_sample_interval_sec=0.0,
    )
    for idx in range(5):
        step2 = s2.process_frame(frame, timestamp=float(idx))
    assert step2.completed is True

    # Verify fresh store instance reloads both profiles persistently without raw images.
    reloaded_store = JsonBiometricProfileStore(tmp_path / "biometrics")
    summaries = reloaded_store.list_profiles()
    assert [s.driver_id for s in summaries] == ["driver_1", "driver_2"]
    assert not list((tmp_path / "biometrics").glob("*.jpg"))
    assert not list((tmp_path / "biometrics").glob("*.png"))

    # Profile deletion.
    reloaded_store.delete_profile("driver_1")
    assert [s.driver_id for s in reloaded_store.list_profiles()] == ["driver_2"]
    with pytest.raises(ProfileNotFoundError):
        reloaded_store.delete_profile("driver_1")


def test_recognition_matching_unknown_no_face_multiface_and_corrupted(tmp_path: Path) -> None:
    store = JsonBiometricProfileStore(tmp_path / "biometrics")
    frame = _make_sharp_frame()
    det = _fake_detection()
    vec_alice = _unit_vec(10)
    vec_stranger = -vec_alice  # Cosine similarity -1.0 (guaranteed unknown)

    # Enroll Alice.
    enroll_det = _StubDetector([[det]] * 5, min_size_px=80, min_blur_variance=10.0)
    enroll_emb = _StubEmbedder([vec_alice] * 5)
    enroll_svc = FaceEnrollmentService(enroll_det, enroll_emb, store)
    sess = enroll_svc.create_session(
        driver_id="alice",
        display_name="Alice",
        consent_confirmed=True,
        target_samples=5,
        min_sample_interval_sec=0.0,
    )
    for idx in range(5):
        sess.process_frame(frame, timestamp=float(idx))

    # Write a corrupted profile alongside Alice to verify resilient loading.
    corrupt_path = tmp_path / "biometrics" / "broken.json"
    corrupt_path.write_text('{"schema_version": 1, "driver_id": "broken"', encoding="utf-8")
    with pytest.raises(InvalidProfileError):
        store.get_profile("broken")

    rec_det = _StubDetector(
        [
            [],                  # NO_FACE
            [det, det],          # MULTIPLE_FACES
            [det],               # CANDIDATE 1/3
            [det],               # CANDIDATE 2/3
            [det],               # MATCHED 3/3
            [det],               # UNKNOWN
        ],
        min_size_px=80,
        min_blur_variance=10.0,
    )
    rec_emb = _StubEmbedder([vec_alice, vec_alice, vec_alice, vec_stranger])
    rec_svc = FaceRecognitionService(
        rec_det,
        rec_emb,
        store,
        recognition_threshold=0.363,
        consistency_frames=3,
    )

    assert len(rec_svc.profile_load_errors) == 1

    r_no_face = rec_svc.recognize_frame(frame)
    assert r_no_face.status == RecognitionStatus.NO_FACE
    assert r_no_face.driver_id is None

    r_multi = rec_svc.recognize_frame(frame)
    assert r_multi.status == RecognitionStatus.MULTIPLE_FACES
    assert r_multi.driver_id is None

    r_cand1 = rec_svc.recognize_frame(frame)
    assert r_cand1.status == RecognitionStatus.CANDIDATE
    assert r_cand1.driver_id is None

    r_cand2 = rec_svc.recognize_frame(frame)
    assert r_cand2.status == RecognitionStatus.CANDIDATE
    assert r_cand2.driver_id is None

    r_matched = rec_svc.recognize_frame(frame)
    assert r_matched.status == RecognitionStatus.MATCHED
    assert r_matched.driver_id == "alice"
    assert r_matched.display_name == "Alice"
    assert r_matched.similarity is not None and r_matched.similarity >= 0.99

    r_unknown = rec_svc.recognize_frame(frame)
    assert r_unknown.status == RecognitionStatus.UNKNOWN
    assert r_unknown.driver_id is None
    assert r_unknown.display_name is None
