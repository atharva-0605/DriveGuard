"""Evaluate YuNet, SFace, MediaPipe Landmarker, and randomized liveness flows."""

from __future__ import annotations

import json
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.config import load_settings
from backend.security.biometric_proof import BiometricProofRegistry
from backend.vision.authentication import (
    AuthenticationState,
    DriverAuthenticationService,
    FaceDetectionResult,
    FaceRecognitionService,
    JsonBiometricProfileStore,
    LivenessChallengeType,
    SFaceEmbedder,
    YuNetFaceDetector,
    cosine_similarity,
    normalize_embedding,
)
from backend.vision.authentication.types import DriverProfile, RecognitionStatus
from backend.vision.landmarks import (
    FaceLandmarkFrame,
    FaceLandmarkService,
    HeadOrientation,
    LEFT_EYE_INDICES,
    LandmarkExtractionResult,
    LandmarkStatus,
    RIGHT_EYE_INDICES,
)

EVAL_CFG_PATH = ROOT_DIR / "evaluation" / "config.json"
ATT_DIR = ROOT_DIR / "evaluation" / "data" / "att_faces"


def _frame_att_face(gray: np.ndarray, *, canvas_w: int = 320, canvas_h: int = 320) -> np.ndarray:
    """Scale 92x112 grayscale PGM uniformly 2x onto a 320x320 BGR frame without stretching."""
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    scaled = cv2.resize(bgr, (184, 224), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((canvas_h, canvas_w, 3), 64, dtype=np.uint8)
    x0 = (canvas_w - 184) // 2
    y0 = (canvas_h - 224) // 2
    canvas[y0 : y0 + 224, x0 : x0 + 184] = scaled
    return canvas


def _dist_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "std": None, "min": None, "median": None, "max": None}
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 4),
        "std": round(statistics.pstdev(values), 4) if len(values) > 1 else 0.0,
        "min": round(min(values), 4),
        "median": round(statistics.median(values), 4),
        "max": round(max(values), 4),
    }


def _make_lm_frame(
    timestamp: float,
    *,
    ear: float = 0.31,
    yaw: float = 0.0,
    pitch: float = 0.0,
    status: LandmarkStatus = LandmarkStatus.OK,
    face_count: int = 1,
) -> LandmarkExtractionResult:
    if status != LandmarkStatus.OK:
        return LandmarkExtractionResult(
            status=status, face_count=face_count, data=None, inference_ms=1.0, message=status.value
        )
    coords = np.zeros((478, 3), dtype=np.float32)
    coords[234, :2] = [0.30, 0.50]
    coords[454, :2] = [0.70, 0.50]
    coords[10, :2] = [0.50, 0.20]
    coords[152, :2] = [0.50, 0.80]
    coords[1, :2] = [0.50 + yaw * 0.20, 0.52]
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
            head_orientation=HeadOrientation(yaw=yaw, pitch=pitch, roll=0.0),
            timestamp=timestamp,
            inference_ms=1.0,
            frame_size=(640, 480),
        ),
        inference_ms=1.0,
        message="ok",
    )


def _passing_landmarks(seq: tuple[LivenessChallengeType, ...], start_ts: float) -> list[LandmarkExtractionResult]:
    ts = start_ts
    out: list[LandmarkExtractionResult] = []
    for ch in seq:
        if ch == LivenessChallengeType.BLINK:
            vals = [(0.31, 0.0), (0.15, 0.0), (0.31, 0.0)]
        elif ch == LivenessChallengeType.TURN_LEFT:
            vals = [(0.31, 0.0), (0.31, 0.24), (0.31, 0.0)]
        else:
            vals = [(0.31, 0.0), (0.31, -0.24), (0.31, 0.0)]
        for ear, yaw in vals:
            ts += 0.1
            out.append(_make_lm_frame(ts, ear=ear, yaw=yaw))
    return out


class _FixedStubDetector(YuNetFaceDetector):
    def __init__(self, seq: list[list[FaceDetectionResult]], **kwargs) -> None:
        super().__init__(detector_handle=object(), **kwargs)
        self._seq = seq
        self._idx = 0

    def detect(self, frame: np.ndarray) -> list[FaceDetectionResult]:
        item = self._seq[min(self._idx, len(self._seq) - 1)]
        self._idx += 1
        return item


class _FixedStubEmbedder(SFaceEmbedder):
    def __init__(self, embs: list[np.ndarray]) -> None:
        super().__init__(recognizer_handle=object())
        self._embs = [normalize_embedding(e) for e in embs]
        self._idx = 0

    def extract_embedding(self, frame: np.ndarray, detection: FaceDetectionResult) -> np.ndarray:
        e = self._embs[min(self._idx, len(self._embs) - 1)]
        self._idx += 1
        return e


class _FixedStubLandmarks(FaceLandmarkService):
    def __init__(self, seq: list[LandmarkExtractionResult]) -> None:
        super().__init__(landmarker_handle=object())
        self._seq = seq
        self._idx = 0

    def extract(self, frame: np.ndarray, *, timestamp: float | None = None) -> LandmarkExtractionResult:
        res = self._seq[min(self._idx, len(self._seq) - 1)]
        self._idx += 1
        return res


def _dummy_det() -> FaceDetectionResult:
    raw = np.zeros(15, dtype=np.float32)
    raw[0], raw[1], raw[2], raw[3], raw[14] = 100, 60, 120, 120, 0.95
    return FaceDetectionResult(
        bbox=(100, 60, 120, 120),
        landmarks=((120.0, 95.0), (160.0, 95.0), (140.0, 115.0), (125.0, 140.0), (155.0, 140.0)),
        confidence=0.95,
        raw_detection=raw,
    )


def _sharp_test_frame() -> np.ndarray:
    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    for y in range(60, 180, 4):
        frame[y : y + 2, 100:220] = 210
    for x in range(100, 220, 6):
        frame[60:180, x : x + 2] = 60
    return frame


def run_liveness_scenarios() -> dict[str, object]:
    """Run controlled deterministic scenarios for Challenge Liveness & DriverAuthenticationService."""
    scenarios: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        store = JsonBiometricProfileStore(tmp_path / "bio")
        rng = np.random.default_rng(7)
        v_drv = normalize_embedding(rng.normal(size=128).astype(np.float32))
        v_imp = -v_drv
        store.save_profile(
            DriverProfile(
                driver_id="driver_eval",
                display_name="Eval Driver",
                embeddings=(v_drv,),
                centroid=v_drv,
                created_at="2026-12-13T00:00:00+00:00",
                updated_at="2026-12-13T00:00:00+00:00",
                sample_count=5,
                consent_confirmed=True,
            )
        )
        frame = _sharp_test_frame()
        blur_frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        det = _dummy_det()

        # 1. Valid randomized challenge completion
        expected_seq = (LivenessChallengeType.BLINK, LivenessChallengeType.TURN_LEFT)
        seed = next(
            s for s in range(500)
            if __import__("backend.vision.authentication", fromlist=["generate_challenge_sequence"]).generate_challenge_sequence(2, rng=random.Random(s)) == expected_seq
        )
        lm_ok = _passing_landmarks(expected_seq, start_ts=1.0)
        rec_ok = FaceRecognitionService(
            _FixedStubDetector([[det]] * 12, min_size_px=80, min_blur_variance=20.0),
            _FixedStubEmbedder([v_drv] * 8),
            store,
            consistency_frames=2,
        )
        auth_ok = DriverAuthenticationService(
            rec_ok, _FixedStubLandmarks(lm_ok), identity_recheck_interval_sec=5.0, rng=random.Random(seed)
        )
        auth_ok.process_frame(frame, timestamp=0.1)
        auth_ok.process_frame(frame, timestamp=0.2)
        res = None
        for idx, _ in enumerate(lm_ok):
            res = auth_ok.process_frame(frame, timestamp=1.0 + 0.1 * (idx + 1))
        scenarios["successful_challenge_completion"] = bool(res and res.authenticated and res.state == AuthenticationState.AUTHENTICATED)

        # 2. Incorrect action (no blink / wrong turn) -> timeout fail closed
        lm_wrong = [_make_lm_frame(1.1 + i * 2.0, ear=0.31, yaw=0.0) for i in range(8)]
        auth_wrong = DriverAuthenticationService(
            FaceRecognitionService(_FixedStubDetector([[det]] * 12, min_size_px=80, min_blur_variance=20.0), _FixedStubEmbedder([v_drv] * 8), store, consistency_frames=2),
            _FixedStubLandmarks(lm_wrong),
            identity_recheck_interval_sec=50.0,
            rng=random.Random(seed),
        )
        auth_wrong.process_frame(frame, timestamp=0.1)
        auth_wrong.process_frame(frame, timestamp=0.2)
        res_w = None
        for i in range(8):
            res_w = auth_wrong.process_frame(frame, timestamp=1.1 + i * 6.0)
            if res_w.state == AuthenticationState.TIMEOUT:
                break
        scenarios["incorrect_action_and_timeout"] = bool(res_w and not res_w.authenticated and res_w.state == AuthenticationState.TIMEOUT)

        # 3. Static / non-monotonic timestamp rejection (static photo replay attempt)
        auth_static = DriverAuthenticationService(
            FaceRecognitionService(_FixedStubDetector([[det]] * 4, min_size_px=80, min_blur_variance=20.0), _FixedStubEmbedder([v_drv] * 4), store, consistency_frames=2),
            _FixedStubLandmarks([]),
        )
        auth_static.process_frame(frame, timestamp=1.0)
        res_static = auth_static.process_frame(frame, timestamp=1.0)
        scenarios["static_duplicate_timestamp_rejected"] = res_static.state == AuthenticationState.AUTHENTICATION_FAILED and not res_static.authenticated

        # 4. Identity swap during liveness rejected
        auth_swap = DriverAuthenticationService(
            FaceRecognitionService(_FixedStubDetector([[det]] * 12, min_size_px=80, min_blur_variance=20.0), _FixedStubEmbedder([v_drv, v_drv, v_imp]), store, consistency_frames=2),
            _FixedStubLandmarks(lm_ok),
            identity_recheck_interval_sec=5.0,
            rng=random.Random(seed),
        )
        auth_swap.process_frame(frame, timestamp=0.1)
        auth_swap.process_frame(frame, timestamp=0.2)
        res_swap = None
        for idx, _ in enumerate(lm_ok):
            res_swap = auth_swap.process_frame(frame, timestamp=1.0 + 0.1 * (idx + 1))
        scenarios["identity_swap_rejected"] = bool(res_swap and res_swap.state == AuthenticationState.AUTHENTICATION_FAILED and not res_swap.authenticated)

        # 5. Multiple faces rejected immediately
        auth_multi = DriverAuthenticationService(
            FaceRecognitionService(_FixedStubDetector([[det, det]] * 3, min_size_px=80, min_blur_variance=20.0), _FixedStubEmbedder([v_drv]), store, consistency_frames=2),
            _FixedStubLandmarks([]),
        )
        res_m = auth_multi.process_frame(frame, timestamp=0.1)
        scenarios["multiple_faces_rejected"] = res_m.state == AuthenticationState.WAITING_FOR_FACE and not res_m.authenticated

        # 6. BiometricProofRegistry replay & expiry rejection
        registry = BiometricProofRegistry(proof_ttl_sec=5.0)
        assert res is not None and res.authenticated
        proof = registry.issue_from_result(user_id=1, expected_driver_identifier="driver_eval", auth_result=res)
        registry.consume_proof(proof.proof_token, user_id=1, driver_identifier="driver_eval")
        replay_blocked = False
        try:
            registry.consume_proof(proof.proof_token, user_id=1, driver_identifier="driver_eval")
        except Exception:
            replay_blocked = True
        proof2 = registry.issue_from_result(
            user_id=1, expected_driver_identifier="driver_eval", auth_result=res, now_monotonic=100.0
        )
        expiry_blocked = False
        try:
            registry.consume_proof(proof2.proof_token, user_id=1, driver_identifier="driver_eval", now_monotonic=110.0)
        except Exception:
            expiry_blocked = True
        scenarios["replayed_and_expired_proof_blocked"] = replay_blocked and expiry_blocked

        # 7. Quality retry elapsed timeout fail closed
        lm_q = _passing_landmarks(expected_seq, start_ts=1.0)
        lm_q.append(_make_lm_frame(lm_q[-1].data.timestamp + 6.5, ear=0.31, yaw=0.0))
        auth_qt = DriverAuthenticationService(
            FaceRecognitionService(_FixedStubDetector([[det]] * 12, min_size_px=80, min_blur_variance=20.0), _FixedStubEmbedder([v_drv] * 6), store, consistency_frames=2),
            _FixedStubLandmarks(lm_q),
            identity_recheck_interval_sec=20.0,
            rng=random.Random(seed),
        )
        auth_qt.process_frame(frame, timestamp=0.1)
        auth_qt.process_frame(frame, timestamp=0.2)
        ts = 1.0
        for _ in lm_q[:-2]:
            ts += 0.1
            auth_qt.process_frame(frame, timestamp=ts)
        auth_qt.process_frame(blur_frame, timestamp=ts + 0.1)
        res_qt = auth_qt.process_frame(frame, timestamp=ts + 6.5)
        scenarios["reconfirmation_timeout_bounded"] = res_qt.state == AuthenticationState.TIMEOUT and not res_qt.authenticated

    return {
        "total_scenarios": len(scenarios),
        "passed_scenarios": sum(1 for v in scenarios.values() if v),
        "scenario_results": scenarios,
    }


def evaluate() -> dict[str, object]:
    cfg = json.loads(EVAL_CFG_PATH.read_text(encoding="utf-8"))
    settings = load_settings()

    detector = YuNetFaceDetector(settings=settings, min_size_px=60)
    embedder = SFaceEmbedder(settings=settings)
    landmarker = FaceLandmarkService(settings=settings)

    subjects = sorted([p for p in ATT_DIR.iterdir() if p.is_dir()], key=lambda p: p.name)
    enrolled_subjects = subjects[:20]
    unknown_subjects = subjects[20:40]

    total_images = 0
    yunet_detected = 0
    yunet_single_valid = 0
    mp_detected = 0
    det_latencies_ms: list[float] = []
    rec_latencies_ms: list[float] = []
    mp_latencies_ms: list[float] = []

    enrolled_templates: dict[str, np.ndarray] = {}
    probe_tasks: list[tuple[str | None, np.ndarray]] = []  # (expected_id or None if unknown, frame)

    try:
        for subj_dir in enrolled_subjects:
            imgs = sorted(subj_dir.glob("*.pgm"), key=lambda p: int(p.stem))
            enroll_vecs: list[np.ndarray] = []
            for idx, img_path in enumerate(imgs):
                gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                assert gray is not None
                frame = _frame_att_face(gray)
                total_images += 1

                t0 = time.perf_counter()
                dets = detector.detect(frame)
                det_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if dets:
                    yunet_detected += 1
                    if len(dets) == 1:
                        yunet_single_valid += 1

                t_mp = time.perf_counter()
                lm = landmarker.extract(frame)
                mp_latencies_ms.append((time.perf_counter() - t_mp) * 1000.0)
                if lm.status == LandmarkStatus.OK:
                    mp_detected += 1

                if idx < 3 and len(dets) == 1:
                    t1 = time.perf_counter()
                    emb = embedder.extract_embedding(frame, dets[0])
                    rec_latencies_ms.append((time.perf_counter() - t1) * 1000.0)
                    enroll_vecs.append(emb)
                elif idx >= 3:
                    probe_tasks.append((subj_dir.name, frame))

            if enroll_vecs:
                mean_emb = normalize_embedding(np.mean(np.stack(enroll_vecs, axis=0), axis=0))
                enrolled_templates[subj_dir.name] = mean_emb

        for subj_dir in unknown_subjects:
            imgs = sorted(subj_dir.glob("*.pgm"), key=lambda p: int(p.stem))
            for img_path in imgs:
                gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                assert gray is not None
                frame = _frame_att_face(gray)
                total_images += 1

                t0 = time.perf_counter()
                dets = detector.detect(frame)
                det_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if dets:
                    yunet_detected += 1
                    if len(dets) == 1:
                        yunet_single_valid += 1

                t_mp = time.perf_counter()
                lm = landmarker.extract(frame)
                mp_latencies_ms.append((time.perf_counter() - t_mp) * 1000.0)
                if lm.status == LandmarkStatus.OK:
                    mp_detected += 1

                probe_tasks.append((None, frame))

        cosine_threshold = float(cfg["thresholds_kept_unchanged"]["sface_cosine_threshold"])
        genuine_sims: list[float] = []
        imposter_sims: list[float] = []
        genuine_accepts = 0
        genuine_rejects = 0
        imposter_accepts = 0
        imposter_total = 0
        genuine_total = 0

        for expected_id, frame in probe_tasks:
            dets = detector.detect(frame)
            if len(dets) != 1:
                if expected_id is not None:
                    genuine_total += 1
                    genuine_rejects += 1
                else:
                    imposter_total += 1
                continue
            t1 = time.perf_counter()
            emb = embedder.extract_embedding(frame, dets[0])
            rec_latencies_ms.append((time.perf_counter() - t1) * 1000.0)

            best_id = None
            best_sim = -1.0
            for eid, tpl in enrolled_templates.items():
                sim = cosine_similarity(emb, tpl)
                if sim > best_sim:
                    best_sim = sim
                    best_id = eid

            if expected_id is not None:
                genuine_total += 1
                genuine_sims.append(best_sim)
                if best_sim >= cosine_threshold and best_id == expected_id:
                    genuine_accepts += 1
                else:
                    genuine_rejects += 1
            else:
                imposter_total += 1
                imposter_sims.append(best_sim)
                if best_sim >= cosine_threshold:
                    imposter_accepts += 1

        imposter_rejects = imposter_total - imposter_accepts
        tp, fn, fp, tn = genuine_accepts, genuine_rejects, imposter_accepts, imposter_rejects
        total_probes = tp + fn + fp + tn
        accuracy = (tp + tn) / max(1, total_probes)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1_score = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        # Quality / Degradation / Multi-Face Safeguards using real sample + degraded variants
        sample_gray = cv2.imread(str(ATT_DIR / "s1" / "1.pgm"), cv2.IMREAD_GRAYSCALE)
        assert sample_gray is not None
        sample_frame = _frame_att_face(sample_gray)
        blur_frame = cv2.GaussianBlur(sample_frame, (21, 21), 8.0)
        dark_frame = np.clip(sample_frame.astype(np.int16) - 180, 5, 255).astype(np.uint8)
        blank_frame = np.zeros((320, 320, 3), dtype=np.uint8)
        multi_canvas = np.full((320, 480, 3), 64, dtype=np.uint8)
        face_2x = cv2.resize(cv2.cvtColor(sample_gray, cv2.COLOR_GRAY2BGR), (140, 170))
        multi_canvas[60:230, 40:180] = face_2x
        multi_canvas[60:230, 280:420] = face_2x

        with tempfile.TemporaryDirectory() as tmp:
            q_store = JsonBiometricProfileStore(Path(tmp) / "qbio")
            q_store.save_profile(
                DriverProfile(
                    driver_id="s1",
                    display_name="Subject 1",
                    embeddings=(enrolled_templates["s1"],),
                    centroid=enrolled_templates["s1"],
                    created_at="2026-12-13T00:00:00+00:00",
                    updated_at="2026-12-13T00:00:00+00:00",
                    sample_count=3,
                    consent_confirmed=True,
                )
            )
            rec_service = FaceRecognitionService(detector, embedder, q_store, consistency_frames=1)
            blur_res = rec_service.verify_single_frame(blur_frame)
            dark_res = rec_service.verify_single_frame(dark_frame)
            blank_res = rec_service.verify_single_frame(blank_frame)
            multi_res = rec_service.verify_single_frame(multi_canvas)

        quality_checks = {
            "blur_rejected": blur_res.status == RecognitionStatus.LOW_QUALITY,
            "dark_rejected": dark_res.status in (RecognitionStatus.LOW_QUALITY, RecognitionStatus.NO_FACE),
            "no_face_rejected": blank_res.status == RecognitionStatus.NO_FACE,
            "multi_face_rejected": multi_res.status == RecognitionStatus.MULTIPLE_FACES,
        }
    finally:
        landmarker.close()

    liveness_results = run_liveness_scenarios()

    return {
        "dataset": "AT&T Database of Faces (ORL)",
        "total_images_evaluated": total_images,
        "enrolled_subjects": len(enrolled_templates),
        "unknown_subjects": len(unknown_subjects),
        "cosine_threshold": cosine_threshold,
        "yunet_detection_rate": round(yunet_detected / max(1, total_images), 4),
        "yunet_single_face_rate": round(yunet_single_valid / max(1, total_images), 4),
        "mediapipe_landmark_rate": round(mp_detected / max(1, total_images), 4),
        "genuine_probes": genuine_total,
        "imposter_probes": imposter_total,
        "confusion_matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1_score, 4),
        "genuine_acceptance_rate": round(genuine_accepts / max(1, genuine_total), 4),
        "false_rejection_rate": round(genuine_rejects / max(1, genuine_total), 4),
        "false_acceptance_rate": round(imposter_accepts / max(1, imposter_total), 4),
        "genuine_similarity_distribution": _dist_stats(genuine_sims),
        "imposter_similarity_distribution": _dist_stats(imposter_sims),
        "genuine_scores": [round(s, 4) for s in genuine_sims],
        "imposter_scores": [round(s, 4) for s in imposter_sims],
        "avg_yunet_latency_ms": round(statistics.mean(det_latencies_ms), 2),
        "p95_yunet_latency_ms": round(float(np.percentile(det_latencies_ms, 95)), 2),
        "avg_sface_latency_ms": round(statistics.mean(rec_latencies_ms), 2) if rec_latencies_ms else None,
        "p95_sface_latency_ms": round(float(np.percentile(rec_latencies_ms, 95)), 2) if rec_latencies_ms else None,
        "avg_mediapipe_latency_ms": round(statistics.mean(mp_latencies_ms), 2),
        "p95_mediapipe_latency_ms": round(float(np.percentile(mp_latencies_ms, 95)), 2),
        "quality_and_safeguard_checks": quality_checks,
        "liveness_controlled_scenarios": liveness_results,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
