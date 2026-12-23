"""Focused automated tests for Phase 4.1 YOLO object detection and integration."""

from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from backend.app.core.config import load_settings
from backend.vision.attention import CombinedDriverMonitoringService, JsonAttentionCalibrationStore
from backend.vision.camera import CameraPipeline
from backend.vision.fatigue import JsonCalibrationStore
from backend.vision.landmarks import FaceLandmarkService, LandmarkExtractionResult, LandmarkStatus
from backend.vision.object_detection import (
    CELL_PHONE_CLASS_ID,
    DetectionStatus,
    ObjectDetectionModelError,
    ObjectDetectionWorker,
    YoloOnnxDetector,
    decode_yolo_output,
    default_coco_class_map,
    letterbox_image,
    prepare_yolo_blob,
    restore_bbox_to_frame,
)


class _FakeNet:
    def __init__(self, output_tensor: np.ndarray, *, raise_on_forward: bool = False) -> None:
        self._out = output_tensor
        self._raise = raise_on_forward
        self.calls = 0

    def setInput(self, blob: np.ndarray) -> None:
        self.last_blob_shape = blob.shape

    def forward(self) -> np.ndarray:
        self.calls += 1
        if self._raise:
            raise RuntimeError("synthetic DNN error")
        return self._out


class _FakeVideoCapture:
    def __init__(self) -> None:
        self._opened = True
        self.reads = 0
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def set(self, _prop_id: int, _value: float) -> bool:
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return 640.0
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return 480.0
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        time.sleep(0.01)
        if not self._opened:
            return False, None
        self.reads += 1
        return True, np.full((480, 640, 3), 120, dtype=np.uint8)

    def release(self) -> None:
        self.released = True
        self._opened = False


def test_model_validation_and_real_yolo11n_smoke(tmp_path: Path) -> None:
    with pytest.raises(ObjectDetectionModelError, match="not found"):
        YoloOnnxDetector(model_path=tmp_path / "missing.onnx")

    pointer = tmp_path / "pointer.onnx"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\n", encoding="utf-8")
    with pytest.raises(ObjectDetectionModelError, match="too small"):
        YoloOnnxDetector(model_path=pointer)

    app_settings = load_settings()
    if not app_settings.yolo_model_path.is_file():
        pytest.skip("yolo11n.onnx not downloaded in this environment.")

    detector = YoloOnnxDetector(settings=app_settings)
    assert detector.input_size == 480
    assert detector.class_names[CELL_PHONE_CLASS_ID] == "cell phone"

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    result = detector.detect(blank, frame_id=1, timestamp=1.0)
    assert result.available is True
    assert result.status == DetectionStatus.NO_DETECTIONS
    assert result.detections == ()
    assert result.inference_ms > 0.0


def test_letterbox_preprocessing_and_bbox_restoration() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    letterboxed, meta = letterbox_image(frame, input_size=320)

    assert letterboxed.shape == (320, 320, 3)
    assert meta.scale == pytest.approx(0.5, rel=1e-6)
    assert meta.pad_x == 0.0
    assert meta.pad_y == 40.0

    blob = prepare_yolo_blob(letterboxed)
    assert blob.shape == (1, 3, 320, 320)
    assert blob.dtype == np.float32
    assert 0.0 <= float(blob.min()) <= float(blob.max()) <= 1.0

    # Box centered at (160, 160) with size (100, 80) in 320x320 -> (320, 240, 200, 160) in 640x480
    restored = restore_bbox_to_frame(160.0, 160.0, 100.0, 80.0, meta)
    assert restored == (220, 160, 200, 160)

    # Out-of-bounds box is clipped cleanly to frame limits
    clipped = restore_bbox_to_frame(10.0, 50.0, 100.0, 100.0, meta)
    assert clipped is not None
    assert clipped[0] == 0 and clipped[1] == 0


def test_decode_yolo_output_class_filtering_and_nms() -> None:
    _, meta = letterbox_image(np.zeros((480, 640, 3), dtype=np.uint8), input_size=320)
    tensor = np.zeros((1, 84, 2100), dtype=np.float32)

    # Anchor 0: cell phone (class 67) high confidence
    tensor[0, :4, 0] = [160.0, 160.0, 80.0, 120.0]
    tensor[0, 4 + CELL_PHONE_CLASS_ID, 0] = 0.85

    # Anchor 1: overlapping duplicate cell phone (suppressed by NMS)
    tensor[0, :4, 1] = [162.0, 162.0, 78.0, 118.0]
    tensor[0, 4 + CELL_PHONE_CLASS_ID, 1] = 0.65

    # Anchor 2: non-target class (person class 0) high confidence -> ignored
    tensor[0, :4, 2] = [80.0, 120.0, 60.0, 100.0]
    tensor[0, 4 + 0, 2] = 0.92

    # Anchor 3: below-threshold cell phone -> filtered out
    tensor[0, :4, 3] = [240.0, 160.0, 50.0, 80.0]
    tensor[0, 4 + CELL_PHONE_CLASS_ID, 3] = 0.20

    detections = decode_yolo_output(
        tensor,
        meta,
        class_names=default_coco_class_map(),
        confidence_threshold=0.35,
        nms_threshold=0.45,
    )
    assert len(detections) == 1
    assert detections[0].class_id == CELL_PHONE_CLASS_ID
    assert detections[0].class_name == "cell phone"
    assert detections[0].confidence == pytest.approx(0.85, abs=1e-3)


def test_unavailable_vs_no_detections_status() -> None:
    empty_out = np.zeros((1, 84, 2100), dtype=np.float32)
    det_ok = YoloOnnxDetector(
        net_handle=_FakeNet(empty_out),
        class_names=default_coco_class_map(),
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    no_det = det_ok.detect(frame, frame_id=1, timestamp=1.0)
    assert no_det.available is True
    assert no_det.status == DetectionStatus.NO_DETECTIONS

    det_fail = YoloOnnxDetector(
        net_handle=_FakeNet(empty_out, raise_on_forward=True),
        class_names=default_coco_class_map(),
    )
    unavail = det_fail.detect(frame, frame_id=2, timestamp=2.0)
    assert unavail.available is False
    assert unavail.status == DetectionStatus.UNAVAILABLE


def test_shared_camera_worker_freshness_and_combined_resilience(tmp_path: Path) -> None:
    tensor = np.zeros((1, 84, 2100), dtype=np.float32)
    tensor[0, :4, 0] = [160.0, 160.0, 60.0, 100.0]
    tensor[0, 4 + CELL_PHONE_CLASS_ID, 0] = 0.78

    fake_net = _FakeNet(tensor)
    detector = YoloOnnxDetector(
        net_handle=fake_net,
        class_names=default_coco_class_map(),
    )
    fake_cap = _FakeVideoCapture()
    pipeline = CameraPipeline(camera_index=9, capture_factory=lambda _idx: fake_cap)
    worker = ObjectDetectionWorker(
        pipeline,
        detector,
        target_fps=10.0,
        max_age_sec=0.5,
    )

    with pipeline:
        worker.start()
        deadline = time.monotonic() + 2.0
        latest = worker.get_latest_result()
        while time.monotonic() < deadline and latest.status != DetectionStatus.DETECTED:
            time.sleep(0.02)
            latest = worker.get_latest_result()

        assert latest.status == DetectionStatus.DETECTED
        assert latest.phone_count == 1

        # Freshness limit rejects expired detections rather than reusing them as current.
        stale = worker.get_latest_result(max_age_sec=0.5, now=latest.timestamp + 2.0)
        assert stale.status == DetectionStatus.STALE
        assert stale.available is False
        assert stale.detections == ()

        worker.stop()
        assert worker.is_running is False

    assert fake_cap.released is True

    # Combined monitoring remains operational even when object detection worker is unavailable.
    app_settings = load_settings(project_root=tmp_path)
    unavailable_worker = ObjectDetectionWorker(pipeline, detector=None, target_fps=2.0, max_age_sec=1.0)
    lm_stub = FaceLandmarkService(landmarker_handle=object())
    combined = CombinedDriverMonitoringService(
        lm_stub,
        driver_id="driver_01",
        settings=app_settings,
        fatigue_calibration_store=JsonCalibrationStore(tmp_path / "fat"),
        attention_calibration_store=JsonAttentionCalibrationStore(tmp_path / "att"),
        object_detection_worker=unavailable_worker,
    )
    res = combined.process_landmarks(
        LandmarkExtractionResult(
            status=LandmarkStatus.NO_FACE,
            face_count=0,
            data=None,
            inference_ms=1.0,
            message="no face",
        ),
        timestamp=1.0,
    )
    assert res.fatigue.state is not None
    assert res.attention.state is not None
    assert res.object_detection is not None
    assert res.object_detection.status == DetectionStatus.UNAVAILABLE
