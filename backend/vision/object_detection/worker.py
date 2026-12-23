"""Independent background object detection worker sharing CameraPipeline."""

from collections import deque
import threading
import time

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.camera import CameraPipeline, FrameSampler
from backend.vision.object_detection.detector import YoloOnnxDetector
from backend.vision.object_detection.types import (
    DetectionStatus,
    ObjectDetectionResult,
)


class ObjectDetectionWorker:
    """Runs sampled YOLO inference in a dedicated worker thread without blocking preview."""

    def __init__(
        self,
        pipeline: CameraPipeline,
        detector: YoloOnnxDetector | None = None,
        *,
        settings: Settings | None = None,
        target_fps: float | None = None,
        max_age_sec: float | None = None,
    ) -> None:
        app_settings = settings or default_settings
        self._pipeline = pipeline
        self._detector = detector
        self._target_fps = (
            app_settings.object_detection_target_fps if target_fps is None else target_fps
        )
        self.max_age_sec = (
            app_settings.object_detection_max_age_sec if max_age_sec is None else max_age_sec
        )
        if self._target_fps <= 0.0:
            raise ValueError(f"target_fps must be > 0, got {self._target_fps}.")
        if self.max_age_sec <= 0.0:
            raise ValueError(f"max_age_sec must be > 0, got {self.max_age_sec}.")

        self._sampler = FrameSampler(min_interval_sec=1.0 / self._target_fps)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_result: ObjectDetectionResult | None = None
        self._infer_timestamps: deque[float] = deque(maxlen=60)
        self._latencies_ms: deque[float] = deque(maxlen=60)
        self._evaluations: int = 0

    @property
    def is_running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def start(self) -> None:
        """Start the background object detection worker thread."""
        if self.is_running:
            return
        self._sampler.reset()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="SafeDriveObjectDetection",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the object detection worker thread cleanly."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None

    def get_latest_result(
        self,
        *,
        max_age_sec: float | None = None,
        now: float | None = None,
    ) -> ObjectDetectionResult:
        """Return latest detection result if fresh, otherwise UNAVAILABLE or STALE."""
        current_ts = time.monotonic() if now is None else now
        limit = self.max_age_sec if max_age_sec is None else max_age_sec

        with self._lock:
            latest = self._latest_result

        if latest is None:
            return ObjectDetectionResult(
                status=DetectionStatus.UNAVAILABLE,
                detections=(),
                frame_id=None,
                timestamp=current_ts,
                inference_ms=0.0,
                available=False,
                message="Object detection result not yet available.",
            )

        if not latest.available:
            return latest

        age = current_ts - latest.timestamp
        if age > limit:
            return ObjectDetectionResult(
                status=DetectionStatus.STALE,
                detections=(),
                frame_id=latest.frame_id,
                timestamp=latest.timestamp,
                inference_ms=latest.inference_ms,
                available=False,
                message=f"Object detection result expired ({age:.2f}s > {limit:.2f}s).",
            )
        return latest

    def get_metrics(self) -> dict[str, float | int]:
        """Return measured worker update rate (Hz), average latency (ms), and evaluations."""
        now = time.monotonic()
        with self._lock:
            recent = [ts for ts in self._infer_timestamps if ts >= (now - 3.0)]
            if not self._infer_timestamps or (now - self._infer_timestamps[-1]) > 2.5 or len(recent) < 2:
                fps = 0.0
            else:
                elapsed = recent[-1] - recent[0]
                fps = round((len(recent) - 1) / elapsed, 2) if elapsed > 0.0 else 0.0
            avg_ms = (
                round(sum(self._latencies_ms) / len(self._latencies_ms), 2)
                if self._latencies_ms
                else 0.0
            )
            return {
                "inference_fps": fps,
                "avg_inference_ms": avg_ms,
                "evaluations": self._evaluations,
            }

    def _run_loop(self) -> None:
        last_frame_id: int | None = None
        while not self._stop_event.is_set():
            if self._detector is None:
                with self._lock:
                    self._latest_result = ObjectDetectionResult(
                        status=DetectionStatus.UNAVAILABLE,
                        detections=(),
                        frame_id=None,
                        timestamp=time.monotonic(),
                        inference_ms=0.0,
                        available=False,
                        message="Object detection model is unavailable.",
                    )
                self._stop_event.wait(0.25)
                continue

            packet = self._pipeline.wait_for_frame(
                last_frame_id=last_frame_id,
                timeout=0.3,
                copy=False,
            )
            if self._stop_event.is_set():
                break
            if packet is None:
                continue

            last_frame_id = packet.frame_id
            if not self._sampler.should_sample(packet):
                continue

            # Copy only the sampled frame before inference so shared camera frames are never mutated.
            frame_copy = packet.frame.copy()
            result = self._detector.detect(
                frame_copy,
                frame_id=packet.frame_id,
                timestamp=packet.timestamp,
            )
            done_ts = time.monotonic()
            with self._lock:
                self._latest_result = result
                self._evaluations += 1
                self._infer_timestamps.append(done_ts)
                if result.available:
                    self._latencies_ms.append(result.inference_ms)
