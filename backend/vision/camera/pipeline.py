"""Thread-safe, CPU-friendly webcam capture pipeline for SafeDrive Cockpit 2.0."""

from collections import deque
from dataclasses import replace
import sys
import threading
import time
from typing import Any, Callable

import cv2

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.camera.types import (
    CameraAlreadyActiveError,
    CameraMetrics,
    CameraStatus,
    CameraUnavailableError,
    FramePacket,
)

_ACTIVE_CAMERAS_LOCK = threading.Lock()
_ACTIVE_CAMERAS: dict[int, "CameraPipeline"] = {}

_SHARED_PIPELINE_LOCK = threading.Lock()
_SHARED_PIPELINE: "CameraPipeline | None" = None


def _default_capture_factory(camera_index: int) -> cv2.VideoCapture:
    """Open a VideoCapture device using the most reliable backend for the OS."""
    if sys.platform == "win32":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(camera_index)


def _compute_fps(
    timestamps: deque[float],
    now: float,
    *,
    window_sec: float = 2.0,
    stale_sec: float = 1.5,
) -> float:
    """Compute measured FPS from monotonic timestamps without stale carryover."""
    if not timestamps or (now - timestamps[-1]) > stale_sec:
        return 0.0
    cutoff = now - window_sec
    recent = [ts for ts in timestamps if ts >= cutoff]
    if len(recent) < 2:
        return 0.0
    elapsed = recent[-1] - recent[0]
    if elapsed <= 0.0:
        return 0.0
    return round((len(recent) - 1) / elapsed, 2)


class FrameSampler:
    """Configurable frame-sampling helper for downstream inference modules."""

    def __init__(self, *, stride: int = 1, min_interval_sec: float = 0.0) -> None:
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")
        if min_interval_sec < 0.0:
            raise ValueError(f"min_interval_sec must be >= 0.0, got {min_interval_sec}.")
        self.stride = stride
        self.min_interval_sec = min_interval_sec
        self._last_seen_id: int | None = None
        self._last_sampled_id: int | None = None
        self._last_sampled_ts: float | None = None

    def should_sample(self, packet: FramePacket) -> bool:
        """Return True if the given packet meets stride and interval rules."""
        if self._last_seen_id is not None and packet.frame_id <= self._last_seen_id:
            return False
        self._last_seen_id = packet.frame_id

        if self._last_sampled_id is not None:
            if (packet.frame_id - self._last_sampled_id) < self.stride:
                return False
        if self._last_sampled_ts is not None and self.min_interval_sec > 0.0:
            if (packet.timestamp - self._last_sampled_ts) < self.min_interval_sec:
                return False

        self._last_sampled_id = packet.frame_id
        self._last_sampled_ts = packet.timestamp
        return True

    def next_frame(
        self,
        pipeline: "CameraPipeline",
        *,
        copy: bool = False,
    ) -> FramePacket | None:
        """Fetch the latest frame from the pipeline if it passes sampling rules."""
        packet = pipeline.get_latest_frame(copy=False)
        if packet is None or not self.should_sample(packet):
            return None
        if copy:
            return replace(packet, frame=packet.frame.copy())
        return packet

    def reset(self) -> None:
        """Reset sampling state for a new monitoring session."""
        self._last_seen_id = None
        self._last_sampled_id = None
        self._last_sampled_ts = None


class CameraPipeline:
    """Single-instance webcam pipeline with latest-frame buffering and metrics."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        camera_index: int | None = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
        target_preview_fps: int | None = None,
        max_consecutive_failures: int = 15,
        retry_delay_sec: float = 0.05,
        capture_factory: Callable[[int], Any] | None = None,
    ) -> None:
        app_settings = settings or default_settings
        self.camera_index = app_settings.camera_index if camera_index is None else camera_index
        self.frame_width = app_settings.frame_width if frame_width is None else frame_width
        self.frame_height = app_settings.frame_height if frame_height is None else frame_height
        self.target_preview_fps = (
            app_settings.target_preview_fps if target_preview_fps is None else target_preview_fps
        )
        self._max_consecutive_failures = max_consecutive_failures
        self._retry_delay_sec = retry_delay_sec
        self._capture_factory = capture_factory or _default_capture_factory

        self._validate_params()

        self._lock = threading.Lock()
        self._frame_condition = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.Lock()

        self._capture: Any = None
        self._thread: threading.Thread | None = None
        self._status: CameraStatus = CameraStatus.IDLE
        self._actual_resolution: tuple[int, int] | None = None
        self._latest_packet: FramePacket | None = None
        self._frames_captured: int = 0
        self._failed_reads: int = 0
        self._last_error: str | None = None
        self._last_acquisition_ms: float = 0.0
        self._capture_timestamps: deque[float] = deque(maxlen=60)
        self._preview_timestamps: deque[float] = deque(maxlen=60)
        self._acquisition_times_ms: deque[float] = deque(maxlen=60)

    def _validate_params(self) -> None:
        if self.camera_index < 0:
            raise ValueError(f"camera_index must be >= 0, got {self.camera_index}.")
        if self.frame_width <= 0:
            raise ValueError(f"frame_width must be > 0, got {self.frame_width}.")
        if self.frame_height <= 0:
            raise ValueError(f"frame_height must be > 0, got {self.frame_height}.")
        if self.target_preview_fps <= 0:
            raise ValueError(f"target_preview_fps must be > 0, got {self.target_preview_fps}.")
        if self._max_consecutive_failures < 1:
            raise ValueError(
                f"max_consecutive_failures must be >= 1, got {self._max_consecutive_failures}."
            )
        if self._retry_delay_sec < 0.0:
            raise ValueError(f"retry_delay_sec must be >= 0.0, got {self._retry_delay_sec}.")

    @property
    def is_running(self) -> bool:
        """Return True while the background capture thread is alive."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def start(self) -> None:
        """Open the webcam and start the background capture thread."""
        with self._lifecycle_lock:
            if self.is_running:
                return

            with _ACTIVE_CAMERAS_LOCK:
                existing = _ACTIVE_CAMERAS.get(self.camera_index)
                if existing is not None and existing is not self:
                    raise CameraAlreadyActiveError(
                        f"Camera index {self.camera_index} is already active in another pipeline."
                    )
                _ACTIVE_CAMERAS[self.camera_index] = self

            with self._lock:
                self._status = CameraStatus.STARTING
                self._last_error = None
                self._actual_resolution = None
                self._latest_packet = None
                self._frames_captured = 0
                self._failed_reads = 0
                self._last_acquisition_ms = 0.0
                self._capture_timestamps.clear()
                self._preview_timestamps.clear()
                self._acquisition_times_ms.clear()

            cap = None
            try:
                cap = self._capture_factory(self.camera_index)
                if cap is None or not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    raise CameraUnavailableError(
                        f"Unable to open camera index {self.camera_index}. "
                        "Verify the webcam is connected, not used by another app, and permitted."
                    )

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.frame_width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.frame_height))
                cap.set(cv2.CAP_PROP_FPS, float(self.target_preview_fps))

                negotiated_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                negotiated_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

                with self._lock:
                    self._capture = cap
                    if negotiated_w > 0 and negotiated_h > 0:
                        self._actual_resolution = (negotiated_w, negotiated_h)
                    self._status = CameraStatus.RUNNING

                self._stop_event.clear()
                self._thread = threading.Thread(
                    target=self._capture_loop,
                    name=f"SafeDriveCamera-{self.camera_index}",
                    daemon=True,
                )
                self._thread.start()
            except Exception as exc:
                if cap is not None and cap is not self._capture:
                    try:
                        cap.release()
                    except Exception:
                        pass
                with self._lock:
                    self._capture = None
                    self._status = CameraStatus.ERROR
                    self._last_error = str(exc)
                    self._frame_condition.notify_all()
                self._unregister_active()
                raise

    def stop(self, timeout: float = 3.0) -> None:
        """Stop the capture thread and release the webcam."""
        with self._lifecycle_lock:
            self._stop_event.set()
            with self._lock:
                self._frame_condition.notify_all()

            thread = self._thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=timeout)

            self._release_capture()
            self._thread = None

            with self._lock:
                if self._status in (
                    CameraStatus.STARTING,
                    CameraStatus.RUNNING,
                    CameraStatus.RETRYING,
                ):
                    self._status = CameraStatus.STOPPED
                self._frame_condition.notify_all()

            self._unregister_active()

    def release(self, timeout: float = 3.0) -> None:
        """Stop capture, release camera resources, and clear the frame buffer."""
        self.stop(timeout=timeout)
        with self._lock:
            self._latest_packet = None

    def __enter__(self) -> "CameraPipeline":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def get_latest_frame(self, *, copy: bool = False) -> FramePacket | None:
        """Return the most recent FramePacket without blocking."""
        with self._lock:
            packet = self._latest_packet
        if packet is None:
            return None
        if copy:
            return replace(packet, frame=packet.frame.copy())
        return packet

    def wait_for_frame(
        self,
        last_frame_id: int | None = None,
        timeout: float = 1.0,
        *,
        copy: bool = False,
    ) -> FramePacket | None:
        """Wait up to timeout seconds for a frame newer than last_frame_id."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._frame_condition:
            while True:
                packet = self._latest_packet
                if packet is not None and (last_frame_id is None or packet.frame_id > last_frame_id):
                    return replace(packet, frame=packet.frame.copy()) if copy else packet
                if self._stop_event.is_set() or self._status in (
                    CameraStatus.DISCONNECTED,
                    CameraStatus.ERROR,
                    CameraStatus.STOPPED,
                ):
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._frame_condition.wait(timeout=remaining)

    def record_preview_frame(self, timestamp: float | None = None) -> None:
        """Record a displayed preview frame timestamp for independent preview FPS tracking."""
        ts = time.monotonic() if timestamp is None else timestamp
        with self._lock:
            self._preview_timestamps.append(ts)

    def get_metrics(self) -> CameraMetrics:
        """Return current camera status, negotiated resolution, and measured performance."""
        now = time.monotonic()
        with self._lock:
            latest = self._latest_packet
            frame_age_ms = (
                round((now - latest.timestamp) * 1000.0, 2) if latest is not None else None
            )
            avg_acq_ms = (
                round(sum(self._acquisition_times_ms) / len(self._acquisition_times_ms), 2)
                if self._acquisition_times_ms
                else 0.0
            )
            return CameraMetrics(
                status=self._status,
                camera_index=self.camera_index,
                requested_resolution=(self.frame_width, self.frame_height),
                actual_resolution=self._actual_resolution,
                target_preview_fps=self.target_preview_fps,
                capture_fps=_compute_fps(self._capture_timestamps, now),
                preview_fps=_compute_fps(self._preview_timestamps, now),
                avg_acquisition_ms=avg_acq_ms,
                last_acquisition_ms=round(self._last_acquisition_ms, 2),
                frame_age_ms=frame_age_ms,
                frames_captured=self._frames_captured,
                failed_reads=self._failed_reads,
                last_error=self._last_error,
            )

    def _capture_loop(self) -> None:
        """Background loop that keeps only the newest captured frame."""
        consecutive_failures = 0
        try:
            while not self._stop_event.is_set():
                cap = self._capture
                if cap is None:
                    break

                t0 = time.monotonic()
                try:
                    ok, frame = cap.read()
                except Exception as exc:
                    ok, frame = False, None
                    read_error = str(exc)
                else:
                    read_error = None
                t1 = time.monotonic()

                if not ok or frame is None:
                    consecutive_failures += 1
                    with self._lock:
                        self._failed_reads += 1
                        self._status = CameraStatus.RETRYING
                        if read_error:
                            self._last_error = read_error

                    if consecutive_failures >= self._max_consecutive_failures:
                        with self._lock:
                            self._status = CameraStatus.DISCONNECTED
                            self._last_error = (
                                f"Camera {self.camera_index} disconnected or failed to deliver "
                                f"frames after {consecutive_failures} consecutive read failures."
                            )
                            self._frame_condition.notify_all()
                        break

                    if self._retry_delay_sec > 0.0:
                        self._stop_event.wait(self._retry_delay_sec)
                    continue

                consecutive_failures = 0
                acq_ms = (t1 - t0) * 1000.0
                height, width = frame.shape[:2]

                with self._lock:
                    self._frames_captured += 1
                    frame_id = self._frames_captured
                    self._actual_resolution = (width, height)
                    self._last_acquisition_ms = acq_ms
                    self._capture_timestamps.append(t1)
                    self._acquisition_times_ms.append(acq_ms)
                    self._latest_packet = FramePacket(
                        frame=frame,
                        frame_id=frame_id,
                        timestamp=t1,
                        width=width,
                        height=height,
                        acquisition_ms=acq_ms,
                    )
                    self._status = CameraStatus.RUNNING
                    self._last_error = None
                    self._frame_condition.notify_all()

                # Avoid spinning at 100% CPU if a non-blocking capture source returns instantly.
                if acq_ms < 1.0:
                    self._stop_event.wait(0.001)
        finally:
            self._release_capture()
            self._unregister_active()

    def _release_capture(self) -> None:
        with self._lock:
            cap = self._capture
            self._capture = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _unregister_active(self) -> None:
        with _ACTIVE_CAMERAS_LOCK:
            if _ACTIVE_CAMERAS.get(self.camera_index) is self:
                del _ACTIVE_CAMERAS[self.camera_index]


def get_camera_pipeline(settings: Settings | None = None) -> CameraPipeline:
    """Return the shared single-instance CameraPipeline for application modules."""
    global _SHARED_PIPELINE
    with _SHARED_PIPELINE_LOCK:
        if _SHARED_PIPELINE is None:
            _SHARED_PIPELINE = CameraPipeline(settings=settings)
        return _SHARED_PIPELINE
