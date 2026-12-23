"""Focused unit tests for the Phase 1.2 camera pipeline."""

from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from backend.app.core.config import load_settings
from backend.vision.camera import (
    CameraAlreadyActiveError,
    CameraPipeline,
    CameraStatus,
    CameraUnavailableError,
    FramePacket,
    FrameSampler,
)


class _FakeVideoCapture:
    """In-memory mock of cv2.VideoCapture for deterministic unit tests."""

    def __init__(
        self,
        *,
        opened: bool = True,
        negotiated_width: int = 640,
        negotiated_height: int = 480,
        frames_before_fail: int | None = None,
        read_delay_sec: float = 0.002,
    ) -> None:
        self._opened = opened
        self.negotiated_width = negotiated_width
        self.negotiated_height = negotiated_height
        self.frames_before_fail = frames_before_fail
        self.read_delay_sec = read_delay_sec
        self.set_calls: list[tuple[int, float]] = []
        self.reads = 0
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop_id: int, value: float) -> bool:
        self.set_calls.append((prop_id, value))
        return True

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.negotiated_width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.negotiated_height)
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.read_delay_sec > 0.0:
            time.sleep(self.read_delay_sec)
        if not self._opened or self.released:
            return False, None
        if self.frames_before_fail is not None and self.reads >= self.frames_before_fail:
            return False, None
        self.reads += 1
        frame = np.full((self.negotiated_height, self.negotiated_width, 3), self.reads % 255, dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self.released = True
        self._opened = False


def test_camera_configuration_and_negotiated_resolution(tmp_path: Path) -> None:
    app_settings = load_settings(env_file=tmp_path / ".env", project_root=tmp_path)
    fake_cap = _FakeVideoCapture(negotiated_width=1280, negotiated_height=720)
    pipeline = CameraPipeline(
        settings=app_settings,
        capture_factory=lambda _idx: fake_cap,
    )

    assert pipeline.camera_index == app_settings.camera_index
    assert pipeline.frame_width == app_settings.frame_width
    assert pipeline.frame_height == app_settings.frame_height
    assert pipeline.target_preview_fps == app_settings.target_preview_fps

    with pipeline:
        packet = pipeline.wait_for_frame(timeout=1.0)
        assert packet is not None
        metrics = pipeline.get_metrics()
        assert metrics.requested_resolution == (640, 480)
        assert metrics.actual_resolution == (1280, 720)
        assert packet.width == 1280
        assert packet.height == 720


def test_invalid_camera_parameters_raise() -> None:
    with pytest.raises(ValueError, match="camera_index"):
        CameraPipeline(camera_index=-1)
    with pytest.raises(ValueError, match="frame_width"):
        CameraPipeline(frame_width=0)
    with pytest.raises(ValueError, match="target_preview_fps"):
        CameraPipeline(target_preview_fps=0)


def test_camera_initialization_failure_and_recovery() -> None:
    closed_cap = _FakeVideoCapture(opened=False)
    pipeline = CameraPipeline(camera_index=4, capture_factory=lambda _idx: closed_cap)

    with pytest.raises(CameraUnavailableError, match="camera index 4"):
        pipeline.start()

    assert closed_cap.released is True
    assert pipeline.is_running is False
    metrics = pipeline.get_metrics()
    assert metrics.status == CameraStatus.ERROR
    assert metrics.last_error is not None

    # Active-camera guard must be cleared after failed initialization so reopening works.
    healthy_cap = _FakeVideoCapture(opened=True)
    reopened = CameraPipeline(camera_index=4, capture_factory=lambda _idx: healthy_cap)
    try:
        reopened.start()
        assert reopened.wait_for_frame(timeout=1.0) is not None
    finally:
        reopened.release()


def test_duplicate_camera_instance_is_rejected() -> None:
    cap_one = _FakeVideoCapture(opened=True)
    cap_two = _FakeVideoCapture(opened=True)
    p1 = CameraPipeline(camera_index=2, capture_factory=lambda _idx: cap_one)
    p2 = CameraPipeline(camera_index=2, capture_factory=lambda _idx: cap_two)

    try:
        p1.start()
        with pytest.raises(CameraAlreadyActiveError, match="already active"):
            p2.start()
    finally:
        p1.release()
        p2.release()


def test_disconnection_after_bounded_retries() -> None:
    flaky_cap = _FakeVideoCapture(opened=True, frames_before_fail=2, read_delay_sec=0.001)
    pipeline = CameraPipeline(
        camera_index=5,
        max_consecutive_failures=3,
        retry_delay_sec=0.002,
        capture_factory=lambda _idx: flaky_cap,
    )

    try:
        pipeline.start()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            metrics = pipeline.get_metrics()
            if metrics.status == CameraStatus.DISCONNECTED:
                break
            time.sleep(0.01)

        metrics = pipeline.get_metrics()
        assert metrics.status == CameraStatus.DISCONNECTED
        assert metrics.frames_captured == 2
        assert metrics.failed_reads >= 3
        assert metrics.last_error is not None
        assert flaky_cap.released is True
    finally:
        pipeline.release()


def test_latest_frame_buffer_overwrites_without_queueing() -> None:
    fake_cap = _FakeVideoCapture(opened=True, read_delay_sec=0.002)
    pipeline = CameraPipeline(camera_index=6, capture_factory=lambda _idx: fake_cap)

    try:
        pipeline.start()
        first = pipeline.wait_for_frame(timeout=1.0)
        assert first is not None

        # Simulate slow consumer; pipeline should keep only the newest frame.
        time.sleep(0.04)
        latest_ref = pipeline.get_latest_frame(copy=False)
        latest_copy = pipeline.get_latest_frame(copy=True)
        assert latest_ref is not None and latest_copy is not None
        assert latest_ref.frame_id > first.frame_id
        assert latest_ref.timestamp >= first.timestamp
        assert latest_copy.frame is not latest_ref.frame

        pipeline.record_preview_frame()
        pipeline.record_preview_frame()
        metrics = pipeline.get_metrics()
        assert metrics.frames_captured >= latest_ref.frame_id
        assert metrics.frame_age_ms is not None and metrics.frame_age_ms >= 0.0
    finally:
        pipeline.release()


def test_frame_sampler_stride_and_interval() -> None:
    dummy = np.zeros((10, 10, 3), dtype=np.uint8)
    stride_sampler = FrameSampler(stride=3)
    sampled_ids = [
        fid
        for fid in range(1, 10)
        if stride_sampler.should_sample(
            FramePacket(frame=dummy, frame_id=fid, timestamp=fid * 0.01, width=10, height=10, acquisition_ms=1.0)
        )
    ]
    assert sampled_ids == [1, 4, 7]
    # Duplicate frame_id must not re-sample.
    assert (
        stride_sampler.should_sample(
            FramePacket(frame=dummy, frame_id=9, timestamp=0.09, width=10, height=10, acquisition_ms=1.0)
        )
        is False
    )

    interval_sampler = FrameSampler(min_interval_sec=0.1)
    times = [0.00, 0.04, 0.09, 0.11, 0.15, 0.22]
    picked = [
        idx + 1
        for idx, ts in enumerate(times)
        if interval_sampler.should_sample(
            FramePacket(frame=dummy, frame_id=idx + 1, timestamp=ts, width=10, height=10, acquisition_ms=1.0)
        )
    ]
    assert picked == [1, 4, 6]

    interval_sampler.reset()
    assert (
        interval_sampler.should_sample(
            FramePacket(frame=dummy, frame_id=1, timestamp=0.0, width=10, height=10, acquisition_ms=1.0)
        )
        is True
    )


def test_repeated_start_stop_release_lifecycle() -> None:
    created_caps: list[_FakeVideoCapture] = []

    def factory(_idx: int) -> _FakeVideoCapture:
        cap = _FakeVideoCapture(opened=True, read_delay_sec=0.002)
        created_caps.append(cap)
        return cap

    pipeline = CameraPipeline(camera_index=7, capture_factory=factory)

    for _ in range(3):
        pipeline.start()
        assert pipeline.is_running is True
        packet = pipeline.wait_for_frame(timeout=1.0)
        assert packet is not None
        pipeline.stop()
        assert pipeline.is_running is False
        assert pipeline.get_metrics().status == CameraStatus.STOPPED

    pipeline.release()
    assert pipeline.get_latest_frame() is None
    assert len(created_caps) == 3
    assert all(cap.released for cap in created_caps)
