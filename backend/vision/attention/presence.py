"""Camera-based face presence and driver absence duration monitor."""

from collections import deque

from backend.vision.attention.types import (
    AbsenceEvent,
    PresenceMetricsSnapshot,
    PresenceStatus,
)
from backend.vision.landmarks import LandmarkStatus


class DriverPresenceMonitor:
    """Distinguishes valid face tracking, temporary loss, sustained absence, and camera failure."""

    def __init__(
        self,
        *,
        absence_sec: float = 3.0,
        max_gap_sec: float = 0.75,
        window_sec: float = 300.0,
    ) -> None:
        if absence_sec <= 0.0:
            raise ValueError("absence_sec must be > 0.")
        self.absence_sec = absence_sec
        self.max_gap_sec = max_gap_sec
        self.window_sec = window_sec

        self._status = PresenceStatus.TEMPORARY_LOSS
        self._last_no_face_ts: float | None = None
        self._absence_start_ts: float | None = None
        self._absent_counted = False
        self._absence_count = 0
        self._events: deque[AbsenceEvent] = deque()

    def reset(self) -> None:
        """Reset transient absence and episode history."""
        self._status = PresenceStatus.TEMPORARY_LOSS
        self._last_no_face_ts = None
        self._absence_start_ts = None
        self._absent_counted = False
        self._absence_count = 0
        self._events.clear()

    def _close_absence_episode(self, timestamp: float) -> None:
        if self._absent_counted and self._absence_start_ts is not None:
            self._events.append(
                AbsenceEvent(
                    start_timestamp=self._absence_start_ts,
                    end_timestamp=timestamp,
                    duration_sec=round(max(0.0, timestamp - self._absence_start_ts), 3),
                )
            )
        self._last_no_face_ts = None
        self._absence_start_ts = None
        self._absent_counted = False

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._events and self._events[0].end_timestamp < cutoff:
            self._events.popleft()

    def update(
        self,
        *,
        landmark_status: LandmarkStatus | None,
        face_count: int,
        timestamp: float,
        camera_available: bool = True,
    ) -> PresenceMetricsSnapshot:
        """Update driver face-presence state from one observation."""
        self._prune(timestamp)

        if not camera_available:
            self._close_absence_episode(timestamp)
            self._status = PresenceStatus.CAMERA_UNAVAILABLE
            return self._snapshot(face_count=0, camera_available=False, timestamp=timestamp)

        if landmark_status == LandmarkStatus.OK and face_count == 1:
            self._close_absence_episode(timestamp)
            self._status = PresenceStatus.VALID_SINGLE_FACE
            return self._snapshot(face_count=1, camera_available=True, timestamp=timestamp)

        if landmark_status == LandmarkStatus.MULTIPLE_FACES:
            self._close_absence_episode(timestamp)
            self._status = PresenceStatus.MULTIPLE_FACES
            return self._snapshot(face_count=face_count, camera_available=True, timestamp=timestamp)

        if landmark_status == LandmarkStatus.INVALID_LANDMARKS:
            self._close_absence_episode(timestamp)
            self._status = PresenceStatus.INVALID_LANDMARKS
            return self._snapshot(face_count=face_count, camera_available=True, timestamp=timestamp)

        # LandmarkStatus.NO_FACE (or None while camera is healthy)
        if (
            self._absence_start_ts is None
            or self._last_no_face_ts is None
            or (timestamp - self._last_no_face_ts) <= 0.0
            or (timestamp - self._last_no_face_ts) > self.max_gap_sec
        ):
            self._absence_start_ts = timestamp
            self._absent_counted = False

        self._last_no_face_ts = timestamp
        absent_dur = max(0.0, timestamp - self._absence_start_ts)
        if absent_dur >= self.absence_sec:
            self._status = PresenceStatus.DRIVER_ABSENT
            if not self._absent_counted:
                self._absence_count += 1
                self._absent_counted = True
        else:
            self._status = PresenceStatus.TEMPORARY_LOSS

        return self._snapshot(face_count=0, camera_available=True, timestamp=timestamp)

    def _snapshot(
        self,
        *,
        face_count: int,
        camera_available: bool,
        timestamp: float,
    ) -> PresenceMetricsSnapshot:
        current_absence = (
            round(max(0.0, timestamp - self._absence_start_ts), 3)
            if self._absence_start_ts is not None
            else 0.0
        )
        return PresenceMetricsSnapshot(
            status=self._status,
            face_count=face_count,
            camera_available=camera_available,
            current_absence_sec=current_absence,
            absence_count=self._absence_count,
        )
