"""Non-blocking prioritized audible notification service with replaceable backend."""

from dataclasses import dataclass
import threading
import time
from typing import Protocol

from backend.safety.alerts.types import (
    SEVERITY_RANK,
    AlertCategory,
    AlertSeverity,
    AudioNotificationEvent,
)


class AudioBackend(Protocol):
    """Replaceable low-level audio playback backend."""

    def is_available(self) -> bool:
        """Return whether an audible output backend can play notifications."""
        ...

    def play_tone_sequence(self, tones: tuple[tuple[int, int], ...]) -> bool:
        """Play one or more (frequency_hz, duration_ms) tones synchronously."""
        ...


class WinsoundAudioBackend:
    """Lightweight Windows stdlib winsound backend with graceful device error handling."""

    def __init__(self) -> None:
        self._cancel_event = threading.Event()
        try:
            import winsound  # type: ignore import-not-found
        except ImportError:
            self._winsound = None
        else:
            self._winsound = winsound

    def is_available(self) -> bool:
        return self._winsound is not None

    def cancel(self) -> None:
        """Signal any multi-tone sequence to stop between tones cleanly."""
        self._cancel_event.set()

    def play_tone_sequence(self, tones: tuple[tuple[int, int], ...]) -> bool:
        if self._winsound is None:
            return False
        self._cancel_event.clear()
        try:
            for idx, (freq_hz, duration_ms) in enumerate(tones):
                if self._cancel_event.is_set():
                    return False
                clamped_freq = max(37, min(32767, int(freq_hz)))
                clamped_ms = max(20, min(1000, int(duration_ms)))
                self._winsound.Beep(clamped_freq, clamped_ms)
                if idx + 1 < len(tones):
                    if self._cancel_event.wait(0.045):
                        return False
            return True
        except RuntimeError:
            return False


class NullAudioBackend:
    """Silent audio backend used when audio hardware is unavailable or mocked."""

    def is_available(self) -> bool:
        return False

    def play_tone_sequence(self, tones: tuple[tuple[int, int], ...]) -> bool:
        return False


_AUDIO_PATTERNS: dict[str, tuple[tuple[int, int], ...]] = {
    "warning": ((660, 120),),
    "high": ((880, 150), (880, 150)),
    "critical": ((1046, 170), (1318, 170), (1046, 190)),
    "integrity": ((523, 95), (440, 110)),
}


@dataclass(slots=True)
class _QueuedAudioItem:
    timestamp: float
    severity: AlertSeverity
    category: AlertCategory
    alert_id: str
    pattern_name: str
    tones: tuple[tuple[int, int], ...]

    @property
    def priority(self) -> int:
        return SEVERITY_RANK[self.severity]


class AudioAlertService:
    """Bounded, prioritized, non-blocking audio notification worker."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        muted: bool = False,
        max_queue_size: int = 4,
        backend: AudioBackend | None = None,
        start_worker: bool = True,
    ) -> None:
        self._enabled = enabled
        self._muted = muted
        self._max_queue_size = max(1, int(max_queue_size))
        self._backend: AudioBackend = backend or WinsoundAudioBackend()
        self._cond = threading.Condition()
        self._queue: list[_QueuedAudioItem] = []
        self._running = False
        self._stop_requested = False
        self._worker: threading.Thread | None = None
        self._played_count = 0
        self._dropped_count = 0
        self._last_event: AudioNotificationEvent | None = None
        self._buzzer_active = False
        self._buzzer_pattern: str | None = None
        self._buzzer_category: AlertCategory | None = None
        self._buzzer_severity: AlertSeverity | None = None

        if start_worker and self._enabled and not self._muted and self._backend.is_available():
            self.start()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def muted(self) -> bool:
        return self._muted

    @property
    def available(self) -> bool:
        return self._backend.is_available()

    @property
    def played_count(self) -> int:
        with self._cond:
            return self._played_count

    @property
    def dropped_count(self) -> int:
        with self._cond:
            return self._dropped_count

    @property
    def last_event(self) -> AudioNotificationEvent | None:
        with self._cond:
            return self._last_event

    @property
    def is_running(self) -> bool:
        with self._cond:
            return self._running and self._worker is not None and self._worker.is_alive()

    @property
    def buzzer_active(self) -> bool:
        with self._cond:
            return self._buzzer_active and self._enabled and not self._muted and self._backend.is_available()

    @property
    def buzzer_pattern(self) -> str | None:
        with self._cond:
            return self._buzzer_pattern if self._buzzer_active else None

    @property
    def buzzer_category(self) -> AlertCategory | None:
        with self._cond:
            return self._buzzer_category if self._buzzer_active else None

    def set_muted(self, muted: bool) -> None:
        """Toggle mute at runtime without recreating the worker."""
        with self._cond:
            self._muted = muted
            if muted:
                self._queue.clear()
                self._buzzer_active = False
                self._buzzer_pattern = None
                self._buzzer_category = None
                self._buzzer_severity = None
                cancel_fn = getattr(self._backend, "cancel", None)
                if callable(cancel_fn):
                    cancel_fn()
            self._cond.notify_all()

    def activate_buzzer(
        self,
        *,
        severity: AlertSeverity,
        category: AlertCategory,
        is_integrity_alert: bool = False,
    ) -> bool:
        """Mark the dynamic buzzer state active for an ongoing audible alert."""
        pattern_name = self._select_pattern_name(severity, is_integrity_alert)
        with self._cond:
            if not self._enabled or self._muted or not self._backend.is_available():
                self._buzzer_active = False
                self._buzzer_pattern = None
                self._buzzer_category = None
                self._buzzer_severity = None
                return False
            self._buzzer_active = True
            self._buzzer_pattern = pattern_name
            self._buzzer_category = category
            self._buzzer_severity = severity
            return True

    def stop_buzzer(self, *, reason: str = "Confirmed recovery") -> bool:
        """Immediately deactivate the dynamic buzzer and drop pending queued tones."""
        with self._cond:
            was_active = self._buzzer_active or bool(self._queue)
            self._buzzer_active = False
            self._buzzer_pattern = None
            self._buzzer_category = None
            self._buzzer_severity = None
            self._queue.clear()
            cancel_fn = getattr(self._backend, "cancel", None)
            if callable(cancel_fn):
                cancel_fn()
            self._cond.notify_all()
            return was_active

    def start(self) -> None:
        """Start the dedicated background audio worker if enabled and not running."""
        with self._cond:
            if self._running and self._worker is not None and self._worker.is_alive():
                return
            self._stop_requested = False
            self._running = True
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="SafeDriveAudioAlertWorker",
                daemon=True,
            )
            self._worker.start()

    def clear_pending(self) -> None:
        """Discard any pending queued tones without stopping the worker."""
        with self._cond:
            self._queue.clear()

    def stop(self, timeout_sec: float = 1.5) -> None:
        """Stop the background audio worker cleanly and clear queued notifications."""
        worker: threading.Thread | None = None
        with self._cond:
            self._stop_requested = True
            self._buzzer_active = False
            self._buzzer_pattern = None
            self._buzzer_category = None
            self._buzzer_severity = None
            self._queue.clear()
            cancel_fn = getattr(self._backend, "cancel", None)
            if callable(cancel_fn):
                cancel_fn()
            self._cond.notify_all()
            worker = self._worker

        if worker is not None and worker.is_alive():
            worker.join(timeout=max(0.1, timeout_sec))

        with self._cond:
            self._running = False
            if self._worker is worker and (worker is None or not worker.is_alive()):
                self._worker = None

    def enqueue(
        self,
        *,
        severity: AlertSeverity,
        category: AlertCategory,
        alert_id: str,
        timestamp: float,
        is_integrity_alert: bool = False,
    ) -> AudioNotificationEvent:
        """Schedule an audible cue non-blockingly according to severity priority."""
        pattern_name = self._select_pattern_name(severity, is_integrity_alert)
        tones = _AUDIO_PATTERNS[pattern_name]

        if not self._enabled:
            ev = AudioNotificationEvent(
                timestamp=timestamp,
                severity=severity,
                category=category,
                alert_id=alert_id,
                pattern_name=pattern_name,
                queued=False,
                played=False,
                reason="Audio alerts disabled by configuration",
            )
            with self._cond:
                self._last_event = ev
            return ev

        if self._muted:
            ev = AudioNotificationEvent(
                timestamp=timestamp,
                severity=severity,
                category=category,
                alert_id=alert_id,
                pattern_name=pattern_name,
                queued=False,
                played=False,
                reason="Audio alerts muted",
            )
            with self._cond:
                self._last_event = ev
            return ev

        if not self._backend.is_available():
            ev = AudioNotificationEvent(
                timestamp=timestamp,
                severity=severity,
                category=category,
                alert_id=alert_id,
                pattern_name=pattern_name,
                queued=False,
                played=False,
                reason="Audio output backend unavailable",
            )
            with self._cond:
                self._last_event = ev
            return ev

        if not self.is_running:
            self.start()

        item = _QueuedAudioItem(
            timestamp=timestamp,
            severity=severity,
            category=category,
            alert_id=alert_id,
            pattern_name=pattern_name,
            tones=tones,
        )

        queued = True
        reason = f"Queued {pattern_name} audio pattern"

        with self._cond:
            if severity == AlertSeverity.CRITICAL:
                # Discard obsolete lower-priority queued items so urgent audio plays immediately next.
                kept = [q for q in self._queue if q.priority >= item.priority]
                dropped = len(self._queue) - len(kept)
                self._dropped_count += dropped
                self._queue = kept

            # Replace pending duplicate cue for the same category to avoid stacked chimes.
            deduped = [q for q in self._queue if q.category != category]
            if len(deduped) < len(self._queue):
                self._dropped_count += len(self._queue) - len(deduped)
                self._queue = deduped

            if len(self._queue) >= self._max_queue_size:
                # Drop lowest-priority / oldest item if new item has >= priority.
                lowest_idx = min(
                    range(len(self._queue)),
                    key=lambda idx: (self._queue[idx].priority, self._queue[idx].timestamp),
                )
                if item.priority >= self._queue[lowest_idx].priority:
                    self._queue.pop(lowest_idx)
                    self._dropped_count += 1
                else:
                    queued = False
                    self._dropped_count += 1
                    reason = "Discarded lower-priority audio cue due to full queue"

            if queued:
                self._queue.append(item)
                self._cond.notify_all()

            ev = AudioNotificationEvent(
                timestamp=timestamp,
                severity=severity,
                category=category,
                alert_id=alert_id,
                pattern_name=pattern_name,
                queued=queued,
                played=False,
                reason=reason,
            )
            self._last_event = ev
            return ev

    def _select_pattern_name(self, severity: AlertSeverity, is_integrity_alert: bool) -> str:
        if is_integrity_alert:
            return "integrity"
        if severity == AlertSeverity.CRITICAL:
            return "critical"
        if severity == AlertSeverity.HIGH:
            return "high"
        return "warning"

    def _worker_loop(self) -> None:
        while True:
            item: _QueuedAudioItem | None = None
            with self._cond:
                while not self._stop_requested and not self._queue:
                    self._cond.wait(timeout=0.5)
                if self._stop_requested:
                    break
                if self._queue:
                    best_idx = max(
                        range(len(self._queue)),
                        key=lambda idx: (self._queue[idx].priority, self._queue[idx].timestamp),
                    )
                    item = self._queue.pop(best_idx)

            if item is None:
                continue

            if self._muted or not self._enabled:
                continue

            played = False
            try:
                played = self._backend.play_tone_sequence(item.tones)
            except Exception:
                played = False

            with self._cond:
                if played:
                    self._played_count += 1
                self._last_event = AudioNotificationEvent(
                    timestamp=item.timestamp,
                    severity=item.severity,
                    category=item.category,
                    alert_id=item.alert_id,
                    pattern_name=item.pattern_name,
                    queued=True,
                    played=played,
                    reason="Audio cue played" if played else "Audio backend playback failed",
                )
