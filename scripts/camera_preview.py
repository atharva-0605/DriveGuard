"""Standalone live webcam preview for SafeDrive Cockpit 2.0 (Phase 1.2)."""

import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings  # noqa: E402
from backend.vision.camera import (  # noqa: E402
    CameraError,
    CameraStatus,
    get_camera_pipeline,
)

WINDOW_NAME = "SafeDrive Cockpit 2.0 — Camera Preview"


def _get_process_memory_mb() -> float | None:
    """Return current process working set RSS in MB on Windows, or None if unavailable."""
    if sys.platform != "win32":
        return None

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    try:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        get_mem = getattr(k32, "K32GetProcessMemoryInfo", None)
        if get_mem is None:
            get_mem = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        get_mem.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCounters), wintypes.DWORD]
        get_mem.restype = wintypes.BOOL
        if get_mem(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        return None
    return None


def _draw_overlay(frame, metrics) -> None:
    """Render lightweight status and performance overlay onto a copied frame."""
    res_text = (
        f"{metrics.actual_resolution[0]}x{metrics.actual_resolution[1]}"
        if metrics.actual_resolution is not None
        else "Negotiating..."
    )
    lines = [
        f"Status: {metrics.status.value.upper()} | Cam: {metrics.camera_index} | Res: {res_text}",
        (
            f"Capture FPS: {metrics.capture_fps:.1f} | "
            f"Preview FPS: {metrics.preview_fps:.1f}/{metrics.target_preview_fps}"
        ),
        (
            f"Acq: {metrics.avg_acquisition_ms:.1f} ms | "
            f"Age: {metrics.frame_age_ms:.1f} ms"
            if metrics.frame_age_ms is not None
            else f"Acq: {metrics.avg_acquisition_ms:.1f} ms"
        ),
        "Press Q or Esc to exit",
    ]
    cv2.rectangle(frame, (8, 8), (470, 106), (18, 24, 32), -1)
    for idx, text in enumerate(lines):
        y = 30 + idx * 22
        color = (0, 230, 140) if idx == 0 else (235, 240, 245)
        cv2.putText(frame, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)


def run_preview(*, duration_sec: float = 0.0, headless: bool = False) -> int:
    """Run the live camera preview loop and print session metrics on exit."""
    pipeline = get_camera_pipeline(settings)
    frame_interval = 1.0 / float(pipeline.target_preview_fps)
    last_frame_id: int | None = None
    preview_frames = 0
    capture_fps_samples: list[float] = []
    preview_fps_samples: list[float] = []
    acq_ms_samples: list[float] = []
    peak_mem_mb: float | None = None

    try:
        pipeline.start()
    except CameraError as exc:
        print(f"[Camera Error] {exc}", file=sys.stderr)
        return 1

    wall_start = time.monotonic()
    cpu_start = time.process_time()
    next_tick = wall_start

    try:
        if not headless:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            now = time.monotonic()
            if duration_sec > 0.0 and (now - wall_start) >= duration_sec:
                break

            packet = pipeline.wait_for_frame(last_frame_id=last_frame_id, timeout=0.5)
            metrics = pipeline.get_metrics()

            if metrics.status in (CameraStatus.DISCONNECTED, CameraStatus.ERROR):
                print(
                    f"[Camera Stopped] {metrics.last_error or metrics.status.value}",
                    file=sys.stderr,
                )
                break

            if packet is not None:
                last_frame_id = packet.frame_id
                pipeline.record_preview_frame()
                preview_frames += 1
                metrics = pipeline.get_metrics()

                if metrics.capture_fps > 0.0:
                    capture_fps_samples.append(metrics.capture_fps)
                if metrics.preview_fps > 0.0:
                    preview_fps_samples.append(metrics.preview_fps)
                if metrics.avg_acquisition_ms > 0.0:
                    acq_ms_samples.append(metrics.avg_acquisition_ms)

                mem_mb = _get_process_memory_mb()
                if mem_mb is not None:
                    peak_mem_mb = mem_mb if peak_mem_mb is None else max(peak_mem_mb, mem_mb)

                if not headless:
                    display_frame = packet.frame.copy()
                    _draw_overlay(display_frame, metrics)
                    cv2.imshow(WINDOW_NAME, display_frame)

            next_tick += frame_interval
            sleep_sec = next_tick - time.monotonic()
            if sleep_sec < -frame_interval:
                next_tick = time.monotonic()
                sleep_sec = 0.0

            if headless:
                if sleep_sec > 0.0:
                    time.sleep(sleep_sec)
            else:
                wait_ms = max(1, int(sleep_sec * 1000))
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        wall_elapsed = max(1e-6, time.monotonic() - wall_start)
        cpu_elapsed = max(0.0, time.process_time() - cpu_start)
        final_metrics = pipeline.get_metrics()
        pipeline.release()
        if not headless:
            cv2.destroyAllWindows()

    avg_capture_fps = (
        round(sum(capture_fps_samples) / len(capture_fps_samples), 2)
        if capture_fps_samples
        else round(final_metrics.frames_captured / wall_elapsed, 2)
    )
    avg_preview_fps = (
        round(sum(preview_fps_samples) / len(preview_fps_samples), 2)
        if preview_fps_samples
        else round(preview_frames / wall_elapsed, 2)
    )
    avg_acq_ms = (
        round(sum(acq_ms_samples) / len(acq_ms_samples), 2)
        if acq_ms_samples
        else final_metrics.avg_acquisition_ms
    )
    cpu_pct = round((cpu_elapsed / wall_elapsed) * 100.0, 2)

    print("=== SafeDrive Cockpit 2.0 — Camera Session Summary ===")
    print(f"Duration: {wall_elapsed:.2f}s | Status at exit: {final_metrics.status.value}")
    print(f"Actual resolution: {final_metrics.actual_resolution}")
    print(f"Frames captured: {final_metrics.frames_captured} | Preview frames: {preview_frames}")
    print(f"Average capture FPS: {avg_capture_fps:.2f}")
    print(f"Average preview FPS: {avg_preview_fps:.2f} (target: {final_metrics.target_preview_fps})")
    print(f"Average acquisition time: {avg_acq_ms:.2f} ms")
    print(f"Failed reads: {final_metrics.failed_reads}")
    print(f"Process CPU usage (1-core equiv): {cpu_pct:.2f}%")
    if peak_mem_mb is not None:
        print(f"Peak process memory (RSS): {peak_mem_mb:.2f} MB")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SafeDrive Cockpit 2.0 live webcam preview.")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional auto-exit duration in seconds (0 runs until Q or Escape).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run pipeline loop without opening an OpenCV GUI window.",
    )
    args = parser.parse_args()
    return run_preview(duration_sec=args.duration, headless=args.headless)


if __name__ == "__main__":
    raise SystemExit(main())
