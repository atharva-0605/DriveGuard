"""60-second CPU runtime, latency, CPU%, and RAM benchmark on real DriveGuard pipelines."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time
import winreg

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.config import load_settings
from backend.safety.alerts import AlertConfig, IntelligentSafetyAlertService
from backend.vision.attention import CombinedDriverMonitoringService, JsonAttentionCalibrationStore
from backend.vision.attention.types import AttentionCalibrationProfile
from backend.vision.fatigue import JsonCalibrationStore
from backend.vision.fatigue.types import DriverCalibrationProfile
from backend.vision.landmarks import FaceLandmarkService
from backend.vision.object_detection import YoloOnnxDetector

ATT_DIR = ROOT_DIR / "evaluation" / "data" / "att_faces"
COCO_IMG_DIR = ROOT_DIR / "evaluation" / "data" / "coco128" / "images" / "train2017"


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("sullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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


class _FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", wintypes.DWORD),
        ("dwHighDateTime", wintypes.DWORD),
    ]


class _SilentAudioBackend:
    def is_available(self) -> bool:
        return True

    def play_tone_sequence(self, tones: tuple[tuple[int, int], ...]) -> bool:
        return True


def collect_hardware_specs() -> dict[str, object]:
    """Query actual host CPU, logical core count, RAM, OS, and Python runtime."""
    cpu_name = platform.processor() or "Unknown CPU"
    try:
        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        cpu_name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        winreg.CloseKey(key)
    except OSError:
        pass

    mem = _MEMORYSTATUSEX(dwLength=ctypes.sizeof(_MEMORYSTATUSEX))
    total_ram_gb = None
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
        total_ram_gb = round(mem.ullTotalPhys / (1024**3), 2)

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "cpu_model": cpu_name,
        "logical_cores": os.cpu_count() or 1,
        "total_ram_gb": total_ram_gb,
        "opencv_version": cv2.__version__,
    }


_K32 = ctypes.WinDLL("kernel32", use_last_error=True)
_K32.GetCurrentProcess.restype = wintypes.HANDLE
_K32.K32GetProcessMemoryInfo.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
    wintypes.DWORD,
]
_K32.K32GetProcessMemoryInfo.restype = wintypes.BOOL


def _process_times_sec() -> float:
    return time.process_time()


def _process_memory_mb() -> tuple[float, float]:
    handle = _K32.GetCurrentProcess()
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    if _K32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
        return (
            round(pmc.WorkingSetSize / (1024 * 1024), 2),
            round(pmc.PeakWorkingSetSize / (1024 * 1024), 2),
        )
    return 0.0, 0.0


def _build_640x480_face_frames(limit: int = 40) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for subj in sorted([p for p in ATT_DIR.iterdir() if p.is_dir()], key=lambda p: p.name)[:10]:
        for img_path in sorted(subj.glob("*.pgm"), key=lambda p: int(p.stem))[:4]:
            gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            scaled = cv2.resize(bgr, (276, 336), interpolation=cv2.INTER_CUBIC)
            canvas = np.full((480, 640, 3), 72, dtype=np.uint8)
            canvas[72:408, 182:458] = scaled
            frames.append(canvas)
            if len(frames) >= limit:
                return frames
    return frames


def _build_yolo_frames(limit: int = 24) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    for p in sorted(COCO_IMG_DIR.glob("*.jpg"))[:limit]:
        img = cv2.imread(str(p))
        if img is not None:
            frames.append(cv2.resize(img, (640, 480)))
    return frames


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 3),
        "median": round(statistics.median(values), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "max": round(max(values), 3),
    }


def run_benchmark(duration_sec: float = 60.0) -> dict[str, object]:
    """Run sustained CPU monitoring benchmark measuring FPS, latencies, CPU%, and RAM."""
    hw = collect_hardware_specs()
    logical_cores = int(hw["logical_cores"])
    settings = load_settings()

    face_frames = _build_640x480_face_frames(limit=40)
    yolo_frames = _build_yolo_frames(limit=24)
    if not face_frames or not yolo_frames:
        raise RuntimeError("Evaluation image pools not available; run download_eval_data.py first.")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        fat_store = JsonCalibrationStore(tmp_path / "fat")
        att_store = JsonAttentionCalibrationStore(tmp_path / "att")
        fat_store.save(
            DriverCalibrationProfile(
                driver_id="driver_bench",
                baseline_ear=0.30,
                baseline_mar=0.08,
                ear_std=0.01,
                mar_std=0.02,
                ear_close_threshold=0.22,
                ear_open_threshold=0.25,
                mar_yawn_threshold=0.42,
                mar_yawn_release_threshold=0.32,
                sample_count=50,
                valid_duration_sec=10.0,
                calibrated_at=datetime.now(timezone.utc).isoformat(),
            )
        )
        att_store.save(
            AttentionCalibrationProfile(
                driver_id="driver_bench",
                baseline_yaw=0.0,
                baseline_pitch=0.0,
                baseline_roll=0.0,
                yaw_std=0.01,
                pitch_std=0.01,
                roll_std=0.5,
                sample_count=40,
                valid_duration_sec=7.0,
                calibrated_at=datetime.now(timezone.utc).isoformat(),
            )
        )

        landmarker = FaceLandmarkService(settings=settings)
        yolo = YoloOnnxDetector(settings=settings)
        alert_svc = IntelligentSafetyAlertService(
            config=AlertConfig.from_settings(settings, mute_alerts=True),
            audio_backend=_SilentAudioBackend(),
            start_audio_worker=False,
        )
        combined = CombinedDriverMonitoringService(
            landmarker,
            driver_id="driver_bench",
            settings=settings,
            fatigue_calibration_store=fat_store,
            attention_calibration_store=att_store,
            enable_activity_monitoring=True,
            enable_risk_engine=True,
            alert_service=alert_svc,
            enable_safety_alerts=True,
        )
        combined.reset_session("driver_bench", session_id="sess_bench_60s")

        try:
            # Warmup both ONNX/TFLite pipelines before timing
            warm_det = yolo.detect(yolo_frames[0], frame_id=0, timestamp=0.0)
            warm_ext = landmarker.extract(face_frames[0], timestamp=0.0)
            combined.process_landmarks(warm_ext, object_detection=warm_det, timestamp=0.0)

            ram_baseline_mb, _ = _process_memory_mb()
            combined_lat_ms: list[float] = []
            landmark_lat_ms: list[float] = []
            yolo_lat_ms: list[float] = []
            risk_lat_ms: list[float] = []
            alert_lat_ms: list[float] = []
            e2e_lat_ms: list[float] = []

            preview_interval = 1.0 / float(settings.target_preview_fps)
            combined_interval = 1.0 / float(settings.fatigue_target_fps)
            yolo_interval = 1.0 / float(settings.object_detection_target_fps)

            t_start = time.monotonic()
            next_frame_ts = t_start
            next_combined_ts = t_start
            next_yolo_ts = t_start
            next_sample_ts = t_start + 1.0

            sec_prev_wall = t_start
            sec_prev_cpu = _process_times_sec()
            sec_frames = 0
            sec_combined = 0
            sec_yolo = 0

            total_frames = 0
            total_combined = 0
            total_yolo = 0
            latest_yolo = warm_det
            per_second_series: list[dict[str, float | int]] = []

            while True:
                now = time.monotonic()
                if (now - t_start) >= duration_sec:
                    break

                frame_idx = total_frames
                total_frames += 1
                sec_frames += 1

                ran_any = False
                t_e2e_start = time.perf_counter()

                if now >= next_yolo_ts:
                    y_frame = yolo_frames[total_yolo % len(yolo_frames)]
                    latest_yolo = yolo.detect(y_frame, frame_id=frame_idx + 1, timestamp=now)
                    yolo_lat_ms.append(latest_yolo.inference_ms)
                    total_yolo += 1
                    sec_yolo += 1
                    next_yolo_ts += yolo_interval
                    if next_yolo_ts < now:
                        next_yolo_ts = now + yolo_interval
                    ran_any = True

                if now >= next_combined_ts:
                    f_frame = face_frames[total_combined % len(face_frames)]
                    t_c0 = time.perf_counter()
                    extraction = landmarker.extract(f_frame, timestamp=now)
                    res = combined.process_landmarks(
                        extraction,
                        object_detection=latest_yolo,
                        timestamp=now,
                    )
                    combined_lat_ms.append((time.perf_counter() - t_c0) * 1000.0)
                    landmark_lat_ms.append(res.fatigue.inference_ms)
                    if res.risk is not None:
                        risk_lat_ms.append(res.risk.inference_ms)
                    if res.alerts is not None:
                        alert_lat_ms.append(res.alerts.inference_ms)
                    total_combined += 1
                    sec_combined += 1
                    next_combined_ts += combined_interval
                    if next_combined_ts < now:
                        next_combined_ts = now + combined_interval
                    ran_any = True

                if ran_any:
                    e2e_lat_ms.append((time.perf_counter() - t_e2e_start) * 1000.0)

                if now >= next_sample_ts:
                    wall_dt = max(1e-6, now - sec_prev_wall)
                    cpu_now = _process_times_sec()
                    cpu_dt = max(0.0, cpu_now - sec_prev_cpu)
                    cpu_total_pct = min(100.0, (cpu_dt / (wall_dt * logical_cores)) * 100.0)
                    cpu_single_core_pct = (cpu_dt / wall_dt) * 100.0
                    rss_mb, _ = _process_memory_mb()
                    per_second_series.append(
                        {
                            "second": len(per_second_series) + 1,
                            "preview_fps": round(sec_frames / wall_dt, 2),
                            "combined_hz": round(sec_combined / wall_dt, 2),
                            "yolo_hz": round(sec_yolo / wall_dt, 2),
                            "cpu_total_pct": round(cpu_total_pct, 2),
                            "cpu_single_core_pct": round(cpu_single_core_pct, 2),
                            "ram_rss_mb": rss_mb,
                        }
                    )
                    sec_prev_wall = now
                    sec_prev_cpu = cpu_now
                    sec_frames = 0
                    sec_combined = 0
                    sec_yolo = 0
                    next_sample_ts += 1.0

                next_frame_ts += preview_interval
                sleep_dur = next_frame_ts - time.monotonic()
                if sleep_dur > 0.001:
                    time.sleep(sleep_dur)

            elapsed_sec = time.monotonic() - t_start
            ram_end_mb, ram_peak_mb = _process_memory_mb()

            # Short 3.0s unthrottled combined-pipeline throughput probe (CPU ceiling)
            unthrottled_count = 0
            t_u0 = time.monotonic()
            while (time.monotonic() - t_u0) < 3.0:
                f_frame = face_frames[unthrottled_count % len(face_frames)]
                now_u = time.monotonic()
                ext_u = landmarker.extract(f_frame, timestamp=now_u)
                combined.process_landmarks(
                    ext_u,
                    object_detection=latest_yolo,
                    timestamp=now_u,
                )
                unthrottled_count += 1
            unthrottled_sec = max(1e-6, time.monotonic() - t_u0)
            max_combined_fps = round(unthrottled_count / unthrottled_sec, 2)
        finally:
            combined.close()
            landmarker.close()

    cpu_vals = [float(s["cpu_total_pct"]) for s in per_second_series]
    ram_vals = [float(s["ram_rss_mb"]) for s in per_second_series]

    return {
        "hardware": hw,
        "duration_sec": round(elapsed_sec, 2),
        "target_rates": {
            "preview_fps": settings.target_preview_fps,
            "combined_facial_hz": settings.fatigue_target_fps,
            "yolo_hz": settings.object_detection_target_fps,
            "yolo_input_size": settings.object_detection_input_size,
        },
        "achieved_rates": {
            "avg_loop_fps": round(total_frames / max(1e-6, elapsed_sec), 2),
            "avg_combined_hz": round(total_combined / max(1e-6, elapsed_sec), 2),
            "avg_yolo_hz": round(total_yolo / max(1e-6, elapsed_sec), 2),
            "unthrottled_combined_max_fps": max_combined_fps,
            "total_frames": total_frames,
            "total_combined_evaluations": total_combined,
            "total_yolo_evaluations": total_yolo,
        },
        "latencies_ms": {
            "mediapipe_landmarks": _summary(landmark_lat_ms),
            "combined_facial_pipeline": _summary(combined_lat_ms),
            "yolo11n_onnx": _summary(yolo_lat_ms),
            "risk_engine": _summary(risk_lat_ms),
            "alert_engine": _summary(alert_lat_ms),
            "end_to_end_tick": _summary(e2e_lat_ms),
        },
        "resource_utilization": {
            "cpu_total_pct_mean": round(statistics.mean(cpu_vals), 2) if cpu_vals else None,
            "cpu_total_pct_p95": round(float(np.percentile(cpu_vals, 95)), 2) if cpu_vals else None,
            "cpu_total_pct_max": round(max(cpu_vals), 2) if cpu_vals else None,
            "ram_baseline_mb": ram_baseline_mb,
            "ram_mean_mb": round(statistics.mean(ram_vals), 2) if ram_vals else ram_end_mb,
            "ram_end_mb": ram_end_mb,
            "ram_peak_mb": ram_peak_mb,
        },
        "per_second_series": per_second_series,
    }


if __name__ == "__main__":
    out = run_benchmark(duration_sec=60.0)
    print(json.dumps({k: v for k, v in out.items() if k != "per_second_series"}, indent=2))
