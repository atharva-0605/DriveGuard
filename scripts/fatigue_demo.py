"""Standalone Phase 3.1 real-time fatigue calibration and monitoring demonstration."""

import argparse
from collections import deque
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings  # noqa: E402
from backend.vision.camera import CameraError, CameraStatus, FrameSampler, get_camera_pipeline  # noqa: E402
from backend.vision.fatigue import (  # noqa: E402
    CalibrationError,
    FatigueAssessment,
    FatigueMonitoringService,
    FatigueState,
    JsonCalibrationStore,
)
from backend.vision.landmarks import FaceLandmarkService, LandmarkError  # noqa: E402

WINDOW_NAME = "SafeDrive Cockpit 2.0 — Fatigue Detection Demo"


def _compute_rate(timestamps: deque[float], now: float, window_sec: float = 2.0) -> float:
    if not timestamps or (now - timestamps[-1]) > 1.5:
        return 0.0
    recent = [ts for ts in timestamps if ts >= (now - window_sec)]
    if len(recent) < 2:
        return 0.0
    elapsed = recent[-1] - recent[0]
    return round((len(recent) - 1) / elapsed, 2) if elapsed > 0.0 else 0.0


def _state_color(state: FatigueState) -> tuple[int, int, int]:
    if state == FatigueState.NORMAL:
        return (0, 225, 120)
    if state == FatigueState.ELEVATED_FATIGUE:
        return (0, 190, 255)
    if state == FatigueState.HIGH_FATIGUE:
        return (0, 70, 255)
    if state == FatigueState.CALIBRATING:
        return (255, 200, 0)
    return (180, 190, 205)


def _draw_overlay(
    frame,
    assessment: FatigueAssessment | None,
    *,
    preview_fps: float,
    infer_fps: float,
) -> None:
    cv2.rectangle(frame, (8, 8), (628, 228), (18, 24, 32), -1)

    if assessment is None:
        lines = [
            ("Waiting for landmark extraction...", (235, 240, 245)),
            (f"Preview FPS: {preview_fps:.1f} | Infer Rate: {infer_fps:.1f} Hz", (235, 240, 245)),
            ("Press Q or Esc to exit", (200, 210, 220)),
        ]
    else:
        tracking_str = "OK" if assessment.tracking_valid else "UNAVAILABLE"
        ear_str = f"{assessment.ear:.3f}" if assessment.ear is not None else "N/A"
        mar_str = f"{assessment.mar:.3f}" if assessment.mar is not None else "N/A"

        if assessment.state == FatigueState.CALIBRATING and assessment.calibration_progress is not None:
            cal = assessment.calibration_progress
            cal_str = (
                f"Calibrating ({cal.valid_duration_sec:.1f}/{cal.target_duration_sec:.0f}s, "
                f"{cal.sample_count}/{cal.target_samples})"
            )
        elif assessment.calibrated:
            cal_str = f"Calibrated ({assessment.driver_id})"
        else:
            cal_str = "Incomplete"

        eye_str = "N/A"
        blink_str = "0 (0.0/min)"
        closure_str = "0.0s"
        if assessment.eye_metrics is not None:
            em = assessment.eye_metrics
            eye_str = em.state.value.upper()
            blink_str = f"{em.blink_count} ({em.blinks_per_min:.1f}/min)"
            closure_str = f"{em.current_closure_duration_sec:.2f}s"

        yawn_str = "0"
        if assessment.yawn_metrics is not None:
            ym = assessment.yawn_metrics
            yawn_str = f"{ym.yawn_count} (window: {ym.yawns_in_window})"

        perclos_str = "N/A"
        if assessment.perclos is not None:
            pc = assessment.perclos
            cov_pct = pc.observation_coverage * 100.0
            tag = "" if pc.sufficient_data else " [Low Coverage]"
            perclos_str = f"{pc.value * 100.0:.1f}% (cov {cov_pct:.0f}%){tag}"

        reason_str = (
            assessment.contributing_reasons[0][:68]
            if assessment.contributing_reasons
            else assessment.message[:68]
        )
        lines = [
            (f"Fatigue State: {assessment.state.value.upper()} | Tracking: {tracking_str}", _state_color(assessment.state)),
            (f"Calibration: {cal_str}", (235, 240, 245)),
            (f"EAR: {ear_str} | MAR: {mar_str} | Eye State: {eye_str}", (235, 240, 245)),
            (f"Blinks: {blink_str} | Closure Dur: {closure_str} | Yawns: {yawn_str}", (235, 240, 245)),
            (f"PERCLOS (60s): {perclos_str}", (235, 240, 245)),
            (f"Reason: {reason_str}", (210, 225, 240)),
            (
                f"Preview: {preview_fps:.1f} FPS | Infer: {infer_fps:.1f} Hz ({assessment.inference_ms:.1f} ms)",
                (200, 215, 230),
            ),
            ("Hotkeys: R = Recalibrate | Q / Esc = Exit (Stationary prototype only)", (180, 195, 210)),
        ]

    for idx, (text, color) in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (16, 30 + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            1,
            cv2.LINE_AA,
        )


def run_fatigue_session(
    *,
    driver_id: str,
    calibrate_only: bool,
    recalibrate: bool,
    duration_sec: float,
    headless: bool,
) -> int:
    settings.ensure_directories()
    try:
        landmark_service = FaceLandmarkService(settings=settings)
        store = JsonCalibrationStore(settings.calibration_dir)
        fatigue_service = FatigueMonitoringService(
            landmark_service,
            calibration_store=store,
            driver_id=driver_id,
            settings=settings,
        )
    except (LandmarkError, CalibrationError, ValueError) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1

    if recalibrate or calibrate_only or not fatigue_service.is_calibrated:
        print(
            f"Starting guided stationary calibration for '{driver_id}' "
            f"({settings.fatigue_calibration_duration_sec:.0f}s). "
            "Look naturally toward the camera."
        )
        fatigue_service.start_calibration(driver_id)
    else:
        prof = fatigue_service.calibration_profile
        assert prof is not None
        print(
            f"Loaded calibration for '{driver_id}': EAR={prof.baseline_ear:.3f} "
            f"(close<{prof.ear_close_threshold:.3f}), MAR={prof.baseline_mar:.3f} "
            f"(yawn>{prof.mar_yawn_threshold:.3f})."
        )

    pipeline = get_camera_pipeline(settings)
    sampler = FrameSampler(min_interval_sec=1.0 / settings.fatigue_target_fps)
    infer_timestamps: deque[float] = deque(maxlen=60)
    infer_latencies_ms: list[float] = []
    infer_rates: list[float] = []
    preview_rates: list[float] = []
    last_assessment: FatigueAssessment | None = None
    last_frame_id: int | None = None
    frame_interval = 1.0 / float(pipeline.target_preview_fps)

    try:
        pipeline.start()
    except CameraError as exc:
        landmark_service.close()
        print(f"[Camera Error] {exc}", file=sys.stderr)
        return 1

    wall_start = time.monotonic()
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
                print(f"[Camera Stopped] {metrics.last_error}", file=sys.stderr)
                break

            if packet is not None:
                last_frame_id = packet.frame_id
                pipeline.record_preview_frame()

                if sampler.should_sample(packet):
                    last_assessment = fatigue_service.process_frame(
                        packet.frame,
                        timestamp=packet.timestamp,
                    )
                    infer_timestamps.append(time.monotonic())
                    infer_latencies_ms.append(last_assessment.inference_ms)
                    if (
                        last_assessment.calibration_progress is not None
                        and last_assessment.calibration_progress.failed
                    ):
                        print(f"[Calibration Failed] {last_assessment.message}", file=sys.stderr)
                        if calibrate_only:
                            break
                        fatigue_service.start_calibration(driver_id)
                    elif (
                        calibrate_only
                        and last_assessment.calibration_progress is not None
                        and last_assessment.calibration_progress.completed
                    ):
                        print(last_assessment.message)
                        break

                now = time.monotonic()
                metrics = pipeline.get_metrics()
                infer_fps = _compute_rate(infer_timestamps, now)
                if metrics.preview_fps > 0.0:
                    preview_rates.append(metrics.preview_fps)
                if infer_fps > 0.0:
                    infer_rates.append(infer_fps)

                if not headless:
                    display_frame = packet.frame.copy()
                    _draw_overlay(
                        display_frame,
                        last_assessment,
                        preview_fps=metrics.preview_fps,
                        infer_fps=infer_fps,
                    )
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
                key = cv2.waitKey(max(1, int(sleep_sec * 1000))) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("r"), ord("R")):
                    fatigue_service.start_calibration(driver_id)
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        wall_elapsed = max(1e-6, time.monotonic() - wall_start)
        pipeline.release()
        landmark_service.close()
        if not headless:
            cv2.destroyAllWindows()

    avg_preview = round(sum(preview_rates) / len(preview_rates), 2) if preview_rates else 0.0
    avg_infer_fps = (
        round(sum(infer_rates) / len(infer_rates), 2)
        if infer_rates
        else round(len(infer_latencies_ms) / wall_elapsed, 2)
    )
    avg_latency = (
        round(sum(infer_latencies_ms) / len(infer_latencies_ms), 2) if infer_latencies_ms else 0.0
    )
    print("=== SafeDrive Cockpit 2.0 — Fatigue Monitoring Summary ===")
    print(f"Duration: {wall_elapsed:.2f}s | Evaluations: {len(infer_latencies_ms)}")
    print(f"Average preview FPS: {avg_preview:.2f}")
    print(f"Average inference update rate: {avg_infer_fps:.2f} Hz")
    print(f"Average landmark/fatigue latency: {avg_latency:.2f} ms")
    if last_assessment is not None:
        print(
            f"Last state: {last_assessment.state.value} | "
            f"calibrated={last_assessment.calibrated} | tracking={last_assessment.tracking_valid}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SafeDrive Cockpit 2.0 Phase 3.1 Fatigue Demo")
    subparsers = parser.add_subparsers(dest="command", required=True)

    cal_parser = subparsers.add_parser("calibrate", help="Run guided stationary calibration.")
    cal_parser.add_argument("--driver-id", default="default", help="Driver ID for calibration.")
    cal_parser.add_argument("--duration", type=float, default=0.0, help="Optional timeout (sec).")
    cal_parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI.")

    mon_parser = subparsers.add_parser("monitor", help="Run real-time fatigue monitoring.")
    mon_parser.add_argument("--driver-id", default="default", help="Driver ID to load/calibrate.")
    mon_parser.add_argument("--recalibrate", action="store_true", help="Force recalibration before monitoring.")
    mon_parser.add_argument("--duration", type=float, default=0.0, help="Optional auto-exit duration (sec).")
    mon_parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI.")

    args = parser.parse_args()
    if args.command == "calibrate":
        return run_fatigue_session(
            driver_id=args.driver_id,
            calibrate_only=True,
            recalibrate=True,
            duration_sec=args.duration,
            headless=args.headless,
        )
    if args.command == "monitor":
        return run_fatigue_session(
            driver_id=args.driver_id,
            calibrate_only=False,
            recalibrate=args.recalibrate,
            duration_sec=args.duration,
            headless=args.headless,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
