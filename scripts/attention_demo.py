"""Standalone Phase 3.2 attention calibration and monitoring demonstration."""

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
from backend.vision.attention import (  # noqa: E402
    AttentionAssessment,
    AttentionCalibrationError,
    AttentionMonitoringService,
    AttentionState,
    JsonAttentionCalibrationStore,
)
from backend.vision.camera import CameraError, CameraStatus, FrameSampler, get_camera_pipeline  # noqa: E402
from backend.vision.landmarks import FaceLandmarkService, LandmarkError  # noqa: E402

WINDOW_NAME = "SafeDrive Cockpit 2.0 — Attention Monitoring Demo"


def _compute_rate(timestamps: deque[float], now: float, window_sec: float = 2.0) -> float:
    if not timestamps or (now - timestamps[-1]) > 1.5:
        return 0.0
    recent = [ts for ts in timestamps if ts >= (now - window_sec)]
    if len(recent) < 2:
        return 0.0
    elapsed = recent[-1] - recent[0]
    return round((len(recent) - 1) / elapsed, 2) if elapsed > 0.0 else 0.0


def _state_color(state: AttentionState) -> tuple[int, int, int]:
    if state == AttentionState.ATTENTIVE:
        return (0, 225, 120)
    if state == AttentionState.LOOKING_AWAY:
        return (0, 195, 255)
    if state in (
        AttentionState.SUSTAINED_LOOKING_AWAY,
        AttentionState.REPEATED_HEAD_NODDING,
        AttentionState.DRIVER_ABSENT,
    ):
        return (0, 75, 255)
    if state == AttentionState.CALIBRATING:
        return (255, 200, 0)
    return (180, 190, 205)


def _draw_overlay(
    frame,
    assessment: AttentionAssessment | None,
    *,
    preview_fps: float,
    infer_fps: float,
    mirrored: bool,
) -> None:
    cv2.rectangle(frame, (8, 8), (628, 224), (18, 24, 32), -1)

    if assessment is None:
        lines = [
            ("Waiting for landmark extraction...", (235, 240, 245)),
            (f"Preview FPS: {preview_fps:.1f} | Infer Rate: {infer_fps:.1f} Hz", (235, 240, 245)),
            ("Press Q or Esc to exit", (200, 210, 220)),
        ]
    else:
        tracking_str = "OK" if assessment.tracking_valid else "UNAVAILABLE"
        cal_str = (
            f"Calibrating ({assessment.calibration_progress.valid_duration_sec:.1f}/"
            f"{assessment.calibration_progress.target_duration_sec:.0f}s)"
            if assessment.state == AttentionState.CALIBRATING and assessment.calibration_progress
            else (f"Calibrated ({assessment.driver_id})" if assessment.calibrated else "Incomplete")
        )
        pose_str = "N/A"
        if assessment.relative_orientation is not None:
            p = assessment.relative_orientation
            pose_str = f"yaw={p.yaw:+.3f} pitch={p.pitch:+.3f} roll={p.roll:+.1f}deg"

        away_dur = (
            f"{assessment.directional_metrics.current_looking_away_sec:.2f}s "
            f"(events: {assessment.directional_metrics.looking_away_count})"
            if assessment.directional_metrics is not None
            else "0.00s"
        )
        nod_str = (
            f"{assessment.nod_metrics.nod_count} (window: {assessment.nod_metrics.nods_in_window})"
            if assessment.nod_metrics is not None
            else "0"
        )
        abs_str = (
            f"{assessment.presence_metrics.current_absence_sec:.2f}s "
            f"({assessment.presence_metrics.status.value})"
            if assessment.presence_metrics is not None
            else "0.00s"
        )
        reason_str = (
            assessment.contributing_reasons[0][:68]
            if assessment.contributing_reasons
            else assessment.message[:68]
        )
        view_mode = "Mirrored Preview" if mirrored else "Camera View"
        lines = [
            (f"Attention: {assessment.state.value.upper()} | Tracking: {tracking_str}", _state_color(assessment.state)),
            (f"Profile (selected): {assessment.driver_id} | {cal_str} | {view_mode}", (235, 240, 245)),
            (f"Direction: {assessment.direction.value.upper()} | Rel Pose: {pose_str}", (235, 240, 245)),
            (f"Looking Away: {away_dur} | Head Nods: {nod_str}", (235, 240, 245)),
            (f"Presence / Absence: {abs_str}", (235, 240, 245)),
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
            (16, 30 + idx * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49,
            color,
            1,
            cv2.LINE_AA,
        )


def run_attention_session(
    *,
    driver_id: str,
    calibrate_only: bool,
    recalibrate: bool,
    duration_sec: float,
    headless: bool,
    mirrored: bool,
) -> int:
    settings.ensure_directories()
    try:
        landmark_service = FaceLandmarkService(settings=settings)
        store = JsonAttentionCalibrationStore(settings.attention_calibration_dir)
        service = AttentionMonitoringService(
            landmark_service,
            calibration_store=store,
            driver_id=driver_id,
            settings=settings,
        )
    except (LandmarkError, AttentionCalibrationError, ValueError) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1

    if recalibrate or calibrate_only or not service.is_calibrated:
        print(
            f"Starting neutral head-orientation calibration for '{driver_id}' "
            f"({settings.attention_calibration_duration_sec:.0f}s). Look naturally forward."
        )
        service.start_calibration(driver_id)
    else:
        prof = service.calibration_profile
        assert prof is not None
        print(
            f"Loaded attention calibration for '{driver_id}': "
            f"yaw={prof.baseline_yaw:+.3f}, pitch={prof.baseline_pitch:+.3f}, roll={prof.baseline_roll:+.1f}deg."
        )

    pipeline = get_camera_pipeline(settings)
    sampler = FrameSampler(min_interval_sec=1.0 / settings.attention_target_fps)
    infer_timestamps: deque[float] = deque(maxlen=60)
    infer_latencies_ms: list[float] = []
    infer_rates: list[float] = []
    preview_rates: list[float] = []
    last_assessment: AttentionAssessment | None = None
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
                last_assessment = service.process_camera_unavailable()
                print(f"[Camera Stopped] {metrics.last_error}", file=sys.stderr)
                break

            if packet is not None:
                last_frame_id = packet.frame_id
                pipeline.record_preview_frame()

                if sampler.should_sample(packet):
                    last_assessment = service.process_frame(packet.frame, timestamp=packet.timestamp)
                    infer_timestamps.append(time.monotonic())
                    infer_latencies_ms.append(last_assessment.inference_ms)
                    if (
                        last_assessment.calibration_progress is not None
                        and last_assessment.calibration_progress.failed
                    ):
                        print(f"[Calibration Failed] {last_assessment.message}", file=sys.stderr)
                        if calibrate_only:
                            break
                        service.start_calibration(driver_id)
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
                    display_frame = (
                        cv2.flip(packet.frame, 1) if mirrored else packet.frame.copy()
                    )
                    _draw_overlay(
                        display_frame,
                        last_assessment,
                        preview_fps=metrics.preview_fps,
                        infer_fps=infer_fps,
                        mirrored=mirrored,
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
                    service.start_calibration(driver_id)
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
    print("=== SafeDrive Cockpit 2.0 — Attention Monitoring Summary ===")
    print(f"Duration: {wall_elapsed:.2f}s | Evaluations: {len(infer_latencies_ms)}")
    print(f"Average preview FPS: {avg_preview:.2f}")
    print(f"Average inference update rate: {avg_infer_fps:.2f} Hz")
    print(f"Average attention/landmark latency: {avg_latency:.2f} ms")
    if last_assessment is not None:
        print(
            f"Last state: {last_assessment.state.value} | "
            f"calibrated={last_assessment.calibrated} | tracking={last_assessment.tracking_valid}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SafeDrive Cockpit 2.0 Phase 3.2 Attention Demo")
    subparsers = parser.add_subparsers(dest="command", required=True)

    cal_parser = subparsers.add_parser("calibrate", help="Run guided orientation calibration.")
    cal_parser.add_argument("--driver-id", default="default", help="Selected driver profile ID.")
    cal_parser.add_argument("--duration", type=float, default=0.0, help="Optional timeout (sec).")
    cal_parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI.")
    cal_parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored webcam preview.")

    mon_parser = subparsers.add_parser("monitor", help="Run real-time attention monitoring.")
    mon_parser.add_argument("--driver-id", default="default", help="Selected driver profile ID.")
    mon_parser.add_argument("--recalibrate", action="store_true", help="Force recalibration first.")
    mon_parser.add_argument("--duration", type=float, default=0.0, help="Optional auto-exit duration (sec).")
    mon_parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI.")
    mon_parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored webcam preview.")

    args = parser.parse_args()
    if args.command == "calibrate":
        return run_attention_session(
            driver_id=args.driver_id,
            calibrate_only=True,
            recalibrate=True,
            duration_sec=args.duration,
            headless=args.headless,
            mirrored=not args.no_mirror,
        )
    if args.command == "monitor":
        return run_attention_session(
            driver_id=args.driver_id,
            calibrate_only=False,
            recalibrate=args.recalibrate,
            duration_sec=args.duration,
            headless=args.headless,
            mirrored=not args.no_mirror,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
