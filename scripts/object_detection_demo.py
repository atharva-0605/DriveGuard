"""Standalone Phase 4.1 real-time mobile phone object detection demonstration."""

import argparse
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings  # noqa: E402
from backend.vision.camera import CameraError, CameraStatus, get_camera_pipeline  # noqa: E402
from backend.vision.object_detection import (  # noqa: E402
    DetectionStatus,
    ObjectDetectionModelError,
    ObjectDetectionResult,
    ObjectDetectionWorker,
    YoloOnnxDetector,
)

WINDOW_NAME = "SafeDrive Cockpit 2.0 — Mobile Phone Detection Demo"


def _draw_phone_boxes(frame, result: ObjectDetectionResult | None, *, mirrored: bool) -> None:
    if result is None or not result.available or not result.detections:
        return
    frame_w = frame.shape[1]
    for det in result.detections:
        x, y, w, h = det.bbox
        draw_x = (frame_w - (x + w)) if mirrored else x
        cv2.rectangle(frame, (draw_x, y), (draw_x + w, y + h), (0, 200, 255), 2)
        cv2.putText(
            frame,
            f"{det.class_name}: {det.confidence:.2f}",
            (draw_x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )


def _draw_overlay(
    frame,
    result: ObjectDetectionResult | None,
    *,
    preview_fps: float,
    worker_metrics: dict[str, float | int],
) -> None:
    cv2.rectangle(frame, (8, 8), (560, 128), (18, 24, 32), -1)

    status_str = result.status.value.upper() if result is not None else "INITIALIZING"
    avail_str = "YES" if (result is not None and result.available) else "NO"
    phones = result.phone_count if result is not None else 0
    infer_fps = float(worker_metrics.get("inference_fps", 0.0))
    avg_ms = float(worker_metrics.get("avg_inference_ms", 0.0))

    if result is not None and result.status == DetectionStatus.DETECTED:
        status_color = (0, 210, 255)
    elif result is not None and result.available:
        status_color = (0, 225, 120)
    else:
        status_color = (0, 80, 255)

    lines = [
        (f"Object Detection: {status_str} | Available: {avail_str} | Phones: {phones}", status_color),
        (f"Preview FPS: {preview_fps:.1f} | YOLO Rate: {infer_fps:.2f} Hz | Avg Latency: {avg_ms:.1f} ms", (235, 240, 245)),
        (result.message[:62] if result is not None else "Waiting for YOLO worker...", (210, 225, 240)),
        ("Presence only (not phone usage) | Press Q or Esc to exit", (180, 195, 210)),
    ]
    for idx, (text, color) in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (16, 30 + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.49,
            color,
            1,
            cv2.LINE_AA,
        )


def run_object_detection_demo(
    *,
    confidence: float,
    target_fps: float,
    duration_sec: float,
    headless: bool,
    mirrored: bool,
) -> int:
    try:
        detector = YoloOnnxDetector(
            settings=settings,
            confidence_threshold=confidence,
        )
    except ObjectDetectionModelError as exc:
        print(f"[Model Error] {exc}", file=sys.stderr)
        return 1

    pipeline = get_camera_pipeline(settings)
    worker = ObjectDetectionWorker(
        pipeline,
        detector,
        settings=settings,
        target_fps=target_fps,
    )

    try:
        pipeline.start()
    except CameraError as exc:
        print(f"[Camera Error] {exc}", file=sys.stderr)
        return 1

    worker.start()
    wall_start = time.monotonic()
    next_tick = wall_start
    frame_interval = 1.0 / float(pipeline.target_preview_fps)
    last_frame_id: int | None = None
    last_result: ObjectDetectionResult | None = None
    preview_rates: list[float] = []

    try:
        if not headless:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            now = time.monotonic()
            if duration_sec > 0.0 and (now - wall_start) >= duration_sec:
                break

            packet = pipeline.wait_for_frame(last_frame_id=last_frame_id, timeout=0.5)
            cam_metrics = pipeline.get_metrics()
            if cam_metrics.status in (CameraStatus.DISCONNECTED, CameraStatus.ERROR):
                print(f"[Camera Stopped] {cam_metrics.last_error}", file=sys.stderr)
                break

            if packet is not None:
                last_frame_id = packet.frame_id
                pipeline.record_preview_frame()
                cam_metrics = pipeline.get_metrics()
                if cam_metrics.preview_fps > 0.0:
                    preview_rates.append(cam_metrics.preview_fps)

                last_result = worker.get_latest_result()
                worker_metrics = worker.get_metrics()

                if not headless:
                    display_frame = (
                        cv2.flip(packet.frame, 1) if mirrored else packet.frame.copy()
                    )
                    _draw_phone_boxes(display_frame, last_result, mirrored=mirrored)
                    _draw_overlay(
                        display_frame,
                        last_result,
                        preview_fps=cam_metrics.preview_fps,
                        worker_metrics=worker_metrics,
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
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        wall_elapsed = max(1e-6, time.monotonic() - wall_start)
        final_worker_metrics = worker.get_metrics()
        worker.stop()
        pipeline.release()
        if not headless:
            cv2.destroyAllWindows()

    avg_preview = round(sum(preview_rates) / len(preview_rates), 2) if preview_rates else 0.0
    evals = int(final_worker_metrics["evaluations"])
    avg_infer_fps = (
        float(final_worker_metrics["inference_fps"])
        if float(final_worker_metrics["inference_fps"]) > 0.0
        else round(evals / wall_elapsed, 2)
    )
    print("=== SafeDrive Cockpit 2.0 — Object Detection Summary ===")
    print(f"Duration: {wall_elapsed:.2f}s | YOLO Evaluations: {evals}")
    print(f"Average preview FPS: {avg_preview:.2f}")
    print(f"Object detection update rate: {avg_infer_fps:.2f} Hz")
    print(f"Average YOLO inference latency: {float(final_worker_metrics['avg_inference_ms']):.2f} ms")
    if last_result is not None:
        print(
            f"Last status: {last_result.status.value} | "
            f"available={last_result.available} | phones={last_result.phone_count}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SafeDrive Cockpit 2.0 Mobile Phone Detection Demo")
    parser.add_argument(
        "--confidence",
        type=float,
        default=settings.object_detection_confidence_threshold,
        help="Confidence threshold for YOLO phone detections.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=settings.object_detection_target_fps,
        help="Target YOLO inference sampling rate (Hz).",
    )
    parser.add_argument("--duration", type=float, default=0.0, help="Optional duration (sec).")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored webcam preview.")

    args = parser.parse_args()
    return run_object_detection_demo(
        confidence=args.confidence,
        target_fps=args.fps,
        duration_sec=args.duration,
        headless=args.headless,
        mirrored=not args.no_mirror,
    )


if __name__ == "__main__":
    raise SystemExit(main())
