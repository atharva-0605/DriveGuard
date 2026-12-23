"""Standalone Phase 2.1 facial registration, recognition, and profile management demo."""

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
from backend.vision.authentication import (  # noqa: E402
    AuthenticationError,
    AuthenticationResult,
    AuthenticationState,
    DriverAuthenticationService,
    EnrollmentStepResult,
    FaceEnrollmentService,
    FaceRecognitionService,
    JsonBiometricProfileStore,
    RecognitionResult,
    RecognitionStatus,
    SFaceEmbedder,
    YuNetFaceDetector,
)
from backend.vision.camera import CameraError, CameraStatus, FrameSampler, get_camera_pipeline  # noqa: E402
from backend.vision.landmarks import FaceLandmarkService, LandmarkError  # noqa: E402

WINDOW_NAME = "SafeDrive Cockpit 2.0 — Face Authentication Demo"


def _compute_rate(timestamps: deque[float], now: float, window_sec: float = 2.0) -> float:
    if not timestamps or (now - timestamps[-1]) > 1.5:
        return 0.0
    recent = [ts for ts in timestamps if ts >= (now - window_sec)]
    if len(recent) < 2:
        return 0.0
    elapsed = recent[-1] - recent[0]
    return round((len(recent) - 1) / elapsed, 2) if elapsed > 0.0 else 0.0


def _build_components():
    settings.ensure_directories()
    detector = YuNetFaceDetector(settings=settings)
    embedder = SFaceEmbedder(settings=settings)
    store = JsonBiometricProfileStore(settings.biometric_dir)
    return detector, embedder, store


def _draw_recognition_overlay(
    frame,
    result: RecognitionResult | None,
    *,
    preview_fps: float,
    infer_fps: float,
) -> None:
    if result is not None and result.detection is not None:
        x, y, w, h = result.detection.bbox
        if result.status == RecognitionStatus.MATCHED:
            box_color = (0, 220, 120)
            label = f"{result.display_name} ({result.similarity:.3f})"
        elif result.status == RecognitionStatus.CANDIDATE:
            box_color = (0, 200, 255)
            label = f"Verifying {result.consistent_hits}/{result.required_hits}"
        elif result.status == RecognitionStatus.UNKNOWN:
            box_color = (0, 80, 255)
            sim_str = f" ({result.similarity:.3f})" if result.similarity is not None else ""
            label = f"Unknown{sim_str}"
        else:
            box_color = (0, 165, 255)
            label = result.status.value.upper()

        cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
        cv2.putText(
            frame,
            label,
            (x, max(22, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2,
            cv2.LINE_AA,
        )

    status_text = result.status.value.upper() if result else "WAITING"
    sim_text = f"{result.similarity:.3f}" if result and result.similarity is not None else "N/A"
    lat_text = f"{result.inference_ms:.1f} ms" if result else "N/A"
    msg_text = result.message[:58] if result else "Waiting for inference..."

    cv2.rectangle(frame, (8, 8), (520, 108), (18, 24, 32), -1)
    lines = [
        f"Status: {status_text} | Cosine Sim: {sim_text}",
        f"Preview FPS: {preview_fps:.1f} | Infer FPS: {infer_fps:.1f} | Latency: {lat_text}",
        msg_text,
        "Press Q or Esc to exit (Identity match only, not full auth)",
    ]
    for idx, text in enumerate(lines):
        color = (0, 230, 140) if idx == 0 else (235, 240, 245)
        cv2.putText(
            frame,
            text,
            (16, 30 + idx * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def _draw_enrollment_overlay(
    frame,
    step: EnrollmentStepResult | None,
    *,
    driver_id: str,
    display_name: str,
    preview_fps: float,
    infer_fps: float,
) -> None:
    if step is not None and step.detection is not None:
        x, y, w, h = step.detection.bbox
        color = (0, 220, 120) if step.accepted else (0, 180, 255)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    captured = step.captured_samples if step else 0
    target = step.target_samples if step else settings.face_enrollment_samples
    msg = step.message[:58] if step else "Look at the camera with natural slight variations..."

    cv2.rectangle(frame, (8, 8), (520, 108), (18, 24, 32), -1)
    lines = [
        f"Enrolling: {display_name} ({driver_id}) | Progress: {captured}/{target}",
        f"Preview FPS: {preview_fps:.1f} | Infer FPS: {infer_fps:.1f}",
        msg,
        "Press Q or Esc to cancel",
    ]
    for idx, text in enumerate(lines):
        color = (0, 220, 255) if idx == 0 else (235, 240, 245)
        cv2.putText(
            frame,
            text,
            (16, 30 + idx * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def cmd_list() -> int:
    settings.ensure_directories()
    store = JsonBiometricProfileStore(settings.biometric_dir)
    profiles, errors = store.load_all_profiles()
    if not profiles:
        print(f"No registered driver profiles found in {settings.biometric_dir}.")
    else:
        print(f"Registered driver profiles ({len(profiles)}):")
        for profile in profiles:
            print(
                f"  - {profile.driver_id} | {profile.display_name} | "
                f"samples={profile.sample_count} | updated={profile.updated_at}"
            )
    for err in errors:
        print(f"[Warning] {err}", file=sys.stderr)
    return 0


def cmd_delete(driver_id: str, *, assume_yes: bool) -> int:
    settings.ensure_directories()
    store = JsonBiometricProfileStore(settings.biometric_dir)
    if not assume_yes:
        reply = input(f"Delete biometric profile '{driver_id}' permanently? [y/N]: ").strip().lower()
        if reply not in {"y", "yes"}:
            print("Deletion cancelled.")
            return 0
    try:
        store.delete_profile(driver_id)
    except (AuthenticationError, ValueError) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1
    print(f"Deleted profile '{driver_id}'.")
    return 0


def cmd_register(
    driver_id: str,
    display_name: str,
    *,
    consent: bool,
    overwrite: bool,
    samples: int | None,
) -> int:
    if not consent:
        print("Biometric Consent Notice: Facial embeddings (not raw images) will be saved locally.")
        reply = input(f"Confirm consent to enroll '{display_name}' ({driver_id})? [y/N]: ").strip().lower()
        if reply not in {"y", "yes"}:
            print("Enrollment cancelled because explicit consent was not provided.")
            return 1

    try:
        detector, embedder, store = _build_components()
        enrollment = FaceEnrollmentService(detector, embedder, store, settings=settings)
        session = enrollment.create_session(
            driver_id=driver_id,
            display_name=display_name,
            consent_confirmed=True,
            target_samples=samples,
            overwrite=overwrite,
        )
    except (AuthenticationError, ValueError) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1

    pipeline = get_camera_pipeline(settings)
    sampler = FrameSampler(min_interval_sec=1.0 / settings.face_recognition_target_fps)
    infer_timestamps: deque[float] = deque(maxlen=60)
    last_step: EnrollmentStepResult | None = None
    last_frame_id: int | None = None
    frame_interval = 1.0 / float(pipeline.target_preview_fps)

    try:
        pipeline.start()
    except CameraError as exc:
        print(f"[Camera Error] {exc}", file=sys.stderr)
        return 1

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    next_tick = time.monotonic()

    try:
        while True:
            packet = pipeline.wait_for_frame(last_frame_id=last_frame_id, timeout=0.5)
            metrics = pipeline.get_metrics()
            if metrics.status in (CameraStatus.DISCONNECTED, CameraStatus.ERROR):
                print(f"[Camera Stopped] {metrics.last_error}", file=sys.stderr)
                return 1

            if packet is not None:
                last_frame_id = packet.frame_id
                pipeline.record_preview_frame()
                if sampler.should_sample(packet):
                    last_step = session.process_frame(packet.frame, timestamp=packet.timestamp)
                    infer_timestamps.append(time.monotonic())

                display_frame = packet.frame.copy()
                now = time.monotonic()
                _draw_enrollment_overlay(
                    display_frame,
                    last_step,
                    driver_id=session.driver_id,
                    display_name=session.display_name,
                    preview_fps=pipeline.get_metrics().preview_fps,
                    infer_fps=_compute_rate(infer_timestamps, now),
                )
                cv2.imshow(WINDOW_NAME, display_frame)

                if last_step is not None and last_step.completed:
                    cv2.waitKey(400)
                    print(last_step.message)
                    return 0

            next_tick += frame_interval
            sleep_sec = max(0.0, next_tick - time.monotonic())
            key = cv2.waitKey(max(1, int(sleep_sec * 1000))) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("Enrollment cancelled by user.")
                return 1
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                print("Enrollment cancelled (window closed).")
                return 1
    finally:
        pipeline.release()
        cv2.destroyAllWindows()


def cmd_recognize(*, duration_sec: float, headless: bool) -> int:
    try:
        detector, embedder, store = _build_components()
        recognizer = FaceRecognitionService(detector, embedder, store, settings=settings)
    except AuthenticationError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1

    for err in recognizer.profile_load_errors:
        print(f"[Profile Warning] {err}", file=sys.stderr)

    pipeline = get_camera_pipeline(settings)
    sampler = FrameSampler(min_interval_sec=1.0 / settings.face_recognition_target_fps)
    infer_timestamps: deque[float] = deque(maxlen=60)
    infer_latencies_ms: list[float] = []
    infer_rates: list[float] = []
    preview_rates: list[float] = []
    last_result: RecognitionResult | None = None
    last_frame_id: int | None = None
    frame_interval = 1.0 / float(pipeline.target_preview_fps)

    try:
        pipeline.start()
    except CameraError as exc:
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
                    last_result = recognizer.recognize_frame(packet.frame)
                    infer_timestamps.append(time.monotonic())
                    infer_latencies_ms.append(last_result.inference_ms)

                now = time.monotonic()
                metrics = pipeline.get_metrics()
                infer_fps = _compute_rate(infer_timestamps, now)
                if metrics.preview_fps > 0.0:
                    preview_rates.append(metrics.preview_fps)
                if infer_fps > 0.0:
                    infer_rates.append(infer_fps)

                if not headless:
                    display_frame = packet.frame.copy()
                    _draw_recognition_overlay(
                        display_frame,
                        last_result,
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
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        wall_elapsed = max(1e-6, time.monotonic() - wall_start)
        pipeline.release()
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
    print("=== SafeDrive Cockpit 2.0 — Face Recognition Summary ===")
    print(f"Duration: {wall_elapsed:.2f}s | Evaluations: {len(infer_latencies_ms)}")
    print(f"Average preview FPS: {avg_preview:.2f}")
    print(f"Average recognition update rate: {avg_infer_fps:.2f} Hz")
    print(f"Average inference latency: {avg_latency:.2f} ms")
    if last_result is not None:
        print(
            f"Last result: status={last_result.status.value} | "
            f"driver={last_result.display_name or 'None'} | similarity={last_result.similarity}"
        )
    return 0


def _draw_authentication_overlay(
    frame,
    result: AuthenticationResult | None,
    *,
    preview_fps: float,
    infer_fps: float,
) -> None:
    if result is not None and result.bbox is not None:
        x, y, w, h = result.bbox
        if result.state == AuthenticationState.AUTHENTICATED:
            box_color = (0, 225, 110)
            label = f"AUTHENTICATED: {result.display_name}"
        elif result.state == AuthenticationState.LIVENESS_IN_PROGRESS:
            box_color = (0, 210, 255)
            label = f"{result.display_name} | Liveness"
        elif result.state in (
            AuthenticationState.AUTHENTICATION_FAILED,
            AuthenticationState.TIMEOUT,
            AuthenticationState.UNKNOWN_DRIVER,
        ):
            box_color = (0, 70, 255)
            label = result.state.value.upper()
        else:
            box_color = (255, 200, 0)
            label = result.state.value.upper()

        cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
        cv2.putText(
            frame,
            label,
            (x, max(22, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            box_color,
            2,
            cv2.LINE_AA,
        )

    state_str = result.state.value.upper() if result else "STARTING"
    driver_str = result.display_name if (result and result.display_name) else "None"
    challenge_str = "None"
    progress_str = "-"
    if result and result.liveness is not None:
        liv = result.liveness
        challenge_str = (
            liv.current_challenge.prompt_text if liv.current_challenge is not None else "Completed"
        )
        progress_str = (
            f"{liv.challenge_index}/{liv.total_challenges} | "
            f"Time left: {liv.remaining_sec:.1f}s"
        )

    msg_str = result.message[:60] if result else "Initializing..."
    cv2.rectangle(frame, (8, 8), (575, 134), (18, 24, 32), -1)
    lines = [
        f"Auth State: {state_str} | Driver: {driver_str}",
        f"Challenge: {challenge_str}",
        f"Progress: {progress_str} | Preview: {preview_fps:.1f} FPS | Infer: {infer_fps:.1f} Hz",
        msg_str,
        "Press Q or Esc to exit",
    ]
    for idx, text in enumerate(lines):
        if result and result.state == AuthenticationState.AUTHENTICATED and idx == 0:
            color = (0, 235, 120)
        elif result and result.state in (AuthenticationState.AUTHENTICATION_FAILED, AuthenticationState.TIMEOUT) and idx == 0:
            color = (60, 100, 255)
        elif idx == 0:
            color = (0, 215, 255)
        else:
            color = (235, 240, 245)
        cv2.putText(
            frame,
            text,
            (16, 30 + idx * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def cmd_authenticate(*, duration_sec: float, headless: bool) -> int:
    try:
        detector, embedder, store = _build_components()
        recognition = FaceRecognitionService(detector, embedder, store, settings=settings)
        landmarks = FaceLandmarkService(settings=settings)
    except (AuthenticationError, LandmarkError) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1

    if not recognition.has_profiles:
        landmarks.close()
        print(
            "[Error] No registered driver profiles found. Register a driver first.",
            file=sys.stderr,
        )
        return 1

    auth_service = DriverAuthenticationService(recognition, landmarks, settings=settings)
    pipeline = get_camera_pipeline(settings)
    identity_sampler = FrameSampler(min_interval_sec=1.0 / settings.face_recognition_target_fps)
    landmark_sampler = FrameSampler(min_interval_sec=1.0 / settings.landmark_target_fps)
    infer_timestamps: deque[float] = deque(maxlen=60)
    infer_latencies_ms: list[float] = []
    infer_rates: list[float] = []
    preview_rates: list[float] = []
    last_result: AuthenticationResult | None = None
    last_frame_id: int | None = None
    frame_interval = 1.0 / float(pipeline.target_preview_fps)

    try:
        pipeline.start()
    except CameraError as exc:
        landmarks.close()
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

                terminal = auth_service.state in (
                    AuthenticationState.AUTHENTICATED,
                    AuthenticationState.AUTHENTICATION_FAILED,
                    AuthenticationState.TIMEOUT,
                )
                if not terminal:
                    active_sampler = (
                        landmark_sampler
                        if auth_service.state == AuthenticationState.LIVENESS_IN_PROGRESS
                        else identity_sampler
                    )
                    if active_sampler.should_sample(packet):
                        last_result = auth_service.process_frame(packet.frame, timestamp=packet.timestamp)
                        infer_timestamps.append(time.monotonic())
                        if last_result.inference_ms > 0.0:
                            infer_latencies_ms.append(last_result.inference_ms)
                        if (
                            duration_sec > 0.0
                            and last_result.state
                            in (
                                AuthenticationState.AUTHENTICATED,
                                AuthenticationState.AUTHENTICATION_FAILED,
                                AuthenticationState.TIMEOUT,
                            )
                        ):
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
                    _draw_authentication_overlay(
                        display_frame,
                        last_result,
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
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        wall_elapsed = max(1e-6, time.monotonic() - wall_start)
        pipeline.release()
        landmarks.close()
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
    print("=== SafeDrive Cockpit 2.0 — Authentication Summary ===")
    print(f"Duration: {wall_elapsed:.2f}s | Evaluations: {len(infer_latencies_ms)}")
    print(f"Average preview FPS: {avg_preview:.2f}")
    print(f"Average inference update rate: {avg_infer_fps:.2f} Hz")
    print(f"Average inference latency: {avg_latency:.2f} ms")
    if last_result is not None:
        print(
            f"Final state: {last_result.state.value} | authenticated={last_result.authenticated} | "
            f"driver={last_result.display_name or 'None'} | similarity={last_result.similarity}"
        )
    return 0 if (last_result and last_result.authenticated) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="SafeDrive Cockpit 2.0 Face Auth & Liveness Demo")
    subparsers = parser.add_subparsers(dest="command", required=True)

    reg_parser = subparsers.add_parser("register", help="Enroll a new driver profile.")
    reg_parser.add_argument("--driver-id", required=True, help="Unique driver ID (letters/digits/_/-).")
    reg_parser.add_argument("--name", required=True, help="Display name for the driver.")
    reg_parser.add_argument("--consent", action="store_true", help="Confirm explicit biometric consent.")
    reg_parser.add_argument("--overwrite", action="store_true", help="Allow re-enrolling an existing ID.")
    reg_parser.add_argument("--samples", type=int, default=None, help="Override target sample count.")

    rec_parser = subparsers.add_parser("recognize", help="Run live facial recognition.")
    rec_parser.add_argument("--duration", type=float, default=0.0, help="Optional auto-exit duration (sec).")
    rec_parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window.")

    auth_parser = subparsers.add_parser(
        "authenticate",
        help="Run combined identity + randomized liveness authentication.",
    )
    auth_parser.add_argument("--duration", type=float, default=0.0, help="Optional auto-exit duration (sec).")
    auth_parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window.")

    subparsers.add_parser("list", help="List registered driver profiles.")

    del_parser = subparsers.add_parser("delete", help="Delete a registered driver profile.")
    del_parser.add_argument("--driver-id", required=True, help="Driver ID to delete.")
    del_parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt.")

    args = parser.parse_args()
    if args.command == "list":
        return cmd_list()
    if args.command == "delete":
        return cmd_delete(args.driver_id, assume_yes=args.yes)
    if args.command == "register":
        return cmd_register(
            args.driver_id,
            args.name,
            consent=args.consent,
            overwrite=args.overwrite,
            samples=args.samples,
        )
    if args.command == "recognize":
        return cmd_recognize(duration_sec=args.duration, headless=args.headless)
    if args.command == "authenticate":
        return cmd_authenticate(duration_sec=args.duration, headless=args.headless)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
