"""Standalone Phase 3.2 combined fatigue + attention monitoring demonstration."""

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
from backend.safety.alerts import AlertSeverity  # noqa: E402
from backend.safety.risk import RiskLevel  # noqa: E402
from backend.vision.activity import PhoneActivityState  # noqa: E402
from backend.vision.attention import (  # noqa: E402
    AttentionCalibrationError,
    AttentionState,
    CombinedDriverMonitoringService,
    CombinedMonitoringResult,
)
from backend.vision.camera import CameraError, CameraStatus, FrameSampler, get_camera_pipeline  # noqa: E402
from backend.vision.fatigue import CalibrationError, FatigueState  # noqa: E402
from backend.vision.landmarks import FaceLandmarkService, LandmarkError  # noqa: E402
from backend.vision.object_detection import (  # noqa: E402
    ObjectDetectionModelError,
    ObjectDetectionWorker,
    YoloOnnxDetector,
)

WINDOW_NAME = "SafeDrive Cockpit 2.0 — Combined Driver Monitor Demo"


def _compute_rate(timestamps: deque[float], now: float, window_sec: float = 2.0) -> float:
    if not timestamps or (now - timestamps[-1]) > 1.5:
        return 0.0
    recent = [ts for ts in timestamps if ts >= (now - window_sec)]
    if len(recent) < 2:
        return 0.0
    elapsed = recent[-1] - recent[0]
    return round((len(recent) - 1) / elapsed, 2) if elapsed > 0.0 else 0.0


def _fatigue_color(state: FatigueState) -> tuple[int, int, int]:
    if state == FatigueState.NORMAL:
        return (0, 225, 120)
    if state == FatigueState.ELEVATED_FATIGUE:
        return (0, 190, 255)
    if state == FatigueState.HIGH_FATIGUE:
        return (0, 70, 255)
    if state == FatigueState.CALIBRATING:
        return (255, 200, 0)
    return (180, 190, 205)


def _attention_color(state: AttentionState) -> tuple[int, int, int]:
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


def _activity_display(state: PhoneActivityState) -> tuple[str, tuple[int, int, int]]:
    if state == PhoneActivityState.SUSTAINED_SUSPECTED_USAGE:
        return ("SUSPECTED PHONE ACTIVITY", (0, 70, 255))
    if state == PhoneActivityState.POSSIBLE_PHONE_USAGE:
        return ("POSSIBLE PHONE USAGE", (0, 195, 255))
    if state == PhoneActivityState.PHONE_PRESENT:
        return ("PHONE PRESENT (UNCONFIRMED)", (0, 225, 190))
    if state == PhoneActivityState.NO_PHONE_DETECTED:
        return ("NO PHONE DETECTED", (0, 225, 120))
    return (state.value.upper(), (180, 190, 205))


def _draw_interaction_regions(frame, regions, *, mirrored: bool) -> None:
    if regions is None:
        return
    frame_w = frame.shape[1]
    specs = (
        ("L-EAR", regions.left_ear_region, (255, 170, 0)),
        ("R-EAR", regions.right_ear_region, (255, 170, 0)),
        ("LOWER", regions.lower_face_region, (180, 230, 80)),
        ("APPROX", regions.lower_approx_region, (120, 150, 90)),
    )
    for label, box, color in specs:
        if box is None:
            continue
        x, y, w, h = box
        draw_x = (frame_w - (x + w)) if mirrored else x
        cv2.rectangle(frame, (draw_x, y), (draw_x + w, y + h), color, 1)
        cv2.putText(frame, label, (draw_x + 4, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def _risk_color(level: RiskLevel | None) -> tuple[int, int, int]:
    if level == RiskLevel.LOW:
        return (0, 225, 120)       # Green
    if level == RiskLevel.MODERATE:
        return (0, 225, 255)       # Yellow (BGR)
    if level == RiskLevel.HIGH:
        return (0, 140, 255)       # Orange (BGR)
    if level == RiskLevel.CRITICAL:
        return (0, 50, 255)        # Red (BGR)
    return (170, 175, 185)         # Neutral gray


def _alert_color(severity: AlertSeverity | None) -> tuple[int, int, int]:
    if severity == AlertSeverity.CRITICAL:
        return (0, 40, 255)        # Red
    if severity == AlertSeverity.HIGH:
        return (0, 130, 255)       # Orange
    if severity == AlertSeverity.WARNING:
        return (0, 220, 255)       # Yellow
    if severity == AlertSeverity.INFO:
        return (235, 200, 90)      # Cyan/Blue
    return (0, 220, 120)           # Green (clear)


def _draw_combined_overlay(
    frame,
    result: CombinedMonitoringResult | None,
    *,
    preview_fps: float,
    infer_fps: float,
    mirrored: bool,
    object_metrics: dict[str, float | int] | None = None,
    show_regions: bool = False,
) -> None:
    act = result.phone_activity if result is not None else None
    if show_regions and act is not None and act.regions is not None:
        _draw_interaction_regions(frame, act.regions, mirrored=mirrored)

    obj = result.object_detection if result is not None else None
    if obj is not None and obj.available and obj.detections:
        frame_w = frame.shape[1]
        for det in obj.detections:
            x, y, w, h = det.bbox
            draw_x = (frame_w - (x + w)) if mirrored else x
            cv2.rectangle(frame, (draw_x, y), (draw_x + w, y + h), (0, 200, 255), 2)
            cv2.putText(
                frame,
                f"{det.class_name}: {det.confidence:.2f}",
                (draw_x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 200, 255),
                2,
                cv2.LINE_AA,
            )

    risk = result.risk if result is not None else None
    alerts_res = result.alerts if result is not None else None
    compact = risk is not None or alerts_res is not None
    line_step = 19 if compact else 25
    line_count_est = (
        18
        if alerts_res is not None
        else (16 if risk is not None else (14 if act is not None else (12 if object_metrics is not None else 11)))
    )
    max_panel_h = frame.shape[0] - (62 if alerts_res is not None else 8)
    box_height = min(max_panel_h, 22 + line_count_est * line_step)
    cv2.rectangle(frame, (8, 8), (632, box_height), (18, 24, 32), -1)

    if result is None:
        lines = [
            ("Waiting for combined landmark extraction...", (235, 240, 245)),
            (f"Preview FPS: {preview_fps:.1f} | Infer Rate: {infer_fps:.1f} Hz", (235, 240, 245)),
            ("Press Q or Esc to exit", (200, 210, 220)),
        ]
    else:
        fat = result.fatigue
        att = result.attention
        tracking_str = "OK" if result.tracking_valid else "UNAVAILABLE"
        ear_str = f"{fat.ear:.3f}" if fat.ear is not None else "N/A"
        mar_str = f"{fat.mar:.3f}" if fat.mar is not None else "N/A"
        eye_state = fat.eye_metrics.state.value.upper() if fat.eye_metrics else "N/A"
        blinks = fat.eye_metrics.blink_count if fat.eye_metrics else 0
        yawns = fat.yawn_metrics.yawn_count if fat.yawn_metrics else 0
        perclos_str = (
            f"{fat.perclos.value * 100.0:.1f}% (cov {fat.perclos.observation_coverage * 100.0:.0f}%)"
            if fat.perclos
            else "N/A"
        )

        pose_str = "N/A"
        if att.relative_orientation is not None:
            p = att.relative_orientation
            pose_str = f"yaw={p.yaw:+.3f} pitch={p.pitch:+.3f} roll={p.roll:+.1f}deg"
        away_sec = (
            f"{att.directional_metrics.current_looking_away_sec:.2f}s"
            if att.directional_metrics
            else "0.00s"
        )
        nod_count = att.nod_metrics.nod_count if att.nod_metrics else 0
        absence_sec = (
            f"{att.presence_metrics.current_absence_sec:.2f}s"
            if att.presence_metrics
            else "0.00s"
        )

        lines = [
            (f"Selected Profile: {result.driver_id} (Unauthenticated Demo) | Tracking: {tracking_str}", (235, 240, 245)),
            (f"--- FATIGUE: {fat.state.value.upper()} ---", _fatigue_color(fat.state)),
            (f"EAR: {ear_str} | MAR: {mar_str} | Eye: {eye_state} | Blinks: {blinks}", (235, 240, 245)),
            (f"Yawns: {yawns} | PERCLOS (60s): {perclos_str}", (235, 240, 245)),
            (f"Fatigue Note: {fat.message[:64]}", (205, 220, 235)),
            (f"--- ATTENTION: {att.state.value.upper()} ---", _attention_color(att.state)),
            (f"Direction: {att.direction.value.upper()} | Rel Pose: {pose_str}", (235, 240, 245)),
            (f"Looking Away: {away_sec} | Head Nods: {nod_count} | Absence: {absence_sec}", (235, 240, 245)),
            (f"Attention Note: {att.message[:64]}", (205, 220, 235)),
            (
                f"Preview: {preview_fps:.1f} FPS | Combined Infer: {infer_fps:.1f} Hz ({result.inference_ms:.1f} ms)",
                (200, 215, 230),
            ),
            ("Hotkeys: R = Recalibrate Attention | F = Recalibrate Fatigue | Q/Esc = Exit", (180, 195, 210)),
        ]
        if object_metrics is not None:
            obj_status = obj.status.value.upper() if obj is not None else "UNAVAILABLE"
            phones = obj.phone_count if obj is not None else 0
            obj_fps = float(object_metrics.get("inference_fps", 0.0))
            obj_ms = float(object_metrics.get("avg_inference_ms", 0.0))
            lines.insert(
                -1,
                (
                    f"Phone Detection: {obj_status} | Phones: {phones} | YOLO: {obj_fps:.2f} Hz ({obj_ms:.1f} ms)",
                    (0, 210, 255) if phones > 0 else (205, 220, 235),
                ),
            )
        if act is not None:
            act_label, act_color = _activity_display(act.state)
            fresh_str = "FRESH" if act.observation_fresh else "STALE/UNAVAIL"
            ev_str = ", ".join(act.supporting_evidence[:2]) if act.supporting_evidence else "None"
            lines.insert(-1, (f"--- PHONE ACTIVITY: {act_label} ---", act_color))
            lines.insert(
                -1,
                (
                    f"Subtype: {act.subtype.value} | Dur: {act.current_activity_duration_sec:.1f}s | "
                    f"Events: {act.activity_event_count} | {fresh_str}",
                    (235, 240, 245),
                ),
            )
            lines.insert(-1, (f"Evidence: {ev_str[:62]}", (205, 220, 235)))
        if risk is not None:
            r_color = _risk_color(risk.risk_level)
            score_str = f"{risk.risk_score:.1f}/100" if risk.risk_score is not None else "UNAVAILABLE"
            if risk.is_partial_score and risk.risk_score is not None:
                score_str += " (partial)"
            lvl_str = risk.risk_level.value.upper() if risk.risk_level is not None else "UNAVAILABLE"
            fat_s = f"{risk.fatigue_risk.raw_score:.0f}" if risk.fatigue_risk.raw_score is not None else "N/A"
            att_s = f"{risk.attention_risk.raw_score:.0f}" if risk.attention_risk.raw_score is not None else "N/A"
            ph_s = f"{risk.phone_activity_risk.raw_score:.0f}" if risk.phone_activity_risk.raw_score is not None else "N/A"
            dom_str = ", ".join(risk.dominant_risk_factors[:2]) if risk.dominant_risk_factors else "None"
            lines.insert(
                0,
                (
                    f"RISK: {lvl_str} ({score_str}) | Trend: {risk.risk_trend.value.upper()} | Dur: {risk.current_level_duration_sec:.1f}s",
                    r_color,
                ),
            )
            lines.insert(
                1,
                (
                    f"Avail: {risk.availability.value} | Comp F:{fat_s} A:{att_s} P:{ph_s}",
                    (230, 235, 245),
                ),
            )
            lines.insert(2, (f"Dominant: {dom_str[:64]}", (215, 225, 240)))
        if alerts_res is not None:
            pa = alerts_res.primary_alert
            audio_tag = "MUTED" if alerts_res.audio_muted else ("ON" if alerts_res.audio_available else "UNAVAIL")
            pa_text = (
                f"{pa.severity.value.upper()} [{pa.lifecycle_state.value.upper()}] {pa.title}"
                if pa is not None
                else "NONE"
            )
            pa_col = _alert_color(pa.severity if pa is not None else None)
            rest_state = alerts_res.rest_recommendation.state.value.upper()
            lines.insert(-1, (f"ALERT: {pa_text[:58]}", pa_col))
            lines.insert(
                -1,
                (
                    f"Active: {len(alerts_res.active_alerts)} | Incidents: {len(alerts_res.active_incidents)} | Audio: {audio_tag} | Rest: {rest_state}",
                    (225, 235, 245),
                ),
            )
            lines[-1] = (
                "Keys: A=Ack(Stat) B=Break(Stat) M=Mute R/F=Calib Q=Exit",
                (180, 195, 210),
            )

    for idx, (text, color) in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (16, 26 + idx * line_step),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42 if (result is not None and (result.risk is not None or result.alerts is not None)) else 0.47,
            color,
            1,
            cv2.LINE_AA,
        )

    if result is not None and result.alerts is not None:
        alerts_res = result.alerts
        pa = alerts_res.primary_alert
        banner_col = _alert_color(pa.severity if pa is not None else None)
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (8, h - 54), (w - 8, h - 8), (18, 22, 30), -1)
        cv2.rectangle(frame, (8, h - 54), (w - 8, h - 8), banner_col, 2)
        if pa is not None:
            banner_top = f"[{pa.severity.value.upper()}] {pa.message}"
            banner_rec = f"Advice: {pa.recommendation}"
        elif alerts_res.rest_recommendation.active:
            banner_top = "[REST ADVISORY] Persistent/recurring fatigue observed"
            banner_rec = alerts_res.rest_recommendation.message
        else:
            banner_top = "[OK] No active safety alerts"
            banner_rec = "Driver monitoring active. Prototype assistance only."
        cv2.putText(
            frame,
            banner_top[:74],
            (16, h - 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            banner_col,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            banner_rec[:76],
            (16, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )


def run_combined_demo(
    *,
    driver_id: str,
    recalibrate_attention: bool,
    recalibrate_fatigue: bool,
    duration_sec: float,
    headless: bool,
    mirrored: bool,
    enable_object_detection: bool = False,
    enable_activity_detection: bool = False,
    enable_risk_engine: bool = False,
    enable_safety_alerts: bool = False,
    mute_alerts: bool = False,
    show_regions: bool = False,
    object_confidence: float | None = None,
    object_fps: float | None = None,
) -> int:
    settings.ensure_directories()
    pipeline = get_camera_pipeline(settings)
    object_worker: ObjectDetectionWorker | None = None
    use_risk_engine = enable_risk_engine or enable_safety_alerts
    use_activity = enable_activity_detection or use_risk_engine
    use_object_detection = enable_object_detection or use_activity
    if use_object_detection:
        try:
            yolo_detector = YoloOnnxDetector(
                settings=settings,
                confidence_threshold=object_confidence,
            )
        except ObjectDetectionModelError as exc:
            print(f"[Object Detection Unavailable] {exc}", file=sys.stderr)
            yolo_detector = None
        object_worker = ObjectDetectionWorker(
            pipeline,
            yolo_detector,
            settings=settings,
            target_fps=object_fps,
        )

    try:
        landmark_service = FaceLandmarkService(settings=settings)
        combined = CombinedDriverMonitoringService(
            landmark_service,
            driver_id=driver_id,
            settings=settings,
            object_detection_worker=object_worker,
            enable_activity_monitoring=use_activity,
            enable_risk_engine=use_risk_engine,
            enable_safety_alerts=enable_safety_alerts,
            mute_alerts=mute_alerts,
        )
    except (LandmarkError, CalibrationError, AttentionCalibrationError, ValueError) as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1

    if recalibrate_fatigue or not combined.fatigue.is_calibrated:
        print(f"Fatigue calibration started for '{driver_id}'...")
        combined.fatigue.start_calibration(driver_id)
    else:
        print(f"Loaded existing fatigue calibration for '{driver_id}'.")

    if recalibrate_attention or not combined.attention.is_calibrated:
        print(f"Attention calibration started for '{driver_id}'...")
        combined.attention.start_calibration(driver_id)
    else:
        print(f"Loaded existing attention calibration for '{driver_id}'.")

    pipeline = get_camera_pipeline(settings)
    sampler = FrameSampler(min_interval_sec=1.0 / settings.attention_target_fps)
    infer_timestamps: deque[float] = deque(maxlen=60)
    infer_latencies_ms: list[float] = []
    infer_rates: list[float] = []
    preview_rates: list[float] = []
    last_result: CombinedMonitoringResult | None = None
    last_frame_id: int | None = None
    frame_interval = 1.0 / float(pipeline.target_preview_fps)

    # Risk session summary accumulators (never treating unavailable periods as zero risk).
    risk_scores: list[float] = []
    risk_latencies_ms: list[float] = []
    risk_level_time: dict[str, float] = {lvl.value: 0.0 for lvl in RiskLevel}
    partial_time_sec = 0.0
    unavailable_time_sec = 0.0
    risk_transitions = 0
    prev_risk_level: RiskLevel | None = None
    prev_risk_ts: float | None = None
    dominant_counts: dict[str, int] = {}
    alert_latencies_ms: list[float] = []
    rest_triggered = False

    try:
        pipeline.start()
    except CameraError as exc:
        landmark_service.close()
        print(f"[Camera Error] {exc}", file=sys.stderr)
        return 1

    if object_worker is not None:
        object_worker.start()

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
                    last_result = combined.process_frame(packet.frame, timestamp=packet.timestamp)
                    infer_timestamps.append(time.monotonic())
                    infer_latencies_ms.append(last_result.inference_ms)

                    if last_result.risk is not None:
                        rk = last_result.risk
                        risk_latencies_ms.append(rk.inference_ms)
                        dt_rk = (
                            max(0.0, rk.timestamp - prev_risk_ts)
                            if prev_risk_ts is not None
                            else 0.0
                        )
                        prev_risk_ts = rk.timestamp
                        if rk.risk_score is not None and rk.risk_level is not None:
                            risk_scores.append(rk.risk_score)
                            risk_level_time[rk.risk_level.value] += dt_rk
                            if prev_risk_level is not None and rk.risk_level != prev_risk_level:
                                risk_transitions += 1
                            prev_risk_level = rk.risk_level
                        if rk.availability.value == "partial_monitoring":
                            partial_time_sec += dt_rk
                        elif rk.risk_score is None:
                            unavailable_time_sec += dt_rk
                        for factor in rk.dominant_risk_factors:
                            dominant_counts[factor] = dominant_counts.get(factor, 0) + 1
                    if last_result.alerts is not None:
                        alert_latencies_ms.append(last_result.alerts.inference_ms)
                        if last_result.alerts.rest_recommendation.active:
                            rest_triggered = True

                    if (
                        last_result.fatigue.calibration_progress is not None
                        and last_result.fatigue.calibration_progress.failed
                    ):
                        combined.fatigue.start_calibration(driver_id)
                    if (
                        last_result.attention.calibration_progress is not None
                        and last_result.attention.calibration_progress.failed
                    ):
                        combined.attention.start_calibration(driver_id)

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
                    _draw_combined_overlay(
                        display_frame,
                        last_result,
                        preview_fps=metrics.preview_fps,
                        infer_fps=infer_fps,
                        mirrored=mirrored,
                        object_metrics=(object_worker.get_metrics() if object_worker is not None else None),
                        show_regions=show_regions,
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
                    combined.attention.start_calibration(driver_id)
                if key in (ord("f"), ord("F")):
                    combined.fatigue.start_calibration(driver_id)
                if combined.alerts is not None:
                    if key in (ord("a"), ord("A")):
                        combined.alerts.acknowledge_primary_alert()
                    if key in (ord("b"), ord("B")):
                        combined.alerts.report_break_taken()
                    if key in (ord("m"), ord("M")):
                        combined.alerts.set_muted(not combined.alerts.audio_service.muted)
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        wall_elapsed = max(1e-6, time.monotonic() - wall_start)
        final_obj_metrics = object_worker.get_metrics() if object_worker is not None else None
        if object_worker is not None:
            object_worker.stop()
        combined.close()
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
    print("=== SafeDrive Cockpit 2.0 — Combined Driver Monitor Summary ===")
    print(f"Duration: {wall_elapsed:.2f}s | Evaluations: {len(infer_latencies_ms)}")
    print(f"Average preview FPS: {avg_preview:.2f}")
    print(f"Average combined update rate: {avg_infer_fps:.2f} Hz")
    print(f"Average combined inference latency: {avg_latency:.2f} ms")
    if final_obj_metrics is not None:
        obj_evals = int(final_obj_metrics["evaluations"])
        obj_rate = (
            float(final_obj_metrics["inference_fps"])
            if float(final_obj_metrics["inference_fps"]) > 0.0
            else round(obj_evals / wall_elapsed, 2)
        )
        print(
            f"Object detection evaluations: {obj_evals} | "
            f"Update rate: {obj_rate:.2f} Hz | "
            f"Avg YOLO latency: {float(final_obj_metrics['avg_inference_ms']):.2f} ms"
        )
    if last_result is not None:
        act_str = (
            f" | Last activity: {last_result.phone_activity.state.value}"
            if last_result.phone_activity is not None
            else ""
        )
        print(
            f"Last fatigue: {last_result.fatigue.state.value} | "
            f"Last attention: {last_result.attention.state.value}{act_str}"
        )
    if use_risk_engine:
        avg_rk = round(sum(risk_scores) / len(risk_scores), 2) if risk_scores else None
        max_rk = round(max(risk_scores), 2) if risk_scores else None
        avg_rk_ms = (
            round(sum(risk_latencies_ms) / len(risk_latencies_ms), 3)
            if risk_latencies_ms
            else 0.0
        )
        top_factors = sorted(dominant_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        print("--- Risk Engine Summary ---")
        print(
            f"Valid risk observations: {len(risk_scores)} | "
            f"Avg score: {avg_rk if avg_rk is not None else 'N/A'} | "
            f"Max score: {max_rk if max_rk is not None else 'N/A'} | "
            f"Transitions: {risk_transitions} | Avg risk latency: {avg_rk_ms:.3f} ms"
        )
        print(
            "Time by level (s): "
            + ", ".join(f"{k}={v:.2f}s" for k, v in risk_level_time.items())
            + f" | partial={partial_time_sec:.2f}s, unavailable={unavailable_time_sec:.2f}s"
        )
        if top_factors:
            print("Dominant risk factors: " + ", ".join(f"{k} ({v}x)" for k, v in top_factors))
    if enable_safety_alerts and combined.alerts is not None:
        final_alerts = last_result.alerts if last_result is not None else None
        avg_alt_ms = (
            round(sum(alert_latencies_ms) / len(alert_latencies_ms), 3)
            if alert_latencies_ms
            else 0.0
        )
        print("--- Safety Alerts Summary ---")
        if final_alerts is not None:
            all_alerts = list(final_alerts.active_alerts) + list(final_alerts.recent_alerts)
            by_sev: dict[str, int] = {}
            by_cat: dict[str, int] = {}
            seen_ids: set[str] = set()
            for alt in all_alerts:
                if alt.alert_id in seen_ids:
                    continue
                seen_ids.add(alt.alert_id)
                by_sev[alt.severity.value] = by_sev.get(alt.severity.value, 0) + 1
                by_cat[alt.category.value] = by_cat.get(alt.category.value, 0) + 1
            sev_str = ", ".join(f"{k}={v}" for k, v in sorted(by_sev.items())) or "none"
            cat_str = ", ".join(f"{k}={v}" for k, v in sorted(by_cat.items())) or "none"
            print(
                f"Total unique alerts: {final_alerts.total_unique_alerts} | "
                f"Escalations: {final_alerts.total_escalations} | "
                f"Audio played: {final_alerts.total_audio_played} | "
                f"Suppressed duplicates: {final_alerts.suppressed_duplicate_count}"
            )
            print(f"Alerts by severity: {sev_str}")
            print(f"Alerts by category: {cat_str}")
            print(
                f"Completed incidents: {len(final_alerts.recent_incidents)} | "
                f"Unresolved active incidents: {len(final_alerts.active_incidents)} | "
                f"Rest recommended: {'yes' if rest_triggered else 'no'}"
            )
        print(
            f"Avg alert evaluation latency: {avg_alt_ms:.3f} ms | "
            f"Audio worker running: {combined.alerts.audio_service.is_running}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SafeDrive Cockpit 2.0 Combined Driver Monitor Demo")
    parser.add_argument("--driver-id", default="default", help="Selected driver profile ID.")
    parser.add_argument("--recalibrate-attention", action="store_true", help="Recalibrate neutral orientation.")
    parser.add_argument("--recalibrate-fatigue", action="store_true", help="Recalibrate EAR/MAR baselines.")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional auto-exit duration (sec).")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirrored webcam preview.")
    parser.add_argument(
        "--enable-object-detection",
        action="store_true",
        help="Run background YOLO mobile phone detection alongside fatigue and attention.",
    )
    parser.add_argument(
        "--enable-activity-detection",
        action="store_true",
        help="Enable phone activity estimation (automatically enables YOLO phone detection).",
    )
    parser.add_argument(
        "--enable-risk-engine",
        action="store_true",
        help="Enable multi-signal risk scoring (automatically enables object & activity monitoring).",
    )
    parser.add_argument(
        "--enable-safety-alerts",
        action="store_true",
        help="Enable intelligent safety alerts, recommendations, incidents, and audio cues.",
    )
    parser.add_argument(
        "--mute-alerts",
        action="store_true",
        help="Mute audible alert cues for stationary testing.",
    )
    parser.add_argument(
        "--show-regions",
        action="store_true",
        help="Draw driver-relative interaction region debug boxes on the preview.",
    )
    parser.add_argument(
        "--object-confidence",
        type=float,
        default=None,
        help="Optional confidence threshold override for YOLO detection.",
    )
    parser.add_argument(
        "--object-fps",
        type=float,
        default=None,
        help="Optional sampling rate (Hz) override for YOLO detection.",
    )

    args = parser.parse_args()
    return run_combined_demo(
        driver_id=args.driver_id,
        recalibrate_attention=args.recalibrate_attention,
        recalibrate_fatigue=args.recalibrate_fatigue,
        duration_sec=args.duration,
        headless=args.headless,
        mirrored=not args.no_mirror,
        enable_object_detection=args.enable_object_detection,
        enable_activity_detection=args.enable_activity_detection,
        enable_risk_engine=args.enable_risk_engine,
        enable_safety_alerts=args.enable_safety_alerts,
        mute_alerts=args.mute_alerts,
        show_regions=args.show_regions,
        object_confidence=args.object_confidence,
        object_fps=args.object_fps,
    )


if __name__ == "__main__":
    raise SystemExit(main())
