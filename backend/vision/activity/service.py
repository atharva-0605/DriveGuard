"""Evidence-based phone activity assessment service with temporal validation."""

from __future__ import annotations

from collections import deque
import time
from typing import TYPE_CHECKING

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.activity.spatial import (
    analyze_phone_spatial_association,
    compute_driver_interaction_regions,
)
from backend.vision.activity.tracker import LightweightPhoneTracker
from backend.vision.activity.types import (
    ActivityEvent,
    DriverInteractionRegions,
    PhoneActivityAssessment,
    PhoneActivityState,
    PhoneActivitySubtype,
    SpatialAssociation,
    SpatialZone,
    TrackedPhoneEvidence,
)
from backend.vision.landmarks import LandmarkExtractionResult, LandmarkStatus
from backend.vision.object_detection.types import DetectionStatus, ObjectDetectionResult

if TYPE_CHECKING:
    from backend.vision.attention.types import AttentionAssessment


def _build_heuristic_evidence(
    *,
    spatial: SpatialAssociation,
    is_moving: bool,
    obs_count: int,
    attention: "AttentionAssessment | None",
) -> tuple[float, tuple[str, ...], bool]:
    """Compute a transparent heuristic evidence score [0, 1] and supporting indicators.

    Note: This heuristic score is NOT a calibrated probability of phone usage.
    """
    score = 0.0
    evidence: list[str] = []

    if spatial.zone in (SpatialZone.LEFT_EAR_SIDE, SpatialZone.RIGHT_EAR_SIDE):
        score += 0.50
        evidence.append(f"Phone in {spatial.zone.value} region")
    elif spatial.zone == SpatialZone.LOWER_FACE_INTERACTION:
        score += 0.35
        evidence.append("Phone in lower-face interaction region")
    elif spatial.zone == SpatialZone.NEAR_FACE:
        score += 0.25
        evidence.append("Phone near face")
    elif spatial.zone == SpatialZone.LOWER_APPROX_INTERACTION:
        score += 0.20
        evidence.append("Phone in approximate lower interaction region")

    if is_moving:
        score += 0.25
        evidence.append("Phone position changing relative to frame")

    head_supporting = False
    if attention is not None and attention.tracking_valid:
        direction_val = str(getattr(attention.direction, "value", attention.direction))
        if spatial.subtype == PhoneActivitySubtype.NEAR_EAR and direction_val in (
            "looking_left",
            "looking_right",
            "head_tilted",
        ):
            score += 0.20
            head_supporting = True
            evidence.append(f"Supporting head pose ({direction_val})")
        elif spatial.subtype == PhoneActivitySubtype.LOWER_FACE_INTERACTION and direction_val in (
            "looking_down",
            "looking_left",
            "looking_right",
        ):
            score += 0.25
            head_supporting = True
            evidence.append(f"Supporting downward/sideways head pose ({direction_val})")
        elif (
            attention.relative_orientation is not None
            and attention.relative_orientation.pitch >= 0.10
            and spatial.subtype == PhoneActivitySubtype.LOWER_FACE_INTERACTION
        ):
            score += 0.15
            head_supporting = True
            evidence.append("Supporting downward pitch offset")

    if obs_count >= 3:
        score += 0.10
        evidence.append(f"Consistent across {obs_count} YOLO evaluations")

    # False-positive safeguard: stationary phone outside ear-side without head or movement support
    if (
        spatial.subtype != PhoneActivitySubtype.NEAR_EAR
        and not is_moving
        and not head_supporting
    ):
        score = min(score, 0.35)

    return round(min(1.0, score), 3), tuple(evidence), head_supporting


class PhoneActivityMonitoringService:
    """Fuses facial landmarks, attention cues, and deduplicated YOLO detections."""

    def __init__(self, *, settings: Settings | None = None) -> None:
        app_settings = settings or default_settings
        self._settings = app_settings
        self.min_supporting_observations = app_settings.activity_min_supporting_observations
        self.possible_duration_sec = app_settings.activity_possible_duration_sec
        self.sustained_duration_sec = app_settings.activity_sustained_duration_sec
        self.recovery_sec = app_settings.activity_recovery_sec
        self.max_detection_age_sec = app_settings.object_detection_max_age_sec
        self.max_obs_gap_sec = app_settings.activity_max_obs_gap_sec
        self.face_phone_sync_sec = app_settings.activity_face_phone_sync_sec
        self.window_sec = app_settings.activity_window_sec

        self._tracker = LightweightPhoneTracker(
            max_track_age_sec=self.max_detection_age_sec,
            movement_threshold_norm=app_settings.activity_movement_threshold_norm,
        )
        self._state = PhoneActivityState.NO_PHONE_DETECTED
        self._last_yolo_key: tuple[int | None, float] | None = None
        self._last_yolo_ts: float | None = None
        self._last_tracked: list[TrackedPhoneEvidence] = []

        self._active_track_id: int | None = None
        self._active_subtype = PhoneActivitySubtype.NONE
        self._active_start_ts: float | None = None
        self._sustained_counted = False
        self._event_count = 0
        self._events: deque[ActivityEvent] = deque()
        self._recovery_since_ts: float | None = None

    def reset_session(self) -> None:
        """Reset all activity tracking and temporal validation state."""
        self._tracker.reset()
        self._state = PhoneActivityState.NO_PHONE_DETECTED
        self._last_yolo_key = None
        self._last_yolo_ts = None
        self._last_tracked.clear()
        self._active_track_id = None
        self._active_subtype = PhoneActivitySubtype.NONE
        self._active_start_ts = None
        self._sustained_counted = False
        self._event_count = 0
        self._events.clear()
        self._recovery_since_ts = None

    def _prune_events(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._events and self._events[0].end_timestamp < cutoff:
            self._events.popleft()

    def _close_active_episode(self, now: float) -> None:
        if self._sustained_counted and self._active_start_ts is not None and self._active_track_id is not None:
            self._events.append(
                ActivityEvent(
                    track_id=self._active_track_id,
                    subtype=self._active_subtype,
                    start_timestamp=self._active_start_ts,
                    end_timestamp=now,
                    duration_sec=round(max(0.0, now - self._active_start_ts), 3),
                )
            )
        self._active_track_id = None
        self._active_subtype = PhoneActivitySubtype.NONE
        self._active_start_ts = None
        self._sustained_counted = False

    def _invalidate_in_progress(self, now: float) -> None:
        self._close_active_episode(now)
        self._recovery_since_ts = None

    def _select_best_candidate(
        self,
        tracked: list[TrackedPhoneEvidence],
    ) -> TrackedPhoneEvidence | None:
        if not tracked:
            return None
        return max(
            tracked,
            key=lambda item: (
                1 if item.spatial.is_associated else 0,
                item.heuristic_evidence_score,
                item.observation_count,
                item.detection.confidence,
            ),
        )

    def _evaluate_fresh_tracked(
        self,
        landmarks: LandmarkExtractionResult,
        object_detection: ObjectDetectionResult,
        attention: AttentionAssessment | None,
        regions: DriverInteractionRegions,
        frame_size: tuple[int, int],
        now: float,
    ) -> list[TrackedPhoneEvidence]:
        assert landmarks.data is not None
        yolo_key = (object_detection.frame_id, object_detection.timestamp)
        is_new_yolo = yolo_key != self._last_yolo_key

        if is_new_yolo:
            # Check gap between consecutive YOLO evaluations.
            if (
                self._last_yolo_ts is not None
                and (object_detection.timestamp - self._last_yolo_ts) > self.max_obs_gap_sec
            ):
                self._tracker.reset()
                self._invalidate_in_progress(now)

            self._last_yolo_key = yolo_key
            self._last_yolo_ts = object_detection.timestamp

            track_map = self._tracker.update(
                object_detection.detections,
                frame_size=frame_size,
                timestamp=object_detection.timestamp,
            )
            tracked: list[TrackedPhoneEvidence] = []
            for idx, det in enumerate(object_detection.detections):
                tid, obs_count, age_sec, step_disp, path_len, is_moving = track_map[idx]
                spatial = analyze_phone_spatial_association(
                    det, landmarks.data.landmarks, regions, frame_size
                )
                score, _ev, _hs = _build_heuristic_evidence(
                    spatial=spatial,
                    is_moving=is_moving,
                    obs_count=obs_count,
                    attention=attention,
                )
                tracked.append(
                    TrackedPhoneEvidence(
                        track_id=tid,
                        detection=det,
                        spatial=spatial,
                        observation_count=obs_count,
                        age_sec=age_sec,
                        step_displacement_norm=step_disp,
                        path_length_norm=path_len,
                        is_moving=is_moving,
                        heuristic_evidence_score=score,
                    )
                )
            self._last_tracked = tracked
            return tracked

        # Same YOLO observation seen on intermediate facial frame:
        # re-evaluate spatial geometry against latest face landmarks WITHOUT incrementing observation counts!
        refreshed: list[TrackedPhoneEvidence] = []
        for prev in self._last_tracked:
            spatial = analyze_phone_spatial_association(
                prev.detection, landmarks.data.landmarks, regions, frame_size
            )
            score, _ev, _hs = _build_heuristic_evidence(
                spatial=spatial,
                is_moving=prev.is_moving,
                obs_count=prev.observation_count,
                attention=attention,
            )
            refreshed.append(
                TrackedPhoneEvidence(
                    track_id=prev.track_id,
                    detection=prev.detection,
                    spatial=spatial,
                    observation_count=prev.observation_count,
                    age_sec=prev.age_sec,
                    step_displacement_norm=prev.step_displacement_norm,
                    path_length_norm=prev.path_length_norm,
                    is_moving=prev.is_moving,
                    heuristic_evidence_score=score,
                )
            )
        self._last_tracked = refreshed
        return refreshed

    def update(
        self,
        *,
        landmarks: LandmarkExtractionResult,
        object_detection: ObjectDetectionResult | None,
        attention: "AttentionAssessment | None" = None,
        timestamp: float | None = None,
    ) -> PhoneActivityAssessment:
        """Evaluate possible driver phone activity from face landmarks and YOLO detections."""
        now = (
            landmarks.data.timestamp
            if (timestamp is None and landmarks.data is not None)
            else (time.monotonic() if timestamp is None else timestamp)
        )
        self._prune_events(now)

        # 1. Facial tracking must be valid to build driver-relative spatial regions.
        if landmarks.status != LandmarkStatus.OK or landmarks.data is None:
            self._invalidate_in_progress(now)
            self._state = PhoneActivityState.TRACKING_UNAVAILABLE
            return PhoneActivityAssessment(
                timestamp=now,
                state=self._state,
                subtype=PhoneActivitySubtype.NONE,
                associated_track_id=None,
                detection_confidence=None,
                spatial_association=None,
                regions=None,
                supporting_evidence=(),
                heuristic_evidence_score=0.0,
                current_activity_duration_sec=0.0,
                activity_event_count=self._event_count,
                activities_in_window=len(self._events),
                observation_fresh=False,
                tracking_available=False,
                reasons=(landmarks.message,),
                message=f"Activity estimation unavailable: {landmarks.message}",
            )

        frame_size = landmarks.data.frame_size or (
            self._settings.frame_width,
            self._settings.frame_height,
        )
        regions = compute_driver_interaction_regions(landmarks.data.landmarks, frame_size)

        # 2. Object detection must be available, fresh, and temporally synced with face landmarks.
        if object_detection is None or not object_detection.available or object_detection.status in (
            DetectionStatus.UNAVAILABLE,
            DetectionStatus.STALE,
        ):
            self._invalidate_in_progress(now)
            self._state = PhoneActivityState.INSUFFICIENT_EVIDENCE
            reason = (
                object_detection.message
                if object_detection is not None
                else "Object detection unavailable."
            )
            return PhoneActivityAssessment(
                timestamp=now,
                state=self._state,
                subtype=PhoneActivitySubtype.NONE,
                associated_track_id=None,
                detection_confidence=None,
                spatial_association=None,
                regions=regions,
                supporting_evidence=(),
                heuristic_evidence_score=0.0,
                current_activity_duration_sec=0.0,
                activity_event_count=self._event_count,
                activities_in_window=len(self._events),
                observation_fresh=False,
                tracking_available=True,
                reasons=(reason,),
                message=f"Insufficient object evidence: {reason}",
            )

        det_age = now - object_detection.timestamp
        face_sync_diff = abs(landmarks.data.timestamp - object_detection.timestamp)
        if det_age > self.max_detection_age_sec or face_sync_diff > self.face_phone_sync_sec:
            self._invalidate_in_progress(now)
            self._state = PhoneActivityState.INSUFFICIENT_EVIDENCE
            reason = (
                f"Phone and face observations not fresh/synchronized "
                f"(age={det_age:.2f}s, sync_diff={face_sync_diff:.2f}s)."
            )
            return PhoneActivityAssessment(
                timestamp=now,
                state=self._state,
                subtype=PhoneActivitySubtype.NONE,
                associated_track_id=None,
                detection_confidence=None,
                spatial_association=None,
                regions=regions,
                supporting_evidence=(),
                heuristic_evidence_score=0.0,
                current_activity_duration_sec=0.0,
                activity_event_count=self._event_count,
                activities_in_window=len(self._events),
                observation_fresh=False,
                tracking_available=True,
                reasons=(reason,),
                message=reason,
            )

        # 3. Handle zero detections (with recovery hysteresis if previously active).
        if object_detection.status == DetectionStatus.NO_DETECTIONS or not object_detection.detections:
            yolo_key = (object_detection.frame_id, object_detection.timestamp)
            if yolo_key != self._last_yolo_key:
                self._last_yolo_key = yolo_key
                self._last_yolo_ts = object_detection.timestamp
                self._last_tracked = []
                self._tracker.prune_stale(object_detection.timestamp)

            if self._state in (
                PhoneActivityState.POSSIBLE_PHONE_USAGE,
                PhoneActivityState.SUSTAINED_SUSPECTED_USAGE,
            ):
                if self._recovery_since_ts is None:
                    self._recovery_since_ts = now
                if (now - self._recovery_since_ts) < self.recovery_sec:
                    return PhoneActivityAssessment(
                        timestamp=now,
                        state=self._state,
                        subtype=self._active_subtype,
                        associated_track_id=self._active_track_id,
                        detection_confidence=None,
                        spatial_association=None,
                        regions=regions,
                        supporting_evidence=("Recovering after phone left view...",),
                        heuristic_evidence_score=0.0,
                        current_activity_duration_sec=0.0,
                        activity_event_count=self._event_count,
                        activities_in_window=len(self._events),
                        observation_fresh=True,
                        tracking_available=True,
                        reasons=("No phone currently visible; holding recovery hysteresis.",),
                        message="Phone removed; verifying recovery...",
                    )

            self._invalidate_in_progress(now)
            self._state = PhoneActivityState.NO_PHONE_DETECTED
            return PhoneActivityAssessment(
                timestamp=now,
                state=self._state,
                subtype=PhoneActivitySubtype.NONE,
                associated_track_id=None,
                detection_confidence=None,
                spatial_association=None,
                regions=regions,
                supporting_evidence=(),
                heuristic_evidence_score=0.0,
                current_activity_duration_sec=0.0,
                activity_event_count=self._event_count,
                activities_in_window=len(self._events),
                observation_fresh=True,
                tracking_available=True,
                reasons=("No mobile phone detected in frame.",),
                message="No phone detected.",
            )

        # 4. Evaluate tracked phone detections and choose best driver-associated candidate.
        tracked = self._evaluate_fresh_tracked(
            landmarks, object_detection, attention, regions, frame_size, now
        )
        best = self._select_best_candidate(tracked)
        assert best is not None

        score, evidence, head_supporting = _build_heuristic_evidence(
            spatial=best.spatial,
            is_moving=best.is_moving,
            obs_count=best.observation_count,
            attention=attention,
        )

        # Outside driver interaction region -> PHONE_PRESENT only.
        if not best.spatial.is_associated:
            self._invalidate_in_progress(now)
            self._state = PhoneActivityState.PHONE_PRESENT
            reason = f"Phone visible outside driver interaction region ({best.spatial.zone.value})."
            return PhoneActivityAssessment(
                timestamp=now,
                state=self._state,
                subtype=PhoneActivitySubtype.NONE,
                associated_track_id=best.track_id,
                detection_confidence=best.detection.confidence,
                spatial_association=best.spatial,
                regions=regions,
                supporting_evidence=evidence,
                heuristic_evidence_score=score,
                current_activity_duration_sec=0.0,
                activity_event_count=self._event_count,
                activities_in_window=len(self._events),
                observation_fresh=True,
                tracking_available=True,
                reasons=(reason,),
                message=reason,
            )

        # False-positive safeguard for stationary phones without supporting evidence.
        is_ear = best.spatial.subtype == PhoneActivitySubtype.NEAR_EAR
        has_usage_evidence = is_ear or best.is_moving or head_supporting

        if not has_usage_evidence:
            self._invalidate_in_progress(now)
            self._state = PhoneActivityState.PHONE_PRESENT
            reason = (
                "Phone stationary near driver without movement or head-pose evidence "
                "(possible mounted/resting phone)."
            )
            return PhoneActivityAssessment(
                timestamp=now,
                state=self._state,
                subtype=PhoneActivitySubtype.AMBIGUOUS_INTERACTION,
                associated_track_id=best.track_id,
                detection_confidence=best.detection.confidence,
                spatial_association=best.spatial,
                regions=regions,
                supporting_evidence=evidence,
                heuristic_evidence_score=score,
                current_activity_duration_sec=0.0,
                activity_event_count=self._event_count,
                activities_in_window=len(self._events),
                observation_fresh=True,
                tracking_available=True,
                reasons=(reason,),
                message=reason,
            )

        # Maintain per-track continuous activity duration (never mixing unrelated phone tracks).
        self._recovery_since_ts = None
        if self._active_track_id != best.track_id:
            self._close_active_episode(now)
            self._active_track_id = best.track_id
            self._active_start_ts = object_detection.timestamp
            self._active_subtype = best.spatial.subtype
            self._sustained_counted = False
        else:
            self._active_subtype = best.spatial.subtype

        assert self._active_start_ts is not None
        active_dur = round(max(0.0, object_detection.timestamp - self._active_start_ts), 3)

        enough_obs = best.observation_count >= self.min_supporting_observations
        if enough_obs and active_dur >= self.sustained_duration_sec:
            self._state = PhoneActivityState.SUSTAINED_SUSPECTED_USAGE
            if not self._sustained_counted:
                self._event_count += 1
                self._sustained_counted = True
            msg = (
                f"Sustained suspected phone activity ({best.spatial.subtype.value}, "
                f"{active_dur:.1f}s, {best.observation_count} obs)."
            )
        elif enough_obs and active_dur >= self.possible_duration_sec:
            self._state = PhoneActivityState.POSSIBLE_PHONE_USAGE
            msg = (
                f"Possible phone usage ({best.spatial.subtype.value}, "
                f"{active_dur:.1f}s, {best.observation_count} obs)."
            )
        else:
            self._state = PhoneActivityState.PHONE_PRESENT
            msg = (
                f"Phone near driver ({best.spatial.subtype.value}); "
                f"validating ({best.observation_count}/{self.min_supporting_observations} obs, {active_dur:.1f}s)."
            )

        return PhoneActivityAssessment(
            timestamp=now,
            state=self._state,
            subtype=best.spatial.subtype,
            associated_track_id=best.track_id,
            detection_confidence=best.detection.confidence,
            spatial_association=best.spatial,
            regions=regions,
            supporting_evidence=evidence,
            heuristic_evidence_score=score,
            current_activity_duration_sec=active_dur,
            activity_event_count=self._event_count,
            activities_in_window=len(self._events) + (1 if self._sustained_counted else 0),
            observation_fresh=True,
            tracking_available=True,
            reasons=evidence or (msg,),
            message=msg,
        )
