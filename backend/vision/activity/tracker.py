"""Lightweight multi-phone track association and bounded movement history."""

from collections import deque
from dataclasses import dataclass, field
import math

from backend.vision.object_detection.types import DetectedObject


def _bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    union = float(aw * ah + bw * bh - inter)
    return inter / union if union > 0.0 else 0.0


@dataclass(slots=True)
class _PhoneTrack:
    track_id: int
    last_bbox: tuple[int, int, int, int]
    first_seen_ts: float
    last_seen_ts: float
    observation_count: int = 1
    centers_norm: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=12))
    step_displacement_norm: float = 0.0
    path_length_norm: float = 0.0


class LightweightPhoneTracker:
    """Short-lived greedy IoU + normalized-displacement tracker for detected phones."""

    def __init__(
        self,
        *,
        max_track_age_sec: float = 1.2,
        max_center_jump_norm: float = 0.35,
        min_iou: float = 0.12,
        movement_threshold_norm: float = 0.06,
    ) -> None:
        self.max_track_age_sec = max_track_age_sec
        self.max_center_jump_norm = max_center_jump_norm
        self.min_iou = min_iou
        self.movement_threshold_norm = movement_threshold_norm
        self._next_track_id = 1
        self._tracks: dict[int, _PhoneTrack] = {}

    def reset(self) -> None:
        """Clear all active phone tracks."""
        self._tracks.clear()
        self._next_track_id = 1

    def prune_stale(self, now: float) -> None:
        """Drop tracks not observed within max_track_age_sec."""
        expired = [
            tid
            for tid, trk in self._tracks.items()
            if (now - trk.last_seen_ts) > self.max_track_age_sec
        ]
        for tid in expired:
            del self._tracks[tid]

    def update(
        self,
        detections: tuple[DetectedObject, ...] | list[DetectedObject],
        *,
        frame_size: tuple[int, int],
        timestamp: float,
    ) -> dict[int, tuple[int, float, float, float, bool]]:
        """Associate detections to tracks and return per-detection track metrics.

        Returns mapping: detection_index -> (track_id, obs_count, age_sec, step_disp, path_len, is_moving).
        """
        self.prune_stale(timestamp)
        if not detections:
            return {}

        frame_w, frame_h = frame_size
        frame_diag = max(1.0, math.hypot(float(frame_w), float(frame_h)))

        det_centers = [
            ((d.bbox[0] + d.bbox[2] * 0.5) / frame_diag, (d.bbox[1] + d.bbox[3] * 0.5) / frame_diag)
            for d in detections
        ]

        candidates: list[tuple[float, int, int]] = []
        for det_idx, det in enumerate(detections):
            dcx, dcy = det_centers[det_idx]
            for tid, trk in self._tracks.items():
                iou = _bbox_iou(det.bbox, trk.last_bbox)
                tcx, tcy = trk.centers_norm[-1]
                disp = math.hypot(dcx - tcx, dcy - tcy)
                if iou >= self.min_iou or disp <= self.max_center_jump_norm:
                    score = iou + max(0.0, 1.0 - disp / max(self.max_center_jump_norm, 1e-6)) * 0.5
                    candidates.append((score, det_idx, tid))

        candidates.sort(key=lambda item: item[0], reverse=True)
        assigned_dets: set[int] = set()
        assigned_tracks: set[int] = set()
        results: dict[int, tuple[int, int, float, float, float, bool]] = {}

        for _score, det_idx, tid in candidates:
            if det_idx in assigned_dets or tid in assigned_tracks:
                continue
            assigned_dets.add(det_idx)
            assigned_tracks.add(tid)

            trk = self._tracks[tid]
            det = detections[det_idx]
            dcx, dcy = det_centers[det_idx]
            tcx, tcy = trk.centers_norm[-1]
            step_disp = math.hypot(dcx - tcx, dcy - tcy)

            trk.last_bbox = det.bbox
            trk.last_seen_ts = timestamp
            trk.observation_count += 1
            trk.centers_norm.append((dcx, dcy))
            trk.step_displacement_norm = step_disp

            pts = list(trk.centers_norm)
            path_len = sum(
                math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
                for i in range(1, len(pts))
            )
            trk.path_length_norm = path_len
            is_moving = (
                path_len >= self.movement_threshold_norm or step_disp >= (self.movement_threshold_norm * 0.45)
            )
            results[det_idx] = (
                tid,
                trk.observation_count,
                round(max(0.0, timestamp - trk.first_seen_ts), 3),
                round(step_disp, 4),
                round(path_len, 4),
                is_moving,
            )

        for det_idx, det in enumerate(detections):
            if det_idx in assigned_dets:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            trk = _PhoneTrack(
                track_id=tid,
                last_bbox=det.bbox,
                first_seen_ts=timestamp,
                last_seen_ts=timestamp,
            )
            trk.centers_norm.append(det_centers[det_idx])
            self._tracks[tid] = trk
            results[det_idx] = (tid, 1, 0.0, 0.0, 0.0, False)

        return results
