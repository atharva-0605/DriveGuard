"""Driver-relative spatial region computation and phone spatial association."""

import math

import numpy as np

from backend.vision.activity.types import (
    DriverInteractionRegions,
    PhoneActivitySubtype,
    SpatialAssociation,
    SpatialZone,
)
from backend.vision.landmarks.geometry import (
    CHIN_INDEX,
    LEFT_CHEEK_INDEX,
    RIGHT_CHEEK_INDEX,
)
from backend.vision.object_detection.types import DetectedObject


def _clip_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int] | None:
    cx1 = max(0, min(frame_w, int(round(x1))))
    cy1 = max(0, min(frame_h, int(round(y1))))
    cx2 = max(0, min(frame_w, int(round(x2))))
    cy2 = max(0, min(frame_h, int(round(y2))))
    w = cx2 - cx1
    h = cy2 - cy1
    if w < 12 or h < 12:
        return None
    return (cx1, cy1, w, h)


def _containment_ratio(
    phone_box: tuple[int, int, int, int],
    region_box: tuple[int, int, int, int] | None,
) -> float:
    """Return fraction of phone_box area overlapping region_box."""
    if region_box is None:
        return 0.0
    px, py, pw, ph = phone_box
    rx, ry, rw, rh = region_box
    if pw <= 0 or ph <= 0 or rw <= 0 or rh <= 0:
        return 0.0
    ix1 = max(px, rx)
    iy1 = max(py, ry)
    ix2 = min(px + pw, rx + rw)
    iy2 = min(py + ph, ry + rh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    return min(1.0, inter / float(pw * ph))


def compute_driver_interaction_regions(
    landmarks: np.ndarray,
    frame_size: tuple[int, int],
) -> DriverInteractionRegions:
    """Build driver-relative spatial regions scaled by face size in original frame coordinates."""
    frame_w, frame_h = frame_size
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError(f"Invalid frame_size {frame_size}.")

    xs = landmarks[:, 0] * float(frame_w)
    ys = landmarks[:, 1] * float(frame_h)

    fx1 = max(0.0, float(np.min(xs)))
    fy1 = max(0.0, float(np.min(ys)))
    fx2 = min(float(frame_w), float(np.max(xs)))
    fy2 = min(float(frame_h), float(np.max(ys)))

    face_w = max(16.0, fx2 - fx1)
    face_h = max(16.0, fy2 - fy1)
    face_cx = (fx1 + fx2) * 0.5

    left_ear_x = float(landmarks[LEFT_CHEEK_INDEX, 0]) * float(frame_w)
    left_ear_y = float(landmarks[LEFT_CHEEK_INDEX, 1]) * float(frame_h)
    right_ear_x = float(landmarks[RIGHT_CHEEK_INDEX, 0]) * float(frame_w)
    right_ear_y = float(landmarks[RIGHT_CHEEK_INDEX, 1]) * float(frame_h)
    chin_y = float(landmarks[CHIN_INDEX, 1]) * float(frame_h)

    face_bbox = (
        int(round(fx1)),
        int(round(fy1)),
        max(1, int(round(face_w))),
        max(1, int(round(face_h))),
    )
    left_ear_region = _clip_box(
        left_ear_x - 0.30 * face_w,
        left_ear_y - 0.55 * face_h,
        left_ear_x + 0.80 * face_w,
        left_ear_y + 0.55 * face_h,
        frame_w,
        frame_h,
    ) or face_bbox
    right_ear_region = _clip_box(
        right_ear_x - 0.80 * face_w,
        right_ear_y - 0.55 * face_h,
        right_ear_x + 0.30 * face_w,
        right_ear_y + 0.55 * face_h,
        frame_w,
        frame_h,
    ) or face_bbox
    near_face_region = _clip_box(
        fx1 - 0.35 * face_w,
        fy1 - 0.25 * face_h,
        fx2 + 0.35 * face_w,
        fy2 + 0.25 * face_h,
        frame_w,
        frame_h,
    ) or face_bbox
    lower_face_region = _clip_box(
        face_cx - 0.90 * face_w,
        chin_y - 0.10 * face_h,
        face_cx + 0.90 * face_w,
        chin_y + 1.00 * face_h,
        frame_w,
        frame_h,
    ) or face_bbox
    lower_approx_region = _clip_box(
        face_cx - 1.15 * face_w,
        chin_y + 1.00 * face_h,
        face_cx + 1.15 * face_w,
        chin_y + 2.00 * face_h,
        frame_w,
        frame_h,
    )

    return DriverInteractionRegions(
        face_bbox=face_bbox,
        face_width=round(face_w, 2),
        face_height=round(face_h, 2),
        left_ear_region=left_ear_region,
        right_ear_region=right_ear_region,
        near_face_region=near_face_region,
        lower_face_region=lower_face_region,
        lower_approx_region=lower_approx_region,
    )


def analyze_phone_spatial_association(
    detection: DetectedObject,
    landmarks: np.ndarray,
    regions: DriverInteractionRegions,
    frame_size: tuple[int, int],
) -> SpatialAssociation:
    """Measure normalized distance and zone association for one detected phone."""
    frame_w, frame_h = frame_size
    px, py, pw, ph = detection.bbox
    phone_cx = px + pw * 0.5
    phone_cy = py + ph * 0.5

    fx, fy, fw, fh = regions.face_bbox
    face_cx = fx + fw * 0.5
    face_cy = fy + fh * 0.5
    face_diag = max(16.0, math.hypot(regions.face_width, regions.face_height))

    left_ear_cx = float(landmarks[LEFT_CHEEK_INDEX, 0]) * float(frame_w)
    left_ear_cy = float(landmarks[LEFT_CHEEK_INDEX, 1]) * float(frame_h)
    right_ear_cx = float(landmarks[RIGHT_CHEEK_INDEX, 0]) * float(frame_w)
    right_ear_cy = float(landmarks[RIGHT_CHEEK_INDEX, 1]) * float(frame_h)

    lfx, lfy, lfw, lfh = regions.lower_face_region
    lower_cx = lfx + lfw * 0.5
    lower_cy = lfy + lfh * 0.5

    dist_face = math.hypot(phone_cx - face_cx, phone_cy - face_cy) / face_diag
    dist_left_ear = math.hypot(phone_cx - left_ear_cx, phone_cy - left_ear_cy) / face_diag
    dist_right_ear = math.hypot(phone_cx - right_ear_cx, phone_cy - right_ear_cy) / face_diag
    dist_ear = min(dist_left_ear, dist_right_ear)
    dist_lower = math.hypot(phone_cx - lower_cx, phone_cy - lower_cy) / face_diag

    left_ear_ov = _containment_ratio(detection.bbox, regions.left_ear_region)
    right_ear_ov = _containment_ratio(detection.bbox, regions.right_ear_region)
    ear_ov = max(left_ear_ov, right_ear_ov)
    near_ov = _containment_ratio(detection.bbox, regions.near_face_region)
    lower_ov = _containment_ratio(detection.bbox, regions.lower_face_region)
    approx_ov = _containment_ratio(detection.bbox, regions.lower_approx_region)

    if ear_ov >= 0.25 or dist_ear <= 0.55:
        zone = (
            SpatialZone.LEFT_EAR_SIDE
            if (left_ear_ov > right_ear_ov or (left_ear_ov == right_ear_ov and dist_left_ear <= dist_right_ear))
            else SpatialZone.RIGHT_EAR_SIDE
        )
        subtype = PhoneActivitySubtype.NEAR_EAR
        associated = True
    elif lower_ov >= 0.25 or dist_lower <= 0.55:
        zone = SpatialZone.LOWER_FACE_INTERACTION
        subtype = PhoneActivitySubtype.LOWER_FACE_INTERACTION
        associated = True
    elif near_ov >= 0.25 or dist_face <= 0.65:
        zone = SpatialZone.NEAR_FACE
        subtype = PhoneActivitySubtype.AMBIGUOUS_INTERACTION
        associated = True
    elif approx_ov >= 0.25:
        zone = SpatialZone.LOWER_APPROX_INTERACTION
        subtype = PhoneActivitySubtype.LOWER_FACE_INTERACTION
        associated = True
    else:
        zone = SpatialZone.OUTSIDE_DRIVER_REGION
        subtype = PhoneActivitySubtype.NONE
        associated = False

    return SpatialAssociation(
        zone=zone,
        subtype=subtype,
        normalized_distance_to_face=round(dist_face, 3),
        normalized_distance_to_ear=round(dist_ear, 3),
        normalized_distance_to_lower_face=round(dist_lower, 3),
        ear_overlap_ratio=round(ear_ov, 3),
        near_face_overlap_ratio=round(near_ov, 3),
        lower_region_overlap_ratio=round(max(lower_ov, approx_ov), 3),
        is_associated=associated,
    )
