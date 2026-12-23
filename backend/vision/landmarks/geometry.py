"""Reusable facial landmark geometry helpers (aspect-ratio-aware EAR, MAR, head pose)."""

import math

import numpy as np

from backend.vision.landmarks.types import HeadOrientation

# Canonical MediaPipe 6-point eye contour indices
RIGHT_EYE_INDICES: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
LEFT_EYE_INDICES: tuple[int, ...] = (362, 385, 387, 263, 373, 380)

# Canonical MediaPipe 8-point inner-lip contour indices:
# p0=78 (left corner), p4=308 (right corner),
# vertical inner chords: (82, 87), (13, 14), (312, 317)
INNER_MOUTH_INDICES: tuple[int, ...] = (78, 82, 13, 312, 308, 317, 14, 87)

# Reusable pose/mouth landmark indices
NOSE_TIP_INDEX = 1
FOREHEAD_INDEX = 10
CHIN_INDEX = 152
RIGHT_CHEEK_INDEX = 234
LEFT_CHEEK_INDEX = 454
MOUTH_INDICES: tuple[int, ...] = INNER_MOUTH_INDICES

MIN_LANDMARK_COUNT = 468


def _validate_frame_size(frame_size: tuple[int, int] | None) -> tuple[float, float]:
    if frame_size is None:
        return (1.0, 1.0)
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError(f"frame_size dimensions must be positive, got {frame_size}.")
    return (float(width), float(height))


def _scale_xy(points: np.ndarray, frame_size: tuple[int, int] | None) -> np.ndarray:
    sx, sy = _validate_frame_size(frame_size)
    scaled = np.asarray(points, dtype=np.float32).copy()
    scaled[:, 0] *= sx
    scaled[:, 1] *= sy
    return scaled


def validate_landmarks_array(landmarks: np.ndarray) -> np.ndarray:
    """Validate an (N, 2+) landmark coordinate array."""
    arr = np.asarray(landmarks, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < MIN_LANDMARK_COUNT or arr.shape[1] < 2:
        raise ValueError(
            f"Expected landmark array of shape (>={MIN_LANDMARK_COUNT}, >=2), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr[:, :2])):
        raise ValueError("Landmark coordinates contain NaN or infinite values.")
    return arr


def extract_eye_coordinates(
    landmarks: np.ndarray,
    indices: tuple[int, ...],
    *,
    frame_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Extract (6, 2) eye contour coordinates, scaled by frame_size when provided."""
    arr = validate_landmarks_array(landmarks)
    return _scale_xy(arr[list(indices), :2], frame_size)


def extract_mouth_coordinates(
    landmarks: np.ndarray,
    indices: tuple[int, ...] = INNER_MOUTH_INDICES,
    *,
    frame_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Extract (8, 2) inner-mouth coordinates, scaled by frame_size when provided."""
    arr = validate_landmarks_array(landmarks)
    return _scale_xy(arr[list(indices), :2], frame_size)


def compute_ear(
    eye_points: np.ndarray,
    *,
    frame_size: tuple[int, int] | None = None,
) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 ordered (x, y) eye coordinates."""
    pts = _scale_xy(eye_points, frame_size)
    if pts.shape != (6, 2):
        raise ValueError(f"Expected 6x2 eye coordinates for EAR, got shape {pts.shape}.")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Eye coordinates contain NaN or infinite values.")

    horizontal = float(np.linalg.norm(pts[0] - pts[3]))
    if horizontal <= 1e-6:
        raise ValueError("Eye horizontal width is near zero; invalid eye landmarks.")

    vertical_a = float(np.linalg.norm(pts[1] - pts[5]))
    vertical_b = float(np.linalg.norm(pts[2] - pts[4]))
    ear = (vertical_a + vertical_b) / (2.0 * horizontal)
    return round(ear, 4)


def compute_mar(
    mouth_points: np.ndarray,
    *,
    frame_size: tuple[int, int] | None = None,
) -> float:
    """Compute Mouth Aspect Ratio (MAR) from 8 ordered inner-mouth coordinates."""
    pts = _scale_xy(mouth_points, frame_size)
    if pts.shape != (8, 2):
        raise ValueError(f"Expected 8x2 inner-mouth coordinates for MAR, got shape {pts.shape}.")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Mouth coordinates contain NaN or infinite values.")

    horizontal = float(np.linalg.norm(pts[0] - pts[4]))
    if horizontal <= 1e-6:
        raise ValueError("Mouth horizontal width is near zero; invalid mouth landmarks.")

    vertical_a = float(np.linalg.norm(pts[1] - pts[7]))
    vertical_b = float(np.linalg.norm(pts[2] - pts[6]))
    vertical_c = float(np.linalg.norm(pts[3] - pts[5]))
    mar = (vertical_a + vertical_b + vertical_c) / (3.0 * horizontal)
    return round(mar, 4)


def estimate_head_orientation(
    landmarks: np.ndarray,
    *,
    frame_size: tuple[int, int] | None = None,
) -> HeadOrientation:
    """Estimate normalized yaw, pitch, and roll from key facial landmarks."""
    arr = validate_landmarks_array(landmarks)
    scaled = _scale_xy(arr[:, :2], frame_size)
    nose = scaled[NOSE_TIP_INDEX]
    left_cheek = scaled[LEFT_CHEEK_INDEX]
    right_cheek = scaled[RIGHT_CHEEK_INDEX]
    forehead = scaled[FOREHEAD_INDEX]
    chin = scaled[CHIN_INDEX]

    half_width = float(np.linalg.norm(left_cheek - right_cheek)) * 0.5
    if half_width <= 1e-6:
        raise ValueError("Face cheek span is near zero; invalid facial landmarks.")

    cheek_mid_x = float(left_cheek[0] + right_cheek[0]) * 0.5
    yaw = float(nose[0] - cheek_mid_x) / half_width

    face_height = float(np.linalg.norm(chin - forehead))
    if face_height <= 1e-6:
        raise ValueError("Face vertical span is near zero; invalid facial landmarks.")

    vertical_mid_y = float(forehead[1] + chin[1]) * 0.5
    pitch = float(nose[1] - vertical_mid_y) / (face_height * 0.5)

    eye_r_outer = scaled[33]
    eye_l_outer = scaled[263]
    roll_rad = math.atan2(
        float(eye_l_outer[1] - eye_r_outer[1]),
        float(eye_l_outer[0] - eye_r_outer[0]),
    )
    roll_deg = math.degrees(roll_rad)

    return HeadOrientation(
        yaw=round(yaw, 4),
        pitch=round(pitch, 4),
        roll=round(roll_deg, 2),
    )
