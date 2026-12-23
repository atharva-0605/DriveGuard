"""Aspect-ratio-preserving letterbox preprocessing and blob preparation for YOLO."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class LetterboxMetadata:
    """Geometric transformation parameters needed to restore original frame coordinates."""

    scale: float
    pad_x: float
    pad_y: float
    input_size: int
    orig_width: int
    orig_height: int


def letterbox_image(
    frame: np.ndarray,
    *,
    input_size: int = 320,
    pad_value: int = 114,
) -> tuple[np.ndarray, LetterboxMetadata]:
    """Resize frame with aspect ratio preserved and center-pad to (input_size, input_size)."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a non-empty 3-channel BGR image array.")
    if input_size <= 0:
        raise ValueError(f"input_size must be positive, got {input_size}.")

    orig_h, orig_w = frame.shape[:2]
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid frame dimensions: {orig_w}x{orig_h}.")

    scale = min(float(input_size) / float(orig_w), float(input_size) / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = (
        cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_w, new_h) != (orig_w, orig_h)
        else frame
    )

    dw = input_size - new_w
    dh = input_size - new_h
    left = dw // 2
    right = dw - left
    top = dh // 2
    bottom = dh - top

    letterboxed = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )

    return letterboxed, LetterboxMetadata(
        scale=scale,
        pad_x=float(left),
        pad_y=float(top),
        input_size=input_size,
        orig_width=orig_w,
        orig_height=orig_h,
    )


def prepare_yolo_blob(letterboxed: np.ndarray) -> np.ndarray:
    """Convert letterboxed BGR uint8 image to NCHW float32 RGB normalized [0, 1] blob."""
    if letterboxed is None or letterboxed.ndim != 3 or letterboxed.shape[2] != 3:
        raise ValueError("Expected a 3-channel letterboxed BGR image.")
    h, w = letterboxed.shape[:2]
    return cv2.dnn.blobFromImage(
        letterboxed,
        scalefactor=1.0 / 255.0,
        size=(w, h),
        mean=(0.0, 0.0, 0.0),
        swapRB=True,
        crop=False,
    )
