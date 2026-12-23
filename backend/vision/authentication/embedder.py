"""SFace facial alignment, embedding extraction, and similarity comparison."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.core.config import Settings, settings as default_settings
from backend.vision.authentication.types import FaceDetectionResult, ModelLoadError

SFACE_EMBEDDING_DIM = 128


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Validate and L2-normalize a 128-D SFace embedding vector."""
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if arr.size != SFACE_EMBEDDING_DIM:
        raise ValueError(
            f"Expected {SFACE_EMBEDDING_DIM}-D embedding vector, got shape {embedding.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding contains NaN or infinite values.")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Embedding has zero magnitude and cannot be normalized.")
    return (arr / norm).astype(np.float32, copy=False)


def cosine_similarity(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two normalized embeddings."""
    vec_a = normalize_embedding(embedding_a)
    vec_b = normalize_embedding(embedding_b)
    score = float(np.dot(vec_a, vec_b))
    return max(-1.0, min(1.0, score))


class SFaceEmbedder:
    """Facial alignment and feature extraction backed by OpenCV FaceRecognizerSF."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        settings: Settings | None = None,
        recognizer_handle: Any | None = None,
    ) -> None:
        app_settings = settings or default_settings
        self.model_path = (model_path or app_settings.sface_model_path).resolve()

        if recognizer_handle is not None:
            self._recognizer = recognizer_handle
            return

        if not self.model_path.is_file():
            raise ModelLoadError(
                f"SFace model not found at {self.model_path}. "
                "Run `python scripts/download_models.py` first."
            )
        if self.model_path.stat().st_size < 1024:
            raise ModelLoadError(
                f"SFace model at {self.model_path} is too small to be a valid ONNX binary."
            )

        try:
            self._recognizer = cv2.FaceRecognizerSF.create(model=str(self.model_path), config="")
        except Exception as exc:
            raise ModelLoadError(f"Failed to load SFace model from {self.model_path}: {exc}") from exc

        if self._recognizer is None:
            raise ModelLoadError(f"OpenCV returned None for SFace model at {self.model_path}.")

    def extract_embedding(
        self,
        frame: np.ndarray,
        detection: FaceDetectionResult,
    ) -> np.ndarray:
        """Align the detected face and return a normalized 128-D float32 embedding."""
        aligned = self._recognizer.alignCrop(frame, detection.raw_detection)
        raw_feature = self._recognizer.feature(aligned)
        return normalize_embedding(raw_feature)
