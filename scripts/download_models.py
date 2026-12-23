"""Reproducible downloader and integrity verifier for Phase 2.1 ONNX models."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

import cv2
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings  # noqa: E402


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a required pretrained ONNX model."""

    key: str
    name: str
    version: str
    subdir: str
    filename: str
    url: str
    license_name: str
    min_bytes: int
    expected_sha256: str | None = None
    input_dimensions: str | None = None
    class_mapping: str | None = None
    inference_backend: str | None = None


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="yunet",
        name="YuNet Face Detection",
        version="2026may",
        subdir="face_detection",
        filename="face_detection_yunet_2026may.onnx",
        url=(
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
            "models/face_detection_yunet/face_detection_yunet_2026may.onnx"
        ),
        license_name="MIT",
        min_bytes=100_000,
        expected_sha256="ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    ),
    ModelSpec(
        key="sface",
        name="SFace Face Recognition",
        version="2021dec",
        subdir="face_recognition",
        filename="face_recognition_sface_2021dec.onnx",
        url=(
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
            "models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        license_name="Apache-2.0",
        min_bytes=1_000_000,
        expected_sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
    ModelSpec(
        key="face_landmarker",
        name="MediaPipe Face Landmarker",
        version="float16-v1",
        subdir="face_landmarks",
        filename="face_landmarker.task",
        url=(
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        ),
        license_name="Apache-2.0",
        min_bytes=1_000_000,
        expected_sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    ModelSpec(
        key="yolo11n",
        name="YOLO11n Object Detection",
        version="v8.4.0",
        subdir="object_detection",
        filename="yolo11n.onnx",
        url="https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.onnx",
        license_name="AGPL-3.0",
        min_bytes=5_000_000,
        expected_sha256="634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b",
        input_dimensions="[1, 3, 320, 320] (dynamic HxW; output [1, 84, 2100] at 320x320)",
        class_mapping="COCO-80 (class 67: cell phone)",
        inference_backend="OpenCV DNN (cv2.dnn.readNetFromONNX)",
    ),
)


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def validate_onnx_binary(file_path: Path, spec: ModelSpec) -> None:
    """Ensure the file is a valid ONNX binary and not an LFS pointer or HTML error."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Model file missing: {file_path}")

    size = file_path.stat().st_size
    if size < spec.min_bytes:
        raise ValueError(
            f"Model {file_path.name} is too small ({size} bytes < {spec.min_bytes}); "
            "it may be a Git LFS pointer or truncated download."
        )

    header = file_path.read_bytes()[:256]
    lowered = header.lstrip().lower()
    if b"git-lfs.github.com/spec" in header or lowered.startswith((b"<html", b"<!doctype")):
        raise ValueError(f"Model {file_path.name} contains pointer/HTML text instead of ONNX binary.")

    if spec.expected_sha256:
        actual = compute_sha256(file_path)
        if actual.lower() != spec.expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {file_path.name}: expected {spec.expected_sha256}, got {actual}."
            )


def verify_model_load(spec: ModelSpec, file_path: Path) -> None:
    """Verify the downloaded model loads cleanly with OpenCV or MediaPipe."""
    if spec.key == "yunet":
        detector = cv2.FaceDetectorYN.create(
            model=str(file_path),
            config="",
            input_size=(320, 320),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5000,
        )
        if detector is None:
            raise RuntimeError(f"OpenCV failed to create FaceDetectorYN from {file_path}")
    elif spec.key == "sface":
        recognizer = cv2.FaceRecognizerSF.create(model=str(file_path), config="")
        if recognizer is None:
            raise RuntimeError(f"OpenCV failed to create FaceRecognizerSF from {file_path}")
    elif spec.key == "face_landmarker":
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=file_path.read_bytes()),
            running_mode=RunningMode.IMAGE,
            num_faces=2,
        )
        with FaceLandmarker.create_from_options(options) as landmarker:
            if landmarker is None:
                raise RuntimeError(f"MediaPipe failed to create FaceLandmarker from {file_path}")
    elif spec.key == "yolo11n":
        import numpy as np

        net = cv2.dnn.readNetFromONNX(str(file_path))
        blob = cv2.dnn.blobFromImage(
            np.zeros((320, 320, 3), dtype=np.uint8),
            1.0 / 255.0,
            (320, 320),
            swapRB=True,
            crop=False,
        )
        net.setInput(blob)
        out = net.forward()
        if out.shape != (1, 84, 2100):
            raise RuntimeError(f"Unexpected YOLO11n output shape {out.shape}, expected (1, 84, 2100).")


def download_file(url: str, destination: Path) -> None:
    """Download a binary file atomically via a temporary part file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "SafeDrive-Cockpit-Downloader/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, tmp_path.open("wb") as out:
            while chunk := response.read(65536):
                out.write(chunk)
        tmp_path.replace(destination)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify YuNet and SFace ONNX models.")
    parser.add_argument("--force", action="store_true", help="Re-download existing model files.")
    args = parser.parse_args()

    model_root = settings.model_dir
    model_root.mkdir(parents=True, exist_ok=True)
    manifest_entries: dict[str, dict[str, object]] = {}

    for spec in MODEL_SPECS:
        target = model_root / spec.subdir / spec.filename
        if args.force or not target.is_file():
            print(f"Downloading {spec.name} ({spec.version}) from {spec.url} ...")
            download_file(spec.url, target)
        else:
            print(f"Found existing {spec.filename}; validating...")

        validate_onnx_binary(target, spec)
        verify_model_load(spec, target)
        sha256 = compute_sha256(target)
        size_bytes = target.stat().st_size
        print(f"Verified {spec.filename}: {size_bytes} bytes | SHA-256: {sha256}")

        entry: dict[str, object] = {
            "name": spec.name,
            "version": spec.version,
            "filename": spec.filename,
            "relative_path": f"{spec.subdir}/{spec.filename}",
            "source_url": spec.url,
            "license": spec.license_name,
            "size_bytes": size_bytes,
            "sha256": sha256,
        }
        if spec.input_dimensions:
            entry["input_dimensions"] = spec.input_dimensions
        if spec.class_mapping:
            entry["class_mapping"] = spec.class_mapping
        if spec.inference_backend:
            entry["inference_backend"] = spec.inference_backend
        manifest_entries[spec.key] = entry

    manifest_path = model_root / "manifest.json"
    manifest_path.write_text(
        json.dumps({"models": manifest_entries}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Model manifest written to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
