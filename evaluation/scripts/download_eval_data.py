"""Reproducible downloader and integrity verifier for Phase 8.1 public datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "evaluation" / "config.json"
DATA_DIR = ROOT_DIR / "evaluation" / "data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "SafeDrive-Eval/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def ensure_datasets() -> dict[str, dict[str, object]]:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest: dict[str, dict[str, object]] = {}

    att_cfg = config["datasets"]["att_orl_faces"]
    att_zip = download_if_missing(att_cfg["url"], DATA_DIR / "att_faces.zip")
    att_dir = DATA_DIR / "att_faces"
    if not (att_dir / "s1" / "1.pgm").is_file():
        with zipfile.ZipFile(att_zip, "r") as zf:
            zf.extractall(att_dir)
    manifest["att_orl_faces"] = {
        "url": att_cfg["url"],
        "license": att_cfg["license"],
        "archive_bytes": att_zip.stat().st_size,
        "archive_sha256": sha256_file(att_zip),
        "extracted_images": len(list(att_dir.rglob("*.pgm"))),
    }

    coco_cfg = config["datasets"]["coco128"]
    coco_zip = download_if_missing(coco_cfg["url"], DATA_DIR / "coco128.zip")
    coco_root = DATA_DIR / "coco128"
    if not (coco_root / "images" / "train2017").is_dir():
        with zipfile.ZipFile(coco_zip, "r") as zf:
            zf.extractall(DATA_DIR)
    manifest["coco128"] = {
        "url": coco_cfg["url"],
        "license": coco_cfg["license"],
        "archive_bytes": coco_zip.stat().st_size,
        "archive_sha256": sha256_file(coco_zip),
        "extracted_images": len(list((coco_root / "images" / "train2017").glob("*.jpg"))),
    }

    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    info = ensure_datasets()
    print(json.dumps(info, indent=2))
