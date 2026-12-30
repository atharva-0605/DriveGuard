# DriveGuard — Evaluation Datasets & Attribution

All downloaded evaluation assets live inside `evaluation/data/` and are excluded from Git tracking via `.gitignore`. Zero personal biometric profiles or live user recordings are committed.

## 1. Public Datasets

| Dataset | Use in Evaluation | Official Source URL | Size & Sample Count | License / Usage Terms |
| --- | --- | --- | --- | --- |
| **AT&T / ORL Database of Faces** | YuNet face detection, SFace identity matching (GAR/FAR/FRR), MediaPipe landmark extraction | `https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip` | ~3.77 MB, `40` subjects × `10` PGM images (`400` total) | Academic & non-commercial evaluation with attribution to AT&T Laboratories Cambridge |
| **COCO128** | YOLO11n ONNX `cell phone` (class `67`) evaluation, `123` distractor negative scenes, multi-class sanity mAP@50, latency | `https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip` | ~6.7 MB, `128` images (`5` phone scenes / `8` GT boxes + `123` negatives) | CC-BY-4.0 (COCO images & labels via `ultralytics/assets`) |

## 2. Curated Wikimedia Commons Evaluation Images

Used for the `320×320 → 480×480` phone-detection tuning/held-out splits and real-scene robustness checks (excluded from Git via `evaluation/data/`). Metadata recorded in local `evaluation/data/driver_phone_samples/sources.json`:

| Wikimedia Commons Title | License | Evaluation Role |
| --- | --- | --- |
| `File:Cell phone use while driving.jpg` | CC BY-SA 2.5 | Phone challenge (clear/close) |
| `File:A man using a cell phone to take a photo.jpg` | CC BY 4.0 | Phone challenge (clear/close) |
| `File:Cell phone Sagem my202X ubt.jpeg` | CC BY 4.0 | Phone challenge (clear/close) |
| `File:Cell phones 2005.jpg` | CC BY 4.0 | Held-out phone eval (clear/close) |
| `File:Talking on iPhone 6.jpg` | CC BY-SA 4.0 | Phone challenge (ear/hand occlusion) |
| `File:2009-05-03 Man talking on cell phone in parking lot.jpg` | CC BY-SA 4.0 | Portrait robustness & phone occlusion |
| `File:Connetions.jpg` | CC BY-SA 4.0 | Portrait robustness & phone occlusion |
| `File:Wyręba, Poland (Unsplash).jpg` | CC0 | Held-out phone eval & sunglasses portrait |
| `File:Talking on a Sony Xperia Z Ultra.jpg` | CC BY 2.0 | Held-out phone eval & occluded profile portrait |
| `File:Hand held phone in car.JPG` | CC BY-SA 3.0 | Held-out phone eval (glare) |
| `File:Hombre hablando por télefono en el MAM (Uy).jpg` | CC BY-SA 4.0 | Held-out phone eval & shadow portrait |
| `File:DJ ICE MAN.jpg` | CC BY-SA 3.0 | Held-out phone eval & low-res portrait |
| `File:Driving console of Dennis Alexander double decker bus.jpg` | CC BY-SA 3.0 | Missing-driver cabin negative |
| `File:Driving school, Oberursel (LRM 20231209 100804).jpg` | CC BY-SA 4.0 | Missing-driver cabin negative |
| Additional non-phone / phone Wikimedia Commons images (`14` files) | CC BY 2.0 / CC BY 4.0 / CC BY-SA 2.0 / CC BY-SA 3.0 / CC BY-SA 4.0 / CC0 / Public domain | Tuning & held-out negative distractors (`sources.json`) |

## 3. Capabilities Evaluated Without Large External Video Downloads

Public fatigue/drowsiness video corpora (e.g., YawDD, NTHU-DDD) are multi-gigabyte and restricted to non-commercial academic agreements, so downloading them was intentionally avoided.

Accordingly, [docs/evaluation.md](../docs/evaluation.md) strictly separates:
1. **Public Dataset Benchmarks** — AT&T ORL Faces, COCO128, and curated Wikimedia Commons subsets.
2. **Simulated Robustness Transforms** — Explicit lighting, blur, distance, occlusion, and dual-face stress tests.
3. **Controlled Pipeline Scenarios** — Deterministic verification of liveness, fatigue, attention, phone activity, risk fusion, and alerting.
4. **Reproduction Commands** — Commands to regenerate offline benchmarks and run isolated automated test suites.
