# DriveGuard — Evaluation Datasets & Sources

All downloaded evaluation assets live inside `evaluation/data/` and are excluded from Git tracking via `.gitignore`. Zero personal biometric profiles or live user recordings are committed.

## 1. Public Datasets Used

| Dataset | Use in Evaluation | Official Source URL | Size & Sample Count | License / Usage Terms |
| --- | --- | --- | --- | --- |
| **AT&T / ORL Database of Faces** | Face detection (YuNet), SFace identity matching (GAR / FAR / FRR & similarity distributions), MediaPipe landmark extraction checks | `https://www.cl.cam.ac.uk/research/dtg/attarchive/pub/data/att_faces.zip` | ~3.77 MB, 40 subjects × 10 PGM images (400 total) | Academic & non-commercial evaluation with attribution to AT&T Laboratories Cambridge |
| **COCO128** | Pretrained YOLO11n ONNX object detection (`cell phone`, COCO class `67`) Precision, Recall, F1, AP@50, FP/FN on 123 non-phone distractor scenes, latency | `https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip` | ~6.7 MB, 128 images (`5` positive phone images / `8` GT phone boxes + `123` distractor/negative scenes) | CC-BY-4.0 for COCO images & labels (bundled in `ultralytics/assets`) |

## 2. Capabilities Evaluated Without Large External Video Downloads

Public fatigue/drowsiness video corpora (e.g., YawDD, NTHU-DDD) are multi-gigabyte and restricted to non-commercial academic agreements, so downloading multi-GB video sets was intentionally avoided during Phase 8.1.

Accordingly, this report separates:
1. **Public Dataset Results** (AT&T ORL Faces & COCO128) — real measured precision/recall/GAR/FAR/FRR/AP@50/latency.
2. **Controlled Scenario Results** — deterministic tests of `LivenessChallengeSession`, `DriverAuthenticationService`, `FatigueMonitor`, `AttentionMonitor`, `PhoneActivityMonitor`, `MultiSignalRiskEngine`, and `IntelligentSafetyAlertService`.
3. **Prior Verified Real-Webcam Benchmarks** — recorded user-confirmed runs from Stages 1–6.
4. **Manual Evaluation Protocol** (included in [`docs/EVALUATION_REPORT.md`](../docs/EVALUATION_REPORT.md)) — instructions for collecting field precision/recall on real driver video without claiming unsupported accuracy.
