
# Testing & Evaluation

DriveGuard was evaluated using public datasets, controlled monitoring scenarios, automated tests, and CPU performance benchmarks.

## Datasets

| Dataset | Evaluation | Samples |
| --- | --- | --- |
| AT&T / ORL Faces | Face detection and landmarks | 400 images |
| AT&T / ORL Faces | Face verification | 340 probes |
| COCO128 | Object detection | 128 images |
| Curated phone images | Phone detection tuning | 6 positive and 21 negative scenes |
| Held-out phone images | Phone detection evaluation | 8 phone boxes and 21 negative scenes |
| COCO128 and cabin images | Missing-driver detection | 69 images |

Dataset sources and licenses are listed in [Dataset Attribution](../evaluation/DATASETS.md).

## Face Detection & Recognition

| Metric | Result |
| --- | --- |
| YuNet face detection success | 100% |
| MediaPipe landmark extraction success | 99.75% |
| SFace verification accuracy | 96.47% |
| SFace precision | 92.11% |
| Genuine acceptance rate | 100% |
| False acceptance rate | 6% |
| False rejection rate | 0% |
| SFace F1 score | 95.89% |

Face verification used a cosine similarity threshold of 0.363, with 140 genuine and 200 impostor probes.

![Face Verification](../evaluation/results/charts/face_verification_eval.png)

## Object Detection

YOLO11n was evaluated using COCO128 at an input resolution of 480×480.

| Metric | Result |
| --- | --- |
| Precision | 86.83% |
| Recall | 41.87% |
| F1 score | 56.50% |
| mAP@50 | 56.40% |
| Average inference latency | 85.79 ms |

These results cover the 71 object classes present in the dataset.

The detector missed all eight annotated phone boxes in COCO128 at the selected confidence threshold, while producing no phone false positives across 123 negative images.

![Object Detection](../evaluation/results/charts/yolo_detection_eval.png)

## Phone Detection Improvement

Input resolutions were compared to balance detection performance and CPU inference time.

Held-out evaluation results at a confidence threshold of 0.35:

| Metric | 320×320 | 480×480 | 640×640 |
| --- | ---: | ---: | ---: |
| Precision | 100% | 83.33% | 83.33% |
| Recall | 25% | 62.50% | 62.50% |
| F1 score | 40% | 71.43% | 71.43% |
| AP@50 | 34.38% | 58.33% | 67.86% |
| Average latency | 35.30 ms | 74.67 ms | 134.81 ms |

The 480×480 configuration was selected as a compromise between detection performance and inference latency.

The held-out set contained eight annotated phone boxes. These results are limited to the evaluated samples and do not establish general real-world detection accuracy.

![Phone Detection Improvement](../evaluation/results/charts/phone_improvement_comparison.png)

## CPU Performance

A 60-second benchmark was performed on an Intel Core i5-7200U laptop without GPU acceleration.

| Metric | Result |
| --- | --- |
| Monitoring loop | 20 FPS |
| Facial monitoring | 11.22 Hz |
| YOLO inference | 2.50 Hz |
| Average facial pipeline latency | 23.43 ms |
| Average YOLO latency | 93.09 ms |
| Average CPU usage | 17.32% |
| Average RAM usage | 274.47 MB |
| Peak RAM usage | 442.63 MB |

![Runtime Performance](../evaluation/results/charts/runtime_performance_60s.png)

## Robustness Testing

Evaluation included genuine images, simulated image transformations, and controlled monitoring scenarios.

| Condition | Result |
| --- | --- |
| Blurred authentication images | 40/40 rejected |
| Simulated multiple-face authentication | 20/20 rejected |
| Missing-driver scenarios | 0/69 misleading LOW-risk states |
| Tracking loss and recovery | 7/7 checks passed |
| Challenge liveness | 7/7 checks passed |
| Phone activity logic | 8/8 checks passed |
| Fatigue and attention logic | 8/8 checks passed |
| Simulated low-light phone detection | Recall decreased from 62.5% to 37.5% |

Opaque sunglasses, extreme viewing angles, low light, glare, and occluded phones remain challenging for the vision pipeline.

![Robustness Evaluation](../evaluation/results/charts/robustness_eval.png)

## Automated Testing

Tests use temporary databases, isolated storage, and temporary biometric encryption keys.

| Check | Result |
| --- | --- |
| Backend regression tests | 102 passed |
| Frontend unit tests | 7 passed |
| Frontend lint | Passed |
| Production build | Passed |
| Python dependency check | Passed |
| Backend startup and API health checks | Passed |

The test suite covers authentication, biometric encryption, fatigue monitoring, attention detection, phone activity, risk scoring, alert timing, database persistence, and the parked-only Snake challenge.

## Reproducing Results

Run from the project root after completing the local setup.

```powershell
# Offline evaluation and CPU benchmark
.\.venv\Scripts\python.exe evaluation\run_all.py

# Robustness evaluation
.\.venv\Scripts\python.exe evaluation\scripts\eval_robustness.py

# Backend tests
.\.venv\Scripts\python.exe -m pytest backend/tests -q

# Frontend tests
node --test frontend/tests/snakeGame.test.ts frontend/tests/apiError.test.ts

# Frontend lint and build
cd frontend
npm run lint
npm run build
```

Evaluation outputs are stored in `evaluation/results/`. Running the evaluation regenerates metrics, charts, and a local `generated_report.md` without overwriting this document.

## Limitations

- Phone detection performance decreases with poor lighting, glare, small objects, and occlusion.
- Face verification recorded a 6% false acceptance rate on the evaluated dataset.
- Active liveness checks have not been validated against advanced video-replay or deepfake attacks.
- Phone proximity does not establish physical hand contact.
- Clinical fatigue video datasets and extended real-world driving trials were not evaluated.
- Controlled scenario checks do not establish real-world automotive safety.

DriveGuard is an academic computer vision prototype, not a certified automotive safety system.
