# DriveGuard — Evaluation & Validation

*Related: [Biometric Security](biometric_security.md) · [Dataset Attribution](../evaluation/DATASETS.md) · [Interactive Architecture](../showcase/architecture.html)*

Generated from reproducible offline evaluation scripts (`python evaluation/run_all.py` on `2026-12-23T15:27:26Z`, `185.69 s` runtime; robustness suite `2026-12-23T15:54:46Z`, `33.69 s` runtime). Production model weights, calibrated thresholds, alert timings, and runtime detection logic were kept untouched.

> **Scope Notice:** DriveGuard is an assistance prototype. Metrics below separate **(A) Public Dataset Benchmarks**, **(B) Controlled Scenario & Automated Regression Checks**, **(C) 60-Second CPU Runtime Profiling**, and **(D) Unmeasured Field Video Capabilities**. These results do not represent clinical validation or certified automotive safety.

---

## 1. Datasets, Sample Counts & Methodology

| Component | Source / Protocol | Sample Count | Ground Truth Type | Notes |
| --- | --- | --- | --- | --- |
| **YuNet Face Detection** | AT&T / ORL Faces | `400` images (`40` subjects × `10`) | Single-face PGM frames (`92×112` scaled `2×` on `320×320`) | Public dataset benchmark |
| **SFace Verification** | AT&T / ORL Faces (`20` enrolled, `20` unknown) | `340` probes (`140` genuine, `200` imposter) | Subject identity labels (`3` enroll samples/subject) | Public dataset benchmark |
| **MediaPipe Landmarks** | AT&T / ORL Faces | `400` facial frames | Extraction validity (`478` landmarks) | Success rate & latency |
| **YOLO11n (`cell phone`)** | COCO128 (`CC-BY-4.0`) | `128` images (`8` phone boxes, `123` neg scenes) | COCO class `67` bounding boxes | Public dataset benchmark |
| **YOLO11n (All 80 COCO)** | COCO128 (`CC-BY-4.0`) | `128` images (`929` boxes, `71` classes) | Multi-class COCO boxes | Sanity mAP@50 check |
| **Real Phone & Cabin Set** | Curated Wikimedia Commons + COCO128 Negatives | Tuning: `6` pos + `21` neg; Held-Out: `6` pos (`8` boxes) + `21` neg | Visually verified pixel phone boxes + non-phone scenes | `320×320 → 480×480` split |
| **Liveness & Auth Gate** | `eval_face_and_liveness.py` | `7` scenarios | Expected pass/fail state transitions | Controlled scenario check |
| **Phone Activity Logic** | `eval_object_and_activity.py` | `8` scenarios | Expected `PhoneActivityState` & subtype | Controlled scenario check |
| **Fatigue / Attention / Risk / Alerts** | `eval_safety_and_performance.py` + `pytest` | `20` controlled checks + `102` backend tests | Deterministic state/timer/buzzer transitions | Controlled & regression |
| **CPU Runtime Benchmark** | `benchmark_runtime.py` | `60.0 s` stream (`1,200` frames) | Process CPU% & RAM counters | Measured laptop run |

See [evaluation/DATASETS.md](../evaluation/DATASETS.md) for dataset URLs, licenses, and Wikimedia Commons attributions.

### Excluded External Corpora
- **Fatigue Video Corpora (YawDD, NTHU-DDD):** Multi-GB downloads under non-commercial academic licenses; cross-subject real-world yawning and PERCLOS video precision/recall are not evaluated offline.
- **Head-Pose Angle Benchmarks (BIWI, AFLW2000-3D):** DriveGuard estimates relative orientation against each driver's calibrated neutral posture rather than absolute Euler angles in degrees, so angular MAE is not applicable.
- **Anti-Spoofing Corpora (CelebA-Spoof, OULU-NPU):** Active blink/yaw liveness resists casual static photo presentation in controlled checks, but is not evaluated against HD video-replay or deepfake benchmarks.

---

## 2. Detection Accuracy Results

### A. Face Detection, Verification & Landmarks (`AT&T / ORL`, `n=400`)

- **YuNet Face Detection:** `100.00%` (`400/400`), single-face validity `100.00%`, mean CPU latency `7.81 ms` (`p95`: `15.1 ms`).
- **MediaPipe Face Landmarker:** `99.75%` extraction success, mean CPU latency `16.86 ms` (`p95`: `25.65 ms`).
- **SFace Identity Verification** (cosine threshold `0.363`, `140` genuine + `200` imposter probes):
  - Accuracy: `96.47%` (`328/340`) | Precision: `92.11%` | Recall (GAR): `100.00%` | F1: `95.89%`
  - FRR: `0.00%` | FAR: `6.00%` (`TP=140`, `FN=0`, `FP=12`, `TN=188`)
  - Genuine cosine similarity: mean `0.8624`, std `0.078`, min `0.6017`, median `0.8752`, max `0.976`
  - Imposter max similarity: mean `0.2894`, std `0.0516`, min `0.1611`, median `0.2875`, max `0.4433`
  - CPU latency: mean `22.08 ms` (`p95`: `28.12 ms`)
  - Quality filters: blur, dark, no-face, and multi-face frames all rejected.

![SFace Confusion Matrix and Score Distribution](../evaluation/results/charts/face_verification_eval.png)

### B. Object Detection (`YOLO11n ONNX`, `480×480` CPU)

- **COCO128 Class `67` (`cell phone`, `conf=0.35`, `nms=0.45`, `IoU=0.5`):**
  - Box metrics: `TP=0`, `FP=0`, `FN=8` (Precision/Recall/F1/AP@50 = `0.0000`).
  - Image confusion matrix (`n=128`): `TP=0`, `FN=5`, `FP=0`, `TN=123` (`0.00%` false-positive rate on `123` non-phone distractors).
  - Diagnostic check at `conf=0.20` also yields `0/8` TP because `7/8` COCO128 phone labels are tiny `6–37 px` background clutter and `000000000387.jpg` scores `0.2284`.
- **General Detector Sanity Check (All `71` Present COCO Classes, `929` GT boxes):**
  - Precision `86.83%` | Recall `41.87%` | F1 `56.50%` | mAP@50 `56.40%`
  - CPU latency (`480×480`): mean `85.79 ms` (median `78.0 ms`, `p95`: `125.0 ms`).

![YOLO11n COCO128 Confusion Matrix and Metrics](../evaluation/results/charts/yolo_detection_eval.png)

#### Phone Input-Resolution Tuning (`320×320 → 480×480`)

Preprocessing (`letterbox_image`), BGR→RGB scaling, `(1, 84, N)` decoding, class `67` mapping, and NMS were verified intact. On a disjoint tuning split (`6` real phone scenes + `21` negatives):

| Resolution | Conf | TP / FP / FN | Precision | Recall | F1-Score | Avg CPU Latency |
| --- | --- | --- | --- | --- | --- | --- |
| `320×320` | `0.25–0.40` | `4 / 0 / 2` | `100.0%` | `66.7%` | `80.0%` | `32.33–40.52 ms` |
| `480×480` | `0.25` | `4 / 1 / 2` | `80.0%` | `66.7%` | `72.7%` | `76.33 ms` |
| `480×480` | `0.30` | `3 / 1 / 3` | `75.0%` | `50.0%` | `60.0%` | `74.63 ms` |
| **`480×480`** | **`0.35`** | **`3 / 0 / 3`** | **`100.0%`** | **`50.0%`** | **`66.7%`** | **`76.37 ms`** |
| `480×480` | `0.40` | `3 / 0 / 3` | `100.0%` | `50.0%` | `66.7%` | `88.63 ms` |
| `640×640` | `0.25` | `6 / 2 / 0` | `75.0%` | `100.0%` | `85.7%` | `136.56 ms` |
| `640×640` | `0.35` | `4 / 2 / 2` | `66.7%` | `66.7%` | `66.7%` | `134.26 ms` |

Selecting **`480×480` at `conf=0.35`** avoids lower-threshold hand/wrist false positives and the `134–156 ms` CPU latency of `640×640`.

**Held-Out Evaluation Comparison (`6` unseen phone scenes / `8` GT boxes + `21` unseen negatives, `IoU >= 0.50`):**

| Configuration | Precision | Recall | F1-Score | AP@50 | TP / FP / FN | Unseen Neg FPR (`n=21`) | COCO128 Distractor FP | Avg / P95 Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (`320×320`, `0.35`) | `100.00%` | `25.00%` | `40.00%` | `34.38%` | `2 / 0 / 6` | `0.00%` | `0/123` (`0.00%`) | `35.3 / 47.0 ms` |
| **Selected (`480×480`, `0.35`)** | **`83.33%`** | **`62.50%`** | **`71.43%`** | **`58.33%`** | `5 / 1 / 3` | **`0.00%`** | **`0/123` (`0.00%`)** | `74.67 / 89.5 ms` |
| *Reference (`640×640`, `0.35`)* | `83.33%` | `62.50%` | `71.43%` | `67.86%` | `5 / 1 / 3` | `0.00%` | `—` | `134.81 / 152.2 ms` |

![Phone Detection Improvement Comparison](../evaluation/results/charts/phone_improvement_comparison.png)

### C. Controlled Scenario Checks

- **Challenge Liveness & Identity Recheck:** `7/7` passed (completion, timeout fail-closed, static timestamp replay rejection, mid-session identity swap, multi-face rejection, one-time proof replay block, bounded reconfirmation timeout).
- **Phone Activity Logic:** `8/8` passed (mounted/stationary phones kept as `PHONE_PRESENT`, ear-side and lower-face interaction flagged only after temporal persistence, stale YOLO and tracking loss fail safe).
- **Fatigue & Attention Logic:** `8/8` passed (blink vs prolonged closure, speech vs sustained yawn, PERCLOS calculation, missing landmarks never marked `NORMAL`/`ATTENTIVE`, sideways gaze, head nod, driver absence).

---

## 3. Runtime Performance & Hardware Benchmark (`60.0 s` CPU Run)

- **Hardware / Runtime:** `Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz` (`4` logical threads), `11.48 GB` RAM, Windows 10, Python `3.12.0`, OpenCV `5.1.0`, CPU-only.
- **Workload:** Calibrated `CombinedDriverMonitoringService` (target `12.0 Hz`) + `YoloOnnxDetector` `480×480` (target `2.5 Hz`) on `640×480` frames paced at `20 FPS`.

| Metric | Mean | Median | P95 | Notes |
| --- | --- | --- | --- | --- |
| MediaPipe Landmarks | `20.93 ms` | `16.0 ms` | `47.0 ms` | `673` evaluations |
| Combined Facial + Risk + Alerts | `23.43 ms` | `19.534 ms` | `46.592 ms` | `11.22 Hz` achieved (`target 12.0 Hz`) |
| YOLO11n ONNX (`480×480`) | `93.093 ms` | `94.0 ms` | `125.0 ms` | `2.50 Hz` achieved (`target 2.5 Hz`) |
| Multi-Signal Risk Engine | `0.207 ms` | `0.0 ms` | `0.0 ms` | Sub-millisecond fusion |
| Safety Alert Engine | `0.207 ms` | `0.18 ms` | `0.383 ms` | Cooldown, buzzer, rest timers |
| End-to-End Frame Tick | `41.301 ms` | `21.113 ms` | `116.885 ms` | Capture tick through alert state |

- **Throughput:** `20.0 FPS` loop pace, `11.22 Hz` facial pipeline, `2.50 Hz` YOLO (`41.78 FPS` unthrottled facial ceiling).
- **CPU & RAM:** `17.32%` mean CPU (`p95`: `22.23%`, `max`: `22.27%`); RAM Working Set baseline `273.48 MB`, mean `274.47 MB`, peak `442.63 MB`.
- **SQLite Write Coalescing:** Reduced active-incident writes from `544` batches / `1,723` incident writes to `33` batches / `53` writes (`61` coalesced updates, `0` failures, `0.7035 ms` enqueue overhead).
- **Frontend Bundle Snapshot (`metrics.json`):** `46.96 kB` initial entry chunk across `43` JS chunks (split from `1,198.70 kB` monolithic bundle); current build output after driver-validation error formatting is `48.08 kB` (`gzip: 14.68 kB`, `43` JS chunks).

![CPU Component Latency Breakdown and 60s Resource Timeline](../evaluation/results/charts/runtime_performance_60s.png)

---

## 4. Real-World Robustness Evaluation

Measured offline in `33.69 s` via [eval_robustness.py](../evaluation/scripts/eval_robustness.py), separating **(A) Genuine Dataset Subsets**, **(B) Simulated Transforms**, and **(C) Controlled Pipeline Scenarios**.

| Condition / Scope | Evidence Type | Samples | Key Result | Safeguard / Limitation |
| --- | --- | --- | --- | --- |
| Unmodified Control (`AT&T 2×`) | Control | `40` gen + `40` imp | YuNet/Quality/MP `100%`, GAR `100%` (sim `0.8602`, FAR `7.5%`) | Baseline slice |
| Low Light (`0.25×` / `0.15×`) | Simulated (`AT&T`) | `40` each | YuNet/MP/GAR `100%`, Auth Quality Gate **`0.0%`** pass | Dark frames rejected (`FAR=0%`) |
| Side Lighting (`0.18×→1.15×`) | Simulated (`AT&T`) | `40` gen + `40` imp | Quality `77.5%`, GAR `100%` (FAR `2.5%`) | `9/40` half-shadowed crops blocked |
| Sunglasses / Lower Mask | Simulated (`AT&T`) | `40` each | Sunglasses GAR `100%` (`0.6979`); Mask GAR `95.0%` (`0.5916`) | Synthetic band easier than real opaque sunglasses |
| Off-Axis Yaw (`~25°` warp) | Simulated (`AT&T`) | `40` | YuNet/Quality/MP/GAR `100%` (`0.7946`) | Real extreme profiles drop YuNet/MP |
| Far Distance (`0.50×` / `0.38×`) | Simulated (`AT&T`) | `40` each | Quality Gate `10.0%` (`0.50×`) / **`0.0%`** (`0.38×`) | Small-face gate (`<80 px`) blocks login |
| Defocus Blur (`Gaussian k=11`) | Simulated (`AT&T`) | `40` | Quality Gate **`0.0%`** (`40/40` rejected) | Sharpness filter blocks blurred login |
| Driver + Passenger Pairs | Simulated Composite | `20` pairs | YuNet multi-face reject **`100%`**, MP non-safe **`100%`** | Passenger face blocks login & safe state |
| Glasses / Sunglasses / Low-Res | Genuine (`Wikimedia`) | `6` portraits | YuNet `5/6`, MP `3/6` `OK`, `3/6` `NO_FACE` | Opaque sunglasses, close profile & low-res fail safely |
| Multi-Person Scenes | Genuine (`COCO128`) | `12` frames | YuNet `≥2` faces **`100%`** (`12/12`); MP `1` multi, `9` `no_face`, `2` `ok` | Multi-person auth fails closed |
| Missing Driver (Zero-Person / Cabin) | Genuine (`COCO` + Cabin) | `69` (`67+2`) | Cabins `0/2` FP; `1/69` dog face hit; **`0/69` false `LOW` risk** | Never reports safe `LOW` without valid human driver |
| Phone by Challenge (`480×480`) | Genuine Real Phone Photos | `12` pos (`14` boxes) + `2` cabins | Clear `100%` (`6/6`); Occluded `40%` (`2/5`); Glare/Dark/Tiny `0%` (`0/3`, `1` FP); Cabins `0/2` FP | Glare, shadow & jersey numeral `"9"` remain tough |
| Phone Low-Light (`0.35×`) | Simulated (`Held-Out`) | `6` pos (`8` boxes) | Recall `62.5% → 37.5%` (`prec=75.0%`); Glare washout `62.5%` | Low ambient light nearly halves recall |
| Tracking Loss & Recovery | Controlled Pipeline | `7` checks | **`7/7` passed** (`no_face` freezes timers; recovers cleanly) | No misleading `LOW` risk or false `15s` escalation |

![Real-World Robustness Evaluation](../evaluation/results/charts/robustness_eval.png)

---

## 5. Automated & Startup Verification

All automated tests run against isolated temporary storage (`backend/tests/conftest.py` ephemeral key fixture and `tmp_path` SQLite/JSON directories) without touching local profiles, calibration files, or real encryption keys.

| Check | Scope | Command | Result |
| --- | --- | --- | --- |
| **Backend Tests** | Vision, liveness, fatigue/recovery, attention, phone activity (`480×480`), risk fusion, `5s`/`15s` alerts, SQLite/auth/WS, Snake handover, `AES-256-GCM` crypto & migration, driver ID validation | `.\.venv\Scripts\pytest.exe backend/tests -q` | **`102 passed`** (`0` failed, `0` skipped) |
| **Frontend Unit Tests** | `16×16` Snake wraparound/target/collision + FastAPI 422/409 error formatting | `node --test frontend/tests/snakeGame.test.ts frontend/tests/apiError.test.ts` | **`7 passed`** (`0` failed) |
| **Frontend Lint & Build** | ESLint, `tsc -b`, Vite bundle chunking | `Push-Location frontend; npm run lint; npm run build; Pop-Location` | **Passed** (`0` errors) |
| **Dependency Check** | `.venv` package compatibility | `.\.venv\Scripts\python.exe -m pip check` | **No broken requirements** |
| **FastAPI Smoke** | Isolated `create_app()`, Alembic migrations, `/api/v1/health`, `/api/v1/ready`, `/openapi.json` (`40` paths) | Isolated `TestClient` | **`200 OK`** (`WAL` mode, foreign keys on) |

Key verified safety behaviors:
- Weighted risk fusion (`0.45` fatigue / `0.35` attention / `0.20` phone) with hysteresis and valid-clock PERCLOS decay prevents latching and recovers naturally to `LOW`.
- Independent `5s` buzzer activation and `15s` rest-break intervention across fatigue, attention, and phone activity; confirmed recovery stops the buzzer and resets timers while retaining the notification until dismissed or acted upon.
- Severe events (`PROLONGED_EYE_CLOSURE`, `MULTIPLE_SEVERE_INDICATORS`, `CRITICAL`) bypass the `5s` delay.
- Tracking loss (`NO_FACE` / `MONITORING_UNAVAILABLE`) freezes unsafe and recovery timers rather than falsely resolving incidents.

---

## 6. Known Limitations

1. **Small, Occluded & Low-Light Phone Detection:** Extreme darkness, heavy windshield glare, tiny background objects, and bold numeral lookalikes remain failure cases without IR lighting.
2. **Grayscale AT&T Verification FAR (`6.00%`):** Default SFace threshold `0.363` prioritizes `100%` GAR on small upscaled grayscale PGM portraits (`12/200` unknown accepts, max imposter `0.4433`). Production pairs SFace with randomized challenge liveness.
3. **Spoofing & Proximity Scope:** Challenge liveness mitigates casual static photo presentation, not HD video-replay or deepfake attacks. Bounding-box proximity does not prove physical hand contact.
4. **Offline Video Coverage:** Multi-hour driving videos with clinical drowsiness labels remain outside offline dataset scope.

---

## 7. Reproduction Commands

```powershell
# Complete offline accuracy suite, 60s CPU benchmark, and charts
.\.venv\Scripts\python.exe evaluation\run_all.py

# Real-world robustness suite and chart
.\.venv\Scripts\python.exe evaluation\scripts\eval_robustness.py

# Backend regression suite (isolated temp storage)
.\.venv\Scripts\pytest.exe backend/tests -q

# Frontend unit tests, lint, and production build
node --test frontend/tests/snakeGame.test.ts frontend/tests/apiError.test.ts
Push-Location frontend; npm run lint; npm run build; Pop-Location
```

> Note: Running `evaluation/run_all.py` regenerates `evaluation/results/metrics.json`, charts, and a local draft at `evaluation/results/generated_report.md` (git-ignored) without overwriting this maintained document.
