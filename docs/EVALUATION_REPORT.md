# DriveGuard — Offline Detection Accuracy & Performance Evaluation Report

*Companion Docs: [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md) · [FINAL_VALIDATION_REPORT.md](FINAL_VALIDATION_REPORT.md) · [BIOMETRIC_SECURITY.md](BIOMETRIC_SECURITY.md) · [Interactive Architecture](../architecture.html)*

Generated from reproducible offline evaluation scripts (`python evaluation/run_all.py`) on `2026-12-23T15:27:26Z` (`185.69 s` total evaluation runtime). Production model weights, calibrated thresholds, alert timings, and runtime detection logic were kept untouched.

> **Evaluation Scope Notice**: DriveGuard is an assistance prototype. Metrics below strictly separate **(A) Public Dataset Benchmarks**, **(B) Controlled Scenario & Automated Regression Validation**, **(C) 60-Second CPU Runtime Benchmarking**, and **(D) Unmeasured Field Video Capabilities**. Neither dataset accuracy nor simulated scenarios constitute clinical validation or certified driving safety.

---

## 1. Datasets, Sample Counts & Evaluation Methodology

| Component / Module | Source / Protocol | Sample Count | Ground Truth Type | Notes |
| --- | --- | --- | --- | --- |
| **YuNet Face Detection** | AT&T / ORL Faces (AT&T Labs Cambridge) | `400` images (`40` subjects × `10`) | Real single-face PGM frames (`92×112` scaled `2×` on `320×320`) | Dataset-based benchmark |
| **SFace Verification** | AT&T / ORL Faces (`20` enrolled, `20` unknown) | `340` probes (`140` genuine, `200` imposter) | Subject identity labels (`3` enroll samples/subject) | Dataset-based benchmark |
| **MediaPipe Landmarks** | AT&T / ORL Faces | `400` facial frames | Landmark extraction validity (`478` points) | Extraction rate & latency |
| **YOLO11n (`cell phone`)** | COCO128 (`CC-BY-4.0`, Ultralytics) | `128` images (`8` phone boxes, `123` neg scenes) | COCO `cell phone` class `67` bounding boxes | Dataset-based benchmark |
| **YOLO11n (All 80 COCO)** | COCO128 (`CC-BY-4.0`, Ultralytics) | `128` images (`929` boxes, `71` classes) | Multi-class COCO bounding boxes | Dataset sanity mAP@50 |
| **Real Phone & Cabin Set** | Curated Wikimedia Commons (CC/PD) + COCO128 Negatives | `Tuning: 6 pos + 21 neg`; `Held-Out Eval: 6 pos (8 boxes) + 21 neg` | Visually verified pixel phone boxes + non-phone scenes | Phase 8.6.1.1 before/after split |
| **Liveness & Auth Gate** | `eval_face_and_liveness.py` | `7` deterministic scenarios | Expected pass/fail state transitions | Controlled scenario test |
| **Phone Activity Logic** | `eval_object_and_activity.py` | `8` temporal/spatial scenarios | Expected `PhoneActivityState` & subtype | Controlled scenario test |
| **Fatigue / Attention / Risk / Alerts** | `eval_safety_and_performance.py` + `pytest` | `20` controlled checks (`96` tests at Phase 8.6.1; `99` at Phase 9.1; **`102` current**) | Deterministic state/timer/buzzer transitions | Controlled & regression |
| **CPU Runtime & Hardware** | `benchmark_runtime.py` | `60.0 s` sustained CPU stream (`1200` frames) | Real Windows process CPU% & RAM counters | Measured laptop benchmark |

### Skipped External Benchmarks (Documented Scope Boundary)
- **External Fatigue Video Corpora (YawDD, NTHU-DDD)**: Not evaluated offline. Multi-gigabyte academic video downloads with non-commercial license restrictions; cross-subject real-world yawning / PERCLOS video precision-recall remains unmeasured outside controlled scenarios and single-subject live testing.
- **External Head-Pose Angle Benchmarks (BIWI, AFLW2000-3D)**: Not evaluated offline. DriveGuard intentionally estimates **normalized relative head orientation** against each driver's calibrated neutral posture rather than absolute Euler angles in degrees; angular MAE in degrees is therefore not applicable / not evaluated.
- **Live Presentation Attack / Anti-Spoofing Corpora (CelebA-Spoof, OULU-NPU)**: Not evaluated offline. Active blink/head-turn liveness resists casual static photo presentation in controlled tests but is not evaluated against video-replay or deepfake benchmarks.

---

## 2. Detection Accuracy Results

### A. Face Detection, Verification & Landmarks (`AT&T / ORL Faces`, `n=400`)
- **YuNet Face Detection**: Detection rate `100.00%` (`400/400`), single-face validity `100.00%`, average CPU latency `7.81 ms` (`p95`: `15.1 ms`).
- **MediaPipe Face Landmarker**: Extraction success rate `99.75%`, average CPU latency `16.86 ms` (`p95`: `25.65 ms`).
- **SFace Identity Verification** (cosine threshold `0.363`, `140` genuine + `200` imposter probes):
  - **Accuracy**: `96.47%` (`328/340`)
  - **Precision**: `92.11%` | **Recall (GAR)**: `100.00%` | **F1-Score**: `95.89%`
  - **FRR**: `0.00%` | **FAR**: `6.00%`
  - **Genuine Cosine Similarity**: mean `0.8624`, std `0.078`, min `0.6017`, median `0.8752`, max `0.976`
  - **Imposter Max Cosine Similarity**: mean `0.2894`, std `0.0516`, min `0.1611`, median `0.2875`, max `0.4433`
  - **SFace CPU Latency**: avg `22.08 ms` (`p95`: `28.12 ms`)
  - **Confusion Matrix (`340` probes)**: TP=`140`, FN=`0`, FP=`12`, TN=`188`
  - **Quality & Safeguard Filters**: blur rejected=`True`, dark rejected=`True`, no-face rejected=`True`, multi-face rejected=`True`

![SFace Confusion Matrix and Score Distribution](../evaluation/results/charts/face_verification_eval.png)

### B. Object Detection (`YOLO11n ONNX`, `480×480` CPU on `COCO128` + Real Phone Evaluation)
- **Production Class `67` (`cell phone`, `conf=0.35`, `nms=0.45`, `IoU=0.5`) on `COCO128` (`n=128`)**:
  - **Box Metrics**: TP=`0`, FP=`0`, FN=`8` across `8` GT phone boxes -> Precision `0.0000`, Recall `0.0000`, F1 `0.0000`, AP@50 `0.0000`
  - **Image-Level Confusion Matrix (`128` images)**: TP=`0`, FN=`5`, FP=`0`, TN=`123` (**`0.00%` false positive rate** across `123` non-phone distractor scenes)
  - **Diagnostic Threshold Sensitivity (`conf=0.20`)**: TP=`0`, FP=`0`, FN=`8` (Precision `0.0000`, Recall `0.0000`) — confirms `COCO128` phone labels remain undetectable at `conf=0.20–0.35` across resolutions because `7/8` GT boxes are tiny background clutter (`6–37 px`) and `000000000387.jpg` scores `0.2284`.
- **General Detector Sanity Check (All `71` Present COCO Classes on `COCO128`, `929` GT boxes)**:
  - **Precision**: `86.83%` | **Recall**: `41.87%` | **F1-Score**: `56.50%` | **mAP@50**: `56.40%`
  - **CPU Latency (`480×480`)**: avg `85.79 ms` (median `78.0 ms`, `p95`: `125.0 ms`)

![YOLO11n COCO128 Confusion Matrix and Metrics](../evaluation/results/charts/yolo_detection_eval.png)

#### Phase 8.6.1.1 — COCO128 `0/8` Root Cause & Targeted Phone Improvement (`320×320` -> `480×480`)
- **Root Cause Verified (Zero Pipeline Math Bugs)**: Preprocessing (`letterbox_image`), BGR->RGB normalization, YOLO11n `(1, 84, N)` decoding, class ID `67` (`cell phone`) mapping, NMS, and coordinate restoration are mathematically intact (`56.40%` mAP@50 and `86.83%` precision across all `71` COCO classes on COCO128). Inspection of COCO128 ground truth shows `7/8` phone labels are tiny `6–37 px` background clutter and the single medium label (`000000000387.jpg`, a 2009 flip/slider phone flat on a netbook lid) scores `0.2284 < 0.35`. Even lowering `conf` to `0.20` or using raw class-67 scores without `argmax` yields `0/8` TP on COCO128 across `320`, `480`, and `640`.
- **Disjoint Tuning Sweep (`6` real phone frames + `21` non-phone negatives, including bus cockpit & COCO distractors)**:

| Resolution | Conf | TP / FP / FN | Precision | Recall | F1-Score | Avg CPU Latency |
| --- | --- | --- | --- | --- | --- | --- |
| `320×320` | `0.25` | `4/0/2` | `100.0%` | `66.7%` | `80.0%` | `34.78 ms` |
| `320×320` | `0.30` | `4/0/2` | `100.0%` | `66.7%` | `80.0%` | `34.67 ms` |
| `320×320` | `0.35` | `4/0/2` | `100.0%` | `66.7%` | `80.0%` | `32.33 ms` |
| `320×320` | `0.40` | `4/0/2` | `100.0%` | `66.7%` | `80.0%` | `40.52 ms` |
| `480×480` | `0.25` | `4/1/2` | `80.0%` | `66.7%` | `72.7%` | `76.33 ms` |
| `480×480` | `0.30` | `3/1/3` | `75.0%` | `50.0%` | `60.0%` | `74.63 ms` |
| `480×480` | `0.35` | `3/0/3` | `100.0%` | `50.0%` | `66.7%` | `76.37 ms` |
| `480×480` | `0.40` | `3/0/3` | `100.0%` | `50.0%` | `66.7%` | `88.63 ms` |
| `640×640` | `0.25` | `6/2/0` | `75.0%` | `100.0%` | `85.7%` | `136.56 ms` |
| `640×640` | `0.30` | `5/2/1` | `71.4%` | `83.3%` | `76.9%` | `129.7 ms` |
| `640×640` | `0.35` | `4/2/2` | `66.7%` | `66.7%` | `66.7%` | `134.26 ms` |
| `640×640` | `0.40` | `4/1/2` | `80.0%` | `66.7%` | `72.7%` | `130.85 ms` |

  Selecting **`480×480` with `conf=0.35`** eliminates lower-threshold hand/wrist false positives observed at `0.25–0.30` while avoiding the `134–156 ms` latency of `640×640`.

- **Held-Out Evaluation Comparison (`6` unseen phone scenes / `8` GT phone boxes + `21` unseen negatives; exact box-level `IoU >= 0.50`)**:

| Configuration | Precision | Recall | F1-Score | AP@50 | TP / FP / FN | Unseen Neg FPR (`n=21`) | COCO128 123-Neg FP | Avg / P95 CPU Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Baseline (`320×320`, conf=`0.35`)** | `100.00%` | `25.00%` | `40.00%` | `34.38%` | `2 / 0 / 6` | `0.00%` | `0/123` (`0.00%`) | `35.3 / 47.0 ms` |
| **Final (`480×480`, conf=`0.35`)** | **`83.33%`** | **`62.50%`** | **`71.43%`** | **`58.33%`** | `5 / 1 / 3` | **`0.00%`** | **`0/123` (`0.00%`)** | `74.67 / 89.5 ms` |
| *Reference (`640×640`, conf=`0.35`)* | `83.33%` | `62.50%` | `71.43%` | `67.86%` | `5 / 1 / 3` | `0.00%` | `—` | `134.81 / 152.2 ms` |

![Phone Detection Improvement Comparison](../evaluation/results/charts/phone_improvement_comparison.png)


### C. Liveness, Fatigue, Attention & Phone Activity (Controlled Scenario Validation)
- **Challenge Liveness & Identity Recheck**: `7/7` scenarios passed (challenge completion, timeout fail-closed, static timestamp replay rejection, mid-session identity swap rejection, multi-face violation, one-time biometric proof replay block, bounded reconfirmation timeout).
- **Phone Activity Temporal/Spatial Engine**: `8/8` scenarios passed (stationary & mounted phones kept safe as `PHONE_PRESENT`, ear-side & lower-face interaction flagged only after temporal persistence, stale YOLO & tracking loss fail safe).
- **Fatigue & Attention Detection Logic**: `8/8` controlled checks passed (normal blinks vs prolonged closure, brief speech MAR filtering vs sustained yawn, PERCLOS calculation, missing landmarks never marked `NORMAL`/`ATTENTIVE`, sustained sideways gaze, head nod, driver absence).
- **External Field Video Precision/Recall**: **Not Evaluated** offline (see Section 1).

---

## 3. Runtime Performance & Hardware Benchmark (`60.0 s` CPU Run)

### Hardware Environment (Measured)
- **CPU**: `Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz` (`4` logical threads)
- **System RAM**: `11.48 GB`
- **OS / Runtime**: `Windows 10 (10.0.18362)` | Python `3.12.0` | OpenCV `5.1.0`

### Sustained Production-Paced Pipeline Results (`60.0 s` Continuous Run)
Running calibrated `CombinedDriverMonitoringService` (MediaPipe + Fatigue + Attention + Activity + Risk + Alerts) at target `12.0 Hz` alongside `YoloOnnxDetector` at `2.5 Hz` on `640×480` frames paced at `20 FPS`:

| Metric | Mean | Median | P95 | Notes |
| --- | --- | --- | --- | --- |
| **MediaPipe Landmarks** | `20.93 ms` | `16.0 ms` | `47.0 ms` | `673` evaluations |
| **Combined Facial + Risk + Alerts** | `23.43 ms` | `19.534 ms` | `46.592 ms` | `11.22 Hz` achieved (`target 12.0 Hz`) |
| **YOLO11n ONNX (`480×480`)** | `93.093 ms` | `94.0 ms` | `125.0 ms` | `2.5 Hz` achieved (`target 2.5 Hz`) |
| **Multi-Signal Risk Engine** | `0.207 ms` | `0.0 ms` | `0.0 ms` | Sub-millisecond fusion |
| **Safety Alert Engine** | `0.207 ms` | `0.18 ms` | `0.383 ms` | Cooldown, buzzer, rest timers |
| **End-to-End Frame Tick** | `41.301 ms` | `21.113 ms` | `116.885 ms` | Capture tick through alert state |

- **Achieved Processing Rates**: `20.0 FPS` loop pace, `11.22 Hz` combined facial monitoring, `2.5 Hz` YOLO inference; unthrottled combined facial ceiling measured at **`41.78 FPS`** on CPU alone.
- **CPU & RAM Consumption**: Mean process CPU utilization **`17.32%`** (`p95`: `22.23%`, `max`: `22.27%`); process RAM Working Set baseline `273.48 MB`, mean **`274.47 MB`**, peak **`442.63 MB`** (~`3.77%` of host RAM).
- **Database Persistence Optimization (60s Coalescing Benchmark)**: Reduced `544` write batches / `1,723` incident writes (Phase 6.1 baseline) down to **`33` write batches / `53` incident writes** (`61` intermediate updates coalesced, `0` failed batches, `0.7035 ms` enqueue overhead).
- **Frontend Production Bundle**: `46.96 kB` initial entry chunk across `43 JS chunks` (split from `1,198.70 kB` monolithic bundle).

![CPU Component Latency Breakdown and 60s Resource Timeline](../evaluation/results/charts/runtime_performance_60s.png)

---

## 4. Safety Logic Verification Results

All core safety, alerting, and recovery state machines are verified by deterministic evaluation scenarios (`12/12` in `eval_safety_and_performance.py`) and the full backend automated test suite (`96/96` passing at Phase 8.6.1 benchmark time, `99/99` backend + `5/5` frontend in Phase 9.1, and **`102/102` backend + `7/7` frontend unit tests passing** currently with driver validation & error-formatting tests added; zero skipped assertions):

- **Adaptive Risk Fusion & Stabilization** (`test_risk_engine.py`, `test_phase844_fatigue_recovery.py`): Weighted risk fusion (`0.45` fatigue / `0.35` attention / `0.20` phone), hysteresis confirmation, and Phase 8.4.4 fatigue recovery prevent cumulative latches (`47/100` fatigue / `33/100` risk) and decay scores smoothly back to `LOW` baseline after sustained normal open-eye or quiet non-yawning observations.
- **Unified `5s` Buzzer & `15s` Rest-Break Intervention** (`test_phase843_enhancements.py`): Independent continuous-unsafe timers across `fatigue`, `attention`, and `phone_activity` suppress standard buzzers during `0–5s`, activate audio at `5s`, trigger critical rest-break intervention at `15s`, stop audio upon confirmed recovery, reset condition timers cleanly, and support repeat cycles. Immediate severe alerts (`PROLONGED_EYE_CLOSURE`, `MULTIPLE_SEVERE_INDICATORS`, `CRITICAL`) bypass the `5s` delay.
- **Notification Persistence & Dismissal** (`test_phase843_enhancements.py`, `test_phase844_fatigue_recovery.py`): Once triggered, the rest-break intervention notification stays retained after driver recovery without driving the buzzer until explicitly dismissed (`POST /api/v1/monitoring/rest-break/dismiss`) or acted upon (`parked` confirmation -> 10-point Snake break).
- **Tracking-Loss Safeguards** (`test_safety_alerts.py`, `test_phase844_fatigue_recovery.py`): Missing landmarks (`NO_FACE`) or `MONITORING_UNAVAILABLE` freeze `recent_value` PERCLOS decay, freeze continuous unsafe/recovery timers, and never falsely mark active safety incidents as resolved.

---

## 5. Known Limitations & Failure Cases

1. **Small/Occluded Phone Detection Limits**: Raising YOLO11n CPU input resolution from `320×320` to `480×480` improves real-world phone recall substantially while preserving `2.5 Hz` object detection and `20.0 FPS` camera capture, yet extreme dark occlusion (`Hombre_hablando_por_t_lefono_en_el_MAM_Uy_.jpg`), heavy windshield glare (`Hand_held_phone_in_car.JPG`, scoring `0.267` only at `640×640`), tiny background `COCO128` clutter (`6–37 px`), and visual lookalikes (e.g. bold block jersey digit `"9"` in `DJ_ICE_MAN.jpg` triggered at `conf=0.654`) remain challenging without temporal driver-proximity filtering (`PhoneActivityMonitoringService`).
2. **Grayscale AT&T Verification FAR (`6.00%`)**: Using OpenCV Zoo's default cosine threshold (`0.363`) across small grayscale PGM portraits (`92×112` upscaled) yields `100%` GAR (`0%` FRR) with `12/200` unknown-subject false accepts (max imposter score `0.4433`). Raising the cosine threshold reduces FAR at the cost of tighter enrollment/lighting requirements; production also pairs SFace with randomized challenge liveness.
3. **Spoofing & Hand Detection Scope**: Randomized blink/turn liveness plus monotonic timestamp enforcement mitigate casual static photo attempts, but DriveGuard does not claim resistance against high-definition video-replay or deepfake spoofing, nor does bounding-box proximity prove hand-held operation.

---

## 6. Reproduction Commands

```powershell
# 1. Run complete offline accuracy benchmarks, 60s CPU benchmark, charts, and report
.\.venv\Scripts\python.exe evaluation\run_all.py

# 2. Run Phase 8.6.2 real-world robustness suite & chart
.\.venv\Scripts\python.exe evaluation\scripts\eval_robustness.py

# 3. Run full backend & safety/security verification suite (102 backend tests)
.\.venv\Scripts\pytest.exe backend/tests -q

# 4. Verify frontend unit tests (7 tests: Snake + API error formatting), ESLint, and production bundle
node --test frontend/tests/snakeGame.test.ts frontend/tests/apiError.test.ts
Push-Location frontend; npm run lint; npm run build; Pop-Location
```

---

## 7. Measurable Engineering Highlights (Report-Backed)

- Engineered a CPU-first driver safety platform executing **MediaPipe 478-landmark tracking (`20.93 ms` mean)**, **YOLO11n ONNX `480×480` (`93.093 ms` mean)**, **risk fusion (`0.207 ms`)**, and **alert/buzzer orchestration (`0.207 ms`)** in real time on a `4-thread` `Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz` using **`17.32%` mean CPU** and **`442.63 MB` peak RAM** (`41.78 FPS` unthrottled facial pipeline capacity).
- Achieved **`100.00%` YuNet face detection** (`400` AT&T ORL images), **`100.00%` genuine verification recall / `96.47%` verification accuracy** across `340` SFace biometric probes (`F1=95.89%`), **`56.40%` COCO128 multi-class mAP@50**, and **`0.00%` phone false positives** across `123` COCO distractor scenes. Raised held-out real phone recall from **`25.0%`** (`320×320`) to **`62.5%`** (`480×480`, `F1=71.4%`) with **`0.00%` false positives** on unseen negative scenes.
- Cut SQLite persistence churn from **`544` batches / `1,723` incident writes** down to **`33` batches / `53` writes** per 60-second active-incident session via background write coalescing with **`0` failed batches**.
- Validated end-to-end safety state machines across `96` Phase 8.6.1 automated backend tests (Phase 9.1 baseline: `99` backend + `5` frontend; current post-validation fix suite: **`102` backend + `7` frontend unit tests passing**, incorporating `5s` buzzer activation, `15s` rest-break intervention, non-latching fatigue recovery, notification persistence, tracking-loss safeguards, `AES-256-GCM` biometric security, and driver profile validation) plus **`7/7` Phase 8.6.2 robustness tracking-loss/recovery scenarios**.

---

## 8. Phase 8.6.2 — Real-World Robustness Evaluation

Measured offline in `33.69 s` via [eval_robustness.py](../evaluation/scripts/eval_robustness.py) with all production models, `480×480` phone config, thresholds, calibration, risk fusion, buzzer (`5s`), and rest-intervention (`15s`) logic kept untouched. Evidence sources are strictly separated into **(A) Genuine Unmodified Dataset Subsets**, **(B) Explicitly Simulated Image Transformations**, and **(C) Controlled End-to-End Pipeline Scenarios**.

### A. Robustness Summary Comparison Table

| Condition / Test Scope | Evidence Type | Samples | Key Measured Result | Practical Limitation / Safeguard Outcome |
| --- | --- | --- | --- | --- |
| **Unmodified Control (`AT&T 2x`)** | Simulated Control (`AT&T ORL`) | `40` gen + `40` imp | YuNet `100%`, Quality `100%`, MP `100%`, SFace GAR `100%` (mean sim `0.8602`, FAR `7.5%`) | Baseline reference on same probe slice |
| **Low Lighting (`0.25x` & `0.15x`)** | **Simulated** Transform (`AT&T`) | `40` each | YuNet `100%`, MP `100%`, GAR `100%` (sim `0.8285` / `0.7858`), Auth Quality Gate **`0.0%`** pass | Dark low-contrast faces rejected (`Face too blurry`) by auth gate (`FAR=0%`) |
| **Uneven Side Lighting (`0.18x->1.15x`)** | **Simulated** Transform (`AT&T`) | `40` gen + `40` imp | YuNet `100%`, Quality `77.5%`, MP `100%`, GAR `100%` (sim `0.8373`, FAR `2.5%`) | `9/40` half-shadowed crops blocked cleanly by sharpness gate |
| **Sunglasses / Lower-Mask Occlusion** | **Simulated** Transform (`AT&T`) | `40` each | Sunglasses: YuNet/MP/GAR `100%` (`0.6979`); Lower mask: YuNet/MP `100%`, GAR **`95.0%`** (`0.5916`) | Flat synthetic eye band stays `0.6979`; real opaque sunglasses break MP (see below) |
| **Off-Axis Yaw (`~25°` projective warp)** | **Simulated** Transform (`AT&T`) | `40` | YuNet `100%`, Quality `100%`, MP `100%`, GAR `100%` (`0.7946`) | Projective warp preserves face topology; extreme real profiles drop YuNet/MP |
| **Far Distance (`0.50x` & `0.38x`)** | **Simulated** Transform (`AT&T`) | `40` each | YuNet/MP/GAR `100%`, Quality Gate **`10.0%`** (`0.50x`) / **`0.0%`** (`0.38x`) | `Face too small (<80px)` blocks `36/40` (`0.50x`) and `40/40` (`0.38x`) auth attempts |
| **Severe Defocus Blur (`Gaussian k=11`)** | **Simulated** Transform (`AT&T`) | `40` | YuNet/MP/GAR `100%`, Quality Gate **`0.0%`** (`40/40` rejected) | Auth quality gate cleanly blocks motion/focus blur before matching |
| **Close-Up Driver + Passenger Pairs** | **Simulated** Composite (`AT&T`) | `20` pairs | YuNet multi-face reject **`100%`**, MediaPipe non-safe (`MULTIPLE_FACES`/`NO_FACE`) **`100%`** | Passenger face beside driver reliably blocks biometric login & safe state |
| **Real Glasses, Sunglasses, Shadow & Low-Res Portraits** | **Genuine** Photos (`Wikimedia`) | `6` portraits | YuNet `5/6` (`0/1` on close occluded Sony Xperia profile); MediaPipe `3/6` `OK`, `3/6` `NO_FACE` | Real opaque sunglasses (`Wyr_ba`), close profile (`Sony Xperia`), and `170×247` low-res (`DJ_ICE_MAN`) fail MediaPipe safely (`NO_FACE`) |
| **Real Multi-Person Scenes (`COCO128`)** | **Genuine** Dataset (`COCO128`) | `12` frames | YuNet `>=2` faces **`100%`** (`12/12`); MediaPipe `1` `multiple_faces`, `9` `no_face`, `2` `ok` | Multi-person auth fails closed (`100%`); distant crowd faces can produce partial `ok` (`2/12`) on MediaPipe alone |
| **Missing Driver (`COCO` Zero-Person + Cabins)** | **Genuine** Dataset (`COCO`+Cabin) | `69` (`67+2`) | Cabin interiors `0/2` FP; COCO animal face `000000000394.jpg` (dog) `1/69` (`1.45%`) YuNet/MP hit; **`0/69` false safe `LOW` risk** | Zero-person scenes never yield safe `LOW` risk; YuNet/MP can still trigger on close non-human animal faces |
| **Phone Detection by Challenge (`480×480`)** | **Genuine** Real Phone Photos | `12` pos (`14` boxes) + `2` cabins | Clear/Close **`100.0%`** (`6/6`); Glasses/Ear/Hand Occl. **`40.0%`** (`2/5`); Extreme Glare/Dark/Low-Res **`0.0%`** (`0/3`, `1` FP jersey `"9"`); Cabins **`0/2` FP** | Clear phones are detected reliably; dark shadow (`Hombre`), glare (`Hand_held_phone_in_car`), and lookalike block numerals remain failure cases |
| **Phone Low-Light vs Glare (`Held-Out`)** | **Simulated** Lighting (`n=6` pos) | `6` (`8` boxes) | Unmodified `62.5%` rec -> **Low-Light (`0.35x`): `37.5%`** (`prec=75.0%`); Wind. Glare washout: `62.5%` | Low ambient cabin light cuts phone recall nearly in half (`62.5% -> 37.5%`) |
| **Tracking Loss, Multi-Face & Recovery Loops** | **Controlled Pipeline Scenarios** | `7` checks (`+96` pytest at 8.6.2 / `102` current) | **`7/7` robustness checks passed** (`no_face` never `NORMAL`/`ATTENTIVE`/`LOW`, pauses unsafe timers without false `15s` escalation, recovers to `ATTENTIVE` in `~2.2s` & full PERCLOS in `26s`, stops buzzer cleanly; automated pytest verified) | Missing/invalid observations fail safe and freeze timers rather than decaying fatigue or advancing unsafe episodes |

![Real-World Robustness Evaluation](../evaluation/results/charts/robustness_eval.png)

### B. Identified Robustness Limitations & Documented Scope
1. **Sunglasses & Heavy Ear/Profile Occlusion**: While MediaPipe handles transparent prescription glasses and mild side shadows (`2009-05-03_Man`, `Hombre`, `Connetions`), opaque dark sunglasses (`Wyr_ba`), severe profile occlusion (`Sony_Xperia`), and sub-`200px` low-resolution frames (`DJ_ICE_MAN`) push MediaPipe to `NO_FACE`, cleanly disabling fatigue/attention scoring rather than outputting fabricated safe metrics.
2. **Low-Light Cabin Sensitivity**: Under simulated `0.25x–0.15x` illumination, the YuNet sharpness filter rejects frames (`Face too blurry`) before authentication, and YOLO11n `480×480` phone recall drops from `62.5%` to `37.5%` at `0.35x` brightness (`Hand_held_phone_in_car` & shaded ear phones). Reliable night/tunnel monitoring requires IR-capable or illuminated cabin hardware.
3. **Auth Quality Gate vs Continuous Monitoring**: Simulated eye/mask occlusion leaves `quality_gate_pass_rate=100%` because `assess_quality()` evaluates bounding-box size, Laplacian sharpness, and mean brightness (`>=25.0` variance, `45–220` luma), whereas real challenge liveness additionally enforces blink/head-turn landmarks (`MediaPipe`) and cosine biometric verification (`0.5916` mean similarity under masks).
4. **Live Multi-Hour Cabin Video Not Evaluated**: As documented in Section 1, continuous driving videos with ground-truth clinical drowsiness labels remain outside offline dataset scope and are scheduled for consolidated manual verification after Stage 8.6.
