# DriveGuard — Technical Documentation

**Product Name**: DriveGuard — Proactive Driver Safety System  
**Architecture Status**: Complete (`Phase 9.2`, verified on CPU-only consumer hardware)  
**Interactive Architecture Diagram**: [architecture.html](../architecture.html)  
**Specialized Reports**: [EVALUATION_REPORT.md](EVALUATION_REPORT.md) · [BIOMETRIC_SECURITY.md](BIOMETRIC_SECURITY.md) · [FINAL_VALIDATION_REPORT.md](FINAL_VALIDATION_REPORT.md)

> **Prototype & Responsible-Use Notice**: DriveGuard is a CPU-first driver monitoring and safety analytics prototype. Its `0–100` risk score, safety alerts, and rest recommendations are advisory heuristics, not calibrated accident probabilities, clinical drowsiness diagnoses, OEM vehicle controls (no braking, steering, or immobilization), or regulatory certifications of fitness to drive.

---

## 1. Executive Overview, Problem Statement & Objectives

### Problem Statement
Driver fatigue, visual/cognitive distraction, and handheld mobile phone interaction contribute significantly to preventable roadway collisions. Many commercial monitoring systems rely on dedicated infrared ASICs, embedded automotive NPUs, or cloud video streaming—creating hardware cost barriers, network latency, and biometric privacy exposure.

### Solution & Core Objectives
DriveGuard delivers a **100% locally executed**, CPU-first driver safety monitoring and analytics web application engineered for standard dual-core/quad-thread consumer laptops (`Intel Core i5-7200U`, no discrete GPU, `0` external API keys):

1. **Identity-Gated Monitoring**: Verifies the registered driver via YuNet + SFace facial recognition paired with randomized blink/head-turn challenge liveness before starting a persistent monitoring session.
2. **Personalized Multi-Modal Safety Intelligence**: Calibrates per-driver baseline Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), and neutral head posture rather than using fragile fixed thresholds.
3. **Real-Time Unsafe Phone Activity Assessment**: Runs lightweight CPU YOLO11n (`480×480` ONNX) object detection combined with driver-relative spatial and temporal activity tracking.
4. **Explainable Risk Fusion & Stateful Interventions**: Fuses fatigue, attention, and phone signals (`0–100`), isolates tracking-loss gaps cleanly, activates an audible buzzer after `5.0 s` of continuous unsafe behavior, escalates to a rest-break intervention at `15.0 s`, and preserves immediate severe warnings (`PROLONGED_EYE_CLOSURE`, `CRITICAL`).
5. **Parked Rest-Break Engagement**: Offers an optional, parked-only `16×16` head-controlled Snake Challenge (`10`-point target) after explicit parked confirmation and full camera release—never treating game completion as proof of recovery.
6. **Encrypted Biometric Vault & Auditable Persistence**: Protects stored `128-D` biometric templates with `AES-256-GCM` encryption at rest and persists structured operational sessions, incidents, alerts, risk snapshots, and break history in WAL-mode SQLite.

---

## 2. System Architecture & Component Interactions

![DriveGuard System Architecture](images/architecture.png)

*Open [architecture.html](../architecture.html) directly in a browser for the interactive showcase architecture (pan/zoom, route inspection, light/dark toggle, and PNG/SVG export).*

### Layered Architectural Boundaries
1. **User & Presentation Layer (`frontend/`, React + TypeScript + Tailwind SPA on Vite `:5173`)**:
   - **Enrollment & Auth UI**: Account login/registration, explicit biometric consent capture, `7`-sample facial enrollment, and guided liveness/calibration modals.
   - **Live Safety Monitoring UI**: Binary JPEG camera preview, adaptive risk gauge, component breakdown cards, active alerts, buzzer status indicator, audio mute/acknowledge controls, and the `15s` rest-break handover dialog.
   - **Snake Rest Challenge UI**: Client-side `16×16` boundary-wraparound grid (`10` apples) steered over WebSocket head-pose direction packets once parked confirmation stops active monitoring.
   - **Dashboard, Analytics & Reports**: Overview KPIs, Recharts risk/incident/duration visualizations, paginated Session History, Session Details timeline, Incident History, and CSV export.
2. **Backend & Communication Layer (`backend/app/`, FastAPI + Uvicorn `:8000`)**:
   - **Camera & `FrameSampler` (`backend/vision/camera/`)**: Single-instance background OpenCV `VideoCapture` thread maintaining a bounded thread-safe latest-frame buffer (`640×480 @ 20 FPS`) with frame IDs and monotonic timestamps so inference modules sample independently without duplicate camera handles.
   - **FastAPI REST API & Security**: Session-authenticated REST endpoints protected by `Argon2id` password hashing, SHA-256-hashed opaque server tokens in `HttpOnly` cookies, and `X-CSRF-Token` double-submit validation on mutating requests.
   - **`RuntimeCoordinator` (`backend/app/services/runtime_coordinator.py`)**: Orchestrates mutually exclusive runtime workflows (`enrollment`, `biometric_auth`, `fatigue_calibration`, `attention_calibration`, `monitoring`, `snake_game`), worker threads, and shutdown cleanup.
   - **Real-Time WebSocket Streams (`/api/v1/ws/`)**: Separated dual channels—`/api/v1/ws/telemetry` (`10.0 Hz` JSON telemetry, alerts, liveness prompts, and Snake pose input) and `/api/v1/ws/preview` (`20.0 FPS` binary JPEG frames).
3. **Computer Vision & AI Intelligence Layer (`backend/vision/`, 100% Local CPU)**:
   - Shared **OpenCV Preprocessing** checks resolution, Laplacian sharpness (`>= 25.0`), and brightness (`40.0–225.0`) once per frame and resizes/letterboxes inputs on demand.
   - **Single-Pass `FaceLandmarkService`** runs MediaPipe Face Landmarker (`478` landmarks) once per sampled frame and feeds five consumers: challenge liveness, personalized fatigue, personalized attention, phone-to-face synchronization (`0.8 s` window), and Snake head-pose controls.
   - **YuNet + SFace & Liveness** handles `128-D` identity extraction and single-use `BiometricProofRegistry` issuance (`120.0 s` TTL).
   - **YOLO11n ONNX (`480×480 @ 2.5 Hz`) + Phone Activity** runs asynchronously via OpenCV DNN without blocking the facial pipeline.
4. **Safety Decision & Intervention Layer (`backend/safety/`, `backend/services/`)**:
   - **Tracking Validity & Recovery Guard** ensures missing landmarks (`NO_FACE`) or `MONITORING_UNAVAILABLE` freeze unsafe timers and PERCLOS decay rather than emitting misleading `LOW` risk scores.
   - **`MultiSignalRiskEngine` + `IntelligentSafetyAlertService`** compute weighted heuristic risk (`0–100`), apply hysteresis (`5.0`), arbitrate `5s` buzzer / `15s` rest notifications / immediate severe warnings, and forward transitions to **`PersistenceCoordinator`**, which coalesces rapid updates into batched SQLite writes (`0.70 ms` enqueue overhead).
5. **Local Data Storage & Security Layer (`data/`, `backend/models/`, external OS key path)**:
   - Clearly separates **encrypted at-rest biometric templates** (`AES-256-GCM` with `driver_id`-bound AAD and external `256-bit` OS key) from **unencrypted local operational metadata** (SQLite database and geometric calibration JSON files) and **local pretrained model binaries**. Zero cloud storage or external telemetry exists.

---

## 3. Technology Stack & Repository Structure

| Layer | Technologies & Verified Versions |
| --- | --- |
| **Runtime Baseline** | Windows (tested on Windows 10), CPU-only (`x86_64`), Python `3.12.0`, Node.js `24.13.0`, npm `11.6.2` |
| **Computer Vision & Inference** | `opencv-contrib-python==5.1.0.95` (YuNet, SFace, OpenCV DNN YOLO11n), `mediapipe==1.4.0`, `numpy==2.5.5` |
| **Backend & Security** | `fastapi==0.168.0`, `uvicorn==0.56.0`, `websockets==17.4`, `SQLAlchemy==2.1.10`, `alembic==1.20.1`, `argon2-cffi==25.1.0`, `cryptography==51.0.1`, `python-dotenv==1.2.4`, `httpx==0.29.0` |
| **Frontend SPA** | React `19.3.1`, TypeScript `5.9.3`, Vite `8.4.0`, Tailwind CSS `4.3.5`, `@tanstack/react-query` `5.108.7`, React Router `7.18.7`, Recharts `3.11.3`, Framer Motion `15.0.2`, Radix UI primitives, Lucide React |
| **Testing** | `pytest==9.2.0`, Node native test runner (`node --test`), ESLint `10.17.0` |

### Key Project Directories (Preserving Internal Identifiers)
```text
.
├── architecture.html              # Interactive standalone system architecture viewer
├── backend/
│   ├── app/                       # FastAPI app factory, CORS/CSRF config, routers, schemas, RuntimeCoordinator
│   ├── database/                  # SQLAlchemy ORM models, engine, WAL config, Alembic migrations, repositories
│   ├── models/                    # Local pretrained ONNX / .task weights & manifest.json (weights git-ignored)
│   ├── safety/                    # risk/ (MultiSignalRiskEngine) and alerts/ (IntelligentSafetyAlertService)
│   ├── security/                  # BiometricProofRegistry, biometric crypto re-export, password hashing
│   ├── services/                  # Account, driver, monitoring session, and background PersistenceCoordinator services
│   ├── tests/                     # 102 automated pytest regression & security tests
│   └── vision/                    # camera/, landmarks/, authentication/, fatigue/, attention/, object_detection/, activity/, games/
├── docs/                          # Consolidated technical, evaluation, security, validation docs & images/architecture.png
├── evaluation/                    # Reproducible offline accuracy/robustness/benchmark scripts, metrics & charts
├── frontend/                      # React + Vite + TypeScript SPA & frontend/tests/snakeGame.test.ts
└── scripts/                       # Standalone CLI demos, download_models.py & migrate_biometrics.py
```

---

## 4. Pretrained AI Models, Preprocessing & Inference Pipelines

All four pretrained models are downloaded from verified upstream releases and validated by SHA-256 checksum inside [`backend/models/manifest.json`](../backend/models/manifest.json):

| Model Key | Name & Version | Filename & Destination Path | License | Size (Bytes) | SHA-256 | Official Source |
| --- | --- | --- | --- | --- | --- | --- |
| `yunet` | YuNet Face Detection (`2026may`) | `backend/models/face_detection/face_detection_yunet_2026may.onnx` | MIT | `229,738` | `ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0` | [OpenCV Zoo](https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx) |
| `sface` | SFace Face Recognition (`2021dec`) | `backend/models/face_recognition/face_recognition_sface_2021dec.onnx` | Apache-2.0 | `38,696,353` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | [OpenCV Zoo](https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx) |
| `face_landmarker` | MediaPipe Face Landmarker (`float16-v1`) | `backend/models/face_landmarks/face_landmarker.task` | Apache-2.0 | `3,758,596` | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` | [MediaPipe Models](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) |
| `yolo11n` | YOLO11n Object Detection (`v8.4.0`) | `backend/models/object_detection/yolo11n.onnx` | AGPL-3.0 | `10,930,182` | `634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b` | [Ultralytics Assets](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.onnx) |

### Inference Pipeline Details
- **Camera Acquisition (`CameraPipeline`)**: Captures `640×480` frames at `20.0 FPS` target pace on a daemon thread, exposing zero-copy `FramePacket` snapshots to samplers without blocking camera preview streaming (`20.0 FPS` WebSocket JPEG at `75` quality).
- **Pre-Authentication Quality Filtering**: Enforces single-face presence (`score >= 0.75`), minimum face bounding box (`>= 80 px`), Laplacian sharpness variance (`>= 25.0`), and luma bounds (`40.0–225.0`) before biometric feature extraction.
- **MediaPipe Single Pass (`12.0 Hz` target)**: Extracts `478` normalized 3D landmarks from RGB images (`cv2.cvtColor(..., BGR2RGB)`) once per monitoring cycle and converts normalized distances with frame aspect ratio compensation before EAR/MAR computation.
- **YOLO11n CPU Object Detection (`2.5 Hz` target)**: Uses OpenCV DNN (`cv2.dnn.readNetFromONNX`) with dynamic aspect-preserving letterboxing to **`480×480`** (upgraded from `320×320` in Phase 8.6.1.1), RGB scaling `[0, 1]`, `(1, 84, N)` tensor decoding targeting COCO class `67` (`cell phone`, `conf >= 0.35`, `NMS = 0.45`), and detection staleness rejection beyond `1.2 s`.

---

## 5. Personalized Safety Intelligence & Multi-Signal Risk Fusion

### A. Personalized Fatigue Monitoring (`backend/vision/fatigue/`)
- **Calibration**: Collects `>= 60` valid stationary observations over `12.0 s` (`FATIGUE_CALIBRATION_DURATION_SEC`) using robust median statistics to establish personalized baseline EAR/MAR values stored under `data/calibration/`.
- **Dynamic Thresholds**: Eye closure triggers below `baseline_ear × 0.72` and re-opens above `baseline_ear × 0.84` (hysteresis prevents eyelid jitter).
- **Blink, Prolonged Closure & Yawn Tracking**: Differentiates brief blinks (`0.05–0.50 s`) from severe prolonged closure (`>= 1.2 s`); filters speech/mouth chatter so only sustained wide mouth openings (`>= 1.5 s`) count as yawns, with quiet-streak recovery decay (`Phase 8.4.4`).
- **PERCLOS (`60.0 s` valid-clock window)**: Computed only when valid observation coverage reaches `>= 40%` (`FATIGUE_PERCLOS_MIN_COVERAGE`, `0.15` elevated / `0.30` high), paired with exponential recency weighting and windowed prolonged-closure recovery holds so fatigue decays naturally once sustained open-eye normal driving resumes.

### B. Personalized Attention Monitoring (`backend/vision/attention/`)
- **Calibration**: Collects `>= 35` stable observations over `7.0 s` into `data/attention_calibration/` for driver-specific neutral yaw, pitch, and roll baselines.
- **State Estimation**: Detects sustained looking away (`|Δyaw| >= 0.20` with `0.12` recovery, upward/downward `|Δpitch| >= 0.16` with `0.09` recovery, or `|Δroll| >= 18.0°` with `10.0°` recovery for `>= 2.0 s`), repeated head nods (`>= 2` pitch-down-and-return cycles inside `60.0 s`), and driver absence (`>= 3.0 s` `NO_FACE`).

### C. Phone Detection & Spatial/Temporal Activity (`backend/vision/activity/`)
- Distinguishes passive in-frame detections (`PHONE_PRESENT`, e.g., dashboard/console-mounted phones) from **`SUSPECTED_PHONE_USAGE`** by analyzing YOLO bounding-box proximity to MediaPipe facial zones (ear/lower-face/gaze corridor), `0.8 s` timestamp synchronization, normalized motion displacement (`0.06`), `>= 3` supporting observations, and temporal confirmation (`1.5 s` possible / `3.0 s` sustained / `1.5 s` recovery).

### D. Multi-Signal Risk Fusion & Recovery Guard (`backend/safety/risk/`)
- **Heuristic Fusion Formula (`0–100`)**: `Risk = 0.45 × Fatigue + 0.35 × Attention + 0.20 × PhoneActivity`, augmented by bounded multi-signal recurrence and hysteresis (`5.0` margin, `3.0 s` recovery confirmation).
- **Tracking Validity Rules**: Under `NO_FACE` or `MONITORING_UNAVAILABLE`, `MultiSignalRiskEngine` flags partial/unavailable monitoring rather than emitting a false `LOW` safe state, freezing continuous unsafe timers and PERCLOS recency decay until valid face tracking resumes (`>= 0.75 s` gap cap).

---

## 6. Stateful Alert Management, Timers & Parked Snake Challenge

### Unified Alert & Buzzer Policy (`backend/safety/alerts/`)
- **Immediate Severe-Event Alerts (No `5s` Delay)**: `PROLONGED_EYE_CLOSURE`, `MULTIPLE_SEVERE_INDICATORS`, and `CRITICAL` alerts escalate visually and audibly (`4.0 s` critical cooldown) immediately when triggered.
- **Unified `5s` Standard Buzzer & `15s` Rest Intervention**: Applied independently to continuous `fatigue`, `attention`, and `phone_activity` unsafe episodes:
  - **`0–5.0 s`**: Monitor visually and display non-intrusive status warnings without activating the standard continuous buzzer.
  - **`5.0 s` (`ALERT_BUZZER_ACTIVATION_DELAY_SEC`)**: Activate audible buzzer cleanly (non-blocking worker queue with audio mute toggle and per-episode cooldowns).
  - **`15.0 s` (`REST_CONTINUOUS_UNSAFE_SEC`)**: Trigger a critical **Rest Break Intervention** notification advising the driver to pull over safely.
  - **Confirmed Recovery**: Promptly stops the continuous buzzer when no remaining unsafe condition requires audio, resets that condition's continuous unsafe timer cleanly, and supports repeat cycles. Once triggered, the **rest-break notification remains visible** without driving audio until explicitly dismissed (`POST /api/v1/monitoring/rest-break/dismiss`) or acted upon.

### Parked-Only Head-Controlled Snake Challenge (`backend/vision/games/`, `frontend/src/pages/`)
- Can only launch after the driver explicitly confirms the vehicle is **parked** (`LaunchSnakeFromMonitoringResponse`), which safely stops/persists the active monitoring session and releases or transitions the pipeline cleanly into Snake head-pose streaming (`up`, `down`, `left`, `right`).
- Gameplay runs in React/TypeScript on a **`16×16` boundary-wraparound grid** with self-collision checks, immediate-reverse prevention, pause on tracking loss, and a **`10`-apple completion target** (legacy `5`-point DB records remain backward-compatible).
- Completing or exiting the Snake Challenge logs a `snake_game_activities` break record linked to the session/rest recommendation; **it never auto-resumes driving monitoring or certifies fitness to drive**.

---

## 7. Authentication, Liveness & Biometric Encryption (`BIOMETRIC_SECURITY.md`)

For complete cryptographic architecture, key resolution order, and key backup/recovery steps, see [BIOMETRIC_SECURITY.md](BIOMETRIC_SECURITY.md).

- **Account Security**: `Argon2id` password hashing (`min 12` chars), rate-limited lockout (`5` failed attempts -> `300 s`), opaque `secrets` session tokens stored solely as SHA-256 hashes in `authentication_sessions`, `HttpOnly` cookie + `X-CSRF-Token` validation, and strict CORS origin allowlists.
- **Biometric Identity & Liveness Gate**:
  1. YuNet + SFace extracts `128-D` facial embeddings across `7` quality-verified enrollment frames (after explicit consent timestamping) and validates `3` consecutive consistent frames (`>= 0.363` cosine similarity).
  2. `LivenessChallengeSession` issues randomized blink / yaw turn prompts (`10.0 s` timeout, max `1` retry) backed by `1.0 s` periodic SFace rechecks and `NO_FACE` / `MULTIPLE_FACES` rejection.
  3. Success mints a single-use cryptographic proof (`BiometricProofRegistry`, `120.0 s` TTL) required to call `POST /api/v1/monitoring/start`.
- **Encrypted vs. Unencrypted Storage Boundary**:
  - **Encrypted at Rest (`AES-256-GCM`)**: `data/biometrics/<driver_id>.json` (`schema_version: 2`, fresh `96-bit` random nonce per save, AAD bound to `driveguard:biometric:v2:<driver_id>`, strict fail-closed key check via `BIOMETRIC_ENCRYPTION_KEY` or `%LOCALAPPDATA%\DriveGuard\keys\biometric.key` / `~/.config/driveguard/keys/biometric.key` — zero raw facial images/videos saved).
  - **Unencrypted Local Metadata**: `data/database/safedrive.db` (SQLite relational records—zero biometric embeddings) and `data/calibration/` / `data/attention_calibration/` JSON baseline thresholds.

---

## 8. Database Schema & API Communication

### SQLite Database Schema (`backend/database/models/`, WAL Mode + Alembic)
| Table Name | Role & Key Relationships | Stored Content Sensitivity |
| --- | --- | --- |
| `user_accounts` | Local account credentials & active flag | `Argon2id` password hash, name, email |
| `authentication_sessions` | Opaque login tracking (`FK -> user_accounts`) | `SHA-256` token hash, expiry, revocation timestamps |
| `driver_profiles` | Account-owned driver metadata (`FK -> user_accounts`) | `driver_identifier`, consent timestamp, enrollment/calibration flags (no embeddings) |
| `monitoring_sessions` | Session lifecycle & aggregated duration/risk stats (`FK -> driver_profiles`) | Status (`ACTIVE`/`COMPLETED`/`INTERRUPTED`), risk durations (`low`–`critical`) |
| `safety_incidents` | Persisted safety/integrity episodes (`FK -> monitoring_sessions`, `driver_profiles`) | Category, initial/max severity, peak risk, resolution (`RESOLVED` / `UNRESOLVED_AT_SESSION_END`) |
| `alert_events` | Deduplicated alert audit trail (`FK -> monitoring_sessions`, `safety_incidents`) | `CREATED`/`ESCALATED`/`ACKNOWLEDGED`/`RESOLVED`/`EXPIRED` |
| `risk_snapshots` | Periodic (`5.0 s`) or transition risk telemetry (`FK -> monitoring_sessions`) | Risk score/level, availability, component sub-scores, dominant factors JSON |
| `rest_recommendations` | `15s` rest interventions & break reports (`FK -> monitoring_sessions`, `driver_profiles`) | Status, recommended/break/reassessment timestamps |
| `snake_game_activities` | Parked rest-break Snake records (`FK -> user_accounts`, `driver_profiles`, optional session/rest) | `parked_confirmed`, score, `target_score`, completion status |

### REST & WebSocket Interface (`backend/app/api/routers/`)
- **Health**: `GET /api/v1/health`, `GET /api/v1/ready` (`40` total OpenAPI paths exposed at `/docs`).
- **Auth (`/api/v1/auth`)**: `/register`, `/login`, `/logout`, `/me`, `/change-password`.
- **Drivers & Calibration (`/api/v1/drivers`)**: CRUD (`""`, `"/{driver_id}"`), `/enroll/{start,status,cancel}`, `/authenticate/{start,status,cancel}`, `/calibration/status`, `/calibration/{fatigue,attention}/start`, `/calibration/cancel`. Accepts `1–64` character `[A-Za-z0-9_-]` identifiers (supporting simple numeric IDs such as `1`, `2`, `3` alongside alphanumeric IDs such as `driver_01`) and non-empty `1–120` character display names, with frontend formatting of FastAPI/Pydantic 422 validation arrays and 409 conflict messages into readable alerts.
- **Monitoring (`/api/v1/monitoring`)**: `/start`, `/status`, `/stop`, `/summary`, `/rest-break/launch-snake`, `/rest-break/dismiss`, `/rest/report-break`, `/alerts/acknowledge`, `/audio`.
- **Analytics (`/api/v1/analytics`)**: `/overview`, `/sessions`, `/sessions/{session_id}` (GET/DELETE), `/sessions/{session_id}/{risk-history,alert-events}`, `/incidents`, `/incidents/categories`, `/rest-history`.
- **Snake Rest Break (`/api/v1/games/snake`)**: `/start`, `/{activity_id}/finish`, `/status`, `/history`.
- **WebSockets (`/api/v1/ws`)**: `/telemetry` (authenticated JSON state stream) and `/preview` (authenticated binary JPEG stream).

---

## 9. Installation, Configuration & Execution Guide

### Prerequisites (Verified Baseline)
- **OS & Hardware**: Windows 10/11 (or Linux/macOS), local UVC webcam (`CAMERA_INDEX=0`), CPU-only execution (tested on `Intel Core i5-7200U`, `~11.5 GB` RAM).
- **Python**: `3.12.0` (`py -3.12 --version`).
- **Node.js & npm**: `Node.js 24.13.0`, `npm 11.6.2`.
- **Cloud / External API Keys**: **None required.** All computer vision, risk scoring, and storage execute offline/locally.

### Step-by-Step Local Setup (From Project Root)

1. **Create & Activate Virtual Environment + Install Backend Dependencies**
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r backend/requirements.txt
   ```
   *(Linux/macOS: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r backend/requirements.txt`.)*

2. **Install Frontend Dependencies**
   ```powershell
   Push-Location frontend
   npm ci
   Pop-Location
   ```

3. **Download & Verify All 4 Pretrained AI Models**
   ```powershell
   .\.venv\Scripts\python.exe scripts\download_models.py
   ```
   *(Fetches YuNet, SFace, MediaPipe `face_landmarker.task`, and YOLO11n ONNX into `backend/models/` and verifies SHA-256 checksums + model loading against `backend/models/manifest.json`.)*

4. **Initialize Environment File & External Biometric Encryption Key**
   ```powershell
   Copy-Item .env.example .env
   .\.venv\Scripts\python.exe scripts\migrate_biometrics.py --init-key
   .\.venv\Scripts\python.exe scripts\migrate_biometrics.py --status
   ```
   Back up the generated `256-bit` key (`%LOCALAPPDATA%\DriveGuard\keys\biometric.key` on Windows or `~/.config/driveguard/keys/biometric.key` on POSIX) outside the repository before enrolling drivers. See [BIOMETRIC_SECURITY.md](BIOMETRIC_SECURITY.md) for key recovery procedures.

5. **Run DriveGuard (Two Terminals)**
   - **Backend (`http://127.0.0.1:8000`, Swagger `/docs`)**:
     ```powershell
     .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
     ```
   - **Frontend (`http://localhost:5173`)**:
     ```powershell
     Push-Location frontend
     npm run dev
     Pop-Location
     ```

### Standalone CLI Utilities (`scripts/`)
- `scripts/api_smoke_demo.py`: REST/WebSocket smoke verification (`--live` for full authenticated webcam session verification).
- `scripts/account_demo.py`, `scripts/face_auth_demo.py`, `scripts/fatigue_demo.py`, `scripts/attention_demo.py`, `scripts/object_detection_demo.py`, `scripts/driver_monitor_demo.py`, `scripts/authenticated_monitor_demo.py`, `scripts/camera_preview.py`: Modular CLI verification tools reusing shared backend pipelines.

---

## 10. Evaluation, Performance, Robustness & Testing Summary

Full experimental details, confusion matrices, parameter sweeps, and five reproducible charts reside in [EVALUATION_REPORT.md](EVALUATION_REPORT.md) and [FINAL_VALIDATION_REPORT.md](FINAL_VALIDATION_REPORT.md).

### Key Measured Benchmarks (`Intel Core i5-7200U @ 2.50GHz`, CPU-Only)
- **Face Detection & Verification (`AT&T / ORL`, `n=400` / `340` probes)**:
  - YuNet: **`100.00%`** detection (`7.81 ms` mean latency).
  - MediaPipe Landmarker: **`99.75%`** extraction success (`16.86 ms` mean offline / `20.93 ms` in 60s concurrent run).
  - SFace (`threshold=0.363`): **`96.47%`** accuracy, **`100.00%`** GAR (`0.00%` FRR), **`6.00%`** FAR (`F1=95.89%`, `22.08 ms` mean).
- **Phone Detection Improvement (`320×320 -> 480×480` at `conf=0.35`, Held-Out Set)**:
  - Preserved **`0/123` (`0.00%`)** false positives on `COCO128` distractors (`56.40%` all-class COCO128 `mAP@50`) and **`0/21` (`0.00%`)** on unseen negative scenes.
  - Increased held-out real phone recall **`25.00% -> 62.50%`** and F1 **`40.00% -> 71.43%`** (`93.09 ms` mean YOLO latency at `2.5 Hz`).
- **60-Second Concurrent CPU Runtime & DB Coalescing**:
  - Sustained **`20.0 FPS`** preview pace, **`11.22 Hz`** facial monitoring (`23.43 ms` mean latency), **`2.5 Hz`** YOLO (`480×480`), **`0.207 ms`** risk fusion, and **`0.207 ms`** alert orchestration at **`17.32%`** mean CPU and **`442.63 MB`** peak RAM.
  - Background write coalescing cut SQLite churn from `544` batches / `1,723` writes down to **`33` batches / `53` writes** (`0` failed batches).
- **Real-World Robustness (`33.69 s` Offline Suite)**:
  - Quality filters rejected **`100%`** of simulated severe low-light (`0.25x`/`0.15x`), far distance (`0.38x`), and severe defocus blur attempts (`0%` false auth passes) and **`100%`** of dual-face driver+passenger pairs; zero-person scenes produced **`0/69`** false safe `LOW` risk classifications; `7/7` tracking-loss/timer-freeze/recovery scenarios passed.

### Final Automated & Manual Verification Status
- **Backend Automated Suite (`pytest backend/tests -q`)**: **`102 passed`** (`0` failed, `0` skipped, `74.11 s` on isolated `tmp_path` fixtures; expanded from `99` in Phase 9.1 with numeric/single-char driver profile validation regression tests).
- **Frontend Unit Tests (`node --test frontend/tests/snakeGame.test.ts frontend/tests/apiError.test.ts`)**: **`7 passed`** (`0` failed; expanded from `5` Snake unit tests to verify FastAPI 422/409 readable error formatting).
- **Frontend Static Verification (`npm run lint; npm run build`)**: Passed (`0` ESLint/TypeScript errors, `48.08 kB` entry JS bundle, built in `3.08 s`).
- **Environment & Startup Smoke**: `pip check` found zero broken dependencies; isolated FastAPI `/api/v1/health`, `/api/v1/ready`, and `/openapi.json` (`40` paths) returned `200 OK` with SQLite `WAL` mode and `foreign_keys` enabled.
- **Manual Live Verification *(separate from automated runs)***: User-confirmed live webcam/browser verification across account auth, enrollment/consent, fatigue & attention calibration, `5s` buzzer, `15s` rest-break intervention, natural fatigue recovery, parked-only Snake handover (`10` apples), analytics/reports, and responsive UI.

---

## 11. Known Limitations & Responsible-Use Boundaries

1. **Detection & Illumination Bounds**: Real phone recall drops from `62.5%` to `37.5%` under simulated `0.35x` low light, and extreme windshield glare, dark shadow occlusion, sub-`200 px` faces, and opaque sunglasses push YuNet/MediaPipe to `NO_FACE` or missed phone detections. Nighttime reliability requires IR/illuminated cabin hardware.
2. **Dataset & Anti-Spoofing Scope**: Multi-hour clinical fatigue datasets (e.g., YawDD, NTHU-DDD) were not evaluated offline; randomized blink/yaw challenge liveness deters casual static photo presentation but is not certified against HD video-replay or deepfake attacks.
3. **Storage Threat Model**: Local `AES-256-GCM` encryption protects `data/biometrics/*.json` templates from repository leaks or offline inspection without the external key; `safedrive.db` and geometric calibration JSON files remain unencrypted locally, and OS disk encryption (BitLocker/FileVault/LUKS) is recommended for full-device protection.
4. **Assistance Prototype Boundary**: DriveGuard provides advisory awareness and break prompts only; drivers remain 100% responsible for safe vehicle operation and fitness-to-drive decisions.
