<div align="center">

# DriveGuard — Proactive Driver Safety System

*Detect. Monitor. Protect. Prevent.*

[![Live Showcase](https://img.shields.io/badge/Live%20Showcase-GitHub%20Pages-2563EB?style=for-the-badge&logo=githubpages&logoColor=white)](https://atharva-0605.github.io/DriveGuard/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-5.9-3178C6?style=for-the-badge&logo=typescript&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Computer%20Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV%20%E2%80%A2%20MediaPipe%20%E2%80%A2%20YOLO11n-6366F1?style=for-the-badge)
![Local%20AI](https://img.shields.io/badge/Local%20AI-100%25%20CPU%20%E2%80%A2%20No%20API%20Keys-059669?style=for-the-badge)
![Encryption](https://img.shields.io/badge/Biometrics-AES--256--GCM-DC2626?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Academic%20Portfolio%20Prototype-0EA5E9?style=for-the-badge)

**[Live Showcase](https://atharva-0605.github.io/DriveGuard/)** • **[Interactive Architecture](https://atharva-0605.github.io/DriveGuard/architecture.html)** • **[Technical Documentation](docs/TECHNICAL_DOCUMENTATION.md)** • **[Evaluation Report](docs/EVALUATION_REPORT.md)**

*The public showcase presents project features, screenshots, interactive architecture, and evaluation results; actual real-time AI monitoring runs 100% locally on standard CPU hardware with zero cloud dependencies or external API keys.*

</div>

---

## About

Driver fatigue, visual distraction, and handheld mobile phone usage remain major contributors to preventable road incidents, yet many safety systems depend on specialized hardware or cloud video streams that add latency and biometric privacy exposure. **DriveGuard** addresses these challenges with a real-time, CPU-first monitoring pipeline combining pretrained computer vision inference, driver-personalized calibration, and adaptive multi-signal risk scoring.

Every core workflow—camera capture, identity gating, fatigue and head-pose estimation, phone activity tracking, stateful safety alerts, parked rest breaks, and analytics persistence—executes locally with clear safety and privacy boundaries. Driver facial embeddings are encrypted at rest with **AES-256-GCM** using an external persistent key outside the repository and database, while SQLite operational records and geometric calibration baselines remain cleanly separated locally.

> **Scope Notice:** DriveGuard is an academic AI engineering portfolio prototype, not a certified automotive safety system or clinical diagnostic tool. Pretrained open-source vision models are used for inference without claiming guaranteed accident prevention, autonomous vehicle control, or fitness-to-drive certification.

---

## Key Features

- **Biometric Authentication & Challenge Liveness** — Pretrained YuNet face detection and SFace `128-D` embeddings verify enrolled drivers after explicit consent (supporting simple numeric IDs like `1`, `2`, `3` or alphanumeric IDs with readable API validation), paired with randomized blink/yaw challenge liveness and periodic identity reconfirmation.
- **Personalized Fatigue Detection** — Calibrates driver-specific EAR and MAR baselines to track blinks, prolonged eye closure, sustained yawning, and time-weighted PERCLOS decay on CPU.
- **Attention & Head-Pose Monitoring** — Uses single-pass MediaPipe (`478` landmarks) calibrated to a driver's neutral posture to detect sustained looking away, repeated head nodding, and driver absence.
- **Optimized Phone Activity Detection** — Runs pretrained YOLO11n ONNX at `480×480` alongside spatial phone-to-face proximity and temporal filtering to distinguish mounted phones from suspected handheld usage.
- **Explainable Multi-Signal Risk & Recovery** — Computes a weighted `0–100` heuristic risk index (`Fatigue`, `Attention`, `Phone Activity`) with hysteresis and tracking-loss timer freezing so missing frames never yield misleading safe states.
- **Stateful Safety Alerts & `5s` / `15s` Interventions** — Triggers an audible buzzer after `5s` of continuous unsafe behavior and a rest-break notification at `15s`, while issuing immediate alerts for severe events such as prolonged eye closure.
- **Parked-Only Snake Rest Challenge (`10`-Point Target)** — Launches a `16×16` head-controlled Snake break game only after explicit parked confirmation and monitoring shutdown; never treated as fitness-to-drive certification.
- **Analytics Dashboard, History & CSV Exports** — Tracks historical sessions, incidents, risk timelines, and rest breaks with interactive Recharts visualizations and downloadable reports.
- **AES-256-GCM Encrypted Biometrics** — Protects stored facial embeddings using authenticated encryption with `driver_id`-bound AAD and external OS-level key management.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 19, TypeScript, Vite, Tailwind CSS, TanStack Query, React Router, Recharts, Framer Motion, Radix UI |
| **Backend & Communication** | FastAPI, Uvicorn, WebSockets (`/telemetry` JSON & `/preview` binary JPEG), Pydantic, Python `3.12` |
| **Computer Vision & AI** | OpenCV (`5.1.0`), MediaPipe Face Landmarker (`478` landmarks), YuNet & SFace ONNX, YOLO11n ONNX (`480×480`), NumPy |
| **Safety Intelligence** | `MultiSignalRiskEngine` (`0–100` fusion & hysteresis), `IntelligentSafetyAlertService` (`5s`/`15s`/severe), non-blocking audio queue |
| **Database & Persistence** | SQLite (`WAL` mode, 9 relational tables), SQLAlchemy `2.x`, Alembic migrations, background `PersistenceCoordinator` |
| **Security & Privacy** | Argon2id (`argon2-cffi`), SHA-256 opaque session tokens (`HttpOnly` cookie + CSRF), `cryptography` (`AES-256-GCM`) |
| **Testing & Evaluation** | Pytest (`102` backend tests), Node.js test runner (`7` frontend tests), ESLint, `tsc`, offline dataset & robustness benchmarks |

---

## Application Screenshots

| Landing Page | Safety Overview Dashboard |
| :---: | :---: |
| ![DriveGuard Landing Page](docs/screenshots/01_landing_page.png) | ![DriveGuard Safety Overview Dashboard](docs/screenshots/02_dashboard.png) |

| Live Safety Monitoring | Safety Analytics |
| :---: | :---: |
| ![DriveGuard Live Safety Monitoring](docs/screenshots/03_live_monitoring.png) | ![DriveGuard Safety Analytics](docs/screenshots/04_safety_analytics.png) |

---

## System Architecture

![DriveGuard System Architecture](docs/images/architecture.png)

Explore the **[Interactive Architecture Viewer](https://atharva-0605.github.io/DriveGuard/architecture.html)** online (or open local [architecture.html](architecture.html)) for interactive zoom, route inspection, and light/dark viewing.

1. **User & Presentation Layer**: React/TypeScript SPA handling enrollment, live webcam monitoring, parked Snake rest breaks, analytics charts, and CSV exports.
2. **Backend & Communication Layer**: Shared thread-safe `CameraPipeline` (`640×480 @ 20 FPS`), CSRF-protected FastAPI REST endpoints, `RuntimeCoordinator`, and dual JSON/JPEG WebSocket streams.
3. **Computer Vision & AI Intelligence Layer**: Local CPU inference combining OpenCV preprocessing, YOLO11n (`480×480 @ 2.5 Hz`), single-pass MediaPipe landmarks, and YuNet/SFace liveness.
4. **Safety Decision & Intervention Layer**: Multi-signal risk fusion, `NO_FACE` timer-freeze guards, stateful `5s`/`15s`/severe alerting, parked-only Snake challenge handover, and coalesced session recording.
5. **Local Data Storage & Security Layer**: External `256-bit` key + `AES-256-GCM` encrypted `data/biometrics/*.json`, isolated from unencrypted `SQLite` operational tables, local calibration JSON baselines, and local pretrained weights.

---

## Evaluation Highlights

All benchmarks below come from dataset-specific evaluations, controlled pipeline scenarios, and local `Intel Core i5-7200U` CPU profiling rather than universal clinical or on-road guarantees. On the held-out real phone split (`8` annotated phone boxes across `6` positive scenes + `21` unseen negatives), upgrading YOLO11n inference from `320×320` to `480×480` increased recall (`25% -> 62.5%`) and F1 (`40% -> 71.43%`) while precision shifted from `100%` to `83.33%` (`0/123` COCO128 distractor false positives).

| Metric | Result |
|---|---|
| **YuNet Face Detection** | `100%` detection rate on `400` ORL images |
| **MediaPipe Landmark Extraction** | `99.75%` on evaluated images |
| **SFace Verification Accuracy** | `96.47%` (`340` probes; threshold `0.363`) |
| **Phone Detection Recall** | Improved from `25%` to `62.5%` (`8` held-out phone boxes) |
| **Phone Detection F1 Score** | Improved from `40%` to `71.43%` (precision `100% -> 83.33%`) |
| **Camera Processing Pace** | `20 FPS` (`11.22 Hz` facial / `2.5 Hz` YOLO on `i5-7200U` CPU) |
| **Missing-Driver Robustness** | `0/69` misleading safe states (`0/67` COCO + `0/2` cabins) |
| **Automated Testing** | `102` backend + `7` frontend tests passed |

See the [Evaluation Report](docs/EVALUATION_REPORT.md) for complete sample counts, tuning sweeps, FAR/FRR metrics, 60-second CPU/RAM utilization benchmarks, and robustness limitations.

---

## Documentation

| Document | Description |
|---|---|
| [Technical Documentation](docs/TECHNICAL_DOCUMENTATION.md) | Complete project overview, architecture, implementation, API reference and setup instructions |
| [Evaluation Report](docs/EVALUATION_REPORT.md) | Model accuracy, phone detection improvement, performance benchmarks and robustness testing |
| [Biometric Security](docs/BIOMETRIC_SECURITY.md) | `AES-256-GCM` encryption, key management, migration and privacy boundaries |
| [Final Validation Report](docs/FINAL_VALIDATION_REPORT.md) | Regression testing, manual verification and project readiness |
| [Deployment Feasibility Report](docs/DEPLOYMENT_FEASIBILITY_REPORT.md) | Free-tier cloud hosting audit, architectural blockers and hybrid Edge-AI roadmap |
| [Datasets](evaluation/DATASETS.md) | Evaluation datasets, sources and usage |

---

## Author

**Atharva Pawar** — AI & Data Science Undergraduate  
GitHub: [https://github.com/atharva-0605](https://github.com/atharva-0605)

*Built as an academic AI/ML engineering portfolio project.*
