# DriveGuard

A local, CPU-first driver safety monitoring and analytics web application built with React, TypeScript, FastAPI, OpenCV, MediaPipe, and YOLO11n.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-20232A?style=flat-square&logo=react&logoColor=61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-MediaPipe%20%E2%80%A2%20YOLO11n-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

**[Live Showcase (GitHub Pages)](https://atharva-0605.github.io/DriveGuard/)**

> GitHub Pages hosts a static project showcase (overview, screenshots, interactive architecture, and benchmarks). Real-time webcam monitoring, AI inference, alerts, and local persistence run exclusively on the user's machine with no cloud services or external API keys.

---

## Overview

DriveGuard explores how driver fatigue, distraction, and handheld phone interaction can be monitored on standard CPU-only hardware without streaming raw webcam video to the cloud. The application combines pretrained computer vision models, per-driver baseline calibration, multi-signal risk scoring, stateful alerts, and local analytics inside a React + FastAPI stack.

Stored `128-D` facial embeddings are encrypted at rest with `AES-256-GCM` using an external persistent key outside the repository and database. Operational records (sessions, incidents, risk snapshots, and break logs) remain in a local SQLite database (`WAL` mode).

## Key Features

- **Driver Authentication & Challenge Liveness:** YuNet face detection and SFace `128-D` recognition gate monitoring after explicit consent, paired with randomized blink/yaw liveness checks and periodic reconfirmation.
- **Personalized Fatigue Detection:** Calibrates per-driver EAR and MAR baselines to monitor blinks, prolonged eye closure, sustained yawning, and time-weighted PERCLOS decay.
- **Attention & Head-Pose Monitoring:** Single-pass MediaPipe Face Landmarker (`478` landmarks) calibrated to neutral posture detects sustained looking away, repeated head nods, and driver absence.
- **Phone Activity Detection:** YOLO11n ONNX at `480×480` combined with spatial proximity and temporal filtering separates mounted phones from suspected handheld use.
- **Multi-Signal Risk & Recovery:** Weighted `0–100` heuristic risk score (`0.45` fatigue, `0.35` attention, `0.20` phone) with hysteresis and tracking-loss timer freezing so missing frames never report misleading safe states.
- **Stateful Safety Alerts:** Triggers an audible buzzer after `5s` of continuous unsafe behavior and a rest-break notification after `15s`, while issuing immediate alerts for severe events such as prolonged eye closure.
- **Parked-Only Snake Rest Challenge:** Optional `16×16` head-controlled Snake break game (`10`-apple target) available only after explicit parked confirmation and monitoring shutdown. Completing it never resumes monitoring or assesses fitness to drive.
- **Analytics & Reports:** Session history, incident logs, risk timelines, rest-break history, Recharts visualizations, and CSV exports.
- **Encrypted Biometric Vault:** `AES-256-GCM` authenticated encryption with `driver_id`-bound AAD, random 12-byte nonces, and fail-closed external key management.

## Screenshots

| Landing Page | Safety Overview Dashboard |
| :---: | :---: |
| ![DriveGuard Landing Page](showcase/assets/screenshots/01_landing_page.png) | ![DriveGuard Safety Overview Dashboard](showcase/assets/screenshots/02_dashboard.png) |

| Live Safety Monitoring | Safety Analytics |
| :---: | :---: |
| ![DriveGuard Live Safety Monitoring](showcase/assets/screenshots/03_live_monitoring.png) | ![DriveGuard Safety Analytics](showcase/assets/screenshots/04_safety_analytics.png) |

## Architecture

![DriveGuard System Architecture](showcase/assets/images/architecture.png)

Open the **[Interactive Architecture Viewer](https://atharva-0605.github.io/DriveGuard/architecture.html)** (local file: `showcase/architecture.html`) for pan/zoom, route inspection, and light/dark themes.

The system is organized into five local layers: React/TypeScript UI (`:5173`), FastAPI REST + WebSocket backend (`:8000`) sharing a single `CameraPipeline` (`640×480 @ 20 FPS`), CPU vision inference (YuNet, SFace, MediaPipe, YOLO11n), risk/alert orchestration with coalesced persistence, and isolated local storage (`AES-256-GCM` biometrics, SQLite operational tables, calibration JSONs, and pretrained weights).

## Technology Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | React 19, TypeScript 5.9, Vite 8, Tailwind CSS 4, TanStack Query, React Router, Recharts, Framer Motion, Radix UI |
| **Backend** | Python 3.12, FastAPI, Uvicorn, WebSockets (`/telemetry` JSON & `/preview` JPEG), Pydantic |
| **Computer Vision** | OpenCV 5.1, MediaPipe Face Landmarker (`478` landmarks), YuNet & SFace ONNX, YOLO11n ONNX (`480×480`), NumPy |
| **Database & Persistence** | SQLite (`WAL` mode, 9 tables), SQLAlchemy 2.x, Alembic migrations, background write coalescing |
| **Security** | Argon2id (`argon2-cffi`), SHA-256 opaque session tokens (`HttpOnly` cookie + CSRF), `cryptography` (`AES-256-GCM`) |
| **Testing** | Pytest (`102` backend tests), Node.js test runner (`7` frontend tests), ESLint, `tsc` |

## Evaluation Highlights

All results come from offline dataset evaluations, controlled pipeline scenarios, and local `Intel Core i5-7200U` CPU profiling.

| Metric | Result | Scope |
| --- | --- | --- |
| **YuNet Face Detection** | `100.00%` (`7.81 ms` avg) | `400` AT&T ORL images |
| **MediaPipe Landmarks** | `99.75%` (`16.86 ms` avg) | `400` AT&T ORL images |
| **SFace Verification** | `96.47%` accuracy (`100%` GAR, `6.00%` FAR) | `340` probes (`cos >= 0.363`) |
| **Phone Detection (`320→480`)** | Recall `25% → 62.5%`, F1 `40% → 71.43%` | `8` held-out phone boxes (`0/123` COCO distractor FP) |
| **60s CPU Runtime** | `20.0 FPS` loop, `11.22 Hz` facial, `2.50 Hz` YOLO | `17.32%` avg CPU, `442.63 MB` peak RAM |
| **Missing-Driver Safety** | `0/69` misleading `LOW` states | `67` zero-person COCO + `2` cabins |
| **Automated Tests** | `102` backend + `7` frontend passed | Isolated temp storage + `node --test` |

Full methodology, parameter sweeps, robustness tests, charts, and reproduction commands are in [docs/evaluation.md](docs/evaluation.md).

## Local Setup

### Prerequisites

- Windows 10/11 (or Linux/macOS) with a local webcam (`CAMERA_INDEX=0`)
- Python `3.12`
- Node.js `24.x` and npm `11.x`
- No GPU or external API keys required

### Installation & Run

1. **Create a Python virtual environment and install backend dependencies:**
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r backend/requirements.txt
   ```
   *(Linux/macOS: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r backend/requirements.txt`)*

2. **Install frontend dependencies:**
   ```powershell
   Push-Location frontend
   npm ci
   Pop-Location
   ```

3. **Download and verify the four pretrained models (SHA-256 checked via `backend/models/manifest.json`):**
   ```powershell
   .\.venv\Scripts\python.exe scripts\download_models.py
   ```

4. **Create `.env` and initialize the external biometric encryption key:**
   ```powershell
   Copy-Item .env.example .env
   .\.venv\Scripts\python.exe scripts\migrate_biometrics.py --init-key
   .\.venv\Scripts\python.exe scripts\migrate_biometrics.py --status
   ```
   The key is stored outside the repository (`%LOCALAPPDATA%\DriveGuard\keys\biometric.key` on Windows, `~/.config/driveguard/keys/biometric.key` on Linux/macOS). Back it up securely before enrolling drivers; see [docs/biometric_security.md](docs/biometric_security.md).

5. **Start the backend (`http://127.0.0.1:8000`, Swagger at `/docs`) and frontend (`http://localhost:5173`) in separate terminals:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
   ```powershell
   Push-Location frontend
   npm run dev
   Pop-Location
   ```

*(API and WebSocket smoke verification is available via `scripts/api_smoke_demo.py`; additional modular CLI utilities live in `scripts/`.)*

## Limitations & Responsible Use

DriveGuard is an academic AI/Computer Vision prototype, not a certified automotive safety system or clinical diagnostic tool. Its heuristic risk score, alerts, and break prompts do not guarantee accident prevention, control a vehicle, or assess fitness to drive.

- **Illumination & Occlusion:** Simulated low light (`0.35×`) cuts held-out phone recall from `62.5%` to `37.5%`; opaque sunglasses, severe glare, and extreme profiles degrade tracking and trigger safe `NO_FACE` fallback.
- **Anti-Spoofing & Datasets:** Active blink/yaw liveness resists casual static photo attempts but is not evaluated against HD video-replay or deepfake attacks. Multi-GB clinical fatigue corpora (YawDD, NTHU-DDD) were not evaluated offline.
- **Local Storage Boundary:** Only `data/biometrics/*.json` templates are encrypted at rest with `AES-256-GCM`; SQLite operational metadata (`data/database/safedrive.db`) and geometric calibration files remain unencrypted locally (OS full-disk encryption recommended).

## Documentation

- [Evaluation & Validation](docs/evaluation.md) — Dataset benchmarks, phone detection tuning, 60s CPU profiling, robustness results, automated test verification, and reproduction commands.
- [Biometric Security](docs/biometric_security.md) — `AES-256-GCM` encryption design, external key management, migration CLI, backup/recovery, and threat model.

## Author

**Atharva Pawar** — AI & Data Science Undergraduate  
GitHub: [https://github.com/atharva-0605](https://github.com/atharva-0605)
