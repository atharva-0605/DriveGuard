
# DriveGuard

A real-time driver safety monitoring and analytics application using computer vision and machine learning on local CPU hardware.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-20232A?style=flat-square&logo=react&logoColor=61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)

**[Project Showcase](https://atharva-0605.github.io/DriveGuard/)**

*The showcase is hosted on GitHub Pages. Real-time monitoring and AI inference run locally.*

## Overview

DriveGuard uses computer vision to monitor driver fatigue, distraction, and suspected handheld phone use. It combines facial recognition, personalized calibration, real-time risk assessment, and safety alerts in a single application.

All video processing takes place locally without requiring a GPU, cloud services, or external API keys. Facial embeddings are encrypted, while session and incident records are stored in a local database.

## Key Features

- **Driver Authentication:** Face recognition with consent-based enrollment and active liveness checks.
- **Fatigue Detection:** Personalized eye closure, yawning, and PERCLOS monitoring.
- **Attention Monitoring:** Head-pose tracking, looking-away detection, head nods, and driver absence detection.
- **Phone Detection:** YOLO11n-based detection with spatial and temporal filtering.
- **Risk Assessment:** Combines fatigue, attention, and phone activity into a real-time risk score.
- **Safety Alerts:** Audible warnings and rest-break notifications based on detected unsafe behavior.
- **Snake Rest Challenge:** Head-controlled game available only after monitoring stops and the user confirms the vehicle is parked.
- **Safety Analytics:** Session history, incident logs, risk timelines, and CSV exports.
- **Biometric Security:** AES-256-GCM encryption for stored facial embeddings.

## Tech Stack

- **Frontend:** React, TypeScript, Vite, Tailwind CSS, Recharts
- **Backend:** Python, FastAPI, WebSockets
- **Computer Vision:** OpenCV, MediaPipe, YuNet, SFace, YOLO11n
- **Database:** SQLite, SQLAlchemy, Alembic
- **Security:** Argon2id, AES-256-GCM
- **Testing:** Pytest, Node.js test runner, ESLint

## Screenshots

| Landing Page | Safety Dashboard |
| :---: | :---: |
| ![Landing Page](showcase/assets/screenshots/01_landing_page.png) | ![Dashboard](showcase/assets/screenshots/02_dashboard.png) |

| Live Monitoring | Safety Analytics |
| :---: | :---: |
| ![Live Monitoring](showcase/assets/screenshots/03_live_monitoring.png) | ![Safety Analytics](showcase/assets/screenshots/04_safety_analytics.png) |

## Architecture

![System Architecture](showcase/assets/images/architecture.png)

[Interactive Architecture](https://atharva-0605.github.io/DriveGuard/architecture.html)

## Evaluation

Results from offline dataset evaluation and local Intel Core i5-7200U CPU testing.

| Metric | Result |
| --- | --- |
| YuNet face detection | 100% on 400 ORL images |
| MediaPipe landmark detection | 99.75% on 400 ORL images |
| SFace verification accuracy | 96.47% on 340 probes |
| Phone detection recall | Improved from 25% to 62.5% |
| Phone detection F1 score | Improved from 40% to 71.43% |
| CPU monitoring loop | 20 FPS |
| Average CPU usage | 17.32% |
| Peak RAM usage | 442.63 MB |
| Automated tests | 109 passed |

Phone detection results are based on eight held-out phone boxes. These results reflect the evaluated datasets and hardware, not guaranteed real-world performance.

See [Testing & Evaluation](docs/evaluation.md) for methodology, dataset details, and reproduction instructions.

## Local Setup

### Prerequisites

- Python 3.12
- Node.js 24 and npm 11
- Webcam

### 1. Clone and install backend dependencies

```powershell
git clone https://github.com/atharva-0605/DriveGuard.git
cd DriveGuard

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
```

### 2. Install frontend dependencies

```powershell
cd frontend
npm ci
cd ..
```

### 3. Download pretrained models

```powershell
python scripts/download_models.py
```

### 4. Configure environment and biometric encryption

```powershell
Copy-Item .env.example .env
python scripts/migrate_biometrics.py --init-key
python scripts/migrate_biometrics.py --status
```

The biometric encryption key is stored outside the repository. Back it up securely before enrolling drivers.

See [Biometric Security](docs/biometric_security.md) for key management and recovery instructions.

### 5. Run the application

Backend:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Frontend (second terminal from the project root):

```powershell
cd frontend
npm run dev
```

Open http://localhost:5173 in your browser.

Backend API documentation: http://127.0.0.1:8000/docs

## Limitations & Responsible Use

- Detection performance depends on lighting, camera position, visibility, and hardware.
- Liveness detection has not been validated against advanced video-replay or deepfake attacks.
- Facial embeddings are encrypted, but operational records and calibration files remain unencrypted locally.
- The Snake challenge must only be used while parked. Completing it does not establish fitness to drive or automatically resume monitoring.

DriveGuard is an academic prototype, not a certified automotive safety system or medical diagnostic tool. It does not guarantee accident prevention or replace responsible driving.

## Author

**Atharva Pawar** — AI & Data Science Undergraduate

[GitHub](https://github.com/atharva-0605)
