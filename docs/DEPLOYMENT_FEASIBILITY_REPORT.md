# DriveGuard — Free Deployment Feasibility Audit (Phase 9.4.1)

*Companion Docs: [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md) · [EVALUATION_REPORT.md](EVALUATION_REPORT.md) · [BIOMETRIC_SECURITY.md](BIOMETRIC_SECURITY.md) · [FINAL_VALIDATION_REPORT.md](FINAL_VALIDATION_REPORT.md)*

**Date**: 2026-12-24  
**Scope**: Engineering feasibility audit evaluating **completely free** (`$0`, no mandatory paid plans or credit-card-only subscriptions) public deployment options for DriveGuard while preserving genuine real-time computer vision, biometric authentication/encryption, safety interventions, Snake Challenge, and multi-user analytics.

---

## Executive Verdict: **NO-GO (As-Is)** · **CONDITIONAL GO (Hybrid Edge-AI Architecture)**

| Deployment Mode | Verdict | Primary Reasoning |
| --- | --- | --- |
| **Current Monolithic Architecture ("As-Is" Cloud Port)** | **NO-GO** | FastAPI reads a physical server webcam (`cv2.VideoCapture(0)`), enforces a single global `_owner_user_id` lock, plays buzzer tones on Windows `winsound`, persists state to local ephemeral SQLite/JSON files, and consumes `442.63 MB` peak RAM on a single user (`512 MB` free-tier OOM risk + `0.1` vCPU starvation). |
| **Browser Webcam -> Cloud Inference (WS Frame Streaming)** | **NO-GO** | Even after removing `cv2.VideoCapture`, free no-card Python containers (`512 MB` RAM, `0.1` vCPU on Render Free) cannot sustain `20 FPS` JPEG decoding + MediaPipe (`478` landmarks) + YOLO11n (`480×480` @ `93 ms` on 4-thread i5-7200U), exhaust monthly bandwidth rapidly (`5 GB/mo` Render Hobby allowance), and break DriveGuard's "no raw video leaves device" privacy guarantee. |
| **Hybrid Edge-AI (In-Browser CV + Lightweight REST Backend + Free Postgres)** | **CONDITIONAL GO** | Technologically feasible at **`$0` without a credit card** (`Vercel`/`Cloudflare Pages` SPA + browser WASM/WebGPU CV inference + lightweight `FastAPI` on `Render Free` + `Neon Free` Postgres). However, it requires **~2–4 weeks of refactoring** to port MediaPipe/YuNet/SFace/YOLO11n pipelines to TypeScript (`@mediapipe/tasks-vision` + `onnxruntime-web`), replace file-backed storage with Postgres, and re-verify biometric/detection parity. |

---

## 1. Current Architectural Deployment Blockers (Codebase-Verified)

Inspection of the completed local codebase reveals six concrete blockers preventing direct cloud deployment:

1. **Server-Bound Webcam Capture (`CameraPipeline`)**:
   - `RuntimeCoordinator` (`backend/app/services/runtime_coordinator.py`) calls `get_camera_pipeline(settings)`, which opens a local hardware device via `cv2.VideoCapture(CAMERA_INDEX=0)`. Cloud containers have no camera hardware attached, causing enrollment, authentication, calibration, monitoring, and Snake head-pose input to fail immediately.
2. **Global Single-User Runtime Lock**:
   - `RuntimeCoordinator._owner_user_id` and `can_view_stream()` (`backend/app/services/runtime_coordinator.py#L1080`, `backend/app/api/routers/ws.py#L37`) reject any second account with *"Active camera workflow belongs to another account"*. Multiple concurrent portfolio visitors cannot run independent sessions.
3. **Free-Tier RAM & CPU Ceiling vs. Measured Footprint**:
   - DriveGuard bundles `opencv-contrib-python==5.1.0.95`, `mediapipe==1.4.0`, `numpy==2.5.5`, `fastapi`, `SQLAlchemy`, and `~51.13 MiB` (`53,617,092` bytes) of local models (`backend/models/`).
   - Measured single-user 60s execution on an Intel Core i5-7200U (`4` logical threads) uses **`273.48 MB` baseline RSS** and **`442.63 MB` peak RAM** (`20.93 ms` MediaPipe, `93.09 ms` YOLO11n `480×480` mean CPU latency). A `512 MB` free container (`0.1` vCPU) risks immediate `OOMKilled` crashes and severe inference lag.
4. **Ephemeral Filesystems & Encryption Key Loss**:
   - `DatabaseManager` (`backend/database/engine.py`) uses local SQLite (`data/database/safedrive.db`), `JsonBiometricProfileStore` stores `AES-256-GCM` profiles at `data/biometrics/*.json` unlocked by `%LOCALAPPDATA%\DriveGuard\keys\biometric.key` / `~/.config/driveguard/keys/biometric.key`, and calibration baselines live in `data/calibration/` and `data/attention_calibration/`.
   - Free web containers wipe local disk writes on every spin-down, restart, or redeploy, erasing user accounts, biometric profiles, and session history.
5. **Server-Side Audible Buzzer (`WinsoundAudioBackend`)**:
   - `backend/safety/alerts/audio.py` invokes Windows `winsound.Beep()`. On Linux containers it falls back to silent `NullAudioBackend` — remote users never hear the `5s` buzzer or severe-event audio cues.
6. **Cross-Origin Auth Cookies**:
   - `backend/app/core/security.py` sets `AUTH_COOKIE_SAMESITE=lax` and `AUTH_COOKIE_SECURE=false` by default. Hosting the frontend on `vercel.app`/`pages.dev` and backend on `onrender.com` requires either a same-origin rewrite proxy or `SameSite=None; Secure` (plus WebSocket bearer/handshake compatibility).

---

## 2. Free Hosting Comparison (Verified Official Limits)

| Platform | Free Compute / Storage Limits | WebSockets & Timeouts | Idle / Persistence Caveats | Credit Card Needed? | Fit for DriveGuard | Official Source |
| --- | --- | --- | --- | --- | --- | --- |
| **Render (Free Web Service)** | `512 MB` RAM, `~0.1` vCPU burstable; `750` hrs/mo; `5 GB` hobby workspace egress | Supported natively | Spins down after **`15 min`** idle (`~1 min` cold start); **ephemeral disk**; free Postgres expires in **`30 days`** | **No** | **Good** *only* for stripped FastAPI (no OpenCV/MediaPipe/YOLO) | [render.com/docs/free](https://render.com/docs/free) |
| **Hugging Face Spaces** | `CPU Basic`: `2 vCPU`, `16 GB` RAM, `50 GB` ephemeral disk | Supported on compute Spaces | Sleeps after `48 hrs`; **Docker & standard Gradio compute Spaces require PRO (`$9/mo`) or Team** (free = Static / 2 ZeroGPU Gradio) | No for Static; **Paid PRO (`$9/mo`) for Docker** | **Static SPA only** unless upgraded to paid PRO | [huggingface.co/pricing](https://huggingface.co/pricing) · [Spaces Docs](https://huggingface.co/docs/hub/spaces-overview) |
| **Vercel (Hobby)** | Static CDN + Fluid Compute serverless (`300s` max timeout), `100 GB` transfer/mo | Function-backed WS drops at **`300s` timeout** | Stateless; Python serverless package limits exclude full OpenCV+MediaPipe+51 MiB models | **No** | **Excellent** for React/Vite frontend + same-origin `/api` proxy | [vercel.com/pricing](https://vercel.com/pricing) |
| **Cloudflare Pages / Workers** | Unlimited static Pages bandwidth; Workers Free `100k` req/day, **`10 ms` CPU**, `128 MB` RAM | Workers / Durable Objects Free (`100k` req/day) | `10 ms` CPU & `128 MB` V8 isolate cannot execute Python CV | **No** | **Excellent** for static React SPA + WASM/ONNX asset CDN | [developers.cloudflare.com](https://developers.cloudflare.com/workers/platform/limits/) |
| **GitHub Pages** | Free static sites (`1 GB` repo/site limit, `100 GB/mo` soft bandwidth) | N/A (static only) | Public repo required; no backend runtime; ToS restricts sensitive credential flows | **No** | Secondary static option (`Vercel` / `Cloudflare` preferred) | [docs.github.com](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits) |
| **Railway (Free Plan)** | `$5/mo` usage grant; up to `1 vCPU`, `512 MB` RAM, `0.5 GB` volume | Supported | Sleeps after `5–10 min`; service stops when `$5` grant runs out | **No** (`$5` free allowance) | Same `512 MB` RAM wall as Render for Python CV | [railway.com/pricing](https://railway.com/pricing) |
| **Koyeb (Free)** | `0.1 vCPU`, `512 MB` RAM, `2 GB` SSD | Supported | Scales to zero after `1 hr`; free Postgres sleeps after `5 min` | **Yes** (`$29` pre-auth hold) | Fails no-card constraint & `512 MB` limit | [koyeb.com/pricing](https://www.koyeb.com/pricing) |
| **Fly.io** | Free `$5/mo` credit (`shared-cpu-1x`, `256–512 MB` RAM); cardless = 7-day `$1` trial (`5 min` shutdown) | Supported | Cardless trial shuts down after `5 min`; `$5` recurring tier requires card | **Yes** (for recurring free tier) | Fails no-card constraint | [fly.io/pricing](https://fly.io/docs/about/pricing/) |
| **Oracle Cloud Always Free** | Up to `2 OCPUs`, `12 GB` RAM ARM A1 Flex (reduced from earlier 4/24 caps) | Full VM control | **Mandatory card verification**; frequent ARM *"Out of Capacity"*; idle reclamation (`<20%` CPU for 7d) | **Yes** (card identity check) | High ops overhead + fails no-card constraint | [oracle.com/cloud/free](https://www.oracle.com/cloud/free/) |
| **Google Cloud Run** | Always Free monthly request/vCPU/GiB-s quota; WS active-instance billing; `60 min` max WS timeout | Supported (billed while connected) | Open WS prevents scale-to-zero; billing account required | **Yes** (payment method required) | Fails no-card constraint & continuous WS quota risk | [cloud.google.com/run/pricing](https://cloud.google.com/run/pricing) |
| **Neon (Free Serverless Postgres)** | **`1 GB` storage/project**, `100` CU-hrs/mo, `5 GB` egress | N/A (Postgres DB) | **Persistent**, no 30-day expiry; writes block cleanly at limit | **No** | **Best persistent free database** | [neon.com/pricing](https://neon.com/pricing) |
| **Supabase / Turso** | Supabase: `500 MB` DB (`pauses after 7d idle`); Turso: SQLite/libSQL (`5–9 GB` starter pools) | N/A | Supabase requires manual unpause after 7 days idle | **No** | Strong backups (`Neon` avoids 7d pause) | [supabase.com](https://supabase.com/pricing) · [turso.tech](https://turso.tech/pricing) |

---

## 3. Architectural Strategy Comparison

| Dimension | A. Browser Webcam -> Cloud Inference | B. 100% Browser Static (No Backend) | C. Hybrid Edge-AI (Recommended Cloud Path) | D. Keep Local-First + Static Showcase (Fallback) |
| --- | --- | --- | --- | --- |
| **Hosting Cost & Card** | `$0` (blocked on no-card compute) | `$0`, no card (`Vercel` / `Cloudflare`) | **`$0`, no card** (`Vercel` + `Render Free` + `Neon`) | **`$0`, no card** (`GitHub` + `architecture.html`) |
| **AI Inference Latency** | Poor (`>500 ms` RTT + `0.1` vCPU choke) | Fast (`15–30 FPS` client WASM/WebGL) | **Fast** (`15–30 FPS` client device CPU/GPU) | **Verified** (`20 FPS`, `23 ms` facial, `93 ms` YOLO) |
| **Backend RAM Usage** | **OOM** (`>442 MB` per worker + buffers) | `0 MB` | **`~90–140 MB`** (FastAPI + SQLAlchemy + Argon2id) | `~274–443 MB` on user's local machine |
| **Privacy** | **Weak** (raw webcam sent over internet) | **Maximum** (never leaves browser) | **Maximum** (zero raw frames uploaded; `128-D` vectors HTTPS + AES-256-GCM) | **Maximum** (`100%` offline local CPU) |
| **Persistence & Auth** | Needs external DB | **Broken** (volatile `localStorage` only) | **Preserved** (`Argon2id`, Neon Postgres, AES vault) | **Preserved** (`SQLite` + external OS key) |
| **Reliability (Free Tier)** | Unusable (`OOM`, bandwidth caps) | Very High (CDN only) | Moderate–High (`~60s` Render cold start after `15m` idle) | **100%** deterministic local execution |
| **Implementation Effort** | Medium (`2–3 wks` refactor, still fails RAM) | Medium (`2–3 wks`, loses backend features) | **High (`3–5 wks` TypeScript CV port + DB migration)** | **Zero (`0` code changes required)** |

### Assessment of Specific Strategies
1. **Browser Webcam -> Cloud Inference (Approach A)**: **Not feasible on `$0` no-card free tiers.** Uploading `640×480` frames at `10–20 FPS` (~`25–40 KB` JPEG/frame = `~0.4–0.8 MB/s`) hits Render's `5 GB/mo` workspace transfer limit in `~2–3 hours` of demos, while `512 MB` RAM / `0.1` vCPU cannot run YuNet + SFace + MediaPipe + YOLO11n simultaneously for even one visitor.
2. **Browser-Side Inference with Existing Models (Approach B / Core of C)**: **Feasible.** All four existing model formats are browser-compatible:
   - `face_landmarker.task` (`3.6 MB`) runs directly via official **`@mediapipe/tasks-vision`** (`FaceLandmarker` WASM/GPU, delivering identical `478` landmarks and head-pose transformations).
   - `face_detection_yunet_2026may.onnx` (`0.22 MB`), `face_recognition_sface_2021dec.onnx` (`36.9 MB`), and `yolo11n.onnx` (`10.4 MB`) run via **`onnxruntime-web`** (WASM SIMD / WebGL / WebGPU). Wait time on first page visit is a ~`51 MB` cached CDN download.

---

## 4. Recommended Cloud Architecture & Minimum Changes Required

If a live public URL with **working browser webcam monitoring** is required at **`$0` without a credit card**, adopt **Architecture C — Hybrid Edge-AI Split**:

```text
Browser (Vercel Hobby / Cloudflare Pages CDN)
  ├─ getUserMedia (640x480 local webcam — zero video leaves device)
  ├─ Edge CV Worker: @mediapipe/tasks-vision (EAR/MAR/Pose/Liveness/Snake)
  │                + onnxruntime-web (YuNet, SFace 128-D, YOLO11n 480x480)
  ├─ Safety State Engine + Web Audio API Buzzer + 16x16 Parked Snake Game
  └─ HTTPS REST (Same-Origin Vercel Rewrites -> Render)
        │
        ▼
Lightweight FastAPI Backend (Render Free — 512 MB RAM, no OpenCV/MediaPipe)
  ├─ Argon2id Account Auth + HttpOnly/CSRF Sessions
  ├─ Biometric Vault Service (AES-256-GCM using BIOMETRIC_ENCRYPTION_KEY env)
  ├─ Driver Profiles, Calibration Thresholds, Session/Incident/Analytics APIs
  └─ SQLAlchemy -> Neon Free Serverless Postgres (1 GB persistent, 0 expiry)
```

### Minimum Code Changes to Preserve Every Feature
| DriveGuard Feature | Required Adaptation for Hybrid Free Deployment | Effort Estimate |
| --- | --- | --- |
| **Enrollment, Auth & Liveness** | Capture webcam via `getUserMedia`; run YuNet + SFace + MediaPipe blink/yaw liveness in a Web Worker (`onnxruntime-web` + `@mediapipe/tasks-vision`); post `128-D` embeddings over HTTPS for server-side `AES-256-GCM` encryption & proof issuance. | High (`5–7 days`) |
| **Fatigue, Attention & Phone Detection** | Port `backend/vision/{landmarks,fatigue,attention,object_detection,activity}` math (EAR/MAR, PERCLOS valid-clock decay, head-pose baselines, `480×480` letterbox + NMS, phone-to-face proximity) to TypeScript Canvas/Web Worker modules; preserve identical thresholds and re-validate against `evaluation/` fixtures. | Very High (`7–12 days`) |
| **Risk Scoring, Buzzer & Rest Interventions** | Run `MultiSignalRiskEngine` & `IntelligentSafetyAlertService` state machine inside the client monitoring loop; replace `WinsoundAudioBackend` with browser **Web Audio API** (`AudioContext` oscillator beeps synchronized to audio mute state); batch session/incident/snapshot telemetry to FastAPI over REST (`POST` every `5s` + transitions) — eliminating unstable `15m`/`300s` WS bottlenecks. | Medium (`3–4 days`) |
| **Head-Controlled Snake Challenge** | Read yaw/pitch deltas directly from the local MediaPipe Web Worker instead of `/ws/telemetry`; record start/parked confirmation/finish via existing `/api/v1/games/snake` endpoints. | Low (`1–2 days`) |
| **Auth, Sessions, Analytics & Multi-User Isolation** | Remove global `RuntimeCoordinator` single-camera lock cleanly; switch SQLAlchemy + Alembic from SQLite to **PostgreSQL** (`psycopg[binary]`, Neon Free); store encrypted biometric payloads + calibration JSON in Postgres tables backed by `BIOMETRIC_ENCRYPTION_KEY` env secret; proxy `/api/*` via `vercel.json` rewrites so `HttpOnly` + CSRF cookies remain first-party. | Medium (`4–5 days`) |
| **Render Lightweight Packaging** | Split `backend/requirements.txt` into `requirements-local.txt` (existing full CV stack preserved untouched) and `requirements-cloud.txt` (`fastapi`, `uvicorn`, `SQLAlchemy`, `psycopg[binary]`, `alembic`, `argon2-cffi`, `cryptography` -> `< 140 MB` RSS). | Low (`1 day`) |

**Total Estimated Refactoring Effort**: **~3 to 4.5 weeks** (single developer, full parity + cross-browser verification).

---

## 5. Expected Free-Tier Limitations & Risks

1. **Render Cold Starts (`~45–60 s`)**: After `15 minutes` of inactivity, the first login or API request hits a sleeping container; requires an explicit loading banner on `LoginPage` / `LandingPage`.
2. **Initial Model Asset Download (`~51 MB`)**: First-time visitors on slow connections must download SFace (`36.9 MB`) + YOLO11n (`10.4 MB`) + MediaPipe (`3.6 MB`) WASM/ONNX assets before biometric auth/monitoring activates (mitigated afterward by HTTP/IndexedDB browser caching).
3. **Browser Hardware Variance**: Visitors without WebGPU or SIMD WASM support—or on low-power mobile devices—will see slower YOLO11n `480×480` FPS than desktop CPUs (`target 2.5 Hz` may drop on phones). Safari/iOS WebGL memory caps can occasionally throttle `onnxruntime-web` unless quantized or falling back gracefully.
4. **Neon Monthly Compute Allowance (`100 CU-hr/mo`)**: Sufficient for portfolio/interviewer demos, though continuous 24/7 traffic would require throttling or caching analytics responses.
5. **Security Boundary Shift in Hybrid Mode**: Because SFace matching or embedding extraction occurs in the browser before upload, a malicious client could alter client JS checks; server-side matching (`POST /authenticate` comparing uploaded `128-D` probe against `AES-256-GCM`-decrypted stored centroid + signed liveness evidence) limits server risk while keeping raw camera video strictly local.

---

## 6. Practical Decision & Implementation Roadmap

### Decision Summary
- **Do NOT deploy the current Python CV backend as-is** to Render Free / Railway Free / Vercel / Cloudflare — it will fail immediately due to missing server webcam hardware, `RuntimeCoordinator` single-user locking, ephemeral disk wiping, silent `winsound`, and `512 MB` OOM crashes.
- **Choose between two honest, recruiter-strong paths**:
  - **Path 1 (Portfolio Execution Now — Recommended if Timeline < 2 Weeks)**: Keep DriveGuard as a verified **Local-First Edge AI Desktop/Web Application** (preserving `99` backend + `5` frontend passing tests, `AES-256-GCM` vault, and real `20 FPS` i5-7200U benchmarks) and link [architecture.html](../architecture.html), screenshots, and a live screen-recorded demo walkthrough from GitHub.
  - **Path 2 (Live Public Web Demo — 3–4 Week Hybrid Upgrade)**: Implement **Hybrid Edge-AI** (`Vercel Hobby` + `Render Free` lightweight API + `Neon Free` Postgres) in four focused phases:
    1. **Phase A**: Migrate DB layer (`SQLite -> Neon Postgres`), move encrypted biometrics + calibrations into DB tables, drop `RuntimeCoordinator` single-camera lock, create `requirements-cloud.txt`.
    2. **Phase B**: Build browser `EdgeVisionWorker` (`@mediapipe/tasks-vision` + `onnxruntime-web` for YuNet/SFace/YOLO11n `480×480`) + Web Audio API buzzer + parity tests against Python outputs.
    3. **Phase C**: Rewire frontend monitoring/calibration/enrollment/Snake hooks to consume local worker outputs while persisting sessions/incidents/snapshots over Vercel same-origin `/api` proxy to Render.
    4. **Phase D**: Deploy, tune model caching (`Cache-Control: immutable`), verify multi-user concurrency and cold-start UX, and test on Chrome/Edge/Firefox.
