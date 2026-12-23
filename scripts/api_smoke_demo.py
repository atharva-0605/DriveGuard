"""Lightweight manual verification script for running FastAPI REST and WebSocket endpoints."""

import argparse
import asyncio
from collections import deque
from getpass import getpass
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import httpx
import numpy as np
import websockets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PREVIEW_WINDOW_NAME = "SafeDrive Cockpit 2.0 — API WebSocket Live Verification"


def _compute_rate(timestamps: deque[float], now: float, window_sec: float = 2.0) -> float:
    if not timestamps or (now - timestamps[-1]) > 1.5:
        return 0.0
    recent = [ts for ts in timestamps if ts >= (now - window_sec)]
    if len(recent) < 2:
        return 0.0
    elapsed = recent[-1] - recent[0]
    return round((len(recent) - 1) / elapsed, 2) if elapsed > 0.0 else 0.0


async def _check_telemetry_ws(ws_url: str, session_cookie: str, origin: str) -> None:
    headers = {
        "Cookie": f"safedrive_session={session_cookie}",
        "Origin": origin,
    }
    async with websockets.connect(ws_url, additional_headers=headers) as ws:
        msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
        print(f"WebSocket /ws/telemetry handshake received: {msg}")


def run_api_smoke(
    *,
    base_url: str,
    email: str | None,
    origin: str,
) -> int:
    """Preserved Phase 6.2 basic REST + idle WebSocket smoke verification."""
    base = base_url.rstrip("/")
    ws_base = base.replace("http://", "ws://", 1).replace("https://", "wss://", 1)

    with httpx.Client(base_url=base, timeout=10.0) as client:
        health = client.get("/api/v1/health")
        health.raise_for_status()
        print("Health:", health.json())

        ready = client.get("/api/v1/ready")
        ready.raise_for_status()
        print("Ready:", ready.json())

        if email is None:
            print("No --email supplied; public health/readiness verification completed.")
            return 0

        password = getpass("Account password (hidden): ")
        login = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": password},
        )
        login.raise_for_status()
        auth_data = login.json()
        csrf = auth_data.get("csrf_token") or client.cookies.get("safedrive_csrf", "")
        session_cookie = client.cookies.get("safedrive_session", "")
        print(f"Logged in as: {auth_data['user']['email']}")

        me = client.get("/api/v1/auth/me")
        me.raise_for_status()
        print("Current account (/auth/me):", me.json()["email"])

        drivers = client.get("/api/v1/drivers")
        drivers.raise_for_status()
        print(f"Owned drivers ({len(drivers.json())}):", [d["driver_identifier"] for d in drivers.json()])

        overview = client.get("/api/v1/analytics/overview")
        overview.raise_for_status()
        print("Analytics overview:", overview.json())

        if session_cookie:
            asyncio.run(
                _check_telemetry_ws(f"{ws_base}/api/v1/ws/telemetry", session_cookie, origin)
            )

        logout = client.post(
            "/api/v1/auth/logout",
            headers={"X-CSRF-Token": csrf},
        )
        logout.raise_for_status()
        print("Logout:", logout.json())
    return 0


def _draw_live_ws_overlay(
    frame: np.ndarray,
    *,
    stage: str,
    telemetry: dict[str, Any] | None,
    ws_preview_fps: float,
    ws_telemetry_hz: float,
) -> np.ndarray:
    canvas = frame.copy()
    cv2.rectangle(canvas, (8, 8), (632, 162), (18, 24, 32), -1)

    lines: list[tuple[str, tuple[int, int, int]]] = [
        (f"API WS LIVE CHECK | Stage: {stage}", (0, 215, 255)),
    ]
    if telemetry is None:
        lines.append(("Waiting for WebSocket telemetry...", (235, 240, 245)))
    elif telemetry.get("type") == "biometric_auth":
        lines.append((f"Auth State: {telemetry.get('state', 'unknown')}", (0, 235, 160)))
        ch = telemetry.get("challenge") or "Waiting / Completing"
        rem = telemetry.get("remaining_sec")
        rem_str = f"{rem:.1f}s" if isinstance(rem, (int, float)) else "-"
        lines.append((f"Challenge: {ch} | Time Left: {rem_str}", (0, 220, 255)))
        lines.append((str(telemetry.get("message", ""))[:68], (235, 240, 245)))
    elif telemetry.get("type") == "telemetry":
        fat = telemetry.get("fatigue") or {}
        att = telemetry.get("attention") or {}
        rk = telemetry.get("risk") or {}
        alt = telemetry.get("alerts") or {}
        perf = telemetry.get("performance") or {}
        pa = alt.get("primary_alert")
        lvl = str(rk.get("risk_level") or "UNAVAILABLE").upper()
        score = rk.get("risk_score")
        score_str = f"{score:.1f}/100" if isinstance(score, (int, float)) else "N/A"
        lines.append(
            (
                f"Session: {telemetry.get('session_id')} | Dur: {telemetry.get('session_duration_sec', 0.0):.1f}s",
                (235, 240, 245),
            )
        )
        lines.append(
            (
                f"Risk: {lvl} ({score_str}) | Fatigue: {fat.get('state')} | Att: {att.get('state')}",
                (0, 235, 140) if lvl == "LOW" else (0, 140, 255),
            )
        )
        lines.append(
            (
                f"Alert: {pa['title'] if pa else 'NONE'} | Infer: {perf.get('combined_inference_ms', 0.0)} ms",
                (0, 80, 255) if pa else (215, 225, 240),
            )
        )
    else:
        lines.append((f"Message: {str(telemetry)[:68]}", (235, 240, 245)))

    lines.append(
        (
            f"Received WS Preview: {ws_preview_fps:.1f} FPS | Received Telemetry: {ws_telemetry_hz:.1f} Hz | Q/Esc=Stop",
            (195, 210, 225),
        )
    )

    for idx, (text, col) in enumerate(lines):
        cv2.putText(
            canvas,
            text,
            (16, 30 + idx * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            col,
            1,
            cv2.LINE_AA,
        )
    return canvas


async def _run_live_async(
    *,
    base_url: str,
    email: str,
    password: str,
    driver_id: str,
    duration_sec: float,
    origin: str,
    mute_alerts: bool,
    headless: bool,
) -> int:
    import json

    base = base_url.rstrip("/")
    ws_base = base.replace("http://", "ws://", 1).replace("https://", "wss://", 1)

    state_box: dict[str, Any] = {
        "latest_frame": None,
        "latest_telemetry": None,
        "preview_ts": deque(maxlen=90),
        "telemetry_ts": deque(maxlen=90),
        "preview_count": 0,
        "telemetry_count": 0,
        "monitoring_preview_ts": [],
        "monitoring_telemetry_ts": [],
        "infer_latencies_ms": [],
        "recording_monitoring": False,
        "ws_closed_code": None,
        "stop_tasks": False,
    }

    logged_in = False
    csrf = ""
    session_cookie = ""
    auth_started = False
    monitoring_started = False
    session_id: str | None = None
    ws_tel = None
    ws_prev = None
    tel_task = None
    prev_task = None

    async with httpx.AsyncClient(base_url=base, timeout=15.0) as client:
        try:
            health = await client.get("/api/v1/health")
            health.raise_for_status()
            ready = await client.get("/api/v1/ready")
            ready.raise_for_status()
            print("Server Health & Ready OK:", ready.json())

            login = await client.post(
                "/api/v1/auth/login",
                json={"email": email, "password": password},
            )
            login.raise_for_status()
            auth_data = login.json()
            logged_in = True
            csrf = auth_data.get("csrf_token") or client.cookies.get("safedrive_csrf", "")
            session_cookie = client.cookies.get("safedrive_session", "")
            print(f"Authenticated account via REST: {auth_data['user']['email']}")

            drv_res = await client.get(f"/api/v1/drivers/{driver_id}")
            drv_res.raise_for_status()
            drv_info = drv_res.json()
            print(
                f"Driver '{driver_id}' verified (biometrics={drv_info['biometric_enrollment_status']}, "
                f"fatigue={drv_info['fatigue_calibration_status']}, attention={drv_info['attention_calibration_status']})."
            )

            ws_headers = {
                "Cookie": f"safedrive_session={session_cookie}",
                "Origin": origin,
            }
            ws_tel = await websockets.connect(
                f"{ws_base}/api/v1/ws/telemetry", additional_headers=ws_headers
            )
            ws_prev = await websockets.connect(
                f"{ws_base}/api/v1/ws/preview", additional_headers=ws_headers
            )
            hello = json.loads(await asyncio.wait_for(ws_tel.recv(), timeout=5.0))
            print("Connected to /ws/telemetry & /ws/preview:", hello.get("type"))

            async def _consume_telemetry() -> None:
                try:
                    while not state_box["stop_tasks"]:
                        raw = await ws_tel.recv()
                        msg = json.loads(raw)
                        now_m = time.monotonic()
                        state_box["latest_telemetry"] = msg
                        state_box["telemetry_ts"].append(now_m)
                        state_box["telemetry_count"] += 1
                        if state_box["recording_monitoring"] and msg.get("type") == "telemetry":
                            state_box["monitoring_telemetry_ts"].append(now_m)
                            lat = (msg.get("performance") or {}).get("combined_inference_ms")
                            if isinstance(lat, (int, float)) and lat > 0.0:
                                state_box["infer_latencies_ms"].append(float(lat))
                except websockets.exceptions.ConnectionClosed as exc:
                    state_box["ws_closed_code"] = exc.code
                except asyncio.CancelledError:
                    pass

            async def _consume_preview() -> None:
                try:
                    while not state_box["stop_tasks"]:
                        raw_bytes = await ws_prev.recv()
                        if isinstance(raw_bytes, (bytes, bytearray)):
                            now_m = time.monotonic()
                            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if img is not None:
                                state_box["latest_frame"] = img
                            state_box["preview_ts"].append(now_m)
                            state_box["preview_count"] += 1
                            if state_box["recording_monitoring"]:
                                state_box["monitoring_preview_ts"].append(now_m)
                except websockets.exceptions.ConnectionClosed:
                    pass
                except asyncio.CancelledError:
                    pass

            tel_task = asyncio.create_task(_consume_telemetry())
            prev_task = asyncio.create_task(_consume_preview())

            if not headless:
                cv2.namedWindow(PREVIEW_WINDOW_NAME, cv2.WINDOW_NORMAL)

            # Start backend biometric + liveness verification and display received WS data.
            auth_start = await client.post(
                f"/api/v1/drivers/{driver_id}/authenticate/start",
                headers={"X-CSRF-Token": csrf},
            )
            auth_start.raise_for_status()
            auth_started = True
            print("Biometric + liveness authentication started via REST. Perform challenges on preview...")

            auth_deadline = time.monotonic() + 45.0
            auth_passed = False
            while time.monotonic() < auth_deadline:
                tel_msg = state_box["latest_telemetry"]
                if not headless and state_box["latest_frame"] is not None:
                    now_m = time.monotonic()
                    disp = _draw_live_ws_overlay(
                        state_box["latest_frame"],
                        stage="BIOMETRIC_AUTH",
                        telemetry=tel_msg,
                        ws_preview_fps=_compute_rate(state_box["preview_ts"], now_m),
                        ws_telemetry_hz=_compute_rate(state_box["telemetry_ts"], now_m),
                    )
                    cv2.imshow(PREVIEW_WINDOW_NAME, disp)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        print("Cancelled by user during biometric authentication.")
                        return 1
                    if cv2.getWindowProperty(PREVIEW_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        print("Preview window closed during biometric authentication.")
                        return 1

                if tel_msg and tel_msg.get("type") == "biometric_auth":
                    st = tel_msg.get("state")
                    if st == "authenticated" and tel_msg.get("authenticated"):
                        st_resp = await client.get(f"/api/v1/drivers/{driver_id}/authenticate/status")
                        st_resp.raise_for_status()
                        if st_resp.json().get("proof_ready"):
                            auth_passed = True
                            auth_started = False
                            print(
                                f"Biometric auth passed via backend (similarity={tel_msg.get('similarity')})."
                            )
                            break
                    elif st in ("authentication_failed", "timeout"):
                        print(f"[Auth Failed] {tel_msg.get('message')}", file=sys.stderr)
                        auth_started = False
                        return 1
                await asyncio.sleep(0.03)

            if not auth_passed:
                print("[Auth Timeout] Timed out waiting for biometric authentication.", file=sys.stderr)
                return 1

            # Start persistent monitoring session over REST and render live telemetry + frames.
            mon_start = await client.post(
                "/api/v1/monitoring/start",
                headers={"X-CSRF-Token": csrf},
                json={"driver_identifier": driver_id, "mute_alerts": mute_alerts},
            )
            mon_start.raise_for_status()
            monitoring_started = True
            session_id = mon_start.json()["data"]["session_id"]
            print(f"Monitoring session '{session_id}' started via REST. Streaming for {duration_sec:.0f}s...")

            state_box["recording_monitoring"] = True
            mon_start_m = time.monotonic()
            while (time.monotonic() - mon_start_m) < duration_sec:
                if not headless and state_box["latest_frame"] is not None:
                    now_m = time.monotonic()
                    disp = _draw_live_ws_overlay(
                        state_box["latest_frame"],
                        stage="LIVE_MONITORING",
                        telemetry=state_box["latest_telemetry"],
                        ws_preview_fps=_compute_rate(state_box["preview_ts"], now_m),
                        ws_telemetry_hz=_compute_rate(state_box["telemetry_ts"], now_m),
                    )
                    cv2.imshow(PREVIEW_WINDOW_NAME, disp)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        print("Early exit requested by user.")
                        break
                    if cv2.getWindowProperty(PREVIEW_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                await asyncio.sleep(0.03)

            mon_elapsed = max(1e-6, time.monotonic() - mon_start_m)
            state_box["recording_monitoring"] = False

            # Stop session via REST and verify persisted session summary & historical details.
            stop_resp = await client.post(
                "/api/v1/monitoring/stop",
                headers={"X-CSRF-Token": csrf},
            )
            stop_resp.raise_for_status()
            monitoring_started = False
            stop_data = stop_resp.json()

            detail_resp = await client.get(f"/api/v1/analytics/sessions/{session_id}")
            detail_resp.raise_for_status()
            detail = detail_resp.json()

            rx_preview_fps = len(state_box["monitoring_preview_ts"]) / mon_elapsed
            rx_telemetry_hz = len(state_box["monitoring_telemetry_ts"]) / mon_elapsed
            lats = state_box["infer_latencies_ms"]
            avg_infer_ms = round(sum(lats) / len(lats), 2) if lats else 0.0

            print("=== SafeDrive Cockpit 2.0 — Phase 6.2 Live API/WS Report ===")
            print(
                f"Session: {session_id} | Final Status: {stop_data['final_status']} | "
                f"Duration: {stop_data['duration_seconds']:.2f}s"
            )
            print(
                f"Received WS Preview FPS: {rx_preview_fps:.2f} | "
                f"Received Telemetry Rate: {rx_telemetry_hz:.2f} Hz | "
                f"Avg Reported Inference Latency: {avg_infer_ms:.2f} ms"
            )
            print(
                f"Persisted DB Counts: snapshots={len(detail['risk_snapshots'])}, "
                f"incidents={len(detail['incidents'])}, alert_events={len(detail['alert_events'])}, "
                f"failed_batches={stop_data['persistence_metrics']['failed_batches']}"
            )

            # Revoke authentication via logout and verify active & subsequent WS enforcement.
            logout_resp = await client.post(
                "/api/v1/auth/logout",
                headers={"X-CSRF-Token": csrf},
            )
            logout_resp.raise_for_status()
            logged_in = False
            print("Logged out via REST; verifying revoked WebSocket enforcement...")

            deadline_close = time.monotonic() + 3.0
            while time.monotonic() < deadline_close and state_box["ws_closed_code"] is None:
                await asyncio.sleep(0.1)
            print(f"Existing live telemetry WS closed after logout with code: {state_box['ws_closed_code']}")

            revoked_rejected = False
            try:
                async with websockets.connect(
                    f"{ws_base}/api/v1/ws/telemetry", additional_headers=ws_headers
                ) as ws_revoked:
                    await asyncio.wait_for(ws_revoked.recv(), timeout=2.0)
            except Exception:
                revoked_rejected = True
            print(f"Revoked token reconnect rejected: {revoked_rejected}")
            return 0 if revoked_rejected else 1

        finally:
            state_box["stop_tasks"] = True
            if tel_task is not None and not tel_task.done():
                tel_task.cancel()
            if prev_task is not None and not prev_task.done():
                prev_task.cancel()
            if monitoring_started and logged_in:
                try:
                    await client.post("/api/v1/monitoring/stop", headers={"X-CSRF-Token": csrf})
                except Exception:
                    pass
            elif auth_started and logged_in:
                try:
                    await client.post(
                        f"/api/v1/drivers/{driver_id}/authenticate/cancel",
                        headers={"X-CSRF-Token": csrf},
                    )
                except Exception:
                    pass
            if logged_in:
                try:
                    await client.post("/api/v1/auth/logout", headers={"X-CSRF-Token": csrf})
                except Exception:
                    pass
            if ws_tel is not None:
                await ws_tel.close()
            if ws_prev is not None:
                await ws_prev.close()
            if not headless:
                cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="SafeDrive Cockpit 2.0 FastAPI & WS Smoke Client")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running FastAPI base URL.")
    parser.add_argument("--email", default=None, help="Account email for authenticated checks.")
    parser.add_argument("--origin", default="http://localhost:5173", help="Origin header for WS check.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run full live biometric auth + 60s monitoring + WS preview/telemetry verification.",
    )
    parser.add_argument("--driver-id", default="driver_01", help="Owned driver ID for --live mode.")
    parser.add_argument("--duration", type=float, default=60.0, help="Live monitoring duration (sec).")
    parser.add_argument("--mute-alerts", action="store_true", help="Mute alerts during --live monitoring.")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV preview window in --live mode.")
    args = parser.parse_args()

    if args.live:
        acct_email = args.email or input("Account email: ").strip()
        acct_pw = getpass("Account password (hidden): ")
        return asyncio.run(
            _run_live_async(
                base_url=args.base_url,
                email=acct_email,
                password=acct_pw,
                driver_id=args.driver_id,
                duration_sec=args.duration,
                origin=args.origin,
                mute_alerts=args.mute_alerts,
                headless=args.headless,
            )
        )

    return run_api_smoke(base_url=args.base_url, email=args.email, origin=args.origin)


if __name__ == "__main__":
    raise SystemExit(main())
