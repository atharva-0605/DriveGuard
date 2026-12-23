"""Authenticated real-time WebSocket endpoints for telemetry JSON and binary JPEG preview."""

import asyncio
import logging

from anyio import to_thread
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status

from backend.app.core.security import extract_ws_token, is_allowed_ws_origin
from backend.app.services import RuntimeCoordinator
from backend.services import AccountAuthenticationService, AccountServiceError

logger = logging.getLogger("safedrive.ws")
router = APIRouter(prefix="/api/v1/ws", tags=["Real-Time Streams"])


async def _authenticate_websocket(websocket: WebSocket) -> tuple[int, str] | None:
    app_settings = websocket.app.state.settings
    auth_service: AccountAuthenticationService = websocket.app.state.account_service
    runtime: RuntimeCoordinator = websocket.app.state.runtime

    if not is_allowed_ws_origin(websocket, app_settings):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Origin not allowed")
        return None

    raw_token = extract_ws_token(websocket, app_settings)
    if not raw_token:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Authentication required")
        return None

    try:
        validated = await to_thread.run_sync(auth_service.validate_session, raw_token)
    except AccountServiceError:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Invalid or expired session")
        return None

    if not runtime.can_view_stream(user_id=validated.user.id):
        await websocket.close(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Active camera workflow belongs to another account",
        )
        return None

    return validated.user.id, raw_token


async def _revalidate_token(websocket: WebSocket, raw_token: str) -> bool:
    auth_service: AccountAuthenticationService = websocket.app.state.account_service
    try:
        await to_thread.run_sync(
            lambda: auth_service.validate_session(raw_token, touch_last_used=False)
        )
        return True
    except AccountServiceError:
        return False


@router.websocket("/telemetry")
async def stream_telemetry(websocket: WebSocket) -> None:
    """Stream structured live monitoring, auth, and risk telemetry updates as JSON."""
    auth_info = await _authenticate_websocket(websocket)
    if auth_info is None:
        return
    user_id, raw_token = auth_info

    runtime: RuntimeCoordinator = websocket.app.state.runtime
    loop = asyncio.get_running_loop()
    await websocket.accept()
    queue = runtime.telemetry_broadcaster.subscribe(loop)

    recv_task = asyncio.create_task(websocket.receive())
    try:
        snap = runtime.get_runtime_snapshot(user_id=user_id)
        await websocket.send_json(
            {
                "type": "connected",
                "mode": snap.mode.value,
                "session_id": snap.session_id,
                "driver_id": snap.driver_identifier,
                "camera_status": snap.camera_status,
                "latest_telemetry": snap.latest_telemetry,
            }
        )

        while True:
            q_task = asyncio.create_task(queue.get())
            done, _pending = await asyncio.wait(
                {recv_task, q_task},
                timeout=1.5,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if recv_task in done:
                q_task.cancel()
                msg = recv_task.result()
                if msg.get("type") == "websocket.disconnect":
                    break
                recv_task = asyncio.create_task(websocket.receive())
                continue

            if q_task in done:
                payload = q_task.result()
                if not runtime.can_view_stream(user_id=user_id):
                    await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
                    break
                await websocket.send_json(payload)
            else:
                q_task.cancel()
                if not await _revalidate_token(websocket, raw_token):
                    await websocket.close(
                        code=status.WS_1008_POLICY_VIOLATION,
                        reason="Session expired or revoked",
                    )
                    break
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if not recv_task.done():
            recv_task.cancel()
        runtime.telemetry_broadcaster.unsubscribe(queue)


@router.websocket("/preview")
async def stream_preview(websocket: WebSocket) -> None:
    """Stream live webcam preview as efficient binary JPEG frames."""
    auth_info = await _authenticate_websocket(websocket)
    if auth_info is None:
        return
    user_id, raw_token = auth_info

    runtime: RuntimeCoordinator = websocket.app.state.runtime
    loop = asyncio.get_running_loop()
    await websocket.accept()
    queue = runtime.preview_broadcaster.subscribe(loop)

    recv_task = asyncio.create_task(websocket.receive())
    try:
        while True:
            q_task = asyncio.create_task(queue.get())
            done, _pending = await asyncio.wait(
                {recv_task, q_task},
                timeout=1.5,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if recv_task in done:
                q_task.cancel()
                msg = recv_task.result()
                if msg.get("type") == "websocket.disconnect":
                    break
                recv_task = asyncio.create_task(websocket.receive())
                continue

            if q_task in done:
                frame_bytes = q_task.result()
                if not runtime.can_view_stream(user_id=user_id):
                    await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
                    break
                await websocket.send_bytes(frame_bytes)
            else:
                q_task.cancel()
                if not await _revalidate_token(websocket, raw_token):
                    await websocket.close(
                        code=status.WS_1008_POLICY_VIOLATION,
                        reason="Session expired or revoked",
                    )
                    break
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        if not recv_task.done():
            recv_task.cancel()
        runtime.preview_broadcaster.unsubscribe(queue)
