"""WebSocket HTTP reverse-tunnel relay and live session manager."""

from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from fastapi import Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app.auth import verify_session_claims
from app.config import (
    DEFAULT_CTX_SIZE,
    MODEL_ALIAS,
    PROXY_FIRST_BYTE_TIMEOUT,
    PROXY_STREAM_IDLE_TIMEOUT,
    SESSION_TTL_SECONDS,
    WS_CHUNK_BYTES,
)

MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024
HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


@dataclass
class PendingResponse:
    start_event: asyncio.Event = field(default_factory=asyncio.Event)
    status_code: int = 502
    headers: list[tuple[str, str]] = field(default_factory=list)
    chunks: asyncio.Queue[bytes | None] = field(default_factory=asyncio.Queue)
    error: str | None = None


@dataclass
class SessionState:
    session_id: str
    owner: str
    slug: str
    api_key: str
    quant: str
    ctx_size: int
    vision: bool
    kaggle_url: str
    stage: str = "queued"
    message: str = "Queued on Kaggle GPU..."
    gpus: list[dict[str, Any]] = field(default_factory=list)
    log_tail: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    stop_requested: bool = False
    ws: WebSocket | None = None
    ws_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending: dict[str, PendingResponse] = field(default_factory=dict)
    subscribers: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)

    def to_public_dict(self, base_url: str | None = None) -> dict[str, Any]:
        endpoint_url = (
            f"{base_url.rstrip('/')}/r/{self.session_id}/v1" if base_url else f"/r/{self.session_id}/v1"
        )
        return {
            "session_id": self.session_id,
            "owner": self.owner,
            "slug": self.slug,
            "kaggle_url": self.kaggle_url,
            "model_id": MODEL_ALIAS,
            "quant": self.quant,
            "ctx_size": self.ctx_size,
            "vision": self.vision,
            "stage": self.stage,
            "message": self.message,
            "connected": self.ws is not None and self.stage == "ready",
            "stop_requested": self.stop_requested,
            "endpoint_url": endpoint_url,
            "api_key": self.api_key,
            "gpus": self.gpus,
            "log_tail": self.log_tail[-60:],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class RelayManager:
    """Manages active Kaggle sessions and proxies HTTP traffic over WebSocket."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    @property
    def active_count(self) -> int:
        return sum(1 for s in self._sessions.values() if s.ws is not None)

    @property
    def total_count(self) -> int:
        return len(self._sessions)

    def _prune_expired(self) -> None:
        now = time.time()
        expired = [
            sid
            for sid, sess in self._sessions.items()
            if sess.ws is None and (now - sess.updated_at) > SESSION_TTL_SECONDS
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def create_session(
        self,
        *,
        session_id: str,
        owner: str,
        slug: str,
        api_key: str,
        quant: str,
        ctx_size: int,
        vision: bool,
        kaggle_url: str,
    ) -> SessionState:
        self._prune_expired()
        sess = SessionState(
            session_id=session_id,
            owner=owner,
            slug=slug,
            api_key=api_key,
            quant=quant,
            ctx_size=ctx_size,
            vision=vision,
            kaggle_url=kaggle_url,
        )
        self._sessions[session_id] = sess
        return sess

    def get_session(self, session_id: str) -> SessionState | None:
        return self._sessions.get(session_id)

    def list_sessions_for_owner(self, owner: str) -> list[SessionState]:
        items = [s for s in self._sessions.values() if s.owner == owner]
        items.sort(key=lambda s: s.created_at, reverse=True)
        return items

    def _rehydrate_from_claims(self, claims: dict[str, Any]) -> SessionState:
        sid = str(claims["session_id"])
        owner = str(claims.get("owner") or "")
        slug = str(claims.get("slug") or "erun-inkling-2-mini")
        return self.create_session(
            session_id=sid,
            owner=owner,
            slug=slug,
            api_key=str(claims.get("api_key") or ""),
            quant=str(claims.get("quant") or "UD-Q4_K_XL"),
            ctx_size=int(claims.get("ctx_size") or DEFAULT_CTX_SIZE),
            vision=bool(claims.get("vision", False)),
            kaggle_url=str(claims.get("kaggle_url") or f"https://www.kaggle.com/code/{owner}/{slug}"),
        )

    def _notify(self, sess: SessionState) -> None:
        payload = sess.to_public_dict()
        for q in list(sess.subscribers):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def update_status(
        self,
        session_id: str,
        *,
        stage: str,
        message: str,
        gpus: list[dict[str, Any]] | None = None,
        log_tail: list[str] | None = None,
        claims: dict[str, Any] | None = None,
    ) -> SessionState | None:
        sess = self._sessions.get(session_id)
        if sess is None and claims is not None:
            sess = self._rehydrate_from_claims(claims)
        if sess is None:
            return None

        # Do not overwrite live 'ready' stage with a delayed HTTP status callback.
        if sess.ws is not None and sess.stage == "ready" and stage not in ("stopped", "error", "stopping"):
            return sess

        sess.stage = stage
        sess.message = message
        if gpus is not None:
            sess.gpus = gpus
        if log_tail is not None:
            sess.log_tail = log_tail
        sess.updated_at = time.time()
        self._notify(sess)
        return sess

    async def request_stop(self, session_id: str) -> SessionState | None:
        sess = self._sessions.get(session_id)
        if sess is None:
            return None
        sess.stop_requested = True
        if sess.stage not in ("stopped", "error"):
            sess.stage = "stopping"
            sess.message = "Stop requested — shutting down Kaggle server..."
        sess.updated_at = time.time()
        self._notify(sess)

        if sess.ws is not None:
            try:
                async with sess.ws_lock:
                    await sess.ws.send_text(json.dumps({"type": "shutdown"}))
            except Exception:
                pass
        return sess

    def subscribe(self, session_id: str) -> asyncio.Queue[dict[str, Any]] | None:
        sess = self._sessions.get(session_id)
        if sess is None:
            return None
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        sess.subscribers.add(q)
        return q

    def unsubscribe(self, session_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        sess = self._sessions.get(session_id)
        if sess is not None:
            sess.subscribers.discard(q)

    async def _send_ws(self, sess: SessionState, ws: WebSocket, obj: dict[str, Any]) -> None:
        text = json.dumps(obj, separators=(",", ":"))
        async with sess.ws_lock:
            await ws.send_text(text)

    async def handle_ws_relay(self, websocket: WebSocket, session_id: str, secret: str) -> None:
        await websocket.accept()
        sess: SessionState | None = None
        try:
            raw_hello = await asyncio.wait_for(websocket.receive_text(), timeout=25.0)
            hello = json.loads(raw_hello)
            if hello.get("type") != "hello":
                await websocket.close(code=4001, reason="Expected hello frame")
                return

            claims = verify_session_claims(
                hello.get("session_token"),
                secret,
                expected_session_id=session_id,
            )
            if claims is None:
                await websocket.close(code=4001, reason="Invalid session token")
                return

            sess = self._sessions.get(session_id)
            if sess is None:
                sess = self._rehydrate_from_claims(claims)

            old_ws = sess.ws
            if old_ws is not None and old_ws is not websocket:
                try:
                    await old_ws.close(code=4000, reason="Replaced by new relay connection")
                except Exception:
                    pass

            sess.ws = websocket
            sess.gpus = hello.get("gpus") or sess.gpus
            sess.log_tail = hello.get("log_tail") or sess.log_tail
            sess.updated_at = time.time()

            if sess.stop_requested:
                sess.stage = "stopping"
                sess.message = "Stop requested — shutting down Kaggle server..."
                self._notify(sess)
                await self._send_ws(sess, websocket, {"type": "shutdown"})
            else:
                sess.stage = "ready"
                sess.message = "Live — Inkling-2-Mini is ready via Render HTTPS Relay."
                self._notify(sess)

            while True:
                raw = await websocket.receive_text()
                frame = json.loads(raw)
                ftype = frame.get("type")
                if ftype == "res_start":
                    pending = sess.pending.get(frame["req_id"])
                    if pending is not None:
                        pending.status_code = int(frame.get("status", 200))
                        pending.headers = [
                            (str(k), str(v))
                            for k, v in (frame.get("headers") or [])
                        ]
                        pending.start_event.set()
                elif ftype == "res_chunk":
                    pending = sess.pending.get(frame["req_id"])
                    if pending is not None:
                        data = base64.b64decode(frame["data_b64"])
                        await pending.chunks.put(data)
                elif ftype == "res_end":
                    pending = sess.pending.get(frame["req_id"])
                    if pending is not None:
                        await pending.chunks.put(None)
                elif ftype == "res_error":
                    pending = sess.pending.get(frame["req_id"])
                    if pending is not None:
                        pending.error = str(frame.get("error") or "Upstream error")
                        pending.status_code = 502
                        pending.start_event.set()
                        await pending.chunks.put(None)
                elif ftype == "telemetry":
                    sess.gpus = frame.get("gpus") or sess.gpus
                    if frame.get("log_tail") is not None:
                        sess.log_tail = frame["log_tail"]
                    sess.updated_at = time.time()
                    self._notify(sess)
                elif ftype == "fatal":
                    sess.stage = "error"
                    sess.message = str(frame.get("error") or "Kaggle server exited unexpectedly.")
                    if frame.get("log_tail") is not None:
                        sess.log_tail = frame["log_tail"]
                    sess.updated_at = time.time()
                    self._notify(sess)
                    break
                elif ftype == "pong":
                    sess.updated_at = time.time()
        except (WebSocketDisconnect, asyncio.TimeoutError):
            pass
        except Exception:
            pass
        finally:
            if sess is not None and sess.ws is websocket:
                sess.ws = None
                for req_id, pending in list(sess.pending.items()):
                    if not pending.start_event.is_set():
                        pending.error = "Kaggle relay disconnected."
                        pending.status_code = 502
                        pending.start_event.set()
                    await pending.chunks.put(None)
                if sess.stage == "ready" and not sess.stop_requested:
                    sess.stage = "reconnecting"
                    sess.message = "Relay connection dropped — waiting for Kaggle reconnect..."
                    sess.updated_at = time.time()
                    self._notify(sess)
                elif sess.stage == "stopping":
                    sess.stage = "stopped"
                    sess.message = "Kaggle session disconnected."
                    sess.updated_at = time.time()
                    self._notify(sess)

    async def proxy_http(self, request: Request, session_id: str, subpath: str) -> Response:
        sess = self._sessions.get(session_id)
        if sess is None:
            return JSONResponse(
                {"error": {"message": "ERUN session not found or expired.", "type": "not_found"}},
                status_code=404,
            )

        ws = sess.ws
        if ws is None or sess.stage in ("stopped", "error"):
            return JSONResponse(
                {
                    "error": {
                        "message": f"ERUN Kaggle backend is not connected (stage: {sess.stage}).",
                        "type": "service_unavailable",
                    }
                },
                status_code=503,
            )

        req_id = uuid.uuid4().hex
        pending = PendingResponse()
        sess.pending[req_id] = pending

        norm_path = "/" + subpath.lstrip("/")
        if subpath == "":
            norm_path = "/"
        query = request.url.query
        headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in HOP_BY_HOP_HEADERS
        }

        try:
            await self._send_ws(
                sess,
                ws,
                {
                    "type": "req_start",
                    "req_id": req_id,
                    "method": request.method,
                    "path": norm_path,
                    "query": query,
                    "headers": headers,
                },
            )

            total_read = 0
            buf = bytearray()
            async for part in request.stream():
                if not part:
                    continue
                total_read += len(part)
                if total_read > MAX_REQUEST_BODY_BYTES:
                    await self._send_ws(sess, ws, {"type": "req_cancel", "req_id": req_id})
                    return JSONResponse(
                        {"error": {"message": "Request body exceeds 32 MB limit.", "type": "invalid_request_error"}},
                        status_code=413,
                    )
                buf.extend(part)
                while len(buf) >= WS_CHUNK_BYTES:
                    chunk = bytes(buf[:WS_CHUNK_BYTES])
                    del buf[:WS_CHUNK_BYTES]
                    await self._send_ws(
                        sess,
                        ws,
                        {
                            "type": "req_body",
                            "req_id": req_id,
                            "data_b64": base64.b64encode(chunk).decode("ascii"),
                        },
                    )
            if buf:
                await self._send_ws(
                    sess,
                    ws,
                    {
                        "type": "req_body",
                        "req_id": req_id,
                        "data_b64": base64.b64encode(bytes(buf)).decode("ascii"),
                    },
                )
            await self._send_ws(sess, ws, {"type": "req_end", "req_id": req_id})

            await asyncio.wait_for(pending.start_event.wait(), timeout=PROXY_FIRST_BYTE_TIMEOUT)
        except asyncio.TimeoutError:
            sess.pending.pop(req_id, None)
            try:
                await self._send_ws(sess, ws, {"type": "req_cancel", "req_id": req_id})
            except Exception:
                pass
            return JSONResponse(
                {"error": {"message": "Timed out waiting for llama-server response.", "type": "timeout"}},
                status_code=504,
            )
        except Exception as exc:
            sess.pending.pop(req_id, None)
            return JSONResponse(
                {"error": {"message": f"Relay error: {exc}", "type": "bad_gateway"}},
                status_code=502,
            )

        if pending.error is not None:
            sess.pending.pop(req_id, None)
            return JSONResponse(
                {"error": {"message": pending.error, "type": "bad_gateway"}},
                status_code=502,
            )

        out_headers: dict[str, str] = {}
        content_type = ""
        for k, v in pending.headers:
            kl = k.lower()
            if kl in HOP_BY_HOP_HEADERS:
                continue
            out_headers[k] = v
            if kl == "content-type":
                content_type = v.lower()

        if "text/event-stream" in content_type:
            out_headers["Cache-Control"] = "no-cache"
            out_headers["X-Accel-Buffering"] = "no"

        async def stream_body() -> AsyncIterator[bytes]:
            cancelled = False
            idle_elapsed = 0.0
            poll_step = 5.0
            try:
                while True:
                    if await request.is_disconnected():
                        cancelled = True
                        break
                    try:
                        chunk = await asyncio.wait_for(pending.chunks.get(), timeout=poll_step)
                        idle_elapsed = 0.0
                    except asyncio.TimeoutError:
                        idle_elapsed += poll_step
                        if idle_elapsed >= PROXY_STREAM_IDLE_TIMEOUT:
                            cancelled = True
                            break
                        continue
                    if chunk is None:
                        break
                    yield chunk
            except asyncio.CancelledError:
                cancelled = True
                raise
            finally:
                sess.pending.pop(req_id, None)
                if cancelled and sess.ws is not None:
                    try:
                        await self._send_ws(sess, sess.ws, {"type": "req_cancel", "req_id": req_id})
                    except Exception:
                        pass

        return StreamingResponse(
            stream_body(),
            status_code=pending.status_code,
            headers=out_headers,
        )
