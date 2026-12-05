"""FastAPI entrypoint for ERUN Web GUI, /ping health page, and Kaggle WS relay."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, Header, HTTPException, Request, Response, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.auth import (
    KaggleCredentials,
    decrypt_credentials,
    encrypt_credentials,
    parse_credentials_input,
    sign_session_claims,
    verify_session_claims,
)
from app.config import (
    COOKIE_MAX_AGE,
    COOKIE_NAME,
    DEFAULT_CTX_SIZE,
    DEFAULT_KERNEL_SLUG,
    DEFAULT_QUANT,
    MAX_CTX_SIZE,
    MIN_CTX_SIZE,
    MODEL_ALIAS,
    MODEL_REPO,
    QUANT_SPECS,
    get_settings,
)
from app.kaggle_service import (
    KaggleServiceError,
    get_kernel_status,
    push_erun_notebook,
    sanitize_slug,
    verify_credentials,
)
from app.relay import RelayManager

STARTED_AT = time.time()
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="ERUN — Emergency Inkling-2-Mini Launcher", version="1.0.0")
relay = RelayManager()


class LoginRequest(BaseModel):
    kaggle_json: str | None = None
    username: str | None = None
    key: str | None = None
    api_token: str | None = None


class LaunchRequest(BaseModel):
    quant: str = DEFAULT_QUANT
    ctx_size: int = Field(default=DEFAULT_CTX_SIZE, ge=MIN_CTX_SIZE, le=MAX_CTX_SIZE)
    vision: bool = False
    slug: str | None = DEFAULT_KERNEL_SLUG
    kaggle_json: str | None = None
    username: str | None = None
    key: str | None = None
    api_token: str | None = None


class StatusCallbackRequest(BaseModel):
    stage: str
    message: str = ""
    gpus: list[dict[str, Any]] | None = None
    log_tail: list[str] | None = None


def _is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if proto:
        return proto == "https"
    return request.url.scheme == "https"


def _public_base_url(request: Request) -> str:
    render_url = os.environ.get("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    req_host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip()
    if render_url and (not req_host or req_host in render_url):
        return render_url
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "http").split(",")[0].strip()
    if req_host:
        return f"{proto}://{req_host}".rstrip("/")
    return str(request.base_url).rstrip("/")


def _set_auth_cookie(response: Response, request: Request, creds: KaggleCredentials) -> None:
    settings = get_settings()
    token = encrypt_credentials(creds, settings.secret)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=COOKIE_MAX_AGE,
        httponly=True,
        samesite="lax",
        secure=_is_https(request),
        path="/",
    )


def _read_cookie_creds(request: Request) -> KaggleCredentials | None:
    settings = get_settings()
    return decrypt_credentials(request.cookies.get(COOKIE_NAME), settings.secret)


def _require_owner_session(request: Request, session_id: str):
    creds = _read_cookie_creds(request)
    if creds is None:
        raise HTTPException(status_code=401, detail="Kaggle browser session cookie missing or expired.")
    sess = relay.get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found or expired.")
    if sess.owner != creds.username:
        raise HTTPException(status_code=403, detail="This session belongs to another Kaggle user.")
    return creds, sess


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@app.api_route("/ping", methods=["GET", "HEAD"])
async def ping(request: Request, format: str | None = None):
    settings = get_settings()
    uptime_s = round(time.time() - STARTED_AT, 1)
    payload = {
        "status": "ok",
        "service": "erun",
        "uptime_seconds": uptime_s,
        "active_relays": relay.active_count,
        "tracked_sessions": relay.total_count,
        "persistent_cookie_secret": not settings.ephemeral_secret,
    }
    if request.method == "HEAD":
        return Response(status_code=200)

    accept = request.headers.get("accept", "")
    wants_html = format != "json" and "text/html" in accept
    if not wants_html:
        return JSONResponse(payload)

    base = _public_base_url(request)
    ping_url = f"{base}/ping"
    secret_badge = "Configured" if not settings.ephemeral_secret else "Ephemeral (set ERUN_COOKIE_SECRET)"
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>ERUN /ping — Service Alive</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
      background: #0b0f17; color: #e5e7eb; display: grid; place-items: center; min-height: 100vh;
      padding: 20px;
    }}
    .card {{
      width: 100%; max-width: 560px; background: #121826; border: 1px solid #243047;
      border-radius: 14px; padding: 24px; box-shadow: 0 20px 50px rgba(0,0,0,.45);
    }}
    .pill {{
      display: inline-flex; align-items: center; gap: 8px; padding: 4px 12px;
      border-radius: 999px; background: rgba(16,185,129,.15); color: #34d399;
      font-weight: 600; font-size: 13px;
    }}
    .dot {{ width: 8px; height: 8px; border-radius: 50%; background: #34d399; }}
    h1 {{ margin: 14px 0 8px; font-size: 22px; }}
    p {{ color: #9ca3af; font-size: 14px; line-height: 1.5; }}
    .grid {{
      display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin: 18px 0;
    }}
    .stat {{
      background: #0d1320; border: 1px solid #1e293b; border-radius: 10px; padding: 12px;
    }}
    .stat label {{ display: block; font-size: 11px; color: #94a3b8; text-transform: uppercase; }}
    .stat span {{ font-size: 16px; font-weight: 600; color: #f8fafc; }}
    code {{
      display: block; background: #090d16; border: 1px solid #1e293b; border-radius: 8px;
      padding: 10px 12px; color: #7dd3fc; font-size: 13px; word-break: break-all; margin-top: 8px;
    }}
    a {{ color: #60a5fa; text-decoration: none; font-size: 14px; }}
  </style>
</head>
<body>
  <div class="card">
    <div class="pill"><span class="dot"></span> HTTP 200 · ALIVE</div>
    <h1>ERUN Keep-Alive &amp; Health</h1>
    <p>Point UptimeRobot, cron-job.org, or Render health checks at this endpoint every 10 minutes to prevent free-tier 15-minute spin-down.</p>
    <div class="grid">
      <div class="stat"><label>Uptime</label><span>{uptime_s:.0f}s</span></div>
      <div class="stat"><label>Active Kaggle Relays</label><span>{relay.active_count}</span></div>
      <div class="stat"><label>Tracked Sessions</label><span>{relay.total_count}</span></div>
      <div class="stat"><label>Cookie Secret</label><span>{secret_badge}</span></div>
    </div>
    <label style="font-size:12px;color:#94a3b8;">Monitor URL (JSON via <code>/ping?format=json</code>)</label>
    <code>{ping_url}</code>
    <p style="margin-top:16px;"><a href="/">← Back to ERUN Launcher</a></p>
  </div>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get("/healthz")
async def healthz() -> dict[str, bool]:
    return {"ok": True}


@app.get("/api/meta")
async def get_meta() -> dict[str, Any]:
    return {
        "model_repo": MODEL_REPO,
        "model_id": MODEL_ALIAS,
        "default_quant": DEFAULT_QUANT,
        "default_ctx_size": DEFAULT_CTX_SIZE,
        "default_slug": DEFAULT_KERNEL_SLUG,
        "quants": [
            {"id": k, "size": v["size"], "label": v["label"]}
            for k, v in QUANT_SPECS.items()
        ],
    }


@app.post("/api/auth/login")
async def auth_login(body: LoginRequest, request: Request) -> JSONResponse:
    try:
        creds = parse_credentials_input(
            kaggle_json=body.kaggle_json,
            username=body.username,
            key=body.key,
            api_token=body.api_token,
        )
        resolved, quota = await asyncio.to_thread(verify_credentials, creds)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KaggleServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    resp = JSONResponse(
        {
            "authenticated": True,
            "username": resolved.username,
            "auth_type": resolved.auth_type,
            "masked_secret": resolved.masked_secret(),
            "quota": quota,
        }
    )
    _set_auth_cookie(resp, request, resolved)
    return resp


@app.get("/api/auth/session")
async def auth_session(request: Request, refresh: int = 0) -> dict[str, Any]:
    creds = _read_cookie_creds(request)
    if creds is None:
        return {"authenticated": False}

    quota: dict[str, Any] = {}
    quota_error: str | None = None
    if refresh:
        try:
            _, quota = await asyncio.to_thread(verify_credentials, creds)
        except KaggleServiceError as exc:
            if exc.status_code == 401:
                return {"authenticated": False, "error": str(exc)}
            quota_error = str(exc)

    return {
        "authenticated": True,
        "username": creds.username,
        "auth_type": creds.auth_type,
        "masked_secret": creds.masked_secret(),
        "quota": quota,
        "quota_error": quota_error,
    }


@app.post("/api/auth/logout")
async def auth_logout() -> JSONResponse:
    resp = JSONResponse({"authenticated": False})
    resp.delete_cookie(COOKIE_NAME, path="/")
    return resp


@app.post("/api/sessions/launch")
async def launch_session(body: LaunchRequest, request: Request) -> JSONResponse:
    if body.quant not in QUANT_SPECS:
        raise HTTPException(status_code=400, detail=f"Unsupported quant '{body.quant}'.")

    inline_auth = any([body.kaggle_json, body.username, body.key, body.api_token])
    creds = _read_cookie_creds(request)
    should_set_cookie = False

    if inline_auth:
        try:
            parsed = parse_credentials_input(
                kaggle_json=body.kaggle_json,
                username=body.username,
                key=body.key,
                api_token=body.api_token,
            )
            creds, _ = await asyncio.to_thread(verify_credentials, parsed)
            should_set_cookie = True
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KaggleServiceError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    elif creds is None:
        raise HTTPException(status_code=401, detail="Sign in with Kaggle first.")

    settings = get_settings()
    base_url = _public_base_url(request)
    session_id = secrets.token_urlsafe(12)
    api_key = "sk-erun-" + secrets.token_urlsafe(24)
    clean_slug, _ = sanitize_slug(body.slug)
    kaggle_url = f"https://www.kaggle.com/code/{creds.username}/{clean_slug}"

    session_token = sign_session_claims(
        {
            "session_id": session_id,
            "owner": creds.username,
            "slug": clean_slug,
            "api_key": api_key,
            "quant": body.quant,
            "ctx_size": body.ctx_size,
            "vision": body.vision,
            "kaggle_url": kaggle_url,
        },
        settings.secret,
    )

    try:
        pushed = await asyncio.to_thread(
            push_erun_notebook,
            creds,
            session_id=session_id,
            session_token=session_token,
            api_key=api_key,
            callback_base_url=base_url,
            quant=body.quant,
            ctx_size=body.ctx_size,
            vision=body.vision,
            slug=clean_slug,
        )
    except KaggleServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    sess = relay.create_session(
        session_id=session_id,
        owner=creds.username,
        slug=pushed["slug"],
        api_key=api_key,
        quant=body.quant,
        ctx_size=body.ctx_size,
        vision=body.vision,
        kaggle_url=pushed["url"],
    )
    resp = JSONResponse(sess.to_public_dict(base_url))
    if should_set_cookie:
        _set_auth_cookie(resp, request, creds)
    return resp


@app.get("/api/sessions")
async def list_sessions(request: Request) -> dict[str, Any]:
    creds = _read_cookie_creds(request)
    if creds is None:
        return {"sessions": []}
    base_url = _public_base_url(request)
    return {
        "sessions": [s.to_public_dict(base_url) for s in relay.list_sessions_for_owner(creds.username)]
    }


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str, request: Request, sync: int = 0) -> dict[str, Any]:
    creds, sess = _require_owner_session(request, session_id)
    if sync and sess.stage in ("queued", "booting", "installing"):
        try:
            kstat = await asyncio.to_thread(get_kernel_status, creds, sess.owner, sess.slug)
            if kstat["status"] == "error":
                relay.update_status(
                    session_id,
                    stage="error",
                    message=kstat["failure_message"] or "Kaggle kernel failed.",
                )
            elif kstat["status"] == "running" and sess.stage == "queued":
                relay.update_status(
                    session_id,
                    stage="booting",
                    message="Kaggle allocated GPU worker — booting runner...",
                )
            elif kstat["status"] == "complete" and sess.ws is None and sess.stage != "stopped":
                relay.update_status(
                    session_id,
                    stage="stopped",
                    message="Kaggle kernel finished.",
                )
        except KaggleServiceError:
            pass
    return sess.to_public_dict(_public_base_url(request))


@app.get("/api/sessions/{session_id}/events")
async def session_events(session_id: str, request: Request) -> StreamingResponse:
    creds, sess = _require_owner_session(request, session_id)
    base_url = _public_base_url(request)
    sub_queue = relay.subscribe(session_id)
    if sub_queue is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    async def event_stream() -> AsyncIterator[str]:
        last_kaggle_poll = 0.0
        try:
            yield f"data: {json.dumps(sess.to_public_dict(base_url))}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(sub_queue.get(), timeout=12.0)
                    item["endpoint_url"] = f"{base_url}/r/{session_id}/v1"
                    yield f"data: {json.dumps(item)}\n\n"
                except asyncio.TimeoutError:
                    now = time.monotonic()
                    if sess.stage == "queued" and (now - last_kaggle_poll) >= 12.0:
                        last_kaggle_poll = now
                        try:
                            kstat = await asyncio.to_thread(
                                get_kernel_status, creds, sess.owner, sess.slug
                            )
                            if kstat["status"] == "error":
                                relay.update_status(
                                    session_id,
                                    stage="error",
                                    message=kstat["failure_message"] or "Kaggle kernel failed before connecting.",
                                )
                            elif kstat["status"] == "running" and sess.stage == "queued":
                                relay.update_status(
                                    session_id,
                                    stage="booting",
                                    message="Kaggle allocated GPU worker — booting runner...",
                                )
                        except KaggleServiceError:
                            pass
                    yield ": keepalive\n\n"
        finally:
            relay.unsubscribe(session_id, sub_queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/sessions/{session_id}/status")
async def session_status_callback(
    session_id: str,
    body: StatusCallbackRequest,
    x_erun_token: str | None = Header(default=None),
) -> dict[str, Any]:
    settings = get_settings()
    claims = verify_session_claims(
        x_erun_token,
        settings.secret,
        expected_session_id=session_id,
    )
    if claims is None:
        raise HTTPException(status_code=401, detail="Invalid session callback token.")

    sess = relay.update_status(
        session_id,
        stage=body.stage,
        message=body.message,
        gpus=body.gpus,
        log_tail=body.log_tail,
        claims=claims,
    )
    return {"ok": True, "stop": bool(sess.stop_requested) if sess else False}


@app.post("/api/sessions/{session_id}/stop")
async def stop_session(session_id: str, request: Request) -> dict[str, Any]:
    _, _ = _require_owner_session(request, session_id)
    sess = await relay.request_stop(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return sess.to_public_dict(_public_base_url(request))


@app.websocket("/ws/relay/{session_id}")
async def ws_relay(websocket: WebSocket, session_id: str) -> None:
    settings = get_settings()
    await relay.handle_ws_relay(websocket, session_id, settings.secret)


@app.api_route(
    "/r/{session_id}/{subpath:path}",
    methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "HEAD", "PATCH"],
)
async def relay_openai(session_id: str, subpath: str, request: Request) -> Response:
    cors_headers = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS, HEAD, PATCH",
        "Access-Control-Allow-Headers": "Authorization, Content-Type, Accept",
    }
    if request.method == "OPTIONS":
        return Response(status_code=204, headers=cors_headers)

    resp = await relay.proxy_http(request, session_id, subpath)
    for k, v in cors_headers.items():
        resp.headers[k] = v
    return resp
