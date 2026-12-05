"""Comprehensive unit & end-to-end tests for ERUN Web GUI and WS Relay."""

from __future__ import annotations

import ast
import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
import websockets
from fastapi.testclient import TestClient

from app import kaggle_service, main as main_mod
from app.auth import (
    KaggleCredentials,
    decrypt_credentials,
    encrypt_credentials,
    parse_credentials_input,
    sign_session_claims,
    verify_session_claims,
)
from app.config import COOKIE_NAME, DEFAULT_QUANT
from app.kaggle_runner_template import build_notebook_json, build_runner_script
from app.kaggle_service import KaggleServiceError, sanitize_slug
from app.relay import RelayManager


# ---------------------------------------------------------------------------
# Auth & Crypto Tests
# ---------------------------------------------------------------------------

def test_parse_credentials_variants():
    c1 = parse_credentials_input(kaggle_json='{"username":"alice","key":"k123"}')
    assert c1 == KaggleCredentials(username="alice", key="k123")

    c2 = parse_credentials_input(username="bob", key="KGAT_secret_tok")
    assert c2 == KaggleCredentials(username="bob", api_token="KGAT_secret_tok")

    c3 = parse_credentials_input(api_token="KGAT_only")
    assert c3 == KaggleCredentials(username="", api_token="KGAT_only")

    with pytest.raises(ValueError):
        parse_credentials_input(kaggle_json="{not-json")

    with pytest.raises(ValueError):
        parse_credentials_input(username="alice", key="")


def test_cookie_encryption_roundtrip_and_tamper():
    secret = "test-secret-key-123"
    creds = KaggleCredentials(username="ali", key="secret_key")
    cookie = encrypt_credentials(creds, secret)

    restored = decrypt_credentials(cookie, secret)
    assert restored == creds
    assert decrypt_credentials(cookie + "x", secret) is None
    assert decrypt_credentials(cookie, "wrong-secret") is None


def test_session_token_signing_and_verification():
    secret = "session-secret"
    tok = sign_session_claims({"session_id": "sid123", "owner": "ali"}, secret)
    claims = verify_session_claims(tok, secret, expected_session_id="sid123")
    assert claims is not None
    assert claims["owner"] == "ali"

    assert verify_session_claims(tok, secret, expected_session_id="other") is None
    assert verify_session_claims(tok, "bad-secret", expected_session_id="sid123") is None


# ---------------------------------------------------------------------------
# Kaggle Runner & Notebook Generation Tests
# ---------------------------------------------------------------------------

def test_generated_kaggle_runner_and_notebook_valid():
    cfg = {
        "session_id": "sid-abc",
        "session_token": "tok-xyz",
        "api_key": "sk-erun-test",
        "callback_base_url": "https://erun.onrender.com",
        "model_repo": "unsloth/Inkling-2-Mini-GGUF",
        "model_alias": "inkling-mini",
        "model_filename": "Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "quant": DEFAULT_QUANT,
        "ctx_size": 1048576,
        "vision": True,
        "llama_asset_suffix": "linux-x64-cuda12-portable.tar.gz",
        "llama_fallback_url": "https://example.com/llama.tar.gz",
    }
    script = build_runner_script(cfg)
    ast.parse(script)
    assert "--mmproj" in script
    assert "--split-mode" in script
    assert "auto_decompress=False" in script
    assert '"q4_0" if ctx_size > 131072 else "q8_0"' in script

    nb_raw = build_notebook_json(cfg)
    nb = json.loads(nb_raw)
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 2
    assert nb["cells"][1]["cell_type"] == "code"
    ast.parse(nb["cells"][1]["source"])


@pytest.mark.anyio
async def test_kaggle_runner_thread_wrapper_works_inside_running_event_loop():
    """Kaggle notebooks execute inside IPython's running asyncio loop."""
    cfg = {
        "session_id": "sid-loop",
        "session_token": "tok-loop",
        "api_key": "sk-erun-loop",
        "callback_base_url": "https://erun.onrender.com",
        "model_repo": "unsloth/Inkling-2-Mini-GGUF",
        "model_alias": "inkling-mini",
        "model_filename": "Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "quant": DEFAULT_QUANT,
        "ctx_size": 32768,
        "vision": False,
        "llama_asset_suffix": "linux-x64-cuda12-portable.tar.gz",
        "llama_fallback_url": "https://example.com/llama.tar.gz",
    }
    script = build_runner_script(cfg)
    ns: dict[str, Any] = {}
    exec(compile(script, "<erun_runner>", "exec"), ns)

    async def fake_relay(proc):
        await asyncio.sleep(0.01)
        assert asyncio.get_running_loop() is not None

    ns["run_ws_relay"] = fake_relay
    # Must NOT raise "RuntimeError: asyncio.run() cannot be called from a running event loop"
    ns["run_ws_relay_in_thread"](None)


def test_sanitize_slug():
    slug, title = sanitize_slug("My Custom ERUN!!")
    assert slug == "my-custom-erun"
    assert title == "My Custom Erun"
    slug2, title2 = sanitize_slug("ab")
    assert slug2 == "erun-inkling-2-mini"
    assert len(title2) >= 5


# ---------------------------------------------------------------------------
# Web GUI, Auth Cookies, /ping, and Kaggle Push API Tests
# ---------------------------------------------------------------------------

def test_ping_json_and_html_and_healthz():
    client = TestClient(main_mod.app)

    r_json = client.get("/ping")
    assert r_json.status_code == 200
    data = r_json.json()
    assert data["status"] == "ok"
    assert data["service"] == "erun"

    r_head = client.head("/ping")
    assert r_head.status_code == 200

    r_html = client.get("/ping", headers={"Accept": "text/html"})
    assert r_html.status_code == 200
    assert "ERUN Keep-Alive" in r_html.text

    r_hz = client.get("/healthz")
    assert r_hz.status_code == 200
    assert r_hz.json() == {"ok": True}

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "ERUN" in r_root.text


def test_auth_cookie_flow_and_session_launch(monkeypatch):
    monkeypatch.setenv("ERUN_COOKIE_SECRET", "unit-test-cookie-secret")
    main_mod.get_settings.cache_clear()
    main_mod.relay = RelayManager()

    def fake_verify(creds: KaggleCredentials):
        resolved = KaggleCredentials(
            username=creds.username or "resolved_user",
            key=creds.key,
            api_token=creds.api_token,
        )
        return resolved, {"used_hours": 2.5, "reserved_hours": 0.0, "total_hours": 30.0, "remaining_hours": 27.5}

    def fake_push(creds: KaggleCredentials, **kwargs):
        return {
            "ref": f"{creds.username}/{kwargs['slug']}",
            "url": f"https://www.kaggle.com/code/{creds.username}/{kwargs['slug']}",
            "version_number": 1,
            "slug": kwargs["slug"],
        }

    monkeypatch.setattr(main_mod, "verify_credentials", fake_verify)
    monkeypatch.setattr(main_mod, "push_erun_notebook", fake_push)

    client = TestClient(main_mod.app)

    # Initially unauthenticated
    assert client.get("/api/auth/session").json()["authenticated"] is False

    # Login via KGAT token without username -> resolved via introspect mock
    r_login = client.post("/api/auth/login", json={"api_token": "KGAT_abc123456"})
    assert r_login.status_code == 200
    assert r_login.json()["username"] == "resolved_user"
    assert r_login.json()["quota"]["remaining_hours"] == 27.5
    assert COOKIE_NAME in client.cookies

    # Cookie persists across requests
    r_sess = client.get("/api/auth/session?refresh=1")
    assert r_sess.status_code == 200
    assert r_sess.json()["authenticated"] is True
    assert r_sess.json()["username"] == "resolved_user"

    # Launch Inkling-2-Mini (default 1M context)
    r_launch = client.post("/api/sessions/launch", json={"quant": "UD-Q4_K_XL"})
    assert r_launch.status_code == 200
    launched = r_launch.json()
    assert launched["ctx_size"] == 1048576
    sid = launched["session_id"]
    assert launched["stage"] == "queued"
    assert launched["endpoint_url"].endswith(f"/r/{sid}/v1")
    assert launched["api_key"].startswith("sk-erun-")

    # Owner can list & view session
    assert len(client.get("/api/sessions").json()["sessions"]) == 1
    assert client.get(f"/api/sessions/{sid}").json()["session_id"] == sid

    # Relay returns 503 while queued (WS not connected yet) and 404 for unknown session
    assert client.get(f"/r/{sid}/v1/models").status_code == 503
    assert client.get("/r/does-not-exist/v1/models").status_code == 404

    # Status callback rejects bad token and accepts valid signed token
    assert client.post(
        f"/api/sessions/{sid}/status",
        json={"stage": "booting", "message": "hi"},
        headers={"X-ERUN-Token": "bad"},
    ).status_code == 401

    tok = sign_session_claims({"session_id": sid, "owner": "resolved_user"}, "unit-test-cookie-secret")
    cb1 = client.post(
        f"/api/sessions/{sid}/status",
        json={"stage": "downloading_model", "message": "Pulling GGUF"},
        headers={"X-ERUN-Token": tok},
    )
    assert cb1.status_code == 200
    assert cb1.json() == {"ok": True, "stop": False}
    assert client.get(f"/api/sessions/{sid}").json()["stage"] == "downloading_model"

    # Stopping sets stop=True for next status callback
    stop_res = client.post(f"/api/sessions/{sid}/stop")
    assert stop_res.status_code == 200
    assert stop_res.json()["stop_requested"] is True
    cb2 = client.post(
        f"/api/sessions/{sid}/status",
        json={"stage": "downloading_model", "message": "Still pulling"},
        headers={"X-ERUN-Token": tok},
    )
    assert cb2.json()["stop"] is True

    # Different Kaggle user gets 403 on owner-restricted session
    client_other = TestClient(main_mod.app)
    monkeypatch.setattr(
        main_mod,
        "verify_credentials",
        lambda c: (KaggleCredentials(username="other_user", key="k"), {}),
    )
    client_other.post("/api/auth/login", json={"username": "other_user", "key": "k"})
    assert client_other.get(f"/api/sessions/{sid}").status_code == 403
    assert client_other.post(f"/api/sessions/{sid}/stop").status_code == 403

    # Logout clears cookie and blocks access
    client.post("/api/auth/logout")
    assert client.get("/api/auth/session").json()["authenticated"] is False
    assert client.get(f"/api/sessions/{sid}").status_code == 401


def test_kaggle_service_push_and_verify_with_mock_client(monkeypatch):
    from datetime import datetime, timedelta, timezone

    captured: dict[str, Any] = {}

    class _DummyQuota:
        time_used = timedelta(hours=3)
        time_reserved = timedelta(hours=1)
        total_time_allowed = timedelta(hours=30)

    class _DummyQuotaResp:
        gpu_quota = _DummyQuota()
        quota_refresh_time = datetime(2026, 12, 12, tzinfo=timezone.utc)

    class _DummyIntrospect:
        active = True
        username = "token_owner"

    class _DummySaveResp:
        error = ""
        ref = "token_owner/erun-inkling-2-mini"
        url = "https://www.kaggle.com/code/token_owner/erun-inkling-2-mini"
        version_number = 4

    class _DummyStatus:
        name = "RUNNING"

    class _DummyStatusResp:
        status = _DummyStatus()
        failure_message = ""

    class _FakeKernelsApi:
        def get_accelerator_quota_statistics(self, req):
            return _DummyQuotaResp()

        def save_kernel(self, req):
            captured["save_req"] = req
            return _DummySaveResp()

        def get_kernel_session_status(self, req):
            captured["status_req"] = req
            return _DummyStatusResp()

    class _FakeOAuth:
        def introspect_token(self, req):
            return _DummyIntrospect()

    class _FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        class kernels:
            kernels_api_client = _FakeKernelsApi()

        class security:
            oauth_client = _FakeOAuth()

    monkeypatch.setattr(kaggle_service, "_make_client", lambda creds: _FakeClient())

    resolved, quota = kaggle_service.verify_credentials(
        KaggleCredentials(username="", api_token="KGAT_demo")
    )
    assert resolved.username == "token_owner"
    assert quota["remaining_hours"] == 26.0

    pushed = kaggle_service.push_erun_notebook(
        resolved,
        session_id="sid1",
        session_token="tok1",
        api_key="sk-erun-1",
        callback_base_url="https://erun.onrender.com",
        quant="UD-Q4_K_XL",
        ctx_size=32768,
        vision=False,
    )
    req = captured["save_req"]
    assert req.machine_shape == "NvidiaTeslaT4"
    assert req.enable_gpu is True
    assert req.enable_internet is True
    assert req.is_private is True
    assert req.kernel_type == "notebook"
    assert pushed["version_number"] == 4

    # Phone verification error produces helpful hint
    _DummySaveResp.error = "Internet requires phone verification"
    with pytest.raises(KaggleServiceError) as exc_info:
        kaggle_service.push_erun_notebook(
            resolved,
            session_id="sid1",
            session_token="tok1",
            api_key="sk-erun-1",
            callback_base_url="https://erun.onrender.com",
            quant="UD-Q4_K_XL",
            ctx_size=32768,
            vision=False,
        )
    assert "kaggle.com/settings" in str(exc_info.value)

    kstat = kaggle_service.get_kernel_status(resolved, "token_owner", "erun-inkling-2-mini")
    assert kstat == {"status": "running", "failure_message": ""}
    assert captured["status_req"].user_name == "token_owner"
    assert captured["status_req"].kernel_slug == "erun-inkling-2-mini"

    # Real _make_client construction (without network call)
    monkeypatch.undo()
    with kaggle_service._make_client(KaggleCredentials(username="u", key="k")) as c1:
        assert c1.username == "u"
        assert c1.password == "k"
    with kaggle_service._make_client(KaggleCredentials(username="", api_token="KGAT_x")) as c2:
        assert c2.api_token == "KGAT_x"


# ---------------------------------------------------------------------------
# End-to-End Live WebSocket Relay + SSE Streaming + Rehydration Tests
# ---------------------------------------------------------------------------

class _MockLlamaHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/v1/models":
            auth = self.headers.get("Authorization", "")
            if auth != "Bearer sk-erun-live":
                body = b'{"error":"unauthorized"}'
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps({"object": "list", "data": [{"id": "inkling-mini"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        if self.path == "/v1/chat/completions" and payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for token in ["ERUN", " ", "ONLINE"]:
                chunk = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": token}}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.03)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        body = json.dumps({"echo": payload, "ok": True}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


async def _run_fake_kaggle_ws_client(
    ws_url: str,
    session_token: str,
    llama_base: str,
    stop_signal: asyncio.Event,
) -> None:
    """Simulates the Kaggle runner connecting over WebSocket and relaying to local llama-server."""
    import base64
    import aiohttp

    async with aiohttp.ClientSession(auto_decompress=False) as http_client:
        async with websockets.connect(ws_url) as ws:
            await ws.send(
                json.dumps(
                    {
                        "type": "hello",
                        "session_token": session_token,
                        "gpus": [{"index": "0", "name": "Tesla T4", "total_mb": 15360, "used_mb": 9000, "free_mb": 6360, "util_pct": 12}],
                        "log_tail": ["llama-server listening on 127.0.0.1:8080"],
                    }
                )
            )
            ws_lock = asyncio.Lock()
            active: dict[str, dict[str, Any]] = {}

            async def send_obj(obj: dict[str, Any]) -> None:
                async with ws_lock:
                    await ws.send(json.dumps(obj))

            async def forward(rid: str, meta: dict[str, Any], q: asyncio.Queue[bytes | None]) -> None:
                parts = []
                while True:
                    c = await q.get()
                    if c is None:
                        break
                    parts.append(c)
                body = b"".join(parts)
                url = f"{llama_base}{meta['path']}"
                if meta.get("query"):
                    url += f"?{meta['query']}"
                headers = {
                    k: v
                    for k, v in (meta.get("headers") or {}).items()
                    if k.lower() not in {"host", "content-length", "transfer-encoding", "connection"}
                }
                async with http_client.request(
                    meta["method"],
                    url,
                    headers=headers,
                    data=body if body else None,
                ) as resp:
                    await send_obj(
                        {
                            "type": "res_start",
                            "req_id": rid,
                            "status": resp.status,
                            "headers": [[k, v] for k, v in resp.headers.items()],
                        }
                    )
                    async for chunk in resp.content.iter_any():
                        if chunk:
                            await send_obj(
                                {
                                    "type": "res_chunk",
                                    "req_id": rid,
                                    "data_b64": base64.b64encode(chunk).decode("ascii"),
                                }
                            )
                    await send_obj({"type": "res_end", "req_id": rid})

            while not stop_signal.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=0.2)
                except asyncio.TimeoutError:
                    continue
                frame = json.loads(raw)
                ftype = frame.get("type")
                if ftype == "req_start":
                    rid = frame["req_id"]
                    q: asyncio.Queue[bytes | None] = asyncio.Queue()
                    t = asyncio.create_task(forward(rid, frame, q))
                    active[rid] = {"q": q, "t": t}
                elif ftype == "req_body":
                    await active[frame["req_id"]]["q"].put(base64.b64decode(frame["data_b64"]))
                elif ftype == "req_end":
                    await active[frame["req_id"]]["q"].put(None)
                elif ftype == "req_cancel":
                    entry = active.pop(frame["req_id"], None)
                    if entry:
                        entry["t"].cancel()
                elif ftype == "shutdown":
                    stop_signal.set()
                    break


@pytest.mark.anyio
async def test_e2e_ws_relay_sse_streaming_and_rehydration(monkeypatch):
    import uvicorn

    monkeypatch.setenv("ERUN_COOKIE_SECRET", "e2e-secret-xyz")
    main_mod.get_settings.cache_clear()
    # Start fresh RelayManager WITHOUT pre-creating the session to also test rehydration!
    main_mod.relay = RelayManager()

    # 1. Start mock local llama-server
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockLlamaHandler)
    llama_port = httpd.server_address[1]
    llama_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    llama_thread.start()

    # 2. Start real Uvicorn server on ephemeral port
    config = uvicorn.Config(main_mod.app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    uv_task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)

    render_port = server.servers[0].sockets[0].getsockname()[1]
    render_http = f"http://127.0.0.1:{render_port}"
    render_ws = f"ws://127.0.0.1:{render_port}"

    sid = "e2e-sess-01"
    session_token = sign_session_claims(
        {
            "session_id": sid,
            "owner": "ali",
            "slug": "erun-inkling-2-mini",
            "api_key": "sk-erun-live",
            "quant": "UD-Q4_K_XL",
            "ctx_size": 32768,
            "vision": False,
            "kaggle_url": "https://www.kaggle.com/code/ali/erun-inkling-2-mini",
        },
        "e2e-secret-xyz",
    )

    stop_signal = asyncio.Event()
    ws_task = asyncio.create_task(
        _run_fake_kaggle_ws_client(
            f"{render_ws}/ws/relay/{sid}",
            session_token,
            f"http://127.0.0.1:{llama_port}",
            stop_signal,
        )
    )

    try:
        # Wait until Kaggle WS relay rehydrates and marks session ready
        for _ in range(40):
            sess = main_mod.relay.get_session(sid)
            if sess and sess.stage == "ready":
                break
            await asyncio.sleep(0.05)
        assert main_mod.relay.get_session(sid) is not None
        assert main_mod.relay.get_session(sid).stage == "ready"

        async with httpx.AsyncClient(base_url=render_http, timeout=15.0) as client:
            # Unauthorized request passes through to llama-server and returns 401
            r_unauth = await client.get(f"/r/{sid}/v1/models")
            assert r_unauth.status_code == 401

            # Authorized GET /v1/models
            r_models = await client.get(
                f"/r/{sid}/v1/models",
                headers={"Authorization": "Bearer sk-erun-live"},
            )
            assert r_models.status_code == 200
            assert r_models.json()["data"][0]["id"] == "inkling-mini"

            # CORS preflight works
            r_opt = await client.options(f"/r/{sid}/v1/chat/completions")
            assert r_opt.status_code == 204
            assert r_opt.headers["access-control-allow-origin"] == "*"

            # SSE streaming /v1/chat/completions delivers tokens & proxy anti-buffer headers
            collected = []
            async with client.stream(
                "POST",
                f"/r/{sid}/v1/chat/completions",
                headers={"Authorization": "Bearer sk-erun-live"},
                json={"model": "inkling-mini", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            ) as stream_resp:
                assert stream_resp.status_code == 200
                assert "text/event-stream" in stream_resp.headers["content-type"]
                assert stream_resp.headers.get("x-accel-buffering") == "no"
                async for line in stream_resp.aiter_lines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        part = json.loads(line[6:])
                        collected.append(part["choices"][0]["delta"]["content"])
            assert "".join(collected) == "ERUN ONLINE"

        # Remote shutdown closes WS cleanly
        await main_mod.relay.request_stop(sid)
        await asyncio.wait_for(ws_task, timeout=5.0)
    finally:
        stop_signal.set()
        if not ws_task.done():
            ws_task.cancel()
        server.should_exit = True
        await uv_task
        httpd.shutdown()
        httpd.server_close()
