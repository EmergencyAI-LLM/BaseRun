"""Generates the self-contained Kaggle T4x2 runner script and notebook JSON."""

from __future__ import annotations

import json
from typing import Any


_RUNNER_BODY = '''
import asyncio
import base64
import collections
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

WORK_ROOT = Path("/tmp/erun")
LLAMA_DIR = WORK_ROOT / "llama"
MODEL_DIR = WORK_ROOT / "models"
os.environ["HF_HOME"] = str(WORK_ROOT / "hf_cache")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

LOG_RING = collections.deque(maxlen=150)
LOG_LOCK = threading.Lock()


def add_log(line: str) -> None:
    text = line.rstrip("\\r\\n")
    if not text:
        return
    print(text, flush=True)
    with LOG_LOCK:
        LOG_RING.append(text)


def get_log_tail(n: int = 50) -> list[str]:
    with LOG_LOCK:
        return list(LOG_RING)[-n:]


def query_gpus() -> list[dict]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
    except Exception:
        return []

    gpus = []
    for raw in out.strip().splitlines():
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 6:
            continue
        gpus.append(
            {
                "index": parts[0],
                "name": parts[1],
                "total_mb": int(float(parts[2])),
                "used_mb": int(float(parts[3])),
                "free_mb": int(float(parts[4])),
                "util_pct": int(float(parts[5])),
            }
        )
    return gpus


def post_status(stage: str, message: str, gpus: list[dict] | None = None) -> bool:
    """Report boot status back to Render and return True if remote stop was requested."""
    url = f"{ERUN_CONFIG['callback_base_url'].rstrip('/')}/api/sessions/{ERUN_CONFIG['session_id']}/status"
    payload = {
        "stage": stage,
        "message": message,
        "gpus": gpus if gpus is not None else query_gpus(),
        "log_tail": get_log_tail(40),
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-ERUN-Token": ERUN_CONFIG["session_token"],
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return bool(body.get("stop", False))
    except Exception as exc:
        add_log(f"[ERUN] Status callback warning: {exc}")
        return False


def check_stop(stage: str, message: str, gpus: list[dict] | None = None) -> None:
    if post_status(stage, message, gpus=gpus):
        raise SystemExit("Stopped by user from ERUN dashboard.")


def resolve_llama_url() -> str:
    api_url = "https://api.github.com/repos/unslothai/llama.cpp/releases/latest"
    suffix = ERUN_CONFIG["llama_asset_suffix"]
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "ERUN-Kaggle-Runner"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for asset in data.get("assets", []):
            name = asset.get("name", "")
            if name.endswith(suffix):
                add_log(f"[ERUN] Resolved Unsloth llama.cpp release: {data.get('tag_name')} ({name})")
                return asset["browser_download_url"]
    except Exception as exc:
        add_log(f"[ERUN] GitHub latest lookup failed ({exc}); using pinned build.")
    return ERUN_CONFIG["llama_fallback_url"]


def prepare_llama() -> Path:
    existing = list(LLAMA_DIR.rglob("llama-server"))
    if existing:
        return existing[0]

    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    archive = WORK_ROOT / "llama.tar.gz"
    url = resolve_llama_url()
    add_log(f"[ERUN] Downloading llama.cpp from {url}")
    tmp = archive.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "ERUN-Kaggle-Runner"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(archive)

    add_log("[ERUN] Extracting llama.cpp...")
    with tarfile.open(archive, "r:gz") as bundle:
        try:
            bundle.extractall(LLAMA_DIR, filter="data")
        except TypeError:
            bundle.extractall(LLAMA_DIR)
    archive.unlink(missing_ok=True)

    matches = list(LLAMA_DIR.rglob("llama-server"))
    if not matches:
        raise RuntimeError("llama-server binary not found inside Unsloth release archive.")
    binary = matches[0]
    binary.chmod(binary.stat().st_mode | 0o111)
    return binary


def install_deps() -> None:
    add_log("[ERUN] Ensuring huggingface_hub and aiohttp are installed...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-input", "-U", "huggingface_hub", "aiohttp"],
        check=True,
    )


def prepare_model() -> tuple[Path, Path | None]:
    from huggingface_hub import hf_hub_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    repo_id = ERUN_CONFIG["model_repo"]
    filename = ERUN_CONFIG["model_filename"]
    add_log(f"[ERUN] Downloading {repo_id}/{filename} to /tmp/erun/models ...")
    model_path = Path(
        hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(MODEL_DIR))
    )
    mmproj_path = None
    if ERUN_CONFIG.get("vision"):
        add_log("[ERUN] Downloading mmproj-F16.gguf for vision...")
        mmproj_path = Path(
            hf_hub_download(repo_id=repo_id, filename="mmproj-F16.gguf", local_dir=str(MODEL_DIR))
        )
    return model_path, mmproj_path


def stream_process_logs(proc: subprocess.Popen) -> None:
    assert proc.stdout is not None
    for line in iter(proc.stdout.readline, ""):
        add_log(f"[llama] {line}")


def wait_for_llama_health(proc: subprocess.Popen, api_key: str, timeout_s: int = 900) -> None:
    url = "http://127.0.0.1:8080/health"
    deadline = time.monotonic() + timeout_s
    last_cb = 0.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = "\\n".join(get_log_tail(25))
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}:\\n{tail}")
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    add_log("[ERUN] llama-server is healthy and ready!")
                    try:
                        mreq = urllib.request.Request(
                            "http://127.0.0.1:8080/v1/models",
                            headers={"Authorization": f"Bearer {api_key}"},
                        )
                        with urllib.request.urlopen(mreq, timeout=5) as mresp:
                            mdata = json.loads(mresp.read().decode("utf-8"))
                            n_ctx = (
                                ((mdata.get("data") or [{}])[0].get("meta") or {}).get("n_ctx")
                            )
                            if n_ctx:
                                add_log(f"[ERUN] Effective context loaded: n_ctx={n_ctx}")
                    except Exception:
                        pass
                    return
        except Exception:
            pass

        now = time.monotonic()
        if now - last_cb >= 10.0:
            check_stop("starting_llama", "Loading Inkling-2-Mini weights into T4x2 VRAM...")
            last_cb = now
        time.sleep(2.0)

    raise TimeoutError("Timed out waiting 15 minutes for llama-server /health.")


async def run_ws_relay(llama_proc: subprocess.Popen) -> None:
    import aiohttp

    base = ERUN_CONFIG["callback_base_url"].rstrip("/")
    if base.startswith("https://"):
        ws_base = "wss://" + base[len("https://"):]
    elif base.startswith("http://"):
        ws_base = "ws://" + base[len("http://"):]
    else:
        ws_base = base
    ws_url = f"{ws_base}/ws/relay/{ERUN_CONFIG['session_id']}"

    stop_event = asyncio.Event()
    backoff = 2.0

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=20, sock_read=None),
        auto_decompress=False,
    ) as http_client:
        while not stop_event.is_set():
            if llama_proc.poll() is not None:
                raise RuntimeError(f"llama-server terminated unexpectedly (code {llama_proc.returncode})")

            try:
                add_log(f"[ERUN] Connecting WebSocket relay to {ws_url}")
                async with http_client.ws_connect(
                    ws_url,
                    heartbeat=20.0,
                    max_msg_size=16 * 1024 * 1024,
                ) as ws:
                    backoff = 2.0
                    ws_lock = asyncio.Lock()

                    async def ws_send(obj: dict) -> None:
                        text = json.dumps(obj, separators=(",", ":"))
                        async with ws_lock:
                            await ws.send_str(text)

                    await ws_send(
                        {
                            "type": "hello",
                            "session_token": ERUN_CONFIG["session_token"],
                            "gpus": query_gpus(),
                            "log_tail": get_log_tail(40),
                        }
                    )
                    add_log("[ERUN] Relay connected! Endpoint is LIVE on Render.")

                    active_reqs: dict[str, dict] = {}

                    async def forward_http(req_id: str, meta: dict, body_queue: asyncio.Queue) -> None:
                        method = meta.get("method", "GET")
                        path = meta.get("path", "/")
                        query = meta.get("query", "")
                        target = f"http://127.0.0.1:8080{path}"
                        if query:
                            target = f"{target}?{query}"

                        skip = {"host", "content-length", "transfer-encoding", "connection"}
                        headers = {
                            k: v
                            for k, v in (meta.get("headers") or {}).items()
                            if k.lower() not in skip
                        }

                        body_parts: list[bytes] = []
                        while True:
                            chunk = await body_queue.get()
                            if chunk is None:
                                break
                            body_parts.append(chunk)
                        body_bytes = b"".join(body_parts)
                        data = body_bytes if body_bytes or method not in ("GET", "HEAD", "OPTIONS", "DELETE") else None
                        if method in ("GET", "HEAD", "OPTIONS", "DELETE") and not body_bytes:
                            data = None

                        try:
                            async with http_client.request(
                                method,
                                target,
                                headers=headers,
                                data=data,
                                allow_redirects=False,
                            ) as resp:
                                resp_headers = [
                                    [k, v]
                                    for k, v in resp.headers.items()
                                    if k.lower() not in ("transfer-encoding", "connection", "keep-alive")
                                ]
                                await ws_send(
                                    {
                                        "type": "res_start",
                                        "req_id": req_id,
                                        "status": resp.status,
                                        "headers": resp_headers,
                                    }
                                )
                                async for chunk in resp.content.iter_any():
                                    if chunk:
                                        await ws_send(
                                            {
                                                "type": "res_chunk",
                                                "req_id": req_id,
                                                "data_b64": base64.b64encode(chunk).decode("ascii"),
                                            }
                                        )
                                await ws_send({"type": "res_end", "req_id": req_id})
                        except asyncio.CancelledError:
                            pass
                        except Exception as exc:
                            await ws_send({"type": "res_error", "req_id": req_id, "error": str(exc)})
                        finally:
                            active_reqs.pop(req_id, None)

                    async def telemetry_loop() -> None:
                        while not stop_event.is_set() and not ws.closed:
                            await asyncio.sleep(12.0)
                            if llama_proc.poll() is not None:
                                stop_event.set()
                                await ws_send(
                                    {
                                        "type": "fatal",
                                        "error": f"llama-server exited with code {llama_proc.returncode}",
                                        "log_tail": get_log_tail(40),
                                    }
                                )
                                await ws.close()
                                return
                            await ws_send(
                                {
                                    "type": "telemetry",
                                    "gpus": query_gpus(),
                                    "log_tail": get_log_tail(40),
                                }
                            )

                    tele_task = asyncio.create_task(telemetry_loop())
                    try:
                        async for msg in ws:
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                frame = json.loads(msg.data)
                                ftype = frame.get("type")
                                if ftype == "req_start":
                                    rid = frame["req_id"]
                                    q: asyncio.Queue = asyncio.Queue()
                                    t = asyncio.create_task(forward_http(rid, frame, q))
                                    active_reqs[rid] = {"queue": q, "task": t}
                                elif ftype == "req_body":
                                    entry = active_reqs.get(frame["req_id"])
                                    if entry:
                                        await entry["queue"].put(base64.b64decode(frame["data_b64"]))
                                elif ftype == "req_end":
                                    entry = active_reqs.get(frame["req_id"])
                                    if entry:
                                        await entry["queue"].put(None)
                                elif ftype == "req_cancel":
                                    entry = active_reqs.pop(frame["req_id"], None)
                                    if entry:
                                        entry["task"].cancel()
                                elif ftype == "shutdown":
                                    add_log("[ERUN] Shutdown command received from dashboard.")
                                    stop_event.set()
                                    break
                                elif ftype == "ping":
                                    await ws_send({"type": "pong"})
                            elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
                                break
                    finally:
                        tele_task.cancel()
                        for entry in list(active_reqs.values()):
                            entry["task"].cancel()
                        active_reqs.clear()

            except Exception as exc:
                add_log(f"[ERUN] Relay connection dropped: {exc}")

            if not stop_event.is_set():
                add_log(f"[ERUN] Reconnecting in {backoff:.0f}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.5, 15.0)


def run_ws_relay_in_thread(llama_proc: subprocess.Popen) -> None:
    """Run the async WS relay in a dedicated thread to avoid Jupyter's running loop."""
    err_box: list[BaseException] = []

    def _target() -> None:
        try:
            asyncio.run(run_ws_relay(llama_proc))
        except BaseException as exc:
            err_box.append(exc)

    thread = threading.Thread(target=_target, name="erun-ws-relay", daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(timeout=1.0)
    if err_box:
        raise err_box[0]


def main() -> None:
    add_log("[ERUN] Booting Inkling-2-Mini emergency server on Kaggle...")
    gpus = query_gpus()
    if not gpus:
        raise RuntimeError(
            "No NVIDIA GPU detected in this Kaggle session. Verify phone verification & GPU quota."
        )
    add_log(f"[ERUN] Detected GPUs: {json.dumps(gpus)}")
    check_stop("booting", f"Detected {len(gpus)}x {gpus[0]['name']}", gpus=gpus)

    check_stop("installing", "Installing huggingface_hub & aiohttp...", gpus=gpus)
    install_deps()

    check_stop("downloading_llama", "Fetching Unsloth llama.cpp CUDA 12 build...", gpus=gpus)
    llama_server = prepare_llama()

    check_stop(
        "downloading_model",
        f"Downloading {ERUN_CONFIG['model_repo']}/{ERUN_CONFIG['model_filename']}...",
        gpus=gpus,
    )
    model_path, mmproj_path = prepare_model()

    check_stop("starting_llama", "Starting llama-server across T4x2...", gpus=gpus)
    ctx_size = int(ERUN_CONFIG["ctx_size"])
    kv_type = "q4_0" if ctx_size > 131072 else "q8_0"
    add_log(f"[ERUN] Requesting ctx_size={ctx_size} with KV cache type={kv_type} (--fit on)")
    cmd = [
        str(llama_server),
        "--model", str(model_path),
        "--alias", ERUN_CONFIG["model_alias"],
        "--jinja",
        "--ctx-size", str(ctx_size),
        "--parallel", "1",
        "--split-mode", "layer",
        "--batch-size", "512",
        "--ubatch-size", "256",
        "--cache-type-k", kv_type,
        "--cache-type-v", kv_type,
        "--flash-attn", "on",
        "--fit", "on",
        "--fit-ctx", "32768",
        "--temp", "1.0",
        "--top-p", "1.0",
        "--top-k", "0",
        "--min-p", "0.0",
        "--api-key", ERUN_CONFIG["api_key"],
        "--host", "127.0.0.1",
        "--port", "8080",
    ]
    if mmproj_path is not None:
        cmd.extend(["--mmproj", str(mmproj_path)])

    env = os.environ.copy()
    lib_dir = str(llama_server.parent)
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    llama_proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    log_thread = threading.Thread(target=stream_process_logs, args=(llama_proc,), daemon=True)
    log_thread.start()

    try:
        wait_for_llama_health(llama_proc, ERUN_CONFIG["api_key"])
        run_ws_relay_in_thread(llama_proc)
    finally:
        add_log("[ERUN] Cleaning up llama-server...")
        if llama_proc.poll() is None:
            llama_proc.terminate()
            try:
                llama_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                llama_proc.kill()


if __name__ == "__main__":
    try:
        main()
        post_status("stopped", "Kaggle session stopped cleanly.")
    except SystemExit as exc:
        add_log(f"[ERUN] Exiting: {exc}")
        post_status("stopped", str(exc) or "Stopped.")
    except Exception as exc:
        add_log(f"[ERUN] FATAL ERROR: {exc}")
        post_status("error", str(exc))
        raise
'''


def build_runner_script(config: dict[str, Any]) -> str:
    """Render the complete Python runner script with injected ERUN_CONFIG."""
    cfg_json = json.dumps(config, indent=2)
    # Use json literal booleans/strings cleanly via json.loads so True/False never break.
    header = (
        "# ERUN Auto-Generated Kaggle Runner\n"
        "import json as _json\n"
        f"ERUN_CONFIG = _json.loads({json.dumps(cfg_json)})\n"
    )
    return header + _RUNNER_BODY


def build_notebook_json(config: dict[str, Any]) -> str:
    """Render a single-cell nbformat-4 Jupyter notebook for Kaggle."""
    script = build_runner_script(config)
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# ⚡ ERUN — Inkling-2-Mini Emergency Server\n",
                    "Auto-launched via ERUN Web Dashboard using Render HTTPS WebSocket Relay.",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": script,
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    return json.dumps(nb)
