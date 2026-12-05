# ⚡ ERUN — Emergency Inkling-2-Mini Launcher

Run **[Inkling-2-Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)** on **Kaggle's dual Tesla T4 (`T4 x2`, 32 GB VRAM)** servers in the background, controlled from a lightweight Web GUI hosted on **Render Free Web Services** with a built-in HTTPS WebSocket reverse tunnel and `/ping` keep-alive endpoint.

Not intended for daily production hosting—built for emergency coding sessions in **Cline**, **Unsloth Studio**, or any OpenAI-compatible client. MIT License.

---

## How It Works

```text
Cline / Unsloth Studio  ──HTTPS /v1 (SSE)──▶  Render Web Service (/r/<id>/v1)
                                                    ▲
                                                    │ Outbound WSS Relay
                                                    ▼
Web GUI (Cookie Auth)   ──Kaggle API Push──▶  Kaggle T4 x2 Background Kernel
                                              └─ Unsloth llama-server :8080
```

1. **One-Click Kaggle Cookie Auth:** Authenticate once in the Web GUI (`kaggle.json`, `username` + API key, or `KGAT_...` token). Credentials are encrypted with `ERUN_COOKIE_SECRET` and stored in an `HttpOnly` browser cookie—never written to Render's disk.
2. **Background Kaggle T4x2 Launch:** Clicking **Launch Inkling-2-Mini** pushes a private GPU notebook (`machine_shape: "NvidiaTeslaT4"`, `enable_internet: true`) to Kaggle.
3. **Instant HTTPS OpenAI Endpoint:** Once Unsloth's CUDA 12 `llama-server` (`b12966-mix-e49c75f` / latest) loads `Inkling-2-Mini-UD-Q4_K_XL.gguf`, the Kaggle runner opens an outbound WebSocket back to Render and exposes your live endpoint immediately:
   - **Base URL:** `https://<your-app>.onrender.com/r/<session_id>/v1`
   - **API Key:** `sk-erun-...` (generated per run)
   - **Model ID:** `inkling-mini`
4. **`/ping` Keep-Alive:** Render Free Web Services spin down after 15 minutes without traffic. Point UptimeRobot or cron-job.org at `https://<your-app>.onrender.com/ping` every 10 minutes to keep the service warm (`200 OK` HTML in browsers, JSON for monitors or `/ping?format=json`).

---

## Deploy to Render (Free Web Service)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/EmergencyAI-LLM/BaseRun)

Or create a **Web Service** manually on Render using [`Dockerfile`](Dockerfile) and [`render.yaml`](render.yaml):
- **Runtime:** Docker (`runtime: docker`, `dockerfilePath: ./Dockerfile`)
- **Health Check Path:** `/ping`
- **Port:** `10000` (binds `$PORT` automatically)
- **Environment Variable:** `ERUN_COOKIE_SECRET` (auto-generated via `generateValue: true` in `render.yaml`)

---

## Kaggle Prerequisites

1. Create an API key or `KGAT_...` token at `https://www.kaggle.com/settings` (**API → Create New Token**).
2. Complete **Phone Verification** in Kaggle Settings—Kaggle requires phone verification to enable `enable_internet: true` and GPU accelerators on background notebooks.

---

## Local Development & Tests

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt pytest aiohttp
uvicorn app.main:app --reload --port 8000
```

Run tests:

```bash
python -m pytest -v
```
