"""Stateless per-request Kaggle API service powered by kagglesdk."""

from __future__ import annotations

import re
from datetime import timedelta
from typing import Any

import requests
from kagglesdk.kaggle_client import KaggleClient
from kagglesdk.kernels.types.kernels_api_service import (
    ApiGetAcceleratorQuotaStatisticsRequest,
    ApiGetKernelSessionStatusRequest,
    ApiSaveKernelRequest,
)
from kagglesdk.security.types.oauth_service import IntrospectTokenRequest

from app.auth import KaggleCredentials
from app.config import (
    DEFAULT_KERNEL_SLUG,
    KAGGLE_MACHINE_SHAPE,
    MODEL_ALIAS,
    MODEL_REPO,
    QUANT_SPECS,
    UNSLOTH_LLAMA_ASSET_SUFFIX,
    UNSLOTH_LLAMA_FALLBACK_URL,
)
from app.kaggle_runner_template import build_notebook_json


class KaggleServiceError(Exception):
    """Domain error returned when Kaggle rejects auth or kernel operations."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def sanitize_slug(slug: str | None) -> tuple[str, str]:
    """Normalize a Kaggle kernel slug and derive a matching title."""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", (slug or "").strip().lower()).strip("-")
    if len(cleaned) < 5:
        cleaned = DEFAULT_KERNEL_SLUG
    title = " ".join(part.capitalize() for part in cleaned.split("-") if part)
    if len(title) < 5:
        title = "Erun Inkling 2 Mini"
    return cleaned, title


def _make_client(creds: KaggleCredentials) -> KaggleClient:
    if creds.api_token:
        return KaggleClient(api_token=creds.api_token)
    return KaggleClient(username=creds.username, password=creds.key)


def _td_hours(value: timedelta | None) -> float | None:
    if value is None:
        return None
    return round(value.total_seconds() / 3600.0, 2)


def _format_quota(resp: Any) -> dict[str, Any]:
    gpu = getattr(resp, "gpu_quota", None)
    if gpu is None:
        return {}
    used = _td_hours(getattr(gpu, "time_used", None)) or 0.0
    reserved = _td_hours(getattr(gpu, "time_reserved", None)) or 0.0
    total = _td_hours(getattr(gpu, "total_time_allowed", None))
    remaining = round(max(0.0, total - used - reserved), 2) if total is not None else None
    refresh = getattr(resp, "quota_refresh_time", None)
    return {
        "used_hours": used,
        "reserved_hours": reserved,
        "total_hours": total,
        "remaining_hours": remaining,
        "refresh_time": refresh.isoformat() if refresh else None,
    }


def _http_error_message(exc: requests.exceptions.HTTPError, default: str) -> KaggleServiceError:
    status = exc.response.status_code if exc.response is not None else 502
    detail = ""
    if exc.response is not None:
        try:
            body = exc.response.json()
            detail = str(body.get("message") or body.get("error") or "")
        except Exception:
            detail = (exc.response.text or "")[:240]
    if status in (401, 403):
        return KaggleServiceError(
            "Kaggle authentication failed (401/403). Check your username, API key, or KGAT_ token.",
            status_code=401,
        )
    msg = f"{default}: {detail}" if detail else default
    return KaggleServiceError(msg, status_code=400 if 400 <= status < 500 else 502)


def verify_credentials(creds: KaggleCredentials) -> tuple[KaggleCredentials, dict[str, Any]]:
    """Validate Kaggle credentials and return normalized creds + GPU quota."""
    resolved = creds
    try:
        with _make_client(creds) as client:
            if creds.api_token:
                intro_req = IntrospectTokenRequest()
                intro_req.token = creds.api_token
                introspect = client.security.oauth_client.introspect_token(intro_req)
                if not getattr(introspect, "active", False) or not getattr(introspect, "username", ""):
                    raise KaggleServiceError("Kaggle access token is invalid or expired.", status_code=401)
                resolved = KaggleCredentials(
                    username=introspect.username,
                    api_token=creds.api_token,
                )

            quota_resp = client.kernels.kernels_api_client.get_accelerator_quota_statistics(
                ApiGetAcceleratorQuotaStatisticsRequest()
            )
            return resolved, _format_quota(quota_resp)
    except KaggleServiceError:
        raise
    except requests.exceptions.HTTPError as exc:
        raise _http_error_message(exc, "Kaggle credential check failed") from exc
    except Exception as exc:
        raise KaggleServiceError(f"Unable to reach Kaggle API: {exc}", status_code=502) from exc


def push_erun_notebook(
    creds: KaggleCredentials,
    *,
    session_id: str,
    session_token: str,
    api_key: str,
    callback_base_url: str,
    quant: str,
    ctx_size: int,
    vision: bool,
    slug: str | None = None,
) -> dict[str, Any]:
    """Push and launch the ERUN Inkling-2-Mini notebook on Kaggle T4x2."""
    if quant not in QUANT_SPECS:
        raise KaggleServiceError(f"Unsupported quant '{quant}'.", status_code=400)

    clean_slug, title = sanitize_slug(slug)
    runner_cfg = {
        "session_id": session_id,
        "session_token": session_token,
        "api_key": api_key,
        "callback_base_url": callback_base_url,
        "model_repo": MODEL_REPO,
        "model_alias": MODEL_ALIAS,
        "model_filename": QUANT_SPECS[quant]["filename"],
        "quant": quant,
        "ctx_size": ctx_size,
        "vision": vision,
        "llama_asset_suffix": UNSLOTH_LLAMA_ASSET_SUFFIX,
        "llama_fallback_url": UNSLOTH_LLAMA_FALLBACK_URL,
    }
    nb_text = build_notebook_json(runner_cfg)

    req = ApiSaveKernelRequest()
    req.slug = f"{creds.username}/{clean_slug}"
    req.new_title = title
    req.text = nb_text
    req.language = "python"
    req.kernel_type = "notebook"
    req.is_private = True
    req.enable_gpu = True
    req.enable_tpu = False
    req.enable_internet = True
    req.machine_shape = KAGGLE_MACHINE_SHAPE

    try:
        with _make_client(creds) as client:
            resp = client.kernels.kernels_api_client.save_kernel(req)
    except requests.exceptions.HTTPError as exc:
        raise _http_error_message(exc, "Kaggle refused notebook push") from exc
    except Exception as exc:
        raise KaggleServiceError(f"Failed to push notebook to Kaggle: {exc}", status_code=502) from exc

    err = getattr(resp, "error", "")
    if err:
        hint = ""
        if "phone" in err.lower() or "internet" in err.lower():
            hint = " (Ensure phone verification is completed at kaggle.com/settings.)"
        raise KaggleServiceError(f"Kaggle kernel error: {err}{hint}", status_code=400)

    url = getattr(resp, "url", "") or f"https://www.kaggle.com/code/{creds.username}/{clean_slug}"
    return {
        "ref": getattr(resp, "ref", "") or f"{creds.username}/{clean_slug}",
        "url": url,
        "version_number": getattr(resp, "version_number", 0),
        "slug": clean_slug,
    }


def get_kernel_status(creds: KaggleCredentials, owner: str, slug: str) -> dict[str, Any]:
    """Query Kaggle kernel session status."""
    req = ApiGetKernelSessionStatusRequest()
    req.user_name = owner
    req.kernel_slug = slug
    try:
        with _make_client(creds) as client:
            resp = client.kernels.kernels_api_client.get_kernel_session_status(req)
    except requests.exceptions.HTTPError as exc:
        raise _http_error_message(exc, "Failed to query Kaggle kernel status") from exc
    except Exception as exc:
        raise KaggleServiceError(f"Failed to query Kaggle kernel status: {exc}", status_code=502) from exc

    status_enum = getattr(resp, "status", None)
    status_name = status_enum.name.lower() if hasattr(status_enum, "name") else str(status_enum).lower()
    return {
        "status": status_name,
        "failure_message": getattr(resp, "failure_message", "") or "",
    }
