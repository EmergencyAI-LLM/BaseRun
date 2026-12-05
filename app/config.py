"""Application configuration and verified Inkling-2-Mini / Kaggle constants."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from functools import lru_cache

MODEL_REPO = "unsloth/Inkling-2-Mini-GGUF"
MODEL_ALIAS = "inkling-mini"

QUANT_SPECS: dict[str, dict[str, str]] = {
    "UD-Q4_K_XL": {
        "filename": "Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "size": "17.63 GB",
        "label": "UD-Q4_K_XL (17.6 GB · Best Quality for Kaggle T4x2)",
    },
    "UD-IQ3_XXS": {
        "filename": "Inkling-2-Mini-UD-IQ3_XXS.gguf",
        "size": "11.66 GB",
        "label": "UD-IQ3_XXS (11.7 GB · Balanced Speed & Context)",
    },
    "UD-Q2_K_XL": {
        "filename": "Inkling-2-Mini-UD-Q2_K_XL.gguf",
        "size": "9.14 GB",
        "label": "UD-Q2_K_XL (9.1 GB · Fastest / Max Context)",
    },
}

DEFAULT_QUANT = "UD-Q4_K_XL"
DEFAULT_CTX_SIZE = 1048576
MIN_CTX_SIZE = 4096
MAX_CTX_SIZE = 1048576

UNSLOTH_LLAMA_TAG = "b12966-mix-e49c75f"
UNSLOTH_LLAMA_FALLBACK_URL = (
    f"https://github.com/unslothai/llama.cpp/releases/download/{UNSLOTH_LLAMA_TAG}/"
    f"app-{UNSLOTH_LLAMA_TAG}-linux-x64-cuda12-portable.tar.gz"
)
UNSLOTH_LLAMA_ASSET_SUFFIX = "linux-x64-cuda12-portable.tar.gz"

KAGGLE_MACHINE_SHAPE = "NvidiaTeslaT4"
DEFAULT_KERNEL_SLUG = "erun-inkling-2-mini"
DEFAULT_KERNEL_TITLE = "ERUN Inkling 2 Mini"

COOKIE_NAME = "erun_kaggle_auth"
COOKIE_MAX_AGE = 60 * 60 * 24 * 30  # 30 days
SESSION_TTL_SECONDS = 60 * 60 * 14  # 14 hours (covers max 12h Kaggle run + margin)

WS_CHUNK_BYTES = 64 * 1024
PROXY_FIRST_BYTE_TIMEOUT = 600.0
PROXY_STREAM_IDLE_TIMEOUT = 600.0


@dataclass(frozen=True)
class Settings:
    secret: str
    ephemeral_secret: bool


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return runtime settings, generating an ephemeral secret if unset."""
    env_secret = os.environ.get("ERUN_COOKIE_SECRET", "").strip()
    if env_secret:
        return Settings(secret=env_secret, ephemeral_secret=False)
    return Settings(secret=secrets.token_urlsafe(32), ephemeral_secret=True)
