"""Encrypted browser-cookie auth and signed Kaggle session tokens."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import asdict, dataclass
from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from app.config import COOKIE_MAX_AGE, SESSION_TTL_SECONDS


@dataclass(frozen=True)
class KaggleCredentials:
    username: str
    key: str | None = None
    api_token: str | None = None

    @property
    def auth_type(self) -> str:
        return "access_token" if self.api_token else "legacy_key"

    def masked_secret(self) -> str:
        raw = self.api_token or self.key or ""
        if len(raw) <= 8:
            return "****"
        return f"{raw[:4]}...{raw[-4:]}"


def _derive_fernet(secret: str) -> Fernet:
    digest = hashlib.sha256(f"erun-cookie:{secret}".encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def _derive_hmac_key(secret: str) -> bytes:
    return hashlib.sha256(f"erun-session:{secret}".encode("utf-8")).digest()


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def parse_credentials_input(
    *,
    kaggle_json: str | None = None,
    username: str | None = None,
    key: str | None = None,
    api_token: str | None = None,
) -> KaggleCredentials:
    """Parse flexible Kaggle credential inputs (kaggle.json, key, or KGAT_ token)."""
    raw_json = (kaggle_json or "").strip()
    user = (username or "").strip()
    secret_key = (key or "").strip()
    token = (api_token or "").strip()

    # Handle pasting full kaggle.json into either field.
    if not raw_json and secret_key.startswith("{"):
        raw_json = secret_key
        secret_key = ""

    if raw_json:
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid kaggle.json format (expected JSON object).") from exc
        if not isinstance(parsed, dict):
            raise ValueError("kaggle.json must be a JSON object.")
        user = str(parsed.get("username") or user or "").strip()
        token = str(parsed.get("token") or parsed.get("api_token") or token or "").strip()
        secret_key = str(parsed.get("key") or secret_key or "").strip()

    if secret_key.startswith("KGAT_") and not token:
        token = secret_key
        secret_key = ""

    if token:
        return KaggleCredentials(username=user, api_token=token)

    if not user or not secret_key:
        raise ValueError(
            "Provide Kaggle username + API key, paste kaggle.json, or paste a KGAT_ token."
        )
    return KaggleCredentials(username=user, key=secret_key)


def encrypt_credentials(creds: KaggleCredentials, secret: str) -> str:
    """Encrypt Kaggle credentials for storage in an HttpOnly browser cookie."""
    payload = json.dumps(asdict(creds), separators=(",", ":")).encode("utf-8")
    return _derive_fernet(secret).encrypt(payload).decode("ascii")


def decrypt_credentials(
    cookie_value: str | None,
    secret: str,
    max_age: int = COOKIE_MAX_AGE,
) -> KaggleCredentials | None:
    """Decrypt and validate Kaggle credentials from the browser cookie."""
    if not cookie_value:
        return None
    try:
        raw = _derive_fernet(secret).decrypt(cookie_value.encode("ascii"), ttl=max_age)
        data = json.loads(raw.decode("utf-8"))
        username = str(data.get("username") or "").strip()
        key = data.get("key")
        api_token = data.get("api_token")
        if not username or (not key and not api_token):
            return None
        return KaggleCredentials(
            username=username,
            key=str(key) if key else None,
            api_token=str(api_token) if api_token else None,
        )
    except (InvalidToken, ValueError, TypeError, json.JSONDecodeError):
        return None


def sign_session_claims(claims: dict[str, Any], secret: str) -> str:
    """Create a compact HMAC-signed session token embedded into the Kaggle runner."""
    body = dict(claims)
    body.setdefault("iat", int(time.time()))
    encoded = _b64url_encode(json.dumps(body, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(
        _derive_hmac_key(secret),
        encoded.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{encoded}.{_b64url_encode(sig)}"


def verify_session_claims(
    token: str | None,
    secret: str,
    *,
    expected_session_id: str | None = None,
    max_age: int = SESSION_TTL_SECONDS,
) -> dict[str, Any] | None:
    """Verify an HMAC-signed session token and return its decoded claims."""
    if not token or "." not in token:
        return None
    try:
        encoded, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(
            _derive_hmac_key(secret),
            encoded.encode("ascii"),
            hashlib.sha256,
        ).digest()
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        claims = json.loads(_b64url_decode(encoded).decode("utf-8"))
        if not isinstance(claims, dict):
            return None
        iat = int(claims.get("iat", 0))
        if iat <= 0 or (time.time() - iat) > max_age:
            return None
        if expected_session_id and claims.get("session_id") != expected_session_id:
            return None
        return claims
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
