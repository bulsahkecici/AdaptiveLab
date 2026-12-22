"""API keys, sent in the `X-API-Key` header."""

from __future__ import annotations

import hmac

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from app.core.config import settings

_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="Not needed when the API runs without keys")


def _matches(sent: str | None, expected: str) -> bool:
    # Bytes, because compare_digest refuses non-ASCII text.
    return bool(expected) and hmac.compare_digest((sent or "").encode(), expected.encode())


def require_admin(key: str | None = Security(_header)) -> None:
    if not settings.admin_api_key or _matches(key, settings.admin_api_key):
        return
    if _matches(key, settings.serving_api_key):
        raise HTTPException(403, "this key may only request decisions and report outcomes")
    raise HTTPException(401, "a valid X-API-Key header is required")


def require_serving(key: str | None = Security(_header)) -> None:
    if not settings.admin_api_key or _matches(key, settings.serving_api_key) or _matches(key, settings.admin_api_key):
        return
    raise HTTPException(401, "a valid X-API-Key header is required")
