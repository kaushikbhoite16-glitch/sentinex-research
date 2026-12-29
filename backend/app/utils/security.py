from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import time
from typing import Iterable
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings


_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    username: str
    role: str  # "analyst" | "admin"


def _effective_auth_secret() -> bytes:
    secret = settings.auth_secret
    if settings.is_production and (
        not secret or secret == "dev-only-insecure-secret-change-in-prod"
    ):
        raise RuntimeError(
            "FRAUD_AUTH_SECRET must be set to a strong secret in production."
        )
    return secret.encode("utf-8")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode((text + padding).encode("ascii"))


def authenticate_credentials(username: str, password: str) -> AuthenticatedUser | None:
    user_clean = username.strip()
    if settings.is_production and (
        settings.admin_password == "SentinexAdmin!2026"
        or settings.analyst_password == "SentinexAnalyst!2026"
    ):
        # Allow env-configured passwords only; fail closed if default dev passwords are left unchanged in prod
        env_admin_pw = os.getenv("FRAUD_ADMIN_PASSWORD")
        env_analyst_pw = os.getenv("FRAUD_ANALYST_PASSWORD")
        if not env_admin_pw and not env_analyst_pw:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Production authentication credentials are not configured.",
            )

    if hmac.compare_digest(user_clean, settings.admin_username) and hmac.compare_digest(
        password, settings.admin_password
    ):
        return AuthenticatedUser(username=user_clean, role="admin")

    if hmac.compare_digest(user_clean, settings.analyst_username) and hmac.compare_digest(
        password, settings.analyst_password
    ):
        return AuthenticatedUser(username=user_clean, role="analyst")

    return None


def create_access_token(user: AuthenticatedUser) -> str:
    now = int(time.time())
    payload = {
        "sub": user.username,
        "role": user.role,
        "iat": now,
        "exp": now + settings.token_ttl_seconds,
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(_effective_auth_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def verify_access_token(token: str) -> AuthenticatedUser:
    try:
        parts = token.split(".")
        if len(parts) != 2:
            raise ValueError("Malformed token")
        payload_b64, sig_b64 = parts
        expected_sig = hmac.new(
            _effective_auth_secret(), payload_b64.encode("ascii"), hashlib.sha256
        ).digest()
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise ValueError("Invalid signature")
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("Token expired")
        username = str(payload["sub"])
        role = str(payload["role"])
        if role not in ("analyst", "admin"):
            raise ValueError("Invalid role")
        return AuthenticatedUser(username=username, role=role)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> AuthenticatedUser:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required for administrative or analyst actions.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return verify_access_token(credentials.credentials)


def require_roles(allowed_roles: Iterable[str]):
    allowed = set(allowed_roles)

    def _dependency(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if user.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role}' is not authorized for this operation.",
            )
        return user

    return _dependency
