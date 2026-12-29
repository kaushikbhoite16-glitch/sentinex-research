from __future__ import annotations

from collections import defaultdict, deque
from threading import Lock
import time
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import settings


class SlidingWindowRateLimiter(BaseHTTPMiddleware):
    """Lightweight in-memory per-IP rate limiter for API protection."""

    def __init__(self, app) -> None:
        super().__init__(app)
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = Lock()

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if not path.startswith("/api") or path == "/api/health":
            return await call_next(request)

        forwarded = request.headers.get("x-forwarded-for")
        client_ip = (
            forwarded.split(",")[0].strip()
            if forwarded
            else (request.client.host if request.client else "unknown")
        )

        is_sensitive = path in ("/api/auth/login", "/api/model/retrain") or path.startswith(
            "/api/model/rollback"
        )
        bucket_type = "sensitive" if is_sensitive else "general"
        limit = (
            settings.sensitive_rate_limit_per_minute
            if is_sensitive
            else settings.rate_limit_per_minute
        )

        now = time.monotonic()
        cutoff = now - 60.0
        key = (client_ip, bucket_type)

        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(60 - (now - q[0])))
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Rate limit exceeded. Please retry shortly.",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after)},
                )
            q.append(now)

        return await call_next(request)
