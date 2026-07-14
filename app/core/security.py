"""
Security — API key authentication + Redis rate limiting middleware.

Usage in FastAPI:
    from app.core.security import require_api_key, RateLimitMiddleware
    app.add_middleware(RateLimitMiddleware)

    @router.post("/upload")
    async def upload(api_key: str = Depends(require_api_key)):
        ...

API keys are stored as bcrypt hashes in the DB or as a comma-separated
env var API_KEYS for simple single-tenant setups.
"""
import time
import hashlib
import logging
from typing import Optional

from fastapi import HTTPException, Security, Request
from fastapi.security import APIKeyHeader
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.core.config import settings

logger = logging.getLogger(__name__)

# ── API key header scheme ─────────────────────────────────────────────────────

API_KEY_HEADER = APIKeyHeader(name=settings.API_KEY_HEADER, auto_error=False)

# Simple in-process key store — replace with DB lookup in production
_VALID_KEYS: set[str] = set()


def load_api_keys_from_env():
    """
    Load comma-separated API keys from the API_KEYS env var.
    Stores SHA-256 hashes so plaintext keys never sit in memory.
    """
    import os
    raw = os.getenv("API_KEYS", "")
    for key in raw.split(","):
        key = key.strip()
        if key:
            _VALID_KEYS.add(hashlib.sha256(key.encode()).hexdigest())
    logger.info(f"Loaded {len(_VALID_KEYS)} API key(s)")


async def require_api_key(api_key: Optional[str] = Security(API_KEY_HEADER)):
    """
    FastAPI dependency — validates the X-API-Key header.
    Raises 401 if missing or invalid.
    Skip validation entirely when API_KEYS env var is empty (dev mode).
    """
    if not _VALID_KEYS:
        # Dev mode — no keys configured, allow all
        return "dev"

    if api_key is None:
        raise HTTPException(status_code=401, detail="API key required")

    hashed = hashlib.sha256(api_key.encode()).hexdigest()
    if hashed not in _VALID_KEYS:
        raise HTTPException(status_code=403, detail="Invalid API key")

    return api_key


# ── Rate limiting middleware ───────────────────────────────────────────────────

class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Sliding-window rate limiter backed by Redis.
    Falls back to an in-process dict if Redis is unavailable (dev mode).

    Default: 30 requests per minute per IP (configurable via settings).
    """

    WINDOW_SECONDS = 60
    EXCLUDED_PATHS = {"/api/v1/health", "/api/v1/health/ready", "/docs", "/openapi.json"}

    def __init__(self, app, limit: int = None):
        super().__init__(app)
        self.limit = limit or settings.RATE_LIMIT_PER_MINUTE
        self._redis = None
        self._local_counts: dict[str, list[float]] = {}  # fallback

    def _get_redis(self):
        if self._redis is None:
            try:
                import redis.asyncio as aioredis
                import os
                self._redis = aioredis.from_url(
                    os.getenv("REDIS_URL", "redis://localhost:6379/0"),
                    decode_responses=True,
                )
            except Exception:
                pass
        return self._redis

    async def dispatch(self, request: Request, call_next):
        if request.url.path in self.EXCLUDED_PATHS:
            return await call_next(request)

        ip = request.client.host or "unknown"
        key = f"ratelimit:{ip}"
        now = time.time()

        redis = self._get_redis()

        if redis:
            # Redis sliding window
            try:
                pipe = redis.pipeline()
                pipe.zremrangebyscore(key, 0, now - self.WINDOW_SECONDS)
                pipe.zadd(key, {str(now): now})
                pipe.zcard(key)
                pipe.expire(key, self.WINDOW_SECONDS)
                results = await pipe.execute()
                count = results[2]
            except Exception:
                count = 0  # Redis error → allow request
        else:
            # In-memory fallback
            timestamps = self._local_counts.get(ip, [])
            timestamps = [t for t in timestamps if t > now - self.WINDOW_SECONDS]
            timestamps.append(now)
            self._local_counts[ip] = timestamps
            count = len(timestamps)

        if count > self.limit:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": f"Rate limit exceeded. Max {self.limit} requests per minute.",
                    "retry_after": self.WINDOW_SECONDS,
                },
                headers={"Retry-After": str(self.WINDOW_SECONDS)},
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.limit)
        response.headers["X-RateLimit-Remaining"] = str(max(0, self.limit - count))
        return response