# src/middleware/rate_limit.py (Section 19.7)
import asyncio
import time
from collections import defaultdict

from fastapi import Depends, HTTPException, Request

from src.middleware.auth import verify_api_key


class RateLimiter:
    """
    Token-bucket / sliding-window rate limiter keyed by API key or IP.
    Coroutine-safe with asyncio.Lock.
    """

    def __init__(self, requests_per_minute: int = 60):
        self.rpm = requests_per_minute
        self._buckets: dict[str, list[float]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> None:
        async with self._lock:
            now = time.time()
            window = now - 60.0
            self._buckets[key] = [t for t in self._buckets[key] if t > window]
            if len(self._buckets[key]) >= self.rpm:
                oldest = self._buckets[key][0]
                retry_in = round(60.0 - (now - oldest), 1)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded. Retry after {retry_in}s.",
                    headers={"Retry-After": str(retry_in)},
                )
            self._buckets[key].append(now)


rate_limiter = RateLimiter(requests_per_minute=60)


async def rate_limit_dep(
    req: Request, api_key: str = Depends(verify_api_key)
) -> str:
    await rate_limiter.check(api_key)
    return api_key
