"""
Simple sliding-window rate limiter backed by an in-memory dict.
For production, swap out with Redis (e.g. via fastapi-limiter).
"""
import time
from collections import defaultdict, deque
from typing import Optional

from fastapi import Request, HTTPException


class RateLimiter:
    def __init__(self, max_calls: int = 20, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window = window_seconds
        self._store: dict[str, deque] = defaultdict(deque)

    def _get_key(self, request: Request) -> str:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def check(self, request: Request) -> None:
        key = self._get_key(request)
        now = time.time()
        window_start = now - self.window
        q = self._store[key]

        # evict old timestamps
        while q and q[0] < window_start:
            q.popleft()

        if len(q) >= self.max_calls:
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please slow down.",
            )

        q.append(now)


#singleton instance
limiter = RateLimiter(max_calls=30, window_seconds=60)