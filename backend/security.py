"""
backend/security.py
What a public deployment needs that a local one does not:

  * ADMIN_TOKEN: when set, uploading and deleting documents need the header
    `X-Admin-Token: <token>`. Unset (the local default), they stay open.
  * Per-visitor question limits (QUERY_LIMIT_PER_MINUTE, QUERY_LIMIT_PER_DAY,
    QUERY_LIMIT_GLOBAL_PER_DAY), so one visitor cannot use up the LLM quota.
    0 or unset means no limit. A valid admin token skips them.
  * CORS_ORIGINS: which other websites may call the API from a browser.

Settings are read on every request, so tests (and a restart-free .env change in
development) see the current values.
"""

from __future__ import annotations
import hmac
import os
import threading
import time
from collections import defaultdict, deque
from typing import Callable, Deque, Dict, List, Optional, Tuple

from fastapi import HTTPException, Request

ADMIN_HEADER = "X-Admin-Token"
DEFAULT_CORS_ORIGINS = ["http://localhost:5173", "http://localhost:8080"]


# ── Admin token ───────────────────────────────────────────────────────────────

def _admin_token() -> str:
    return os.getenv("ADMIN_TOKEN", "").strip()


def admin_token_required() -> bool:
    return bool(_admin_token())


def is_admin(request: Request) -> bool:
    """True when no token is configured, or the request carries the right one."""
    expected = _admin_token()
    if not expected:
        return True
    given = request.headers.get(ADMIN_HEADER, "")
    return hmac.compare_digest(given.encode(), expected.encode())


async def require_admin(request: Request) -> None:
    """Dependency for endpoints that change data or spend ingestion quota."""
    if not is_admin(request):
        detail = ("This action needs the admin token." if not request.headers.get(ADMIN_HEADER)
                  else "The admin token is not correct.")
        raise HTTPException(status_code=401, detail=detail,
                            headers={"WWW-Authenticate": ADMIN_HEADER})


# ── Who is asking ─────────────────────────────────────────────────────────────

def client_ip(request: Request) -> str:
    """
    The visitor's address. Behind the bundled nginx (docker-compose.prod.yml)
    every request comes from nginx, which puts the real address in X-Real-IP;
    TRUST_PROXY_HEADERS=true says to use it. Never trust it when the API is
    reachable directly, since any client can send that header.

    A hosting provider's proxy names its own header: CLIENT_IP_HEADERS lists
    them in order of preference (render.yaml: CF-Connecting-IP, set by
    Cloudflare in front of Render, then X-Forwarded-For). For X-Forwarded-For
    the first entry is the visitor; a client can prepend a fake one there, so
    the per-visitor limit is a speed bump and QUERY_LIMIT_GLOBAL_PER_DAY is
    what caps the LLM spend.
    """
    for name in filter(None, (h.strip() for h in os.getenv("CLIENT_IP_HEADERS", "").split(","))):
        value = request.headers.get(name, "").split(",")[0].strip()
        if value:
            return value
    if os.getenv("TRUST_PROXY_HEADERS", "").lower() in ("1", "true", "yes"):
        real = request.headers.get("x-real-ip", "").strip()
        if real:
            return real
    return request.client.host if request.client else "unknown"


# ── Question limits ───────────────────────────────────────────────────────────

class SlidingWindowLimiter:
    """
    Counts events per key in sliding windows held in memory. One uvicorn worker
    (as the Docker image runs) sees every request; with several workers each
    keeps its own counts, so the real limit is that many times higher.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._events: Dict[Tuple[str, int], Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, rules: List[Tuple[str, int, int]]) -> Optional[int]:
        """
        Record one event if every (key, max_events, window_seconds) rule allows
        it; a rule with max_events <= 0 is off. Returns None when allowed (and
        counted under every rule), else the seconds until it would be allowed
        (and nothing is counted).
        """
        rules = [r for r in rules if r[1] > 0]
        now = self._clock()
        with self._lock:
            waits = []
            for key, max_events, window in rules:
                q = self._events[(key, window)]
                while q and q[0] <= now - window:
                    q.popleft()
                if len(q) >= max_events:
                    waits.append(int(q[0] + window - now) + 1)
            if waits:
                return max(waits)
            for key, _max, window in rules:
                self._events[(key, window)].append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


query_limiter = SlidingWindowLimiter()


def _int_env(name: str) -> int:
    try:
        return max(0, int(os.getenv(name, "0") or 0))
    except ValueError:
        return 0


async def limit_queries(request: Request) -> None:
    """Dependency for POST /query: 429 with Retry-After when a limit is reached."""
    if admin_token_required() and is_admin(request):
        return
    per_minute, per_day = _int_env("QUERY_LIMIT_PER_MINUTE"), _int_env("QUERY_LIMIT_PER_DAY")
    global_day = _int_env("QUERY_LIMIT_GLOBAL_PER_DAY")

    ip = f"ip:{client_ip(request)}"
    wait = query_limiter.check([(ip, per_minute, 60), (ip, per_day, 86400),
                                ("global", global_day, 86400)])
    if wait is not None:
        when = f"{wait} seconds" if wait < 120 else f"{wait // 60} minutes"
        raise HTTPException(
            status_code=429,
            detail=f"Question limit reached for this demo. Try again in about {when}.",
            headers={"Retry-After": str(wait)},
        )


# ── CORS ──────────────────────────────────────────────────────────────────────

def cors_origins() -> List[str]:
    """
    CORS_ORIGINS, comma-separated. The bundled setups serve the UI and the API
    from one origin, so they need nothing here; "*" allows every site.
    """
    raw = os.getenv("CORS_ORIGINS")
    if raw is None:
        return DEFAULT_CORS_ORIGINS
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
