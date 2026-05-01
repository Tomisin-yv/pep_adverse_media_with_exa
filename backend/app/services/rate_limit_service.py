"""Rate-limiting service for the screening API.

Enforces a per-user hourly cap on screening requests using a Redis counter with
a one-hour TTL.  The counter is incremented atomically on each request; when it
exceeds the configured limit, an HTTP 429 is raised immediately so no downstream
work (Exa searches, LLM calls) is performed for the rejected request.

Design notes
------------
- The Redis key format is ``rate_limit:screenings:<user_id>``.
- The TTL is set to 3600 seconds (1 hour) on the *first* increment of a new
  window, creating a sliding-window approximation.
- ``decode_responses=True`` ensures Redis returns Python strings rather than
  raw bytes, which simplifies counter comparison.
- The ``redis_client`` is module-level so the connection pool is shared across
  all requests in the same process.
"""

from fastapi import HTTPException
from redis.asyncio import from_url

from backend.app.config import settings

# Shared async Redis client.  Initialised once at module import so the
# connection pool is reused across all calls rather than opened per request.
redis_client = from_url(settings.redis_url, decode_responses=True)


async def enforce_screening_rate_limit(user_id: str) -> None:
    """Atomically increment the user's screening counter and reject if over the hourly limit.

    Uses a Redis INCR + EXPIRE pattern:
        1. ``INCR key`` — atomically increments (or initialises to 1) the counter.
        2. On the first increment (``current == 1``), set a 3600-second TTL so
           the key expires after one hour, resetting the window automatically.
        3. If the counter exceeds ``settings.rate_limit_screenings_per_hour``,
           raise HTTP 429 to abort the request before any expensive work begins.

    The TTL is only set on the first increment to avoid resetting the window
    on every request (which would turn it into a never-expiring counter for
    busy users).

    Args:
        user_id: The authenticated user's identifier (e.g. UUID string from the
                 JWT token).  Used as the Redis key suffix.

    Raises:
        fastapi.HTTPException: HTTP 429 with detail ``"Hourly screening limit exceeded"``
                               when the user has exceeded their per-hour quota.
    """
    key = f"rate_limit:screenings:{user_id}"

    # INCR is atomic — safe for concurrent requests from the same user.
    current = await redis_client.incr(key)

    # Set the expiry only on the first increment to start the one-hour window.
    # Subsequent increments within the same window leave the TTL untouched.
    if current == 1:
        await redis_client.expire(key, 3600)

    if current > settings.rate_limit_screenings_per_hour:
        raise HTTPException(status_code=429, detail="Hourly screening limit exceeded")