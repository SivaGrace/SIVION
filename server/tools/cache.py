"""Redis cache with in-memory fallback and Redis-compatible operations."""

import json
import logging
import os
import time

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
CACHE_PREFIX = "nanban:"
DEFAULT_TTL = 600

# After a failed connection, don't retry Redis for this many seconds.
REDIS_RETRY_DELAY = 30

# Prune expired in-memory cache entries once the dict grows past this size.
MEMORY_CACHE_LIMIT = 500

_memory_cache = {}
_memory_lists = {}
_memory_hashes = {}
_request_counts = {}

_redis = None
_redis_retry_at = 0.0


async def get_redis():
    """Return a Redis client, or None when unavailable (with back-off)."""
    global _redis, _redis_retry_at

    # Reuse the existing connection. If it has died, the failing operation
    # calls _drop_redis(), which makes the next call reconnect.
    if _redis is not None:
        return _redis

    if time.monotonic() < _redis_retry_at:
        return None

    try:
        from redis.asyncio import Redis

        client = Redis.from_url(
            REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )

        await client.ping()
        _redis = client
        logger.info("Redis connected")
        return _redis

    except Exception as exc:
        _redis_retry_at = time.monotonic() + REDIS_RETRY_DELAY
        logger.warning("Redis unavailable; using memory fallback: %s", exc)
        return None


async def _drop_redis():
    """Forget a broken Redis connection and back off before reconnecting."""
    global _redis, _redis_retry_at

    client, _redis = _redis, None
    _redis_retry_at = time.monotonic() + REDIS_RETRY_DELAY

    if client is not None:
        try:
            await client.aclose()
        except Exception:
            pass


def _prune_memory_cache():
    """Remove expired entries so the in-memory cache cannot grow forever."""
    if len(_memory_cache) <= MEMORY_CACHE_LIMIT:
        return

    now = time.monotonic()

    for key in [k for k, (_, exp) in _memory_cache.items() if exp <= now]:
        _memory_cache.pop(key, None)


def _normalize_slice_bounds(length: int, start: int, end: int) -> tuple[int, int] | None:
    """Convert inclusive Redis-style start/end indexes into non-negative slice bounds."""
    if length <= 0:
        return None

    if start < 0:
        start = max(0, length + start)
    if end < 0:
        end = length + end

    if start < 0:
        start = 0
    if end >= length:
        end = length - 1
    if start > end or end < 0:
        return None

    return start, end


async def cache_get(key: str):
    """Get cached JSON data."""
    redis = await get_redis()

    if redis:
        try:
            value = await redis.get(CACHE_PREFIX + key)

            if value is not None:
                return json.loads(value)

        except Exception as exc:
            logger.warning("Redis read failed: %s", exc)
            await _drop_redis()

    item = _memory_cache.get(key)

    if item is None:
        return None

    value, expires_at = item

    if time.monotonic() >= expires_at:
        _memory_cache.pop(key, None)
        return None

    return value


async def cache_set(key: str, value, ttl: int = DEFAULT_TTL):
    """Save JSON-compatible data."""
    ttl = max(1, int(ttl))

    _prune_memory_cache()
    _memory_cache[key] = (value, time.monotonic() + ttl)

    redis = await get_redis()

    if redis:
        try:
            await redis.set(
                CACHE_PREFIX + key,
                json.dumps(value, ensure_ascii=False),
                ex=ttl,
            )
        except Exception as exc:
            logger.warning("Redis write failed: %s", exc)
            await _drop_redis()


async def cache_delete(key: str):
    """Delete a cached JSON key from Redis and memory fallback."""
    _memory_cache.pop(key, None)
    redis = await get_redis()

    if redis:
        try:
            await redis.delete(CACHE_PREFIX + key)
        except Exception as exc:
            logger.warning("Redis delete failed: %s", exc)
            await _drop_redis()


async def allow_request(
    key: str = "web_search",
    limit: int = 20,
    window: int = 60,
) -> bool:
    """Limit requests within a fixed time window."""
    allowed, _ = await check_rate_limit(key=key, limit=limit, window=window)
    return allowed


async def check_rate_limit(
    key: str = "web_search",
    limit: int = 20,
    window: int = 60,
) -> tuple[bool, int]:
    """Limit requests within a fixed time window; returns (allowed, retry_after_sec)."""
    limit = max(1, int(limit))
    window = max(1, int(window))

    redis = await get_redis()

    if redis:
        try:
            redis_key = f"{CACHE_PREFIX}rate:{key}"
            count = int(await redis.incr(redis_key))

            if count == 1 or await redis.ttl(redis_key) == -1:
                await redis.expire(redis_key, window)

            ttl = await redis.ttl(redis_key)
            retry_after = ttl if isinstance(ttl, int) and ttl > 0 else window
            return (count <= limit, 0 if count <= limit else retry_after)

        except Exception as exc:
            logger.warning("Redis rate limit failed: %s", exc)
            await _drop_redis()

    now = time.monotonic()
    count, expires = _request_counts.get(key, (0, now + window))

    if now >= expires:
        count, expires = 0, now + window

    count += 1
    _request_counts[key] = (count, expires)
    retry_after = max(1, int(expires - now))
    return (count <= limit, 0 if count <= limit else retry_after)


class CacheClient:
    """Redis-compatible interface used by existing tools and persistent stores."""

    async def delete(self, *keys: str):
        for k in keys:
            _memory_lists.pop(k, None)
            _memory_hashes.pop(k, None)
            _memory_cache.pop(k, None)

        redis = await get_redis()
        if redis and keys:
            try:
                await redis.delete(*keys)
            except Exception as exc:
                logger.warning("Redis DEL failed: %s", exc)
                await _drop_redis()

    async def llen(self, key: str) -> int:
        redis = await get_redis()

        if redis:
            try:
                return await redis.llen(key)
            except Exception as exc:
                logger.warning("Redis LLEN failed: %s", exc)
                await _drop_redis()

        return len(_memory_lists.get(key, []))

    async def rpush(self, key: str, *values: str):
        if not values:
            return await self.llen(key)

        redis = await get_redis()

        if redis:
            try:
                return await redis.rpush(key, *values)
            except Exception as exc:
                logger.warning("Redis RPUSH failed: %s", exc)
                await _drop_redis()

        items = _memory_lists.setdefault(key, [])
        items.extend(values)
        return len(items)

    async def ltrim(self, key: str, start: int, end: int):
        redis = await get_redis()

        if redis:
            try:
                return await redis.ltrim(key, start, end)
            except Exception as exc:
                logger.warning("Redis LTRIM failed: %s", exc)
                await _drop_redis()

        items = _memory_lists.get(key, [])
        bounds = _normalize_slice_bounds(len(items), start, end)
        if bounds is None:
            _memory_lists[key] = []
        else:
            s, e = bounds
            _memory_lists[key] = items[s : e + 1]
        return True

    async def lrange(self, key: str, start: int, end: int):
        redis = await get_redis()

        if redis:
            try:
                return await redis.lrange(key, start, end)
            except Exception as exc:
                logger.warning("Redis LRANGE failed: %s", exc)
                await _drop_redis()

        items = _memory_lists.get(key, [])
        bounds = _normalize_slice_bounds(len(items), start, end)
        if bounds is None:
            return []
        s, e = bounds
        return items[s : e + 1]

    async def hset(self, name: str, field: str, value: str):
        redis = await get_redis()

        if redis:
            try:
                return await redis.hset(name, field, value)
            except Exception as exc:
                logger.warning("Redis HSET failed: %s", exc)
                await _drop_redis()

        bucket = _memory_hashes.setdefault(name, {})
        is_new = field not in bucket
        bucket[field] = value
        return 1 if is_new else 0

    async def hget(self, name: str, field: str):
        redis = await get_redis()

        if redis:
            try:
                return await redis.hget(name, field)
            except Exception as exc:
                logger.warning("Redis HGET failed: %s", exc)
                await _drop_redis()

        return _memory_hashes.get(name, {}).get(field)

    async def hgetall(self, name: str) -> dict[str, str]:
        redis = await get_redis()

        if redis:
            try:
                return await redis.hgetall(name)
            except Exception as exc:
                logger.warning("Redis HGETALL failed: %s", exc)
                await _drop_redis()

        return dict(_memory_hashes.get(name, {}))

    async def hdel(self, name: str, *fields: str) -> int:
        if not fields:
            return 0

        redis = await get_redis()

        if redis:
            try:
                return await redis.hdel(name, *fields)
            except Exception as exc:
                logger.warning("Redis HDEL failed: %s", exc)
                await _drop_redis()

        bucket = _memory_hashes.get(name, {})
        removed = 0
        for f in fields:
            if f in bucket:
                bucket.pop(f)
                removed += 1
        return removed


# Backward compatibility:
# Existing tools can continue using: from server.tools.cache import r
r = CacheClient()


async def close_cache():
    """Close Redis connection on shutdown."""
    global _redis

    client, _redis = _redis, None

    if client is not None:
        try:
            await client.aclose()
        except Exception as exc:
            logger.warning("Redis shutdown failed: %s", exc)