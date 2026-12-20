from __future__ import annotations

import math
import time
from dataclasses import dataclass

from redis.asyncio import Redis

# Atomic token-bucket Lua script executed inside Redis.
# KEYS[1] = bucket hash key
# ARGV[1] = capacity (max tokens)
# ARGV[2] = refill_per_second
# ARGV[3] = now_unix_seconds (float)
# ARGV[4] = requested_tokens
# Returns: {allowed (0|1), remaining_tokens, retry_after_seconds}
TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])

local data = redis.call("HMGET", key, "tokens", "ts")
local tokens = tonumber(data[1])
local last_ts = tonumber(data[2])

if tokens == nil or last_ts == nil then
    tokens = capacity
    last_ts = now
else
    local elapsed = math.max(0, now - last_ts)
    tokens = math.min(capacity, tokens + (elapsed * refill_rate))
    last_ts = now
end

local allowed = 0
local retry_after = 0

if tokens >= requested then
    tokens = tokens - requested
    allowed = 1
else
    local deficit = requested - tokens
    if refill_rate > 0 then
        retry_after = deficit / refill_rate
    else
        retry_after = 60
    end
end

-- Set key TTL to twice the time required to refill the bucket completely.
local ttl = math.max(60, math.ceil((capacity / refill_rate) * 2))
redis.call("HMSET", key, "tokens", tokens, "ts", last_ts)
redis.call("EXPIRE", key, ttl)

return {allowed, tostring(tokens), tostring(retry_after)}
"""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    remaining: float
    capacity: float
    retry_after_seconds: int


class RedisTokenBucketLimiter:
    def __init__(self, redis_client: Redis, key_prefix: str = "llm_gw:rl") -> None:
        self._redis = redis_client
        self._key_prefix = key_prefix
        self._script = self._redis.register_script(TOKEN_BUCKET_LUA)

    async def acquire(
        self,
        team_id: str,
        capacity: float,
        refill_per_second: float,
        cost: float = 1.0,
    ) -> RateLimitResult:
        key = f"{self._key_prefix}:{team_id}"
        now = time.time()
        allowed_raw, remaining_raw, retry_after_raw = await self._script(
            keys=[key],
            args=[capacity, refill_per_second, now, cost],
        )
        allowed = int(allowed_raw) == 1
        remaining = max(0.0, float(remaining_raw))
        retry_after = 0 if allowed else max(1, math.ceil(float(retry_after_raw)))
        return RateLimitResult(
            allowed=allowed,
            remaining=remaining,
            capacity=capacity,
            retry_after_seconds=retry_after,
        )
