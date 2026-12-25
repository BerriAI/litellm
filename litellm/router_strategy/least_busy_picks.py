from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Final, NamedTuple, Protocol

from pydantic import TypeAdapter

from litellm.caching.redis_cache import RedisCache
from litellm.caching.redis_cluster_cache import RedisClusterCache

SELECTION_RESERVATION_TTL_SECONDS: Final = 30.0
_SCRIPT_INDEX: Final = TypeAdapter(int)

# KEYS: each candidate's reservations, a sorted set of pick tokens scored by expiry in ms, then each candidate's
# in-flight counters, the same number per candidate, or none when the caller already folded them into the floors
# (Redis Cluster, where they live in other slots). ARGV: the reservation TTL in ms, the pick's token ('' to look
# without reserving), then each candidate's floor and unshared count.
_PICK_SCRIPT: Final = """
if redis.replicate_commands then redis.replicate_commands() end
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local candidates = (#ARGV - 2) / 2
local per = (#KEYS - candidates) / candidates
local loads = {}
for i = 1, candidates do
  redis.call('ZREMRANGEBYSCORE', KEYS[i], '-inf', now)
  local shared = 0
  for j = 1, per do
    shared = shared + (tonumber(redis.call('GET', KEYS[candidates + (i - 1) * per + j])) or 0)
  end
  loads[i] = math.max(tonumber(ARGV[1 + 2 * i]), shared) + tonumber(ARGV[2 + 2 * i]) + redis.call('ZCARD', KEYS[i])
end
local best = 1
for i = 2, candidates do
  if loads[i] < loads[best] then best = i end
end
if ARGV[2] ~= '' then
  redis.call('ZADD', KEYS[best], now + tonumber(ARGV[1]), ARGV[2])
  redis.call('PEXPIRE', KEYS[best], ARGV[1])
end
return best - 1
"""
# KEYS: the in-flight counter, then the started pick's reservations. ARGV: the counter's TTL in seconds, the pick's token.
_START_SCRIPT: Final = """
local count = redis.call('INCRBY', KEYS[1], 1)
if count < 0 then count = redis.call('INCRBY', KEYS[1], -count) end
if redis.call('TTL', KEYS[1]) < 0 then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
redis.call('ZREM', KEYS[2], ARGV[2])
return count
"""
_RELEASE_SCRIPT: Final = "return redis.call('ZREM', KEYS[1], ARGV[1])"
# ARGV: the pick's token and the grace in ms it keeps before it lapses, never extending its expiry.
_LINGER_SCRIPT: Final = """
if redis.replicate_commands then redis.replicate_commands() end
local clock = redis.call('TIME')
local lapse = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000) + tonumber(ARGV[2])
local expiry = redis.call('ZSCORE', KEYS[1], ARGV[1])
if expiry and tonumber(expiry) > lapse then redis.call('ZADD', KEYS[1], lapse, ARGV[1]) end
return 0
"""


def reservations_key(deployment_id: str) -> str:
    """One sorted set per deployment, so every group or alias that reaches it sees its picks. The braces keep
    every deployment's set in one Redis Cluster slot."""
    return f"{{least_busy_picks}}:{deployment_id}"


class Candidate(NamedTuple):
    """A deployment a shared pick may choose: ``floor`` is the in-flight count it has at least (this
    worker's own), ``unshared`` the picks this worker holds on it that Redis never saw."""

    deployment_id: str
    floor: int
    unshared: int


class SharedPicks(Protocol):
    """Picks the least loaded candidate and reserves it for every worker sharing the store, in one step."""

    def pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int: ...

    async def async_pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int: ...

    def start(self, deployment_id: str, token: str, counter_key: str, counter_ttl: int) -> None:
        """Count the pick's request in flight under ``counter_key`` and drop its reservation."""
        ...

    def release(self, deployment_id: str, token: str) -> None: ...

    async def async_release(self, deployment_id: str, token: str) -> None: ...


def _script_args(candidates: Sequence[Candidate], token: str, ttl_ms: int) -> tuple[str | int, ...]:
    return (ttl_ms, token, *chain.from_iterable((candidate.floor, candidate.unshared) for candidate in candidates))


def _picked_index(reply: object, candidates: Sequence[Candidate]) -> int:
    index: Final = _SCRIPT_INDEX.validate_python(reply)
    if not 0 <= index < len(candidates):
        raise ValueError(f"the least-busy pick script answered {index} for {len(candidates)} candidates")
    return index


def _at_least_counted(candidates: Sequence[Candidate], counts: Sequence[int | None]) -> tuple[Candidate, ...]:
    per: Final = len(counts) // len(candidates)
    return tuple(
        candidate._replace(
            floor=max(candidate.floor, sum(count or 0 for count in counts[index * per : (index + 1) * per]))
        )
        for index, candidate in enumerate(candidates)
    )


def _reservation_keys(candidates: Sequence[Candidate]) -> tuple[str, ...]:
    return tuple(reservations_key(candidate.deployment_id) for candidate in candidates)


@dataclass(frozen=True, slots=True)
class RedisPicks:
    """``SharedPicks`` in one Lua call. On Redis Cluster the counters sit in other slots than the
    reservations, so they are read first and only the reservation step stays atomic, and a started pick
    lingers ``started_grace_ms`` past its count, since a pick may have read the counters before that
    count and the reservations after it."""

    redis: RedisCache
    ttl_ms: int = int(SELECTION_RESERVATION_TTL_SECONDS * 1000)
    started_grace_ms: int = 2_000

    def _sharded(self) -> bool:
        return isinstance(self.redis, RedisClusterCache)

    def pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int:
        if self._sharded():
            counted: Final = _at_least_counted(candidates, self.redis.batch_get_counts(list(counter_keys)))
            return _picked_index(
                self.redis.run_sync_script(
                    _PICK_SCRIPT, _reservation_keys(candidates), _script_args(counted, token, self.ttl_ms)
                ),
                candidates,
            )
        return _picked_index(
            self.redis.run_sync_script(
                _PICK_SCRIPT,
                (*_reservation_keys(candidates), *counter_keys),
                _script_args(candidates, token, self.ttl_ms),
            ),
            candidates,
        )

    async def async_pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int:
        script: Final = self.redis.async_register_script(_PICK_SCRIPT)
        if self._sharded():
            counted: Final = _at_least_counted(candidates, await self.redis.async_batch_get_counts(list(counter_keys)))
            return _picked_index(
                await script(_reservation_keys(candidates), _script_args(counted, token, self.ttl_ms)), candidates
            )
        return _picked_index(
            await script((*_reservation_keys(candidates), *counter_keys), _script_args(candidates, token, self.ttl_ms)),
            candidates,
        )

    def start(self, deployment_id: str, token: str, counter_key: str, counter_ttl: int) -> None:
        if not self._sharded():
            self.redis.run_sync_script(
                _START_SCRIPT, (counter_key, reservations_key(deployment_id)), (counter_ttl, token)
            )
            return
        self.redis.increment_with_floor(counter_key, 1, counter_ttl)
        self.redis.run_sync_script(_LINGER_SCRIPT, (reservations_key(deployment_id),), (token, self.started_grace_ms))

    def release(self, deployment_id: str, token: str) -> None:
        self.redis.run_sync_script(_RELEASE_SCRIPT, (reservations_key(deployment_id),), (token,))

    async def async_release(self, deployment_id: str, token: str) -> None:
        await self.redis.async_register_script(_RELEASE_SCRIPT)((reservations_key(deployment_id),), (token,))
