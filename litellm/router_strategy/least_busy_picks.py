from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Final, NamedTuple, Protocol

from pydantic import TypeAdapter

from litellm.caching.redis_cache import RedisCache
from litellm.caching.redis_cluster_cache import RedisClusterCache

SELECTION_RESERVATION_TTL_SECONDS: Final = 30.0
_SCRIPT_INDEX: Final = TypeAdapter(int)

# KEYS[1] is the group's reservations, a sorted set of `<32-hex token>:<deployment id>` scored by expiry in ms.
# KEYS[2..] are each candidate's in-flight counters, the same number per candidate, or none when the caller
# already folded them into the floors (Redis Cluster, where they live in other slots).
# ARGV: reservation TTL in ms, the pick's token ('' to look without reserving), then per candidate its
# deployment id, floor and unshared count.
_PICK_SCRIPT: Final = """
if redis.replicate_commands then redis.replicate_commands() end
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
local candidates = (#ARGV - 2) / 3
local per = (#KEYS - 1) / candidates
local index_of, loads = {}, {}
for i = 1, candidates do
  local arg = 3 * i
  index_of[ARGV[arg]] = index_of[ARGV[arg]] or i
  local shared = 0
  for j = 1, per do
    shared = shared + (tonumber(redis.call('GET', KEYS[1 + (i - 1) * per + j])) or 0)
  end
  loads[i] = math.max(tonumber(ARGV[arg + 1]), shared) + tonumber(ARGV[arg + 2])
end
for _, member in ipairs(redis.call('ZRANGE', KEYS[1], 0, -1)) do
  local i = index_of[string.sub(member, 34)]
  if i then loads[i] = loads[i] + 1 end
end
local best = 1
for i = 2, candidates do
  if loads[i] < loads[best] then best = i end
end
if ARGV[2] ~= '' then
  redis.call('ZADD', KEYS[1], now + tonumber(ARGV[1]), ARGV[2] .. ':' .. ARGV[3 * best])
  redis.call('PEXPIRE', KEYS[1], ARGV[1])
end
return best - 1
"""
_RELEASE_SCRIPT: Final = "return redis.call('ZREM', KEYS[1], ARGV[1])"
# ARGV: the pick's member and the grace in ms it keeps before it lapses, never extending its expiry.
_LINGER_SCRIPT: Final = """
if redis.replicate_commands then redis.replicate_commands() end
local clock = redis.call('TIME')
local lapse = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000) + tonumber(ARGV[2])
local expiry = redis.call('ZSCORE', KEYS[1], ARGV[1])
if expiry and tonumber(expiry) > lapse then redis.call('ZADD', KEYS[1], lapse, ARGV[1]) end
return 0
"""


class Candidate(NamedTuple):
    """A deployment a shared pick may choose: ``floor`` is the in-flight count it has at least (this
    worker's own), ``unshared`` the picks this worker holds on it that Redis never saw."""

    deployment_id: str
    floor: int
    unshared: int


class SharedPicks(Protocol):
    """Picks the least loaded candidate and reserves it for every worker sharing the store, in one step."""

    def pick(self, key: str, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int: ...

    async def async_pick(
        self, key: str, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str
    ) -> int: ...

    def release(self, key: str, member: str) -> None: ...

    async def async_release(self, key: str, member: str) -> None: ...


def _script_args(candidates: Sequence[Candidate], token: str, ttl_ms: int) -> tuple[str | int, ...]:
    return (ttl_ms, token, *chain.from_iterable(candidates))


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


@dataclass(frozen=True, slots=True)
class RedisPicks:
    """``SharedPicks`` in one Lua call. On Redis Cluster the counters sit in other slots than the
    reservations, so they are read first and only the reservation step stays atomic. A pick read the
    counters before a request started and the reservations after it, so there a released pick lingers
    ``released_grace_ms`` instead of leaving at once."""

    redis: RedisCache
    ttl_ms: int = int(SELECTION_RESERVATION_TTL_SECONDS * 1000)
    released_grace_ms: int = 2_000

    def _sharded(self) -> bool:
        return isinstance(self.redis, RedisClusterCache)

    def pick(self, key: str, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int:
        if self._sharded():
            counted: Final = _at_least_counted(candidates, self.redis.batch_get_counts(list(counter_keys)))
            return _picked_index(
                self.redis.run_sync_script(_PICK_SCRIPT, (key,), _script_args(counted, token, self.ttl_ms)), candidates
            )
        return _picked_index(
            self.redis.run_sync_script(
                _PICK_SCRIPT, (key, *counter_keys), _script_args(candidates, token, self.ttl_ms)
            ),
            candidates,
        )

    async def async_pick(
        self, key: str, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str
    ) -> int:
        script: Final = self.redis.async_register_script(_PICK_SCRIPT)
        if self._sharded():
            counted: Final = _at_least_counted(candidates, await self.redis.async_batch_get_counts(list(counter_keys)))
            return _picked_index(await script((key,), _script_args(counted, token, self.ttl_ms)), candidates)
        return _picked_index(
            await script((key, *counter_keys), _script_args(candidates, token, self.ttl_ms)), candidates
        )

    def _release_script(self) -> tuple[str, tuple[str, ...]]:
        if self._sharded():
            return _LINGER_SCRIPT, (str(self.released_grace_ms),)
        return _RELEASE_SCRIPT, ()

    def release(self, key: str, member: str) -> None:
        script, extra = self._release_script()
        self.redis.run_sync_script(script, (key,), (member, *extra))

    async def async_release(self, key: str, member: str) -> None:
        script, extra = self._release_script()
        await self.redis.async_register_script(script)((key,), (member, *extra))
