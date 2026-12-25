import asyncio
import functools
from collections.abc import Awaitable, Callable, Sequence
from itertools import chain
from typing import Final, NamedTuple, Protocol, TypeVar

from pydantic import TypeAdapter

from litellm.caching.redis_cache import RedisCache
from litellm.caching.redis_cluster_cache import RedisClusterCache
from litellm.litellm_core_utils.attempt_settlement import release_in_background

SELECTION_RESERVATION_TTL_SECONDS: Final = 30.0
_T = TypeVar("_T")
_SCRIPT_INDEX: Final = TypeAdapter(int)

# KEYS: the shared picks, a sorted set of `<32-hex token>:<deployment id>` scored by expiry in ms, then each
# candidate's in-flight counters, the same number per candidate, or none when the caller already folded them into
# the floors (Redis Cluster, where they live in other slots). ARGV: the pick TTL in ms, the pick's token ('' to look
# without reserving), then each candidate's deployment id, floor, and unshared count.
_PICK_SCRIPT: Final = """
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local candidates = (#ARGV - 2) / 3
local per = (#KEYS - 1) / candidates
local shared = {}
for i = 1, candidates do
  shared[i] = 0
end
for first = 2, #KEYS, 1000 do
  for offset, count in ipairs(redis.call('MGET', unpack(KEYS, first, math.min(first + 999, #KEYS)))) do
    if count then
      local i = math.floor((first + offset - 3) / per) + 1
      shared[i] = shared[i] + tonumber(count)
    end
  end
end
local held = {}
for _, member in ipairs(redis.call('ZRANGEBYSCORE', KEYS[1], '(' .. now, '+inf')) do
  local id = string.sub(member, 34)
  held[id] = (held[id] or 0) + 1
end
local best, best_load = 1, nil
for i = 1, candidates do
  local load = math.max(tonumber(ARGV[1 + 3 * i]), shared[i]) + tonumber(ARGV[2 + 3 * i]) + (held[ARGV[3 * i]] or 0)
  if best_load == nil or load < best_load then
    best, best_load = i, load
  end
end
if ARGV[2] ~= '' then
  redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
  redis.call('ZADD', KEYS[1], now + tonumber(ARGV[1]), ARGV[2] .. ':' .. ARGV[3 * best])
  redis.call('PEXPIRE', KEYS[1], ARGV[1])
end
return best - 1
"""
# KEYS: the in-flight counter, then the shared picks. ARGV: the counter's TTL in seconds, the started pick's member.
_START_SCRIPT: Final = """
local count = redis.call('INCRBY', KEYS[1], 1)
if count < 0 then count = redis.call('INCRBY', KEYS[1], -count) end
if redis.call('TTL', KEYS[1]) < 0 then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
redis.call('ZREM', KEYS[2], ARGV[2])
return count
"""
_RELEASE_SCRIPT: Final = "return redis.call('ZREM', KEYS[1], ARGV[1])"
# ARGV: the pick's member and the grace in ms it keeps before it lapses, never extending its expiry.
_LINGER_SCRIPT: Final = """
local clock = redis.call('TIME')
local lapse = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000) + tonumber(ARGV[2])
local expiry = redis.call('ZSCORE', KEYS[1], ARGV[1])
if expiry and tonumber(expiry) > lapse then redis.call('ZADD', KEYS[1], lapse, ARGV[1]) end
return 0
"""


def outcome(call: Callable[[], _T]) -> _T | Exception:
    """A Redis call's answer, or the error it raised, for the caller to log and route around."""
    try:
        return call()
    except Exception as e:
        return e


async def async_outcome(call: Awaitable[_T]) -> _T | Exception:
    try:
        return await call
    except Exception as e:
        return e


def in_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _refused_across_slots(answer: object) -> bool:
    return isinstance(answer, Exception) and str(answer).startswith("CROSSSLOT")


def _answer(answer: _T | Exception) -> _T:
    if isinstance(answer, Exception):
        raise answer
    return answer


PICKS_KEY: Final = "least_busy_picks"


def _member(deployment_id: str, token: str) -> str:
    return f"{token}:{deployment_id}"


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


class RedisPicks:
    """``SharedPicks`` in one Lua call over the shared picks and the in-flight counters, a fixed number of
    Redis commands whatever the group's size. A server whose keys sit in several slots refuses that call:
    Redis Cluster always, and a sharded database behind one endpoint answers CROSSSLOT, after which this
    store splits as well. Split, it reads the counters first so only the reservation step stays atomic, and
    a started pick lingers ``started_grace_ms`` past its count, since a pick may have read the counters
    before that count and the picks after it."""

    __slots__ = ("_split", "redis", "started_grace_ms", "ttl_ms")

    def __init__(
        self,
        redis: RedisCache,
        ttl_ms: int = int(SELECTION_RESERVATION_TTL_SECONDS * 1000),
        started_grace_ms: int = 500,
    ) -> None:
        self.redis: Final = redis
        self.ttl_ms: Final = ttl_ms
        self.started_grace_ms: Final = started_grace_ms
        self._split = isinstance(redis, RedisClusterCache)

    def pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int:
        if not self._split:
            joined: Final = outcome(
                functools.partial(
                    self.redis.run_sync_script,
                    _PICK_SCRIPT,
                    (PICKS_KEY, *counter_keys),
                    _script_args(candidates, token, self.ttl_ms),
                )
            )
            if not _refused_across_slots(joined):
                return _picked_index(_answer(joined), candidates)
            self._split = True
        counted: Final = _at_least_counted(candidates, self.redis.batch_get_counts(list(counter_keys)))
        return _picked_index(
            self.redis.run_sync_script(_PICK_SCRIPT, (PICKS_KEY,), _script_args(counted, token, self.ttl_ms)),
            candidates,
        )

    async def async_pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int:
        script: Final = self.redis.async_register_script(_PICK_SCRIPT)
        if not self._split:
            joined: Final = await async_outcome(
                script((PICKS_KEY, *counter_keys), _script_args(candidates, token, self.ttl_ms))
            )
            if not _refused_across_slots(joined):
                return _picked_index(_answer(joined), candidates)
            self._split = True
        counted: Final = _at_least_counted(candidates, await self.redis.async_batch_get_counts(list(counter_keys)))
        return _picked_index(await script((PICKS_KEY,), _script_args(counted, token, self.ttl_ms)), candidates)

    def start(self, deployment_id: str, token: str, counter_key: str, counter_ttl: int) -> None:
        member: Final = _member(deployment_id, token)
        if not self._split:
            joined: Final = outcome(
                functools.partial(
                    self.redis.run_sync_script, _START_SCRIPT, (counter_key, PICKS_KEY), (counter_ttl, member)
                )
            )
            if not _refused_across_slots(joined):
                _answer(joined)
                return
            self._split = True
        self.redis.increment_with_floor(counter_key, 1, counter_ttl)
        if in_event_loop():
            release_in_background(self._async_linger(member))
            return
        self.redis.run_sync_script(_LINGER_SCRIPT, (PICKS_KEY,), (member, self.started_grace_ms))

    async def _async_linger(self, member: str) -> None:
        await self.redis.async_register_script(_LINGER_SCRIPT)((PICKS_KEY,), (member, self.started_grace_ms))

    def release(self, deployment_id: str, token: str) -> None:
        self.redis.run_sync_script(_RELEASE_SCRIPT, (PICKS_KEY,), (_member(deployment_id, token),))

    async def async_release(self, deployment_id: str, token: str) -> None:
        await self.redis.async_register_script(_RELEASE_SCRIPT)((PICKS_KEY,), (_member(deployment_id, token),))
