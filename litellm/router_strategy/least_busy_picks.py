import asyncio
import functools
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from itertools import chain
from typing import Final, NamedTuple, Protocol, TypeVar

from pydantic import TypeAdapter

from litellm.caching.redis_cache import RedisCache, is_redis_reply
from litellm.caching.redis_cluster_cache import RedisClusterCache
from litellm.litellm_core_utils.attempt_settlement import release_in_background

SELECTION_RESERVATION_TTL_SECONDS: Final = 30.0
_T = TypeVar("_T")
_SCRIPT_INDEX: Final = TypeAdapter(int)
_LIVE_PICKS: Final = TypeAdapter(tuple[int, ...])
_ONE_SERVER_PROBES: Final = 16
_ONE_SERVER_PROBE_TTL_SECONDS: Final = 10
_REFUSED_FOR_NOW: Final = re.compile(
    r"(?:^|: -)(?:BUSY|MASTERDOWN|MISCONF|NOREPLICAS|OOM|READONLY|TRYAGAIN) "
    r"|command not allowed when used memory > 'maxmemory'"
)

# KEYS: each candidate's picks, a sorted set of pick tokens scored by expiry in ms, then each candidate's in-flight
# counters, the same number per candidate, or none when the caller already folded them into the floors (Redis
# Cluster, where they live in other slots). ARGV: the pick TTL in ms, the pick's token ('' to look without
# reserving), then each candidate's floor, unshared count, and live picks seen before the counters were read.
_PICK_SCRIPT: Final = """
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local candidates = (#ARGV - 2) / 3
local per = (#KEYS - candidates) / candidates
local shared = {}
for i = 1, candidates do
  shared[i] = 0
end
for first = candidates + 1, #KEYS, 1000 do
  for offset, count in ipairs(redis.call('MGET', unpack(KEYS, first, math.min(first + 999, #KEYS)))) do
    if count then
      local i = math.floor((first + offset - candidates - 2) / per) + 1
      shared[i] = shared[i] + tonumber(count)
    end
  end
end
local best, best_load = 1, nil
for i = 1, candidates do
  local load = math.max(tonumber(ARGV[3 * i]), shared[i]) + tonumber(ARGV[1 + 3 * i])
    + math.max(redis.call('ZCOUNT', KEYS[i], '(' .. now, '+inf'), tonumber(ARGV[2 + 3 * i]))
  if best_load == nil or load < best_load then
    best, best_load = i, load
  end
end
if ARGV[2] ~= '' then
  -- Redis refuses a script for memory only at its first write, so the ZADD goes before the trim.
  redis.call('ZADD', KEYS[best], now + tonumber(ARGV[1]), ARGV[2])
  redis.call('ZREMRANGEBYSCORE', KEYS[best], '-inf', now)
  redis.call('PEXPIRE', KEYS[best], ARGV[1])
end
return best - 1
"""
# KEYS: the in-flight counter, then the started pick's set. ARGV: the counter's TTL in seconds, the pick's token.
_START_SCRIPT: Final = """
local count = redis.call('INCRBY', KEYS[1], 1)
if count < 0 then count = redis.call('INCRBY', KEYS[1], -count) end
if redis.call('TTL', KEYS[1]) < 0 then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
redis.call('ZREM', KEYS[2], ARGV[2])
return count
"""
# KEYS: every set the pick may sit in. ARGV: the pick's token.
_RELEASE_SCRIPT: Final = """
for i = 1, #KEYS do
  redis.call('ZREM', KEYS[i], ARGV[1])
end
return 0
"""
# KEYS: probe keys, each written by its own command. Answers 1 when the server running the script holds every one.
_ONE_SERVER_SCRIPT: Final = """
for i = 1, #KEYS do
  if redis.call('EXISTS', KEYS[i]) == 0 then return 0 end
end
return 1
"""
# KEYS: each candidate's picks. Answers how many of each are live.
_LIVE_PICKS_SCRIPT: Final = """
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local live = {}
for i = 1, #KEYS do
  live[i] = redis.call('ZCOUNT', KEYS[i], '(' .. now, '+inf')
end
return live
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


def _refused_by_redis_for_now(error: Exception) -> bool:
    """Redis itself refusing writes for a while (out of memory, busy with a script, cut off from its disk, primary,
    or replicas), which it answers the same way to every worker and lifts once it recovers. redis-py drops the OOM
    code from that reply's message, and Redis 6 wraps a refusal inside a script as ``Error running script ...: -OOM``."""
    return _REFUSED_FOR_NOW.search(str(error)) is not None


def _refused_across_slots(answer: object) -> bool:
    """Redis answered the joined script with an error: CROSSSLOT from a sharded endpoint, or a Redis proxy that
    takes no script across shards, both of which still serve the counters' plain MGET."""
    return isinstance(answer, Exception) and is_redis_reply(answer) and not _refused_by_redis_for_now(answer)


def _answer(answer: _T | Exception) -> _T:
    if isinstance(answer, Exception):
        raise answer
    return answer


def picks_key(deployment_id: str) -> str:
    """One sorted set per deployment, so every group or alias that reaches it sees its picks and a pick's cost
    follows the group's size, never the traffic. The braces keep every set in one Redis Cluster slot."""
    return f"{{least_busy_picks}}:{deployment_id}"


def _picks_keys(deployment_ids: Sequence[str]) -> tuple[str, ...]:
    return tuple(picks_key(deployment_id) for deployment_id in deployment_ids)


def _one_server_probe_keys() -> tuple[str, ...]:
    return tuple(f"least_busy_one_server:{uuid.uuid4().hex}" for _ in range(_ONE_SERVER_PROBES))


class Candidate(NamedTuple):
    """A deployment a shared pick may choose: ``floor`` is the in-flight count it has at least (this
    worker's own), ``unshared`` the picks this worker holds on it that Redis never saw."""

    deployment_id: str
    floor: int
    unshared: int


class SharedCounts(NamedTuple):
    """A store that shares no picks on its server's layout answers with each candidate's in-flight count at
    least, its own floor or the shared counters, for the caller to pick and reserve in this process."""

    counts: tuple[int, ...]


class SharedPicks(Protocol):
    """Picks the least loaded candidate and reserves it for every worker sharing the store, in one step."""

    def pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int | SharedCounts: ...

    async def async_pick(
        self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str
    ) -> int | SharedCounts: ...

    def start(self, deployment_id: str, token: str, counter_key: str, counter_ttl: int) -> None:
        """Count the pick's request in flight under ``counter_key`` and drop its reservation."""
        ...

    def release(self, deployment_ids: Sequence[str], token: str) -> None:
        """Drop the pick from whichever of ``deployment_ids`` holds it."""
        ...

    async def async_release(self, deployment_ids: Sequence[str], token: str) -> None: ...


def _script_args(
    candidates: Sequence[Candidate], token: str, ttl_ms: int, seen: Sequence[int] | None = None
) -> tuple[str | int, ...]:
    seen_picks: Final = tuple(0 for _ in candidates) if seen is None else seen
    return (
        ttl_ms,
        token,
        *chain.from_iterable(
            (candidate.floor, candidate.unshared, live) for candidate, live in zip(candidates, seen_picks, strict=True)
        ),
    )


def _live_picks(reply: object, candidates: Sequence[Candidate]) -> tuple[int, ...]:
    live: Final = _LIVE_PICKS.validate_python(reply)
    if len(live) != len(candidates):
        raise ValueError(
            f"the least-busy live picks script answered {len(live)} counts for {len(candidates)} candidates"
        )
    return live


def _shared_counts(counted: Sequence[Candidate]) -> SharedCounts:
    return SharedCounts(tuple(candidate.floor for candidate in counted))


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
    """``SharedPicks`` in one Lua call over the deployments' picks and their in-flight counters. A server whose
    keys sit in several slots refuses that call: Redis Cluster always, and a sharded database behind one endpoint
    or a Redis proxy answers it with an error, after which this store splits for ``rejoin_after`` seconds before
    it tries the one call again, since a proxy's error may pass. A proxy that sends a script to its first key's
    server without checking the others answers no error, so before its first one-call pick the store writes probe
    keys one command each and runs one script that must find them all. Every script runs with EVAL, since such a
    proxy may close the connection on SCRIPT LOAD. When it finds some missing the keys are spread over servers, picks included, so for ``rejoin_after``
    seconds the store shares no picks and answers with the counters' totals. A refusal Redis gives every worker for
    a while, such as OOM, only fails that call. Split, it reads the live picks, then the counters, then reserves, counting
    each candidate's picks as the larger of its two reads, so a call another worker starts between the reads
    counts as its pick or its count whichever way that worker started it."""

    __slots__ = (
        "_clock",
        "_cluster",
        "_joined_from",
        "_one_server",
        "_spread_until",
        "redis",
        "rejoin_after",
        "ttl_ms",
    )

    def __init__(
        self,
        redis: RedisCache,
        ttl_ms: int = int(SELECTION_RESERVATION_TTL_SECONDS * 1000),
        rejoin_after: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.redis: Final = redis
        self.ttl_ms: Final = ttl_ms
        self.rejoin_after: Final = rejoin_after
        self._clock: Final = clock
        self._cluster: Final = isinstance(redis, RedisClusterCache)
        self._joined_from = 0.0
        self._one_server = False
        self._spread_until = 0.0

    def _joins(self) -> bool:
        return not self._cluster and self._clock() >= self._joined_from

    def _split_for_a_while(self) -> None:
        self._joined_from = self._clock() + self.rejoin_after

    def _joins_on_one_server(self) -> bool:
        if not self._joins():
            return False
        if self._one_server:
            return True
        probe: Final = _one_server_probe_keys()
        for key in probe:
            self.redis.increment_with_floor(key, 1, _ONE_SERVER_PROBE_TTL_SECONDS)
        return self._settle_probe(outcome(functools.partial(self.redis.run_sync_script, _ONE_SERVER_SCRIPT, probe, ())))

    async def _async_joins_on_one_server(self) -> bool:
        if not self._joins():
            return False
        if self._one_server:
            return True
        probe: Final = _one_server_probe_keys()
        await asyncio.gather(
            *(self.redis.async_increment_with_floor(key, 1, _ONE_SERVER_PROBE_TTL_SECONDS) for key in probe)
        )
        return self._settle_probe(await async_outcome(self.redis.async_run_script(_ONE_SERVER_SCRIPT, probe, ())))

    def _settle_probe(self, answer: object) -> bool:
        if _refused_across_slots(answer):
            self._split_for_a_while()
            return False
        if _SCRIPT_INDEX.validate_python(_answer(answer)) == 1:
            self._one_server = True
            return True
        self._split_for_a_while()
        self._spread_until = self._joined_from
        return False

    def _spreads(self) -> bool:
        return self._clock() < self._spread_until

    def pick(self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str) -> int | SharedCounts:
        picks: Final = _picks_keys([candidate.deployment_id for candidate in candidates])
        if self._joins_on_one_server():
            joined: Final = outcome(
                functools.partial(
                    self.redis.run_sync_script,
                    _PICK_SCRIPT,
                    (*picks, *counter_keys),
                    _script_args(candidates, token, self.ttl_ms),
                )
            )
            if not _refused_across_slots(joined):
                return _picked_index(_answer(joined), candidates)
            self._split_for_a_while()
        if self._spreads():
            return _shared_counts(_at_least_counted(candidates, self.redis.batch_get_counts(list(counter_keys))))
        seen: Final = _live_picks(self.redis.run_sync_script(_LIVE_PICKS_SCRIPT, picks, ()), candidates)
        counted: Final = _at_least_counted(candidates, self.redis.batch_get_counts(list(counter_keys)))
        return _picked_index(
            self.redis.run_sync_script(_PICK_SCRIPT, picks, _script_args(counted, token, self.ttl_ms, seen)),
            candidates,
        )

    async def async_pick(
        self, candidates: Sequence[Candidate], counter_keys: Sequence[str], token: str
    ) -> int | SharedCounts:
        picks: Final = _picks_keys([candidate.deployment_id for candidate in candidates])
        if await self._async_joins_on_one_server():
            joined: Final = await async_outcome(
                self.redis.async_run_script(
                    _PICK_SCRIPT, (*picks, *counter_keys), _script_args(candidates, token, self.ttl_ms)
                )
            )
            if not _refused_across_slots(joined):
                return _picked_index(_answer(joined), candidates)
            self._split_for_a_while()
        if self._spreads():
            return _shared_counts(
                _at_least_counted(candidates, await self.redis.async_batch_get_counts(list(counter_keys)))
            )
        seen: Final = _live_picks(await self.redis.async_run_script(_LIVE_PICKS_SCRIPT, picks, ()), candidates)
        counted: Final = _at_least_counted(candidates, await self.redis.async_batch_get_counts(list(counter_keys)))
        return _picked_index(
            await self.redis.async_run_script(_PICK_SCRIPT, picks, _script_args(counted, token, self.ttl_ms, seen)),
            candidates,
        )

    def start(self, deployment_id: str, token: str, counter_key: str, counter_ttl: int) -> None:
        picks: Final = picks_key(deployment_id)
        if self._joins() and self._one_server:
            joined: Final = outcome(
                functools.partial(self.redis.run_sync_script, _START_SCRIPT, (counter_key, picks), (counter_ttl, token))
            )
            if not _refused_across_slots(joined):
                _answer(joined)
                return
            self._split_for_a_while()
        self.redis.increment_with_floor(counter_key, 1, counter_ttl)
        if in_event_loop():
            release_in_background(self.async_release((deployment_id,), token))
            return
        self.release((deployment_id,), token)

    def release(self, deployment_ids: Sequence[str], token: str) -> None:
        self.redis.run_sync_script(_RELEASE_SCRIPT, _picks_keys(deployment_ids), (token,))

    async def async_release(self, deployment_ids: Sequence[str], token: str) -> None:
        await self.redis.async_run_script(_RELEASE_SCRIPT, _picks_keys(deployment_ids), (token,))
