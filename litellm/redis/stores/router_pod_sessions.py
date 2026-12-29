from __future__ import annotations

import asyncio
import hashlib
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_router_logger
from litellm.caching.redis_cache import RedisCircuitBreakerOpenError
from litellm.constants import KUBERNETES_POD_ATTEMPT_TTL_SECONDS, KUBERNETES_POD_SESSION_TTL_SECONDS
from litellm.litellm_core_utils.attempt_settlement import release_in_background, released

if TYPE_CHECKING:
    from collections.abc import Callable

    from litellm.caching.redis_cache import RedisCache


_LOCAL_PIN_LIMIT: Final = 16_384
_LOCAL_PIN_PRUNE_BATCH: Final = 32

_RESERVE: Final = """
local function clear_wrong_type(key, expected)
    local kind = redis.call('TYPE', key).ok
    if kind ~= 'none' and kind ~= expected then redis.call('DEL', key) end
end

local session, retry, id, pin_ttl, lease_ttl = unpack(ARGV)
retry, pin_ttl, lease_ttl = tonumber(retry), tonumber(pin_ttl), tonumber(lease_ttl)
local clock = redis.call('TIME')
local now = tonumber(clock[1]) + tonumber(clock[2]) / 1000000
local best, least, pinned = 2, nil, nil
local pin = false
if session == '1' then
    clear_wrong_type(KEYS[1], 'string')
    pin = redis.call('GET', KEYS[1])
end
for i = 2, #KEYS do
    clear_wrong_type(KEYS[i], 'zset')
    redis.call('ZREMRANGEBYSCORE', KEYS[i], '-inf', now)
    local count = redis.call('ZCARD', KEYS[i])
    if least == nil or count < least then best, least = i, count end
    if KEYS[i] == pin then pinned = i end
end
local selected = 2
if session == '1' then
    local moved = pin and not pinned
    -- KEYS[2] is the pod this retry is due, so a pin replaced mid-request keeps the retry order.
    pinned = pinned or (moved and retry > 0 and 2) or best
    selected = pinned
    if retry > 0 and not moved then
        selected = (pinned - 1) % (#KEYS - 1) + 2
    end
    redis.call('SET', KEYS[1], KEYS[selected], 'EX', pin_ttl)
end
redis.call('ZADD', KEYS[selected], now + lease_ttl, id)
redis.call('EXPIRE', KEYS[selected], lease_ttl)
return selected - 2
"""

_RELEASE: Final = """
local kind = redis.call('TYPE', KEYS[1]).ok
if kind == 'zset' then return redis.call('ZREM', KEYS[1], ARGV[1]) end
if kind ~= 'none' then redis.call('DEL', KEYS[1]) end
return 0
"""


@dataclass(frozen=True, slots=True)
class PodReservationFailure:
    reason: str


def _script_result(value: object) -> int | PodReservationFailure:
    if not isinstance(value, int) or isinstance(value, bool):
        return PodReservationFailure("Invalid Kubernetes pod reservation result")
    return value


def _sync_eval(
    redis: RedisCache, script: str, keys: Sequence[str], args: Sequence[str | int]
) -> int | PodReservationFailure:
    from redis.exceptions import RedisError

    try:
        result: Final = redis.run_sync_script(script, keys, args)
    except NotImplementedError as error:
        return PodReservationFailure(str(error))
    except (RedisError, RedisCircuitBreakerOpenError) as error:
        return PodReservationFailure(type(error).__name__)
    return _script_result(result)


@dataclass(frozen=True, slots=True)
class PodReservation:
    ip: str
    key: str
    attempt: str
    redis: RedisCache | None


class PodAttemptLease:
    def __init__(self, store: RouterPodSessionStore, reservation: PodReservation) -> None:
        self._store: Final = store
        self._reservation: Final = reservation
        self._lock: Final = Lock()
        self.transferred = False
        self._closing: asyncio.Task[None] | None = None
        self._closed = False

    def transfer(self) -> None:
        self.transferred = True

    def close(self) -> None:
        if self._reservation.redis is not None:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                _ = release_in_background(self.aclose())
                return
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            failure: Final = self._store.release(self._reservation)
            if failure is not None:
                verbose_router_logger.warning("Kubernetes pod reservation release failed: %s", failure.reason)
        except Exception as error:  # noqa: BLE001  # an expiring reservation outlives a failed release
            verbose_router_logger.warning("Kubernetes pod reservation release failed: %s", type(error).__name__)

    async def aclose(self) -> None:
        with self._lock:
            if not self._closed:
                self._closing = release_in_background(self._store.async_release(self._reservation))
                self._closed = True
            closing: Final = self._closing
        if closing is not None:
            await released((closing,))


class RouterPodSessionStore:
    def __init__(self, clock: Callable[[], float] = monotonic) -> None:
        self._clock: Final = clock
        self._lock: Final = Lock()
        self._pins: Final[OrderedDict[str, tuple[str, float]]] = OrderedDict()  # mutable-ok: O(1) pin refresh
        self._leases: Final[dict[str, OrderedDict[str, float]]] = {}  # mutable-ok: O(1) reserve and release
        self._lease_expiry: Final[OrderedDict[tuple[str, str], float]] = OrderedDict()  # mutable-ok: O(1) idle pruning

    @staticmethod
    def _keys(pool: str, session: str | None, ips: Sequence[str]) -> tuple[str, ...]:
        scope: Final = hashlib.sha256(pool.encode()).hexdigest()
        session_hash: Final = hashlib.sha256((session or "").encode()).hexdigest()
        prefix: Final = f"router_pod:{{{scope}}}"
        return (f"{prefix}:pin:{session_hash}", *(f"{prefix}:pod:{ip}" for ip in ips))

    @staticmethod
    def _args(session: str | None, retry: int, attempt: str) -> tuple[int | str, ...]:
        return (
            int(session is not None),
            retry,
            attempt,
            KUBERNETES_POD_SESSION_TTL_SECONDS,
            KUBERNETES_POD_ATTEMPT_TTL_SECONDS,
        )

    @staticmethod
    def _reservation(
        index: int | PodReservationFailure,
        ips: Sequence[str],
        keys: Sequence[str],
        attempt: str,
        redis: RedisCache | None,
    ) -> PodReservation | PodReservationFailure:
        if isinstance(index, PodReservationFailure):
            return index
        if not 0 <= index < len(ips):
            return PodReservationFailure("Invalid Kubernetes pod reservation result")
        return PodReservation(ips[index], keys[index + 1], attempt, redis)

    def reserve(
        self,
        pool: str,
        session: str | None,
        ips: tuple[str, ...],
        retry: int,
        attempt: str,
        redis: RedisCache | None = None,
    ) -> PodReservation | PodReservationFailure:
        keys: Final = self._keys(pool, session, ips)
        if redis is None:
            return self._reserve_local(keys, ips, session, retry, attempt)
        index: Final = _sync_eval(redis, _RESERVE, keys, self._args(session, retry, attempt))
        return self._reservation(index, ips, keys, attempt, redis)

    async def async_reserve(
        self,
        pool: str,
        session: str | None,
        ips: tuple[str, ...],
        retry: int,
        attempt: str,
        redis: RedisCache | None = None,
    ) -> PodReservation | PodReservationFailure:
        keys: Final = self._keys(pool, session, ips)
        if redis is None:
            return self._reserve_local(keys, ips, session, retry, attempt)
        from redis.exceptions import RedisError

        try:
            index: Final = await redis.async_register_script(_RESERVE)(keys, self._args(session, retry, attempt))
        except (RedisError, RedisCircuitBreakerOpenError) as error:
            return PodReservationFailure(type(error).__name__)
        return self._reservation(_script_result(index), ips, keys, attempt, redis)

    def _release_local(self, pod: str, attempt: str) -> None:
        _ = self._lease_expiry.pop((pod, attempt), None)
        leases: Final = self._leases.get(pod)
        if leases is not None:
            _ = leases.pop(attempt, None)
            if not leases:
                del self._leases[pod]

    def _prune_idle(self, now: float) -> None:
        for _ in range(_LOCAL_PIN_PRUNE_BATCH):
            if (pin := next(iter(self._pins.items()), None)) is None or pin[1][1] > now:
                break
            del self._pins[pin[0]]
        lease: Final = next(iter(self._lease_expiry.items()), None)
        if lease is not None and lease[1] <= now:
            self._release_local(*lease[0])

    def _count(self, pod: str, now: float) -> int:
        leases: Final = self._leases.get(pod)
        if leases is None:
            return 0
        while leases and next(iter(leases.values())) <= now:
            self._release_local(pod, next(iter(leases)))
        return len(leases)

    def _reserve_local(
        self, keys: tuple[str, ...], ips: tuple[str, ...], session: str | None, retry: int, attempt: str
    ) -> PodReservation:
        pin_key, *pods = keys
        with self._lock:
            now: Final = self._clock()
            self._prune_idle(now)
            pinned, expiry = self._pins.get(pin_key, ("", now))
            moved: Final = expiry > now and pinned not in pods
            can_pin: Final = session is not None and (pin_key in self._pins or len(self._pins) < _LOCAL_PIN_LIMIT)
            primary: Final = (
                pods[0]
                if not can_pin
                else pinned
                if expiry > now and pinned in pods
                # pods[0] is the pod this retry is due, so a pin replaced mid-request keeps the retry order.
                else pods[0]
                if moved and retry > 0
                else min(pods, key=lambda pod: self._count(pod, now))
            )
            selected: Final = (
                pods[(pods.index(primary) + 1) % len(pods)] if can_pin and retry > 0 and not moved else primary
            )
            if can_pin:
                self._pins[pin_key] = (selected, now + KUBERNETES_POD_SESSION_TTL_SECONDS)
                self._pins.move_to_end(pin_key)
            deadline: Final = now + KUBERNETES_POD_ATTEMPT_TTL_SECONDS
            leases: Final = self._leases.setdefault(selected, OrderedDict())
            leases[attempt] = deadline
            leases.move_to_end(attempt)
            self._lease_expiry[(selected, attempt)] = deadline
            self._lease_expiry.move_to_end((selected, attempt))
            return PodReservation(ips[pods.index(selected)], selected, attempt, None)

    def release(self, reservation: PodReservation) -> PodReservationFailure | None:
        redis: Final = reservation.redis
        if redis is None:
            with self._lock:
                self._release_local(reservation.key, reservation.attempt)
            return None
        result: Final = _sync_eval(redis, _RELEASE, (reservation.key,), (reservation.attempt,))
        return result if isinstance(result, PodReservationFailure) else None

    async def async_release(self, reservation: PodReservation) -> None:
        redis: Final = reservation.redis
        if redis is None:
            self.release(reservation)
            return
        _ = await redis.async_register_script(_RELEASE)((reservation.key,), (reservation.attempt,))
