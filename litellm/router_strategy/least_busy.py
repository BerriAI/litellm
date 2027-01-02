import asyncio
import contextlib
import logging
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from contextvars import ContextVar
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, TypeAlias

from pydantic import TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm._internal_context import with_service_target
from litellm._logging import verbose_router_logger
from litellm.caching.caching import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import (
    RedisCache,
    RedisCircuitBreakerOpenError,
    RedisTimeoutLogThrottle,
    log_redis_failure,
)
from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL, REDIS_TIMEOUT_LOG_INTERVAL
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.asyncify import is_event_loop_running
from litellm.litellm_core_utils.attempt_settlement import current_attempt_id, release_in_background, released
from litellm.litellm_core_utils.batch_utils import is_batch_retrieve_call_type
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET
from litellm.types.utils import CallTypes

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

IN_FLIGHT_COUNT_TTL_SECONDS: Final = 60 * 60
IN_FLIGHT_BUCKET_SECONDS: Final = IN_FLIGHT_COUNT_TTL_SECONDS // 2
_LIVE_BUCKETS_BEHIND: Final = 1 + IN_FLIGHT_COUNT_TTL_SECONDS // IN_FLIGHT_BUCKET_SECONDS
_SHARED_KEYS_PER_DEPLOYMENT: Final = _LIVE_BUCKETS_BEHIND + 3
SELECTION_RESERVATION_TTL_SECONDS: Final = 30.0
SELECTION_RESERVATION_MAX_KEYS: Final = 20_000
_RESERVATIONS_LOCK: Final = threading.Lock()
_UNWRITABLE_LOG: Final = RedisTimeoutLogThrottle(REDIS_TIMEOUT_LOG_INTERVAL)
_PICK_RESERVES: Final[ContextVar[bool]] = ContextVar("least_busy_pick_reserves")
_PICK_OWNER: Final[ContextVar[str | None]] = ContextVar("least_busy_pick_owner", default=None)


@contextlib.contextmanager
def picks_reserve(reserve: bool) -> Generator[None, None, None]:
    token: Final = _PICK_RESERVES.set(reserve)
    try:
        yield
    finally:
        _PICK_RESERVES.reset(token)


def pick_reserves(default: bool) -> bool:
    return _PICK_RESERVES.get(default)


class _ModelInfo(TypedDict, total=False):
    id: ReadOnly[str | int | None]


class _Metadata(TypedDict, total=False):
    model_group: ReadOnly[str | None]
    deployment_model_name: ReadOnly[str | None]
    model_info: ReadOnly[_ModelInfo | None]


class _LitellmParams(TypedDict, total=False):
    metadata: ReadOnly[_Metadata | None]
    litellm_metadata: ReadOnly[_Metadata | None]
    model_info: ReadOnly[_ModelInfo | None]


class _CallKwargs(TypedDict, total=False):
    litellm_params: ReadOnly[_LitellmParams | None]


class CallIdentity(TypedDict, total=False):
    litellm_call_id: ReadOnly[object]


class _DeploymentModelInfo(TypedDict):
    id: ReadOnly[str | int]


class _Deployment(TypedDict):
    model_info: ReadOnly[_DeploymentModelInfo]
    model_name: NotRequired[ReadOnly[str | None]]


_CALL_KWARGS: Final = TypeAdapter(_CallKwargs)
CALL_IDENTITY: Final = TypeAdapter(CallIdentity)
_DEPLOYMENTS: Final = TypeAdapter(list[_Deployment])
_MEMORY_COUNTS: Final[TypeAdapter[tuple[float | None, ...] | None]] = TypeAdapter(tuple[float | None, ...] | None)


class _Start(NamedTuple):
    started_at: float
    attempt_id: str | None
    pass_through: bool
    bucket: int
    called_at: datetime | None


class _Writer(NamedTuple):
    loop: asyncio.AbstractEventLoop
    behind: int


_WRITERS: Final[dict[tuple[int, str], _Writer]] = {}  # mutable-ok: holds a counter only while a task writes it
_STARTS: Final[TypeAdapter[tuple[_Start, ...] | None]] = TypeAdapter(tuple[_Start, ...] | None)
_STARTED_ATTEMPT: Final[TypeAdapter[tuple[str, str, str] | None]] = TypeAdapter(tuple[str, str, str] | None)
_Pick: TypeAlias = tuple[float, str | None]
_PICKS: Final[TypeAdapter[tuple[_Pick, ...] | None]] = TypeAdapter(tuple[_Pick, ...] | None)
_PICKED_DEPLOYMENTS: Final[TypeAdapter[tuple[str, ...] | None]] = TypeAdapter(tuple[str, ...] | None)


def _request_count_key(model_group: str, deployment_id: str) -> str:
    return f"{model_group}_request_count:{deployment_id}"


def _shared_count_key(ref: tuple[str, str], bucket: int | None) -> str:
    """A request adds to and later subtracts from the counter of the time bucket it started in.

    Each counter still expires a fixed time after it was created, so a count a dead worker never
    subtracted cannot outlive it. A request that finishes after its counter expired can then only
    touch that expired counter, never one holding the requests that started since.

    A call with no id cannot be matched to its start, so it counts in the one counter without a
    bucket, which is also where workers from before the buckets count."""
    return _request_count_key(*ref) if bucket is None else f"{_request_count_key(*ref)}:{bucket}"


def _bucket_keys(ref: tuple[str, str], buckets: tuple[int, ...]) -> tuple[str, ...]:
    return (_shared_count_key(ref, None), *(_shared_count_key(ref, bucket) for bucket in buckets))


def _live_buckets(bucket: int) -> tuple[int, ...]:
    """Every bucket whose counter can still exist, and the next one for a worker whose clock runs ahead."""
    return tuple(range(bucket + 1, bucket - _LIVE_BUCKETS_BEHIND - 1, -1))


def _model_group(metadata: _Metadata | None) -> str | None:
    return metadata.get("model_group") if metadata else None


def _served_model_group(metadata: _Metadata | None) -> str | None:
    return metadata.get("deployment_model_name") if metadata else None


def _deployment_id(model_info: _ModelInfo | None) -> str | int | None:
    return model_info.get("id") if model_info else None


def _routed_deployment_id(metadata: _Metadata | None) -> str | int | None:
    return _deployment_id(metadata.get("model_info")) if metadata else None


def _group_served_by(metadata: _Metadata | None, deployment_id: str) -> str | None:
    routed_id: Final = _routed_deployment_id(metadata)
    return _served_model_group(metadata) if routed_id is not None and str(routed_id) == deployment_id else None


def _deployment_ref(kwargs: Mapping[str, object]) -> tuple[str, str] | None:
    call_type: Final = kwargs.get("call_type")
    if (
        is_batch_retrieve_call_type(call_type)
        or call_type == CallTypes.arealtime.value
        or kwargs.get(LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL)
    ):
        return None
    try:
        call: Final = _CALL_KWARGS.validate_python(kwargs)
    except ValidationError:
        return None
    litellm_params: Final = call.get("litellm_params") or _LitellmParams()
    routing_metadata: Final = (litellm_params.get("litellm_metadata"), litellm_params.get("metadata"))
    deployment_id: Final = next(
        (
            deployment_id
            for deployment_id in (
                _deployment_id(litellm_params.get("model_info")),
                *map(_routed_deployment_id, routing_metadata),
            )
            if deployment_id is not None
        ),
        None,
    )
    if deployment_id is None:
        return None
    served_groups: Final = (_group_served_by(metadata, str(deployment_id)) for metadata in routing_metadata)
    model_group: Final = next(
        (group for group in (*served_groups, *map(_model_group, routing_metadata)) if group is not None),
        None,
    )
    if model_group is None:
        return None
    return model_group, str(deployment_id)


def _reservation_key(deployment_id: str) -> str:
    return f"least_busy_reservations:{deployment_id}"


def _started_attempts_key(call_id: str, ref: tuple[str, str]) -> str:
    return f"least_busy_started:{call_id}:{_request_count_key(*ref)}"


def _started_attempt_key(attempt_id: str) -> str:
    return f"least_busy_attempt:{attempt_id}"


def _picked_deployments_key(call_id: str) -> str:
    return f"least_busy_picked:{call_id}"


def call_id_of(kwargs: Mapping[str, object]) -> str | None:
    call_id: Final = kwargs.get("litellm_call_id")
    return call_id if isinstance(call_id, str) else None


def _deployment_refs(
    model_group: str, healthy_deployments: Sequence[Mapping[str, object]]
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (deployment.get("model_name") or model_group, str(deployment["model_info"]["id"]))
        for deployment in _DEPLOYMENTS.validate_python(healthy_deployments)
    )


def _as_counts(values: Sequence[float | None]) -> tuple[int, ...]:
    return tuple(0 if value is None else int(value) for value in values)


def _deployment_totals(values: Sequence[float | None], deployments: int) -> tuple[int, ...]:
    counts: Final = _as_counts(values)
    return tuple(
        sum(counts[index : index + _SHARED_KEYS_PER_DEPLOYMENT])
        for index in range(0, deployments * _SHARED_KEYS_PER_DEPLOYMENT, _SHARED_KEYS_PER_DEPLOYMENT)
    )


def _local_counts(raw: object, keys: tuple[str, ...]) -> tuple[int, ...]:
    values: Final = _MEMORY_COUNTS.validate_python(raw)
    if values is None or len(values) != len(keys):
        return (0,) * len(keys)
    return _as_counts(values)


def _unexpired(picks: Sequence[_Pick], now: float) -> tuple[_Pick, ...]:
    return tuple(pick for pick in picks if now - pick[0] < SELECTION_RESERVATION_TTL_SECONDS)


def _without_one_pick(picks: tuple[_Pick, ...], call_id: str | None) -> tuple[_Pick, ...]:
    tags: Final = tuple(tag for _, tag in picks)
    owner: Final = next((tag for tag in (call_id, _PICK_OWNER.get()) if tag is not None and tag in tags), None)
    if owner not in tags:
        return picks
    index: Final = tags.index(owner)
    return (*picks[:index], *picks[index + 1 :])


def _least_busy_index(counts: tuple[int, ...]) -> int:
    return min(range(len(counts)), key=lambda index: counts[index])


def _warn_unreadable(model_group: str, error: Exception) -> None:
    log_redis_failure(
        verbose_router_logger,
        logging.WARNING,
        f"routing could not read the shared in-flight counts for {model_group}, "
        "falling back to this worker's own counts",
        error,
    )


def _warn_unwritable(key: str, error: Exception) -> None:
    """A Redis that refuses the counter script refuses it on every request and never opens the circuit breaker,
    so this warns once per interval and leaves the rest at DEBUG."""
    message: Final = f"routing could not update the in-flight count under {key}, other workers may not see it"
    suppressed: Final = None if isinstance(error, RedisCircuitBreakerOpenError) else _UNWRITABLE_LOG.admit()
    if suppressed is None:
        verbose_router_logger.debug("%s: %s", message, error)
        return
    repeated: Final = f" ({suppressed} more since the previous warning were logged at DEBUG)" if suppressed else ""
    log_redis_failure(verbose_router_logger, logging.WARNING, message + repeated, error)


class _ReservationStore(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: tuple[object, ...], *, ttl: float) -> None: ...

    def delete_cache(self, key: str) -> None: ...


def _picks(store: _ReservationStore, deployment_id: str) -> tuple[_Pick, ...]:
    return _PICKS.validate_python(store.get_cache(_reservation_key(deployment_id))) or ()


def _starts(store: _ReservationStore, key: str) -> tuple[_Start, ...]:
    return _STARTS.validate_python(store.get_cache(key)) or ()


def _picked_deployments(store: _ReservationStore, call_id: str) -> tuple[str, ...]:
    return _PICKED_DEPLOYMENTS.validate_python(store.get_cache(_picked_deployments_key(call_id))) or ()


def _put(store: _ReservationStore, key: str, values: tuple[object, ...], ttl: float) -> None:
    # InMemoryCache keeps a live key's first TTL, so drop the key to restart it
    store.delete_cache(key)
    if values:
        store.set_cache(key, values, ttl=ttl)


def _release_call_on(store: _ReservationStore, deployment_id: str, call_id: str) -> None:
    kept: Final = tuple(pick for pick in _picks(store, deployment_id) if pick[1] != call_id)
    _put(store, _reservation_key(deployment_id), kept, SELECTION_RESERVATION_TTL_SECONDS)


def _end_started_attempt(
    store: _ReservationStore, attempt_id: str, *, every: bool
) -> tuple[tuple[str, str], tuple[int, ...]] | None:
    """Under ``_RESERVATIONS_LOCK``: end one of the attempt's own starts (a call retried inside one
    attempt starts more than once), or ``every`` one still open. Returns the deployment and the
    bucket each ended start counted in."""
    started: Final = _STARTED_ATTEMPT.validate_python(store.get_cache(_started_attempt_key(attempt_id)))
    if started is None:
        return None
    call_id, model_group, deployment_id = started
    key: Final = _started_attempts_key(call_id, (model_group, deployment_id))
    starts: Final = _starts(store, key)
    own: Final = tuple(index for index, start in enumerate(starts) if start.attempt_id == attempt_id)
    ending: Final = frozenset(own if every else own[:1])
    _put(
        store,
        key,
        tuple(start for index, start in enumerate(starts) if index not in ending),
        IN_FLIGHT_COUNT_TTL_SECONDS,
    )
    if len(ending) == len(own):
        store.delete_cache(_started_attempt_key(attempt_id))
    if not ending:
        return None
    return (model_group, deployment_id), tuple(starts[index].bucket for index in sorted(ending))


def _end_first_start(
    store: _ReservationStore, cache: DualCache, call_id: str, ref: tuple[str, str], *, pass_through_only: bool
) -> int | None:
    key: Final = _started_attempts_key(call_id, ref)
    started: Final = _starts(store, key)
    index: Final = next(
        (index for index, start in enumerate(started) if start.pass_through or not pass_through_only), None
    )
    if index is None:
        return None
    attempt_id: Final = started[index].attempt_id
    if attempt_id is not None:
        store.delete_cache(_started_attempt_key(attempt_id))
    _put(store, key, (*started[:index], *started[index + 1 :]), IN_FLIGHT_COUNT_TTL_SECONDS)
    _count_locally(cache, _request_count_key(*ref), -1)
    return started[index].bucket


def _count_locally(cache: DualCache, key: str, delta: int) -> None:
    try:
        local: Final = cache.increment_cache(key, delta, local_only=True, ttl=IN_FLIGHT_COUNT_TTL_SECONDS)
        if local < 0:
            cache.set_cache(key, 0, local_only=True, ttl=IN_FLIGHT_COUNT_TTL_SECONDS)
    except TypeError as e:
        _warn_unwritable(key, e)


def _joins_running_write(redis_cache: RedisCache, key: str, delta: int, *, or_starts_one: bool) -> bool:
    """Leave ``delta`` to the task already writing ``key``, if there is one.

    The counter is clamped at zero, so a call's end written before its start would leave the start counted
    until the counter expires. One write at a time per counter keeps them in order, and merges what piles up
    behind a slow Redis into one write. A writer whose event loop closed never finishes, so the next one takes
    over what it left."""
    counter: Final = (id(redis_cache), key)
    with _RESERVATIONS_LOCK:
        writer: Final = _WRITERS.get(counter)
        if writer is not None and not writer.loop.is_closed():
            _WRITERS[counter] = writer._replace(behind=writer.behind + delta)
            return True
        if or_starts_one:
            _WRITERS[counter] = _Writer(asyncio.get_running_loop(), 0 if writer is None else writer.behind)
        return False


def _take_behind_write(redis_cache: RedisCache, key: str) -> int:
    """What piled up during the write that just ended. When nothing did, the counter has no writer any more."""
    counter: Final = (id(redis_cache), key)
    with _RESERVATIONS_LOCK:
        writer: Final = _WRITERS.pop(counter, None)
        if writer is None or not writer.behind:
            return 0
        _WRITERS[counter] = writer._replace(behind=0)
        return writer.behind


async def _async_write_count(redis_cache: RedisCache, key: str, delta: int) -> None:
    try:
        await redis_cache.async_increment_with_floor(key, delta, IN_FLIGHT_COUNT_TTL_SECONDS)
    except Exception as e:
        _warn_unwritable(key, e)
    except BaseException:
        with _RESERVATIONS_LOCK:
            _ = _WRITERS.pop((id(redis_cache), key), None)
        raise
    behind: Final = _take_behind_write(redis_cache, key)
    if behind:
        _ = release_in_background(_async_write_count(redis_cache, key, behind))


@with_service_target(ROUTER_USAGE_TARGET)
async def _async_count_shared(cache: DualCache, key: str, delta: int) -> None:
    redis_cache: Final = cache.redis_cache
    if redis_cache is None or _joins_running_write(redis_cache, key, delta, or_starts_one=True):
        return
    await _async_write_count(redis_cache, key, delta)


async def _async_uncount_shared(cache: DualCache, ref: tuple[str, str], buckets: tuple[int, ...]) -> None:
    for bucket, count in Counter(buckets).items():
        await _async_count_shared(cache, _shared_count_key(ref, bucket), -count)


def release_started_attempt(store: _ReservationStore, cache: DualCache, attempt_id: str) -> "asyncio.Task[None] | None":
    """End a routed attempt that never reached its success or failure callback (refused, failed
    without logging, or cancelled): its in-flight count drops now, the shared one in the background."""
    with _RESERVATIONS_LOCK:
        ended: Final = _end_started_attempt(store, attempt_id, every=True)
        if ended is None:
            return None
        ref, buckets = ended
        _count_locally(cache, _request_count_key(*ref), -len(buckets))
    return release_in_background(_async_uncount_shared(cache, ref, buckets))


def release_unstarted_picks(store: _ReservationStore, call_id: str | None) -> None:
    if call_id is None:
        return
    if not _picked_deployments(store, call_id):
        return
    with _RESERVATIONS_LOCK:
        for deployment_id in frozenset(_picked_deployments(store, call_id)):
            _release_call_on(store, deployment_id, call_id)
        store.delete_cache(_picked_deployments_key(call_id))


@contextlib.contextmanager
def owning_picks(store: _ReservationStore, call_id: str | None) -> Generator[None, None, None]:
    owner: Final = call_id or uuid.uuid4().hex
    token: Final = _PICK_OWNER.set(owner)
    try:
        yield
    finally:
        _PICK_OWNER.reset(token)
        release_unstarted_picks(store, owner)


class LeastBusyLoggingHandler(CustomLogger):
    test_flag: bool = False
    logged_success: int = 0
    logged_failure: int = 0

    def __init__(
        self,
        router_cache: DualCache,
        clock: Callable[[], float] = time.monotonic,
        reservation_store: _ReservationStore | None = None,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.router_cache = router_cache
        self.router_cache_id = str(id(router_cache))
        self._clock = clock
        self._wall_clock = wall_clock
        self._reservations: Final[_ReservationStore] = (
            reservation_store
            if reservation_store is not None
            else InMemoryCache(max_size_in_memory=SELECTION_RESERVATION_MAX_KEYS, clock=clock)
        )

    def _live_reservations(self, deployment_id: str, now: float) -> tuple[_Pick, ...]:
        return _unexpired(_picks(self._reservations, deployment_id), now)

    def _store_reservations(self, deployment_id: str, picks: tuple[_Pick, ...]) -> None:
        _put(self._reservations, _reservation_key(deployment_id), picks, SELECTION_RESERVATION_TTL_SECONDS)

    def _take_reservation(self, deployment_id: str, call_id: str | None, now: float) -> None:
        self._store_reservations(deployment_id, _without_one_pick(self._live_reservations(deployment_id, now), call_id))

    def _record_pick(self, call_id: str, deployment_id: str) -> None:
        picked: Final = (*_picked_deployments(self._reservations, call_id), deployment_id)
        _put(self._reservations, _picked_deployments_key(call_id), picked, SELECTION_RESERVATION_TTL_SECONDS)

    def _select(
        self,
        healthy_deployments: Sequence[Mapping[str, object]],
        deployment_ids: tuple[str, ...],
        keys: tuple[str, ...],
        shared: tuple[int, ...] | None,
        reserve: bool,
        call_id: str | None,
        choose: Callable[[tuple[int, ...]], int],
    ) -> Mapping[str, object] | None:
        if not healthy_deployments:
            return None
        with _RESERVATIONS_LOCK:
            now: Final = self._clock()
            counts: Final = (
                self._this_workers_counts(keys) if shared is None else self._at_least_this_workers(keys, shared)
            )
            live: Final = tuple(self._live_reservations(deployment_id, now) for deployment_id in deployment_ids)
            index: Final = choose(tuple(count + len(r) for count, r in zip(counts, live, strict=True)))
            if reserve:
                tag: Final = call_id if call_id is not None else _PICK_OWNER.get()
                self._store_reservations(deployment_ids[index], (*live[index], (now, tag)))
                if tag is not None:
                    self._record_pick(tag, deployment_ids[index])
        return healthy_deployments[index]

    def _bucket(self) -> int:
        return int(self._wall_clock() // IN_FLIGHT_BUCKET_SECONDS)

    def _start_attempt(
        self, ref: tuple[str, str], call_id: str | None, pass_through: bool, bucket: int, called_at: datetime | None
    ) -> bool:
        """Count one start. ``False`` when another selector of this router already counted it."""
        attempt_id: Final = current_attempt_id()
        key: Final = None if call_id is None else _started_attempts_key(call_id, ref)
        with _RESERVATIONS_LOCK:
            started: Final = () if key is None else _starts(self._reservations, key)
            if called_at is not None and any(start.called_at == called_at for start in started):
                return False
            now: Final = self._clock()
            self._take_reservation(ref[1], call_id, now)
            _count_locally(self.router_cache, _request_count_key(*ref), 1)
            if key is not None:
                start: Final = _Start(now, attempt_id, pass_through, bucket, called_at)
                _put(self._reservations, key, (*started, start), IN_FLIGHT_COUNT_TTL_SECONDS)
                if attempt_id is not None:
                    _put(
                        self._reservations,
                        _started_attempt_key(attempt_id),
                        (call_id, *ref),
                        IN_FLIGHT_COUNT_TTL_SECONDS,
                    )
        return True

    def _end_attempt(self, ref: tuple[str, str], call_id: str | None) -> str | None:
        """End one start of the call on this worker and return the shared counter it counted in."""
        if call_id is None:
            with _RESERVATIONS_LOCK:
                _count_locally(self.router_cache, _request_count_key(*ref), -1)
            return _shared_count_key(ref, None)
        attempt_id: Final = current_attempt_id()
        if attempt_id is not None:
            with _RESERVATIONS_LOCK:
                ended: Final = _end_started_attempt(self._reservations, attempt_id, every=False)
                if ended is not None:
                    _count_locally(self.router_cache, _request_count_key(*ended[0]), -1)
            return None if ended is None else _shared_count_key(ended[0], ended[1][0])
        with _RESERVATIONS_LOCK:
            bucket: Final = _end_first_start(
                self._reservations, self.router_cache, call_id, ref, pass_through_only=False
            )
            if bucket is None:
                self._take_reservation(ref[1], call_id, self._clock())
        return None if bucket is None else _shared_count_key(ref, bucket)

    @with_service_target(ROUTER_USAGE_TARGET)
    def log_pre_api_call(self, model: str, messages: object, kwargs: Mapping[str, object]) -> None:
        ref: Final = _deployment_ref(kwargs)
        if ref is None:
            return
        call_id: Final = call_id_of(kwargs)
        bucket: Final = self._bucket()
        called_at: Final = kwargs.get("api_call_start_time")
        if self._start_attempt(
            ref,
            call_id,
            kwargs.get("call_type") == CallTypes.pass_through.value,
            bucket,
            called_at if isinstance(called_at, datetime) else None,
        ):
            self._count_shared(_shared_count_key(ref, None if call_id is None else bucket), 1)

    @with_service_target(ROUTER_USAGE_TARGET)
    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._settle(kwargs)
        if self.test_flag:
            self.logged_success += 1

    @with_service_target(ROUTER_USAGE_TARGET)
    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._settle(kwargs)
        if self.test_flag:
            self.logged_failure += 1

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        await self._async_settle(kwargs)
        if self.test_flag:
            self.logged_success += 1

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        await self._async_settle(kwargs)
        if self.test_flag:
            self.logged_failure += 1

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_post_call_failure_hook(
        self,
        request_data: Mapping[str, object],
        original_exception: Exception,
        user_api_key_dict: "UserAPIKeyAuth",
        traceback_str: str | None = None,
    ) -> None:
        if request_data.get("call_type") != CallTypes.pass_through.value:
            return
        ref: Final = _deployment_ref(request_data)
        call_id: Final = call_id_of(request_data)
        if ref is None or call_id is None:
            return
        with _RESERVATIONS_LOCK:
            bucket: Final = _end_first_start(
                self._reservations, self.router_cache, call_id, ref, pass_through_only=True
            )
        if bucket is not None:
            await released(
                (release_in_background(_async_count_shared(self.router_cache, _shared_count_key(ref, bucket), -1)),)
            )

    @with_service_target(ROUTER_USAGE_TARGET)
    def get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: Sequence[Mapping[str, object]],
        reserve: bool = False,
        call_id: str | None = None,
        choose: Callable[[tuple[int, ...]], int] = _least_busy_index,
    ) -> Mapping[str, object] | None:
        refs: Final = _deployment_refs(model_group, healthy_deployments)
        deployment_ids: Final = tuple(deployment_id for _, deployment_id in refs)
        keys: Final = tuple(_request_count_key(*ref) for ref in refs)
        redis_cache: Final = self.router_cache.redis_cache
        if redis_cache is not None and len(refs) > 1:
            try:
                shared: Final = _deployment_totals(
                    redis_cache.batch_get_counts(list(self._shared_keys(refs))), len(refs)
                )
            except Exception as e:
                _warn_unreadable(model_group, e)
            else:
                return self._select(healthy_deployments, deployment_ids, keys, shared, reserve, call_id, choose)
        return self._select(healthy_deployments, deployment_ids, keys, None, reserve, call_id, choose)

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: Sequence[Mapping[str, object]],
        reserve: bool = False,
        call_id: str | None = None,
        choose: Callable[[tuple[int, ...]], int] = _least_busy_index,
    ) -> Mapping[str, object] | None:
        refs: Final = _deployment_refs(model_group, healthy_deployments)
        deployment_ids: Final = tuple(deployment_id for _, deployment_id in refs)
        keys: Final = tuple(_request_count_key(*ref) for ref in refs)
        redis_cache: Final = self.router_cache.redis_cache
        if redis_cache is not None and len(refs) > 1:
            try:
                shared: Final = _deployment_totals(
                    await redis_cache.async_batch_get_counts(list(self._shared_keys(refs))), len(refs)
                )
            except Exception as e:
                _warn_unreadable(model_group, e)
            else:
                return self._select(healthy_deployments, deployment_ids, keys, shared, reserve, call_id, choose)
        return self._select(healthy_deployments, deployment_ids, keys, None, reserve, call_id, choose)

    def _shared_keys(self, refs: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
        buckets: Final = _live_buckets(self._bucket())
        return tuple(chain.from_iterable(_bucket_keys(ref, buckets) for ref in refs))

    def _settle(self, kwargs: Mapping[str, object]) -> None:
        ref: Final = _deployment_ref(kwargs)
        ended: Final = None if ref is None else self._end_attempt(ref, call_id_of(kwargs))
        if ended is not None:
            self._count_shared(ended, -1)

    async def _async_settle(self, kwargs: Mapping[str, object]) -> None:
        ref: Final = _deployment_ref(kwargs)
        ended: Final = None if ref is None else self._end_attempt(ref, call_id_of(kwargs))
        if ended is not None:
            await released((release_in_background(_async_count_shared(self.router_cache, ended, -1)),))

    def _this_workers_counts(self, keys: tuple[str, ...]) -> tuple[int, ...]:
        return _local_counts(self.router_cache.batch_get_cache(list(keys), local_only=True), keys)

    def _at_least_this_workers(self, keys: tuple[str, ...], shared: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(max(counts) for counts in zip(shared, self._this_workers_counts(keys), strict=True))

    def _count_shared(self, key: str, delta: int) -> None:
        redis_cache: Final = self.router_cache.redis_cache
        if redis_cache is None:
            return
        if is_event_loop_running():
            _ = release_in_background(_async_count_shared(self.router_cache, key, delta))
            return
        if _joins_running_write(redis_cache, key, delta, or_starts_one=False):
            return
        try:
            redis_cache.increment_with_floor(key, delta, IN_FLIGHT_COUNT_TTL_SECONDS)
        except Exception as e:
            _warn_unwritable(key, e)
