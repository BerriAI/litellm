import asyncio
import contextlib
import functools
import logging
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, TypeAlias

from pydantic import InstanceOf, TypeAdapter, ValidationError
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm._internal_context import with_service_target
from litellm._logging import verbose_router_logger
from litellm.caching.caching import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache, log_redis_failure
from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.attempt_settlement import current_attempt_id, release_in_background, released
from litellm.litellm_core_utils.batch_utils import is_batch_retrieve_call_type
from litellm.redis.stores.router_usage import ROUTER_USAGE_TARGET
from litellm.router_strategy.least_busy_picks import (
    SELECTION_RESERVATION_TTL_SECONDS,
    Candidate,
    RedisPicks,
    SharedCounts,
    SharedPicks,
    async_outcome,
    in_event_loop,
    outcome,
)
from litellm.types.utils import CallTypes

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

IN_FLIGHT_COUNT_TTL_SECONDS: Final = 60 * 60
IN_FLIGHT_BUCKET_SECONDS: Final = IN_FLIGHT_COUNT_TTL_SECONDS // 2
_LIVE_BUCKETS_BEHIND: Final = 1 + IN_FLIGHT_COUNT_TTL_SECONDS // IN_FLIGHT_BUCKET_SECONDS
SELECTION_RESERVATION_MAX_KEYS: Final = 20_000
_RESERVATIONS_LOCK: Final = threading.Lock()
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


_STARTS: Final[TypeAdapter[tuple[_Start, ...] | None]] = TypeAdapter(tuple[_Start, ...] | None)
_STARTED_ATTEMPT: Final[TypeAdapter[tuple[str, str, str] | None]] = TypeAdapter(tuple[str, str, str] | None)
_PICKED_DEPLOYMENTS: Final[TypeAdapter[tuple[str, ...] | None]] = TypeAdapter(tuple[str, ...] | None)


@dataclass(frozen=True, slots=True)
class _SharedPick:
    picks: SharedPicks
    deployment_ids: tuple[str, ...]
    token: str


_Pick: TypeAlias = tuple[float, str | None, InstanceOf[_SharedPick] | None]
_PICKS: Final[TypeAdapter[tuple[_Pick, ...] | None]] = TypeAdapter(tuple[_Pick, ...] | None)


def _shared_pick(picks: SharedPicks, token: str, deployment_id: str) -> _SharedPick | None:
    return _SharedPick(picks, (deployment_id,), token) if token else None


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


def _local_counts(raw: object, keys: tuple[str, ...]) -> tuple[int, ...]:
    values: Final = _MEMORY_COUNTS.validate_python(raw)
    if values is None or len(values) != len(keys):
        return (0,) * len(keys)
    return _as_counts(values)


def _unexpired(picks: Sequence[_Pick], now: float) -> tuple[_Pick, ...]:
    return tuple(pick for pick in picks if now - pick[0] < SELECTION_RESERVATION_TTL_SECONDS)


def _without_one_pick(picks: tuple[_Pick, ...], call_id: str | None) -> tuple[tuple[_Pick, ...], _Pick | None]:
    tags: Final = tuple(tag for _, tag, _ in picks)
    owner: Final = next((tag for tag in (call_id, _PICK_OWNER.get()) if tag is not None and tag in tags), None)
    if owner not in tags:
        return picks, None
    index: Final = tags.index(owner)
    return (*picks[:index], *picks[index + 1 :]), picks[index]


def _unshared(picks: Sequence[_Pick]) -> int:
    return sum(1 for _, _, shared in picks if shared is None)


def _least_busy_index(counts: tuple[int, ...]) -> int:
    return min(range(len(counts)), key=lambda index: counts[index])


def _warn_unreadable(model_group: str, error: Exception) -> None:
    log_redis_failure(
        verbose_router_logger,
        logging.WARNING,
        f"least-busy routing could not use the shared in-flight counts and picks for {model_group}, "
        "falling back to this worker's own counts",
        error,
    )


def _warn_unwritable(key: str, error: Exception) -> None:
    log_redis_failure(
        verbose_router_logger,
        logging.WARNING,
        f"least-busy routing could not update the in-flight count under {key}",
        error,
    )


def _warn_unreleased(deployment_ids: str, error: Exception) -> None:
    log_redis_failure(
        verbose_router_logger,
        logging.WARNING,
        f"least-busy routing could not drop its pick on {deployment_ids}, which lapses on its own",
        error,
    )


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


def _release_call_on(store: _ReservationStore, deployment_id: str, call_id: str) -> tuple[_SharedPick, ...]:
    picks: Final = _picks(store, deployment_id)
    kept: Final = tuple(pick for pick in picks if pick[1] != call_id)
    _put(store, _reservation_key(deployment_id), kept, SELECTION_RESERVATION_TTL_SECONDS)
    return tuple(shared for _, tag, shared in picks if tag == call_id and shared is not None)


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


@with_service_target(ROUTER_USAGE_TARGET)
async def _async_count_shared(cache: DualCache, key: str, delta: int) -> None:
    redis_cache: Final = cache.redis_cache
    if redis_cache is None:
        return
    counted: Final = await async_outcome(
        redis_cache.async_increment_with_floor(key, delta, IN_FLIGHT_COUNT_TTL_SECONDS)
    )
    if isinstance(counted, Exception):
        _warn_unwritable(key, counted)


async def _async_uncount_shared(cache: DualCache, ref: tuple[str, str], buckets: tuple[int, ...]) -> None:
    for bucket, count in Counter(buckets).items():
        await _async_count_shared(cache, _shared_count_key(ref, bucket), -count)


def _note_unreleased(deployment_ids: str, error: Exception) -> None:
    verbose_router_logger.debug("least-busy routing could not drop an unanswered pick on %s: %s", deployment_ids, error)


_Unreleased: TypeAlias = Callable[[str, Exception], None]


def _release(pick: _SharedPick, unreleased: _Unreleased) -> None:
    released: Final = outcome(functools.partial(pick.picks.release, pick.deployment_ids, pick.token))
    if isinstance(released, Exception):
        unreleased(", ".join(pick.deployment_ids), released)


async def _async_release(pick: _SharedPick, unreleased: _Unreleased) -> None:
    released: Final = await async_outcome(pick.picks.async_release(pick.deployment_ids, pick.token))
    if isinstance(released, Exception):
        unreleased(", ".join(pick.deployment_ids), released)


@with_service_target(ROUTER_USAGE_TARGET)
async def _async_forget_shared(shared: tuple[_SharedPick, ...], unreleased: _Unreleased) -> None:
    for pick in shared:
        await _async_release(pick, unreleased)


@with_service_target(ROUTER_USAGE_TARGET)
def _forget_shared(shared: tuple[_SharedPick, ...], unreleased: _Unreleased = _warn_unreleased) -> None:
    """Drop picks from the shared store once they started or were given up, in the background when a loop runs."""
    if not shared:
        return
    if in_event_loop():
        release_in_background(_async_forget_shared(shared, unreleased))
        return
    for pick in shared:
        _release(pick, unreleased)


def _forget_unanswered(picks: SharedPicks, deployment_ids: tuple[str, ...], token: str) -> None:
    """A pick whose answer never arrived may still have landed, on any candidate, so drop it from each in one call."""
    if token:
        _forget_shared((_SharedPick(picks, tuple(dict.fromkeys(deployment_ids)), token),), _note_unreleased)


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
        shared: Final = tuple(
            chain.from_iterable(
                _release_call_on(store, deployment_id, call_id)
                for deployment_id in frozenset(_picked_deployments(store, call_id))
            )
        )
        store.delete_cache(_picked_deployments_key(call_id))
    _forget_shared(shared)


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
        shared_picks: Callable[[RedisCache], SharedPicks] = RedisPicks,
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
        self._shared_picks: Final = shared_picks
        self._picks: tuple[RedisCache, SharedPicks] | None = None

    def _picks_for(self, redis_cache: RedisCache) -> SharedPicks:
        """One store per Redis client, since it learns whether that server refuses a script across slots."""
        cached: Final = self._picks
        if cached is not None and cached[0] is redis_cache:
            return cached[1]
        picks: Final = self._shared_picks(redis_cache)
        self._picks = (redis_cache, picks)
        return picks

    def _live_reservations(self, deployment_id: str, now: float) -> tuple[_Pick, ...]:
        return _unexpired(_picks(self._reservations, deployment_id), now)

    def _store_reservations(self, deployment_id: str, picks: tuple[_Pick, ...]) -> None:
        _put(self._reservations, _reservation_key(deployment_id), picks, SELECTION_RESERVATION_TTL_SECONDS)

    def _take_reservation(self, deployment_id: str, call_id: str | None, now: float) -> _SharedPick | None:
        kept, taken = _without_one_pick(self._live_reservations(deployment_id, now), call_id)
        self._store_reservations(deployment_id, kept)
        return None if taken is None else taken[2]

    def _record_pick(self, call_id: str, deployment_id: str) -> None:
        picked: Final = (*_picked_deployments(self._reservations, call_id), deployment_id)
        _put(self._reservations, _picked_deployments_key(call_id), picked, SELECTION_RESERVATION_TTL_SECONDS)

    def _hold(self, deployment_id: str, call_id: str | None, now: float, shared: _SharedPick | None) -> None:
        tag: Final = call_id if call_id is not None else _PICK_OWNER.get()
        self._store_reservations(deployment_id, (*self._live_reservations(deployment_id, now), (now, tag, shared)))
        if tag is not None:
            self._record_pick(tag, deployment_id)

    def _select(
        self,
        healthy_deployments: Sequence[Mapping[str, object]],
        deployment_ids: tuple[str, ...],
        keys: tuple[str, ...],
        reserve: bool,
        call_id: str | None,
        shared_counts: SharedCounts | None = None,
    ) -> Mapping[str, object] | None:
        if not healthy_deployments:
            return None
        with _RESERVATIONS_LOCK:
            now: Final = self._clock()
            own: Final = self._this_workers_counts(keys)
            counts: Final = (
                own
                if shared_counts is None
                else tuple(max(mine, shared) for mine, shared in zip(own, shared_counts.counts, strict=True))
            )
            live: Final = tuple(self._live_reservations(deployment_id, now) for deployment_id in deployment_ids)
            index: Final = _least_busy_index(tuple(count + len(r) for count, r in zip(counts, live, strict=True)))
            if reserve:
                self._hold(deployment_ids[index], call_id, now, None)
        return healthy_deployments[index]

    def _candidates(self, deployment_ids: tuple[str, ...], keys: tuple[str, ...]) -> tuple[Candidate, ...]:
        with _RESERVATIONS_LOCK:
            now: Final = self._clock()
            counts: Final = self._this_workers_counts(keys)
            return tuple(
                Candidate(deployment_id, count, _unshared(self._live_reservations(deployment_id, now)))
                for deployment_id, count in zip(deployment_ids, counts, strict=True)
            )

    def _picked(
        self,
        healthy_deployments: Sequence[Mapping[str, object]],
        deployment_ids: tuple[str, ...],
        index: int,
        call_id: str | None,
        shared: _SharedPick | None,
    ) -> Mapping[str, object]:
        if shared is not None:
            with _RESERVATIONS_LOCK:
                self._hold(deployment_ids[index], call_id, self._clock(), shared)
        return healthy_deployments[index]

    def _bucket(self) -> int:
        return int(self._wall_clock() // IN_FLIGHT_BUCKET_SECONDS)

    def _start_attempt(
        self, ref: tuple[str, str], call_id: str | None, pass_through: bool, bucket: int
    ) -> _SharedPick | None:
        attempt_id: Final = current_attempt_id()
        with _RESERVATIONS_LOCK:
            now: Final = self._clock()
            taken: Final = self._take_reservation(ref[1], call_id, now)
            _count_locally(self.router_cache, _request_count_key(*ref), 1)
            if call_id is not None:
                key: Final = _started_attempts_key(call_id, ref)
                started: Final = (*_starts(self._reservations, key), _Start(now, attempt_id, pass_through, bucket))
                _put(self._reservations, key, started, IN_FLIGHT_COUNT_TTL_SECONDS)
                if attempt_id is not None:
                    _put(
                        self._reservations,
                        _started_attempt_key(attempt_id),
                        (call_id, *ref),
                        IN_FLIGHT_COUNT_TTL_SECONDS,
                    )
        return taken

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
            unstarted: Final = None if bucket is not None else self._take_reservation(ref[1], call_id, self._clock())
        _forget_shared(() if unstarted is None else (unstarted,))
        return None if bucket is None else _shared_count_key(ref, bucket)

    @with_service_target(ROUTER_USAGE_TARGET)
    def log_pre_api_call(self, model: str, messages: object, kwargs: Mapping[str, object]) -> None:
        ref: Final = _deployment_ref(kwargs)
        if ref is None:
            return
        call_id: Final = call_id_of(kwargs)
        bucket: Final = self._bucket()
        taken: Final = self._start_attempt(
            ref, call_id, kwargs.get("call_type") == CallTypes.pass_through.value, bucket
        )
        key: Final = _shared_count_key(ref, None if call_id is None else bucket)
        if taken is None:
            self._count_shared(key, 1)
            return
        started: Final = outcome(
            functools.partial(taken.picks.start, taken.deployment_ids[0], taken.token, key, IN_FLIGHT_COUNT_TTL_SECONDS)
        )
        if isinstance(started, Exception):
            _warn_unwritable(key, started)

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
    ) -> Mapping[str, object] | None:
        refs: Final = _deployment_refs(model_group, healthy_deployments)
        deployment_ids: Final = tuple(deployment_id for _, deployment_id in refs)
        keys: Final = tuple(_request_count_key(*ref) for ref in refs)
        redis_cache: Final = self.router_cache.redis_cache
        if redis_cache is None or not healthy_deployments:
            return self._select(healthy_deployments, deployment_ids, keys, reserve, call_id)
        picks: Final = self._picks_for(redis_cache)
        token: Final = uuid.uuid4().hex if reserve else ""
        index: Final = outcome(
            lambda: picks.pick(self._candidates(deployment_ids, keys), self._shared_keys(refs), token)
        )
        if isinstance(index, Exception):
            _warn_unreadable(model_group, index)
            _forget_unanswered(picks, deployment_ids, token)
            return self._select(healthy_deployments, deployment_ids, keys, reserve, call_id)
        if isinstance(index, SharedCounts):
            return self._select(healthy_deployments, deployment_ids, keys, reserve, call_id, index)
        return self._picked(
            healthy_deployments, deployment_ids, index, call_id, _shared_pick(picks, token, deployment_ids[index])
        )

    @with_service_target(ROUTER_USAGE_TARGET)
    async def async_get_available_deployments(
        self,
        model_group: str,
        healthy_deployments: Sequence[Mapping[str, object]],
        reserve: bool = False,
        call_id: str | None = None,
    ) -> Mapping[str, object] | None:
        refs: Final = _deployment_refs(model_group, healthy_deployments)
        deployment_ids: Final = tuple(deployment_id for _, deployment_id in refs)
        keys: Final = tuple(_request_count_key(*ref) for ref in refs)
        redis_cache: Final = self.router_cache.redis_cache
        if redis_cache is None or not healthy_deployments:
            return self._select(healthy_deployments, deployment_ids, keys, reserve, call_id)
        picks: Final = self._picks_for(redis_cache)
        token: Final = uuid.uuid4().hex if reserve else ""
        try:
            index: Final = await async_outcome(
                picks.async_pick(self._candidates(deployment_ids, keys), self._shared_keys(refs), token)
            )
        except asyncio.CancelledError:
            _forget_unanswered(picks, deployment_ids, token)
            raise
        if isinstance(index, Exception):
            _warn_unreadable(model_group, index)
            _forget_unanswered(picks, deployment_ids, token)
            return self._select(healthy_deployments, deployment_ids, keys, reserve, call_id)
        if isinstance(index, SharedCounts):
            return self._select(healthy_deployments, deployment_ids, keys, reserve, call_id, index)
        return self._picked(
            healthy_deployments, deployment_ids, index, call_id, _shared_pick(picks, token, deployment_ids[index])
        )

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

    def _count_shared(self, key: str, delta: int) -> None:
        redis_cache: Final = self.router_cache.redis_cache
        if redis_cache is None:
            return
        counted: Final = outcome(lambda: redis_cache.increment_with_floor(key, delta, IN_FLIGHT_COUNT_TTL_SECONDS))
        if isinstance(counted, Exception):
            _warn_unwritable(key, counted)
