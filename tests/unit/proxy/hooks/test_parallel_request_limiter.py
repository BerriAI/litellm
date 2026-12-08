"""
Unit Tests for the max parallel request limiter v1 for the proxy
"""

import asyncio
import contextlib
import itertools
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from typing import Final
from unittest.mock import AsyncMock, Mock

import pytest
from opentelemetry.trace import Span
from starlette.types import Message, Receive, Scope, Send

from litellm.caching.caching import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.caching.redis_batch import Batch
from litellm.constants import (
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    MANAGED_BACKGROUND_RESPONSE_METADATA_KEY,
    USAGE_ONLY_SETTLEMENT_KEY,
)
from litellm.exceptions import RateLimitType
from litellm.interactions.background_cost_polling import rebuild_logging_obj
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.hooks.parallel_request_limiter import (
    SLOT_RELEASED_BEFORE_LOGGING,
    PROXY_MaxParallelRequestsHandler,
    legacy_websocket_slot_id,
)
from litellm.proxy.middleware.redis_request_batch_middleware import (
    LegacyParallelSlots,
    RedisRequestBatchMiddleware,
    legacy_parallel_slots,
)
from litellm.proxy.utils import InternalUsageCache, ProxyLogging, hash_token
from litellm.redis.stores.rate_limits import RateLimitScope, RateLimitStore
from litellm.rust_bridge._rust import GaugesAcquired, RedisStoreError
from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.utils import (
    BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN,
    CallTypes,
    EmbeddingResponse,
    ModelResponse,
    TextCompletionResponse,
    Usage,
)

FROZEN_INSTANT: Final = datetime(2026, 1, 31, 23, 59, 30)
LAST_MICROSECOND_OF_JANUARY: Final = datetime(2026, 1, 31, 23, 59, 59, 999999)
FIRST_MICROSECOND_OF_FEBRUARY: Final = datetime(2026, 2, 1, 0, 0, 0, 1)
LAST_MINUTE_OF_JANUARY: Final = "2026-01-31-23-59"
FIRST_MINUTE_OF_FEBRUARY: Final = "2026-02-01-00-00"
TORN_MINUTE_OF_JANUARY: Final = "2026-01-31-00-00"


def _frozen_clock() -> datetime:
    return FROZEN_INSTANT


def _clock_reading(instants: Iterator[datetime]) -> Callable[[], datetime]:
    return lambda: next(instants)


def _clock_rolling_over_after_first_read() -> Callable[[], datetime]:
    return _clock_reading(
        itertools.chain([LAST_MICROSECOND_OF_JANUARY], itertools.repeat(FIRST_MICROSECOND_OF_FEBRUARY))
    )


@pytest.mark.asyncio
async def test_native_websocket_keeps_global_slot_after_cache_expiry() -> None:
    now: Final = {"seconds": 0.0}
    memory: Final = InMemoryCache(clock=lambda: now["seconds"])
    cache: Final = DualCache(in_memory_cache=memory)
    handler: Final = PROXY_MaxParallelRequestsHandler(InternalUsageCache(cache), clock=_frozen_clock)
    identity: Final = UserAPIKeyAuth(api_key="test-soniox-key")
    data: Final = {"metadata": {"global_max_parallel_requests": 1}}
    token: Final = legacy_websocket_slot_id.set("first-socket")
    try:
        await handler.async_pre_call_hook(identity, cache, data, "pass_through_endpoint")
    finally:
        legacy_websocket_slot_id.reset(token)
    now["seconds"] = 601.0

    with pytest.raises(ProxyRateLimitError):
        await handler.async_pre_call_hook(identity, cache, data, "completion")

    await handler.async_release_admitted_max_parallel_requests(identity)
    token_after_close: Final = legacy_websocket_slot_id.set("next-socket")
    try:
        await handler.async_pre_call_hook(identity, cache, data, "pass_through_endpoint")
    finally:
        legacy_websocket_slot_id.reset(token_after_close)
        await handler.async_release_admitted_max_parallel_requests(identity)


@pytest.mark.asyncio
async def test_native_websocket_keeps_its_key_slot_across_minute_rollover() -> None:
    clock: Final = {"now": LAST_MICROSECOND_OF_JANUARY}
    cache: Final = DualCache()
    handler: Final = PROXY_MaxParallelRequestsHandler(InternalUsageCache(cache), clock=lambda: clock["now"])
    identity: Final = UserAPIKeyAuth(api_key="test-soniox-key", max_parallel_requests=2)
    token: Final = legacy_websocket_slot_id.set("first-socket")
    try:
        await handler.async_pre_call_hook(identity, cache, {}, "pass_through_endpoint")
    finally:
        legacy_websocket_slot_id.reset(token)

    clock["now"] = FIRST_MICROSECOND_OF_FEBRUARY
    await asyncio.create_task(handler.async_pre_call_hook(identity, cache, {}, "completion"))
    with pytest.raises(ProxyRateLimitError):
        await handler.async_pre_call_hook(identity, cache, {}, "completion")

    await handler.async_release_admitted_max_parallel_requests(identity)
    old_bucket: Final = await cache.async_get_cache(f"{identity.api_key}::{LAST_MINUTE_OF_JANUARY}::request_count")
    current_bucket: Final = await cache.async_get_cache(
        f"{identity.api_key}::{FIRST_MINUTE_OF_FEBRUARY}::request_count"
    )
    assert old_bucket == {"current_requests": 0, "current_tpm": 0, "current_rpm": 1}
    assert current_bucket == {"current_requests": 1, "current_tpm": 0, "current_rpm": 1}


@pytest.mark.asyncio
async def test_late_http_completion_cannot_erase_the_new_minutes_websocket_slot() -> None:
    clock: Final = {"now": LAST_MICROSECOND_OF_JANUARY}
    cache: Final = DualCache()
    handler: Final = PROXY_MaxParallelRequestsHandler(InternalUsageCache(cache), clock=lambda: clock["now"])
    identity: Final = UserAPIKeyAuth(api_key="test-soniox-key", max_parallel_requests=1)
    await asyncio.create_task(handler.async_pre_call_hook(identity, cache, {}, "completion"))

    clock["now"] = FIRST_MICROSECOND_OF_FEBRUARY
    token: Final = legacy_websocket_slot_id.set("first-socket")
    try:
        await handler.async_pre_call_hook(identity, cache, {}, "pass_through_endpoint")
    finally:
        legacy_websocket_slot_id.reset(token)

    await handler.async_log_success_event(
        {"call_type": "completion", "litellm_params": {"metadata": {"user_api_key": identity.api_key}}},
        Usage(total_tokens=0),
        LAST_MICROSECOND_OF_JANUARY,
        FIRST_MICROSECOND_OF_FEBRUARY,
    )
    contender: Final = legacy_websocket_slot_id.set("second-socket")
    try:
        with pytest.raises(ProxyRateLimitError):
            await handler.async_pre_call_hook(identity, cache, {}, "pass_through_endpoint")
    finally:
        legacy_websocket_slot_id.reset(contender)
        await handler.async_release_admitted_max_parallel_requests(identity)


@pytest.mark.parametrize("disconnected", [False, True])
@pytest.mark.asyncio
async def test_http_request_releases_each_admitted_slot_on_response_or_disconnect(disconnected: bool) -> None:
    released: Final[list[str]] = []
    sent_after_release: Final[list[tuple[str, ...]]] = []

    async def release(slot: str) -> None:
        released.append(slot)

    async def admit(slot: str) -> None:
        slots: Final = legacy_parallel_slots.get()
        assert slots is not None
        slots.push_async_callback(release, slot)

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await admit("outer")
        await asyncio.create_task(admit("child"))
        await send({"type": "http.response.body", "body": b"first", "more_body": True})
        if (await receive())["type"] == "http.disconnect" and disconnected:
            return
        await send({"type": "http.response.body", "body": b"last"})

    async def send(message: Message) -> None:
        sent_after_release.append(tuple(released))

    await RedisRequestBatchMiddleware(app)({"type": "http"}, receive, send)

    assert released == ["child", "outer"]
    assert sent_after_release == ([()] if disconnected else [(), ("child", "outer")])
    assert legacy_parallel_slots.get() is None


@pytest.mark.asyncio
async def test_http_admission_releases_the_shared_slot_if_the_response_finishes_mid_acquire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redis: Final = Mock(spec=RedisCache)
    redis.async_batch_get_cache.return_value = {}
    cache: Final = DualCache(redis_cache=redis)
    handler: Final = PROXY_MaxParallelRequestsHandler(InternalUsageCache(cache), clock=_frozen_clock)
    auth: Final = UserAPIKeyAuth(api_key=hash_token("closed-admission"), max_parallel_requests=1)
    acquire_started: Final = asyncio.Event()
    response_finished: Final = asyncio.Event()
    acquired: Final[list[str]] = []
    released: Final[list[str]] = []

    async def acquire(
        scopes: tuple[tuple[RateLimitScope, int], ...], ttl: int, slot: str, *, batch: Batch
    ) -> GaugesAcquired:
        acquired.append(slot)
        acquire_started.set()
        await response_finished.wait()
        return GaugesAcquired([1])

    async def release(scopes: tuple[RateLimitScope, ...], slot: str, *, batch: Batch) -> None:
        released.append(slot)

    store: Final = Mock(spec=RateLimitStore, parallel_acquire=acquire, parallel_release=release)
    monkeypatch.setitem(vars(handler), "_shared_rate_limits", store)

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        response_finished.set()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        admission: Final = asyncio.create_task(handler.async_pre_call_hook(auth, cache, {}, "completion"))
        async with asyncio.timeout(5):
            await acquire_started.wait()
            await send({"type": "http.response.body", "body": b""})
            with pytest.raises(ProxyRateLimitError):
                await admission

    await RedisRequestBatchMiddleware(app)({"type": "http"}, receive, send)

    assert len(acquired) == 1
    assert released == acquired


@pytest.mark.asyncio
async def test_the_per_minute_limit_counts_concurrent_shared_slot_admissions(monkeypatch: pytest.MonkeyPatch) -> None:
    redis: Final = Mock(spec=RedisCache)
    redis.async_batch_get_cache.return_value = {}
    cache: Final = DualCache(redis_cache=redis)
    handler: Final = PROXY_MaxParallelRequestsHandler(InternalUsageCache(cache), clock=_frozen_clock)
    auth: Final = UserAPIKeyAuth(api_key=hash_token("minute-admission"), max_parallel_requests=2, rpm_limit=1)
    both_acquiring: Final = asyncio.Event()
    acquiring: Final[list[str]] = []

    async def acquire(
        scopes: tuple[tuple[RateLimitScope, int], ...], ttl: int, slot: str, *, batch: Batch
    ) -> GaugesAcquired:
        acquiring.append(slot)
        if len(acquiring) == 2:
            both_acquiring.set()
        await both_acquiring.wait()
        return GaugesAcquired([len(acquiring)])

    store: Final = Mock(spec=RateLimitStore, parallel_acquire=acquire)
    monkeypatch.setitem(vars(handler), "_shared_rate_limits", store)

    async def rate_limit(slot: str) -> RateLimitType | None:
        token: Final = legacy_websocket_slot_id.set(slot)
        try:
            await handler.async_pre_call_hook(auth, cache, {}, CallTypes.pass_through.value)
        except ProxyRateLimitError as error:
            return error.rate_limit_type
        else:
            await handler.async_release_admitted_max_parallel_requests(auth)
            return None
        finally:
            legacy_websocket_slot_id.reset(token)

    async with asyncio.timeout(5):
        assert set(await asyncio.gather(rate_limit("one"), rate_limit("two"))) == {None, RateLimitType.REQUESTS}


@pytest.mark.asyncio
async def test_shared_key_still_counts_a_locally_admitted_socket_when_redis_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redis: Final = Mock(spec=RedisCache)
    redis.async_batch_get_cache.return_value = {}
    cache: Final = DualCache(redis_cache=redis)
    handler: Final = PROXY_MaxParallelRequestsHandler(InternalUsageCache(cache), clock=_frozen_clock)
    auth: Final = UserAPIKeyAuth(api_key=hash_token("redis-recovery"), max_parallel_requests=1)
    acquire: Final = AsyncMock(side_effect=[RedisStoreError("timeout"), GaugesAcquired([1])])
    release: Final = AsyncMock(return_value=(0,))
    store: Final = Mock(spec=RateLimitStore, parallel_acquire=acquire, parallel_release=release)
    monkeypatch.setitem(vars(handler), "_shared_rate_limits", store)

    socket_token: Final = legacy_websocket_slot_id.set("active-socket")
    try:
        await handler.async_pre_call_hook(auth, cache, {}, CallTypes.pass_through.value)
    finally:
        legacy_websocket_slot_id.reset(socket_token)

    async with LegacyParallelSlots() as slots:
        http_token: Final = legacy_parallel_slots.set(slots)
        try:
            with pytest.raises(ProxyRateLimitError):
                await handler.async_pre_call_hook(auth, cache, {}, CallTypes.completion.value)
            assert acquire.await_count == 1
            await handler.async_release_admitted_max_parallel_requests(auth)
            await handler.async_pre_call_hook(auth, cache, {}, CallTypes.completion.value)
        finally:
            legacy_parallel_slots.reset(http_token)

    assert acquire.await_count == 2
    assert release.await_count == 2


@pytest.mark.asyncio
async def test_shared_key_retries_the_same_redis_slot_after_a_failed_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redis: Final = Mock(spec=RedisCache)
    redis.async_batch_get_cache.return_value = {}
    cache: Final = DualCache(redis_cache=redis)
    handler: Final = PROXY_MaxParallelRequestsHandler(InternalUsageCache(cache), clock=_frozen_clock)
    auth: Final = UserAPIKeyAuth(api_key=hash_token("redis-release-retry"), max_parallel_requests=1)
    acquire: Final = AsyncMock(return_value=GaugesAcquired([1]))
    recovered: Final = asyncio.Event()
    releases: Final[list[str]] = []

    async def release(scopes: tuple[RateLimitScope, ...], slot: str, *, batch: Batch) -> tuple[int, ...]:
        releases.append(slot)
        if len(releases) == 1:
            raise RedisStoreError("timeout")
        recovered.set()
        return (0,)

    store: Final = Mock(spec=RateLimitStore, parallel_acquire=acquire, parallel_release=release)
    monkeypatch.setitem(vars(handler), "_shared_rate_limits", store)

    async with LegacyParallelSlots() as slots:
        token: Final = legacy_parallel_slots.set(slots)
        try:
            await handler.async_pre_call_hook(auth, cache, {}, CallTypes.completion.value)
        finally:
            legacy_parallel_slots.reset(token)

    async with asyncio.timeout(5):
        await recovered.wait()

    assert acquire.await_count == 1
    assert len(releases) == 2
    assert releases[0] == releases[1]


@pytest.mark.asyncio
async def test_cancelled_shared_release_frees_the_local_websocket_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    redis: Final = Mock(spec=RedisCache)
    redis.async_batch_get_cache.return_value = {}
    cache: Final = DualCache(redis_cache=redis)
    handler: Final = PROXY_MaxParallelRequestsHandler(InternalUsageCache(cache), clock=_frozen_clock)
    first: Final = UserAPIKeyAuth(api_key=hash_token("cancelled-release"), max_parallel_requests=1)
    second: Final = UserAPIKeyAuth(api_key=hash_token("next-admission"), max_parallel_requests=1)
    acquire: Final = AsyncMock(return_value=GaugesAcquired([1]))
    retry: Final = asyncio.Event()
    releases: Final[list[str]] = []

    async def release(scopes: tuple[RateLimitScope, ...], slot: str, *, batch: Batch) -> tuple[int, ...]:
        releases.append(slot)
        if len(releases) == 1:
            raise asyncio.CancelledError
        retry.set()
        return (0,)

    store: Final = Mock(spec=RateLimitStore, parallel_acquire=acquire, parallel_release=release)
    monkeypatch.setitem(vars(handler), "_shared_rate_limits", store)
    data: Final = {"metadata": {"global_max_parallel_requests": 1}}
    first_slot: Final = legacy_websocket_slot_id.set("first")
    try:
        await handler.async_pre_call_hook(first, cache, data, CallTypes.pass_through.value)
        with pytest.raises(asyncio.CancelledError):
            await handler.async_release_admitted_max_parallel_requests(first)
    finally:
        legacy_websocket_slot_id.reset(first_slot)

    async with asyncio.timeout(5):
        await retry.wait()
    next_slot: Final = legacy_websocket_slot_id.set("next")
    try:
        await handler.async_pre_call_hook(second, cache, data, CallTypes.pass_through.value)
        await handler.async_release_admitted_max_parallel_requests(second)
    finally:
        legacy_websocket_slot_id.reset(next_slot)
    assert releases == ["first", "first", "next"]


@pytest.mark.asyncio
@pytest.mark.parametrize("client_disconnects", [False, True])
async def test_websocket_releases_the_slot_before_post_disconnect_work(client_disconnects: bool) -> None:
    released: Final[list[str]] = []

    async def release() -> None:
        released.append("slot")

    async def receive() -> Message:
        return {"type": "websocket.disconnect"}

    async def send(message: Message) -> None:
        assert message["type"] == "websocket.close"
        assert released == ["slot"]

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        slots: Final = legacy_parallel_slots.get()
        assert slots is not None
        slots.push_async_callback(release)
        if client_disconnects:
            assert (await receive())["type"] == "websocket.disconnect"
        else:
            await send({"type": "websocket.close", "code": 1000})
        assert released == ["slot"]
        assert not slots.accepting_slots

    await RedisRequestBatchMiddleware(app)({"type": "websocket"}, receive, send)

    assert released == ["slot"]


@pytest.mark.asyncio
async def test_http_disconnect_keeps_the_parallel_slot_until_the_detached_stream_finishes() -> None:
    from litellm.proxy.common_request_processing import _spawn_detached_stream_drain

    finish_drain: Final = asyncio.Event()
    released: Final = asyncio.Event()

    async def drain() -> None:
        await finish_drain.wait()

    async def release() -> None:
        released.set()

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        pytest.fail(f"Unexpected message after disconnect: {message}")

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        slots: Final = legacy_parallel_slots.get()
        assert slots is not None
        slots.push_async_callback(release)
        assert (await receive())["type"] == "http.disconnect"
        assert _spawn_detached_stream_drain(drain())

    try:
        await RedisRequestBatchMiddleware(app)({"type": "http"}, receive, send)
        assert not released.is_set()
    finally:
        finish_drain.set()
    async with asyncio.timeout(5):
        await released.wait()


class _PausedSocketCallbackCache(DualCache):
    def __init__(self) -> None:
        super().__init__()
        self.callback_read = asyncio.Event()
        self.resume_callback = asyncio.Event()

    async def async_get_cache(
        self, key: str, parent_otel_span: Span | None = None, local_only: bool = False, **kwargs: object
    ) -> object:
        value: Final[object] = await super().async_get_cache(key, parent_otel_span, local_only, **kwargs)
        task: Final = asyncio.current_task()
        if task is not None and task.get_name() == "websocket-spend-callback":
            self.callback_read.set()
            await self.resume_callback.wait()
        return value


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ("success", "failure"))
async def test_tokenless_socket_callback_cannot_restore_a_released_slot(outcome: str) -> None:
    cache: Final = _PausedSocketCallbackCache()
    handler: Final = PROXY_MaxParallelRequestsHandler(InternalUsageCache(cache), clock=_frozen_clock)
    identity: Final = UserAPIKeyAuth(api_key="test-soniox-key", max_parallel_requests=1)
    token: Final = legacy_websocket_slot_id.set("first-socket")
    try:
        await handler.async_pre_call_hook(identity, cache, {}, "pass_through_endpoint")
    finally:
        legacy_websocket_slot_id.reset(token)
    callback: Final = handler.async_log_success_event if outcome == "success" else handler.async_log_failure_event
    kwargs: Final = {
        "call_type": "pass_through_endpoint",
        "litellm_params": {"metadata": {"user_api_key": identity.api_key}},
        "passthrough_logging_payload": {"request_method": "WEBSOCKET"},
        "exception": RuntimeError("upstream closed"),
    }
    logging_task: Final = asyncio.create_task(
        callback(kwargs, Usage(total_tokens=0), FROZEN_INSTANT, FROZEN_INSTANT),
        name="websocket-spend-callback",
    )
    cache_read: Final = asyncio.create_task(cache.callback_read.wait())
    try:
        await asyncio.wait((logging_task, cache_read), return_when=asyncio.FIRST_COMPLETED)
        await handler.async_release_admitted_max_parallel_requests(identity)
    finally:
        cache.resume_callback.set()
        cache_read.cancel()
        await asyncio.gather(cache_read, return_exceptions=True)
        await logging_task

    bucket: Final = f"{identity.api_key}::{LAST_MINUTE_OF_JANUARY}::request_count"
    assert await cache.async_get_cache(bucket) == {"current_requests": 0, "current_tpm": 0, "current_rpm": 1}


@pytest.mark.asyncio
async def test_native_websocket_rejected_at_team_limit_acquires_no_key_slot() -> None:
    cache: Final = DualCache()
    handler: Final = PROXY_MaxParallelRequestsHandler(InternalUsageCache(cache), clock=_frozen_clock)
    identity: Final = UserAPIKeyAuth(
        api_key="test-soniox-key", max_parallel_requests=1, team_id="test-team", team_rpm_limit=0
    )
    data: Final = {"metadata": {"global_max_parallel_requests": 1}}
    token: Final = legacy_websocket_slot_id.set("refused-socket")
    try:
        with pytest.raises(ProxyRateLimitError, match="Hit limit for team"):
            await handler.async_pre_call_hook(identity, cache, data, "pass_through_endpoint")
    finally:
        legacy_websocket_slot_id.reset(token)

    assert await cache.async_get_cache(f"{identity.api_key}::{LAST_MINUTE_OF_JANUARY}::request_count") is None
    allowed: Final = identity.model_copy(update={"team_rpm_limit": 1})
    token_after_refusal: Final = legacy_websocket_slot_id.set("next-socket")
    try:
        await handler.async_pre_call_hook(allowed, cache, data, "pass_through_endpoint")
    finally:
        legacy_websocket_slot_id.reset(token_after_refusal)
        await handler.async_release_admitted_max_parallel_requests(allowed)


@pytest.mark.parametrize(
    "current,rpm_limit",
    [
        (None, 0),
        ({"current_requests": 0, "current_tpm": 0, "current_rpm": 1}, 1),
    ],
)
@pytest.mark.asyncio
async def test_model_per_key_rate_limit_error_carries_descriptor_key(current: Mapping[str, int] | None, rpm_limit: int):
    handler: Final = PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))

    with pytest.raises(ProxyRateLimitError) as exc_info:
        await handler.check_key_in_limits(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=DualCache(),
            data={"model": "gpt-4o-mini"},
            call_type="completion",
            max_parallel_requests=10,
            tpm_limit=100,
            rpm_limit=rpm_limit,
            current=dict(current) if current is not None else None,
            request_count_api_key="test-key:model_per_key",
            rate_limit_type="model_per_key",
            values_to_update_in_cache=[],
        )

    assert exc_info.value.descriptor_key == "model_per_key"


@pytest.mark.asyncio
async def test_pre_call_hook_counts_a_cli_session_under_the_per_user_alias_not_the_login_token():
    handler = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    session = UserAPIKeyAuth(
        api_key="cli-session-Qm7xJ2kP9sLw4vT1nR8yAa",
        user_id="alice",
        key_alias="cli-session-alice",
        is_session_token=True,
        max_parallel_requests=5,
    )

    await handler.async_pre_call_hook(
        user_api_key_dict=session, cache=DualCache(), data={"model": "gpt-4o-mini"}, call_type="completion"
    )

    precise_minute = FROZEN_INSTANT.strftime("%Y-%m-%d-%H-%M")
    counted = await handler.internal_usage_cache.async_get_cache(
        key=f"cli-session-alice::{precise_minute}::request_count", litellm_parent_otel_span=None
    )
    assert counted == {"current_requests": 1, "current_tpm": 0, "current_rpm": 1}, counted


@pytest.mark.parametrize(
    "response_obj",
    [
        EmbeddingResponse(
            model="text-embedding-3-small",
            usage=Usage(prompt_tokens=50, completion_tokens=0, total_tokens=50),
        ),
        TextCompletionResponse(
            model="gpt-3.5-turbo-instruct",
            usage=Usage(prompt_tokens=20, completion_tokens=30, total_tokens=50),
        ),
    ],
)
@pytest.mark.parametrize("opened_this_minute", [True, False], ids=["opened-this-minute", "opened-last-minute"])
@pytest.mark.asyncio
async def test_async_log_success_event_counts_non_chat_response_tokens(response_obj, opened_this_minute):
    """
    Embedding and text completion responses must increment the per key, user,
    team, and end user TPM counters, not just chat completion ModelResponse
    objects.
    """
    _api_key = hash_token("sk-98765")
    user_id = "ishaan"
    team_id = "litellm-team"
    end_user_id = "customer-1"

    parallel_request_handler = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )

    precise_minute = FROZEN_INSTANT.strftime("%Y-%m-%d-%H-%M")

    scope_ids = [_api_key, user_id, team_id, end_user_id]
    for scope_id in scope_ids if opened_this_minute else ():
        await parallel_request_handler.internal_usage_cache.async_set_cache(
            key=f"{scope_id}::{precise_minute}::request_count",
            value={"current_requests": 1, "current_tpm": 0, "current_rpm": 1},
            litellm_parent_otel_span=None,
        )

    kwargs = {
        "litellm_params": {
            "metadata": {
                "user_api_key": _api_key,
                "user_api_key_user_id": user_id,
                "user_api_key_team_id": team_id,
                "user_api_key_model_max_budget": {},
            }
        },
        "user": end_user_id,
    }

    await parallel_request_handler.async_log_success_event(
        kwargs=kwargs,
        response_obj=response_obj,
        start_time=FROZEN_INSTANT,
        end_time=FROZEN_INSTANT,
    )

    for scope_id in scope_ids:
        current = await parallel_request_handler.internal_usage_cache.async_get_cache(
            key=f"{scope_id}::{precise_minute}::request_count",
            litellm_parent_otel_span=None,
        )
        assert current["current_tpm"] == 50, f"expected 50 tokens counted for {scope_id}, got {current['current_tpm']}"


def _socket_turn_events(input_tokens: int, output_tokens: int) -> list[dict[str, object]]:
    usage: Final = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    return [
        {"type": "response.created", "response": {"id": "resp_ws_turn", "status": "in_progress", "output": []}},
        {"type": "response.completed", "response": {"id": "resp_ws_turn", "status": "completed", "usage": usage}},
    ]


@pytest.mark.parametrize(
    "call_type, events, tokens",
    [
        (CallTypes.aresponses_websocket.value, _socket_turn_events(input_tokens=590, output_tokens=10), 600),
        (CallTypes.aresponses.value, _socket_turn_events(input_tokens=590, output_tokens=10), 0),
    ],
    ids=["responses-websocket-turn", "events-of-a-non-socket-call"],
)
@pytest.mark.parametrize("opened_this_minute", [True, False], ids=["opened-this-minute", "opened-last-minute"])
@pytest.mark.asyncio
async def test_async_log_success_event_counts_socket_session_tokens(
    call_type: str, events: list[dict[str, object]], tokens: int, opened_this_minute: bool
):
    api_key: Final = hash_token("sk-socket-session")
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    precise_minute: Final = FROZEN_INSTANT.strftime("%Y-%m-%d-%H-%M")
    scope_ids: Final = (api_key, "socket-user", "socket-team", "socket-end-user")
    for scope_id in scope_ids if opened_this_minute else ():
        await handler.internal_usage_cache.async_set_cache(
            key=f"{scope_id}::{precise_minute}::request_count",
            value={"current_requests": 1, "current_tpm": 0, "current_rpm": 1},
            litellm_parent_otel_span=None,
        )

    await handler.async_log_success_event(
        kwargs={
            "call_type": call_type,
            "litellm_params": {
                "metadata": {
                    "user_api_key": api_key,
                    "user_api_key_user_id": "socket-user",
                    "user_api_key_team_id": "socket-team",
                    "user_api_key_model_max_budget": {},
                }
            },
            "user": "socket-end-user",
        },
        response_obj=events,
        start_time=FROZEN_INSTANT,
        end_time=FROZEN_INSTANT,
    )

    counted: Final = [
        (
            await handler.internal_usage_cache.async_get_cache(
                key=f"{scope_id}::{precise_minute}::request_count", litellm_parent_otel_span=None
            )
        )["current_tpm"]
        for scope_id in scope_ids
    ]
    assert counted == [tokens, tokens, tokens, tokens]


@pytest.mark.asyncio
async def test_a_pre_call_across_a_minute_rollover_lands_in_the_bucket_of_its_first_clock_read():
    internal_usage_cache: Final = InternalUsageCache(DualCache())
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=internal_usage_cache, clock=_clock_rolling_over_after_first_read()
    )
    session: Final = UserAPIKeyAuth(api_key="sk-torn-pre", max_parallel_requests=5)
    api_key: Final = session.api_key

    await handler.async_pre_call_hook(
        user_api_key_dict=session, cache=DualCache(), data={"model": "gpt-4o-mini"}, call_type="completion"
    )

    assert await internal_usage_cache.async_get_cache(
        key=f"{api_key}::{LAST_MINUTE_OF_JANUARY}::request_count", litellm_parent_otel_span=None
    ) == {"current_requests": 1, "current_tpm": 0, "current_rpm": 1}
    for torn_minute in (FIRST_MINUTE_OF_FEBRUARY, TORN_MINUTE_OF_JANUARY):
        assert (
            await internal_usage_cache.async_get_cache(
                key=f"{api_key}::{torn_minute}::request_count", litellm_parent_otel_span=None
            )
            is None
        )


@pytest.mark.asyncio
async def test_a_success_event_across_a_minute_rollover_lands_in_the_bucket_of_its_first_clock_read():
    internal_usage_cache: Final = InternalUsageCache(DualCache())
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=internal_usage_cache, clock=_clock_rolling_over_after_first_read()
    )
    api_key: Final = hash_token("sk-torn-success")
    await internal_usage_cache.async_set_cache(
        key=f"{api_key}::{LAST_MINUTE_OF_JANUARY}::request_count",
        value={"current_requests": 1, "current_tpm": 0, "current_rpm": 1},
        litellm_parent_otel_span=None,
    )

    await handler.async_log_success_event(
        kwargs={"litellm_params": {"metadata": {"user_api_key": api_key, "user_api_key_model_max_budget": {}}}},
        response_obj=ModelResponse(usage=Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7)),
        start_time=LAST_MICROSECOND_OF_JANUARY,
        end_time=FIRST_MICROSECOND_OF_FEBRUARY,
    )

    assert await internal_usage_cache.async_get_cache(
        key=f"{api_key}::{LAST_MINUTE_OF_JANUARY}::request_count", litellm_parent_otel_span=None
    ) == {"current_requests": 0, "current_tpm": 7, "current_rpm": 1}
    for torn_minute in (FIRST_MINUTE_OF_FEBRUARY, TORN_MINUTE_OF_JANUARY):
        assert (
            await internal_usage_cache.async_get_cache(
                key=f"{api_key}::{torn_minute}::request_count", litellm_parent_otel_span=None
            )
            is None
        )


@pytest.mark.asyncio
async def test_a_failure_event_across_a_minute_rollover_lands_in_the_bucket_of_its_first_clock_read():
    internal_usage_cache: Final = InternalUsageCache(DualCache())
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=internal_usage_cache, clock=_clock_rolling_over_after_first_read()
    )
    api_key: Final = hash_token("sk-torn-failure")
    await internal_usage_cache.async_set_cache(
        key=f"{api_key}::{LAST_MINUTE_OF_JANUARY}::request_count",
        value={"current_requests": 1, "current_tpm": 0, "current_rpm": 1},
        litellm_parent_otel_span=None,
    )

    await handler.async_log_failure_event(
        kwargs={
            "litellm_params": {"metadata": {"user_api_key": api_key}},
            "exception": Exception("upstream boom"),
        },
        response_obj=None,
        start_time=LAST_MICROSECOND_OF_JANUARY,
        end_time=FIRST_MICROSECOND_OF_FEBRUARY,
    )

    assert await internal_usage_cache.async_get_cache(
        key=f"{api_key}::{LAST_MINUTE_OF_JANUARY}::request_count", litellm_parent_otel_span=None
    ) == {"current_requests": 0, "current_tpm": 0, "current_rpm": 1}
    for torn_minute in (FIRST_MINUTE_OF_FEBRUARY, TORN_MINUTE_OF_JANUARY):
        assert (
            await internal_usage_cache.async_get_cache(
                key=f"{api_key}::{torn_minute}::request_count", litellm_parent_otel_span=None
            )
            is None
        )


@pytest.mark.asyncio
async def test_a_post_call_headers_read_across_a_minute_rollover_uses_the_bucket_of_its_first_clock_read():
    internal_usage_cache: Final = InternalUsageCache(DualCache())
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=internal_usage_cache, clock=_clock_rolling_over_after_first_read()
    )
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="sk-torn-post", rpm_limit=5, tpm_limit=100)
    api_key: Final = user_api_key_dict.api_key
    await internal_usage_cache.async_set_cache(
        key=f"{api_key}::{LAST_MINUTE_OF_JANUARY}::request_count",
        value={"current_requests": 1, "current_tpm": 10, "current_rpm": 1},
        litellm_parent_otel_span=None,
    )
    response: Final = ModelResponse()
    response._hidden_params = {}

    await handler.async_post_call_success_hook(
        data={"model": "gpt-4o-mini"},
        user_api_key_dict=user_api_key_dict,
        response=response,
    )

    assert response._hidden_params["additional_headers"] == {
        "x-ratelimit-remaining-requests": 4,
        "x-ratelimit-limit-requests": 5,
        "x-ratelimit-remaining-tokens": 90,
        "x-ratelimit-limit-tokens": 100,
    }


@pytest.mark.asyncio
async def test_a_request_in_one_minute_is_not_counted_by_a_pre_call_in_the_next_minute():
    internal_usage_cache: Final = InternalUsageCache(DualCache())
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=internal_usage_cache,
        clock=_clock_reading(iter([datetime(2026, 3, 10, 12, 0, 0), datetime(2026, 3, 10, 12, 1, 0)])),
    )
    session: Final = UserAPIKeyAuth(api_key="sk-minute-reset", rpm_limit=1)
    api_key: Final = session.api_key

    await handler.async_pre_call_hook(
        user_api_key_dict=session, cache=DualCache(), data={"model": "gpt-4o-mini"}, call_type="completion"
    )
    await handler.async_pre_call_hook(
        user_api_key_dict=session, cache=DualCache(), data={"model": "gpt-4o-mini"}, call_type="completion"
    )

    assert await internal_usage_cache.async_get_cache(
        key=f"{api_key}::2026-03-10-12-01::request_count", litellm_parent_otel_span=None
    ) == {"current_requests": 1, "current_tpm": 0, "current_rpm": 1}


@pytest.mark.asyncio
async def test_retry_after_is_the_seconds_until_the_next_minute_of_the_injected_clock():
    internal_usage_cache: Final = InternalUsageCache(DualCache())
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=internal_usage_cache,
        clock=_clock_reading(itertools.repeat(datetime(2026, 3, 10, 12, 0, 45, 500000))),
    )
    session: Final = UserAPIKeyAuth(api_key="sk-retry-after", rpm_limit=1)

    await handler.async_pre_call_hook(
        user_api_key_dict=session, cache=DualCache(), data={"model": "gpt-4o-mini"}, call_type="completion"
    )
    with pytest.raises(ProxyRateLimitError) as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=session, cache=DualCache(), data={"model": "gpt-4o-mini"}, call_type="completion"
        )

    assert exc_info.value.headers["retry-after"] == "14.5"


@pytest.mark.asyncio
async def test_websocket_turn_callbacks_keep_the_sockets_slot_until_the_disconnect_release():
    api_key = hash_token("sk-websocket")
    handler = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    bucket = f"{api_key}::{FROZEN_INSTANT.strftime('%Y-%m-%d-%H-%M')}::request_count"
    await handler.internal_usage_cache.async_set_cache(
        key=bucket,
        value={"current_requests": 1, "current_tpm": 0, "current_rpm": 1},
        litellm_parent_otel_span=None,
    )
    turn_kwargs = {
        "call_type": CallTypes.aresponses_websocket.value,
        "litellm_params": {"metadata": {"user_api_key": api_key}},
        "exception": RuntimeError("provider rejected the turn"),
    }

    await handler.async_log_success_event(
        kwargs=turn_kwargs, response_obj=None, start_time=FROZEN_INSTANT, end_time=FROZEN_INSTANT
    )
    await handler.async_log_failure_event(
        kwargs=turn_kwargs, response_obj=None, start_time=FROZEN_INSTANT, end_time=FROZEN_INSTANT
    )
    after_two_turns = await handler.internal_usage_cache.async_get_cache(key=bucket, litellm_parent_otel_span=None)
    assert after_two_turns["current_requests"] == 1, after_two_turns

    await handler.async_release_max_parallel_requests_on_disconnect(UserAPIKeyAuth(api_key=api_key))
    after_disconnect = await handler.internal_usage_cache.async_get_cache(key=bucket, litellm_parent_otel_span=None)
    assert after_disconnect["current_requests"] == 0, after_disconnect


@pytest.mark.asyncio
async def test_a_background_usage_settlement_counts_its_tokens_without_freeing_another_requests_slot():
    api_key = hash_token("sk-background-creator")
    handler = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    bucket = f"{api_key}::{FROZEN_INSTANT.strftime('%Y-%m-%d-%H-%M')}::request_count"
    await handler.internal_usage_cache.async_set_cache(
        key=bucket,
        value={"current_requests": 1, "current_tpm": 0, "current_rpm": 2},
        litellm_parent_otel_span=None,
    )
    settlement = rebuild_logging_obj(
        model="gpt-5.4-mini",
        custom_llm_provider="openai",
        call_type="pass_through_endpoint",
        litellm_call_id="background-create",
        function_id="background-create",
        litellm_trace_id="background-trace",
        start_time=FROZEN_INSTANT,
        litellm_params={"metadata": {"user_api_key": api_key, "user_api_key_model_max_budget": {}}},
    )

    await handler.async_log_success_event(
        kwargs={**settlement.model_call_details, USAGE_ONLY_SETTLEMENT_KEY: True},
        response_obj=ModelResponse(usage=Usage(prompt_tokens=8, completion_tokens=4, total_tokens=12)),
        start_time=FROZEN_INSTANT,
        end_time=FROZEN_INSTANT,
    )

    after_settlement = await handler.internal_usage_cache.async_get_cache(key=bucket, litellm_parent_otel_span=None)
    assert after_settlement == {"current_requests": 1, "current_tpm": 12, "current_rpm": 2}, after_settlement


@pytest.mark.asyncio
async def test_a_background_usage_settlement_in_an_uncounted_minute_leaves_the_creator_free_to_send_its_next_request():
    api_key: Final = hash_token("sk-background-creator-new-minute")
    minute: Final = FROZEN_INSTANT.strftime("%Y-%m-%d-%H-%M")
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    settlement: Final = rebuild_logging_obj(
        model="gpt-5.4-mini",
        custom_llm_provider="openai",
        call_type="pass_through_endpoint",
        litellm_call_id="background-create",
        function_id="background-create",
        litellm_trace_id="background-trace",
        start_time=FROZEN_INSTANT,
        litellm_params={
            "metadata": {
                "user_api_key": api_key,
                "user_api_key_user_id": "creator-user",
                "user_api_key_team_id": "creator-team",
                "user_api_key_model_max_budget": {},
                "model_group": "gpt-5.4-mini",
            }
        },
    )

    await handler.async_log_success_event(
        kwargs={**settlement.model_call_details, USAGE_ONLY_SETTLEMENT_KEY: True, "user": "creator-end-user"},
        response_obj=ModelResponse(usage=Usage(prompt_tokens=8, completion_tokens=4, total_tokens=12)),
        start_time=FROZEN_INSTANT,
        end_time=FROZEN_INSTANT,
    )

    bucket_keys: Final = (
        f"{api_key}::{minute}::request_count",
        f"{api_key}::gpt-5.4-mini::{minute}::request_count",
        f"creator-user::{minute}::request_count",
        f"creator-team::{minute}::request_count",
        f"creator-end-user::{minute}::request_count",
    )
    buckets: Final = tuple(
        [
            await handler.internal_usage_cache.async_get_cache(key=key, litellm_parent_otel_span=None)
            for key in bucket_keys
        ]
    )
    assert buckets == ({"current_requests": 0, "current_tpm": 12, "current_rpm": 0},) * 5, buckets
    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1),
        cache=DualCache(),
        data={"model": "gpt-5.4-mini"},
        call_type="completion",
    )


def _finished_response(*, background: bool) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(
        id="resp_counted_once",
        created_at=0,
        output=[],
        status="completed",
        background=background,
        usage=ResponseAPIUsage(input_tokens=1407, output_tokens=10, total_tokens=1417),
    )


@pytest.mark.parametrize(
    "call_type,response_obj,call_metadata,counted_tokens",
    [
        (CallTypes.aresponses.value, _finished_response(background=False), {}, 1417),
        (
            CallTypes.anthropic_messages.value,
            {"type": "message", "usage": {"input_tokens": 1407, "output_tokens": 10}},
            {},
            0,
        ),
        (CallTypes.aget_responses.value, _finished_response(background=False), {}, 0),
        (CallTypes.acancel_responses.value, _finished_response(background=False), {}, 0),
        (
            CallTypes.aget_responses.value,
            _finished_response(background=True),
            {INTERNAL_CALL_ORIGIN_METADATA_KEY: BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN},
            1417,
        ),
        (
            CallTypes.aget_responses.value,
            _finished_response(background=True),
            {MANAGED_BACKGROUND_RESPONSE_METADATA_KEY: True},
            0,
        ),
        (CallTypes.aget_responses.value, _finished_response(background=True), {}, 1417),
    ],
    ids=[
        "responses",
        "messages",
        "retrieve-a-stored-response",
        "cancel-a-stored-response",
        "bill-a-finished-background-response",
        "retrieve-a-background-response-the-proxy-bills",
        "retrieve-a-background-response-nothing-else-bills",
    ],
)
@pytest.mark.asyncio
async def test_a_row_carrying_combined_usage_counts_only_the_tokens_its_response_reports(
    call_type: str, response_obj: object, call_metadata: Mapping[str, object], counted_tokens: int
):
    api_key: Final = hash_token("sk-uncounted-route")
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    key: Final = UserAPIKeyAuth(api_key=api_key, tpm_limit=10000)

    async def call() -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=key, cache=DualCache(), data={"model": "gpt-5.4-mini"}, call_type=call_type
        )

    await call()
    await handler.async_log_success_event(
        kwargs={
            "call_type": call_type,
            "litellm_params": {
                "metadata": {"user_api_key": api_key, "user_api_key_model_max_budget": {}, **call_metadata}
            },
            "combined_usage_object": Usage(prompt_tokens=1407, completion_tokens=10, total_tokens=1417),
        },
        response_obj=response_obj,
        start_time=FROZEN_INSTANT,
        end_time=FROZEN_INSTANT,
    )
    await call()

    counted: Final = await handler.internal_usage_cache.async_get_cache(
        key=f"{api_key}::{FROZEN_INSTANT.strftime('%Y-%m-%d-%H-%M')}::request_count", litellm_parent_otel_span=None
    )
    assert counted == {"current_requests": 1, "current_tpm": counted_tokens, "current_rpm": 2}, counted


SOCKET_MODEL: Final = "gpt-5.4-mini"
SOCKET_TPM_LIMIT: Final = 20000


def _minute_bucket(scope_id: str) -> str:
    return f"{scope_id}::{FROZEN_INSTANT.strftime('%Y-%m-%d-%H-%M')}::request_count"


async def _handler_with_minute(bucket: str, minute_usage: Mapping[str, int]) -> PROXY_MaxParallelRequestsHandler:
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    await handler.internal_usage_cache.async_set_cache(
        key=bucket, value=dict(minute_usage), litellm_parent_otel_span=None
    )
    return handler


@pytest.mark.parametrize(
    "current_tpm,turn_outcome",
    [
        (SOCKET_TPM_LIMIT - 1, contextlib.nullcontext()),
        (SOCKET_TPM_LIMIT, pytest.raises(ProxyRateLimitError, match="rate limit type = key")),
    ],
    ids=["below-the-limit", "at-the-limit"],
)
@pytest.mark.asyncio
async def test_a_socket_turn_is_refused_only_once_its_keys_minute_reaches_the_tpm_limit_and_counts_nothing(
    current_tpm: int, turn_outcome: contextlib.AbstractContextManager[object]
):
    api_key: Final = hash_token("sk-socket-turn")
    minute_usage: Final = {"current_requests": 1, "current_tpm": current_tpm, "current_rpm": 1}
    handler: Final = await _handler_with_minute(_minute_bucket(api_key), minute_usage)
    socket_key: Final = UserAPIKeyAuth(
        api_key=api_key, tpm_limit=SOCKET_TPM_LIMIT, rpm_limit=1, max_parallel_requests=1
    )

    with turn_outcome:
        await handler.enforce_token_limits_for_frame(user_api_key_dict=socket_key, requested_model=SOCKET_MODEL)

    assert (
        await handler.internal_usage_cache.async_get_cache(key=_minute_bucket(api_key), litellm_parent_otel_span=None)
        == minute_usage
    )


@pytest.mark.parametrize(
    "scope_id,socket_key,descriptor_key",
    [
        (
            hash_token("sk-throttled"),
            UserAPIKeyAuth(api_key=hash_token("sk-throttled"), tpm_limit=2 * SOCKET_TPM_LIMIT, budget_throttle_pct=0.5),
            "key",
        ),
        (
            f"{hash_token('sk-model-limited')}::{SOCKET_MODEL}",
            UserAPIKeyAuth(
                api_key=hash_token("sk-model-limited"), metadata={"model_tpm_limit": {SOCKET_MODEL: SOCKET_TPM_LIMIT}}
            ),
            "model_per_key",
        ),
        (
            "socket-user",
            UserAPIKeyAuth(api_key="hashed-key", user_id="socket-user", user_tpm_limit=SOCKET_TPM_LIMIT),
            "user",
        ),
        (
            "socket-team",
            UserAPIKeyAuth(api_key="hashed-key", team_id="socket-team", team_tpm_limit=SOCKET_TPM_LIMIT),
            "team",
        ),
        (
            "socket-end-user",
            UserAPIKeyAuth(api_key="hashed-key", end_user_id="socket-end-user", end_user_tpm_limit=SOCKET_TPM_LIMIT),
            "customer",
        ),
    ],
    ids=["throttled-key", "key-model", "user", "team", "end-user"],
)
@pytest.mark.asyncio
async def test_a_socket_turn_is_refused_by_every_tpm_limit_a_fresh_request_would_check(
    scope_id: str, socket_key: UserAPIKeyAuth, descriptor_key: str
):
    handler: Final = await _handler_with_minute(
        _minute_bucket(scope_id), {"current_requests": 1, "current_tpm": SOCKET_TPM_LIMIT, "current_rpm": 1}
    )

    with pytest.raises(ProxyRateLimitError) as refusal:
        await handler.enforce_token_limits_for_frame(user_api_key_dict=socket_key, requested_model=SOCKET_MODEL)

    assert (refusal.value.descriptor_key, refusal.value.rate_limit_type) == (descriptor_key, "tokens")


@pytest.mark.parametrize(
    "minute_usage,tpm_limit",
    [
        ({"current_requests": 0, "current_tpm": SOCKET_TPM_LIMIT, "current_rpm": 1}, SOCKET_TPM_LIMIT),
        (None, 0),
    ],
    ids=["minute-at-the-limit", "no-tokens-allowed"],
)
@pytest.mark.asyncio
async def test_a_refused_socket_turn_gets_the_same_429_a_fresh_request_gets(
    minute_usage: Mapping[str, int] | None, tpm_limit: int
):
    api_key: Final = hash_token("sk-socket-same-429")
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    if minute_usage is not None:
        await handler.internal_usage_cache.async_set_cache(
            key=_minute_bucket(api_key), value=dict(minute_usage), litellm_parent_otel_span=None
        )
    socket_key: Final = UserAPIKeyAuth(api_key=api_key, tpm_limit=tpm_limit)

    with pytest.raises(ProxyRateLimitError) as turn_refusal:
        await handler.enforce_token_limits_for_frame(user_api_key_dict=socket_key, requested_model=SOCKET_MODEL)
    with pytest.raises(ProxyRateLimitError) as request_refusal:
        await handler.async_pre_call_hook(
            user_api_key_dict=socket_key, cache=DualCache(), data={"model": SOCKET_MODEL}, call_type="aresponses"
        )

    def wire(error: ProxyRateLimitError) -> tuple[object, ...]:
        return (error.status_code, error.detail, error.headers, error.rate_limit_type, error.llm_provider)

    assert wire(turn_refusal.value) == wire(request_refusal.value)
    assert turn_refusal.value.headers == {"retry-after": "30.0"}


@pytest.mark.asyncio
async def test_a_responses_row_without_usage_counts_the_combined_usage_of_a_request_whose_slot_was_released_first():
    api_key: Final = hash_token("sk-usageless-responses")
    handler: Final = await _handler_with_minute(
        _minute_bucket(api_key), {"current_requests": 0, "current_tpm": 0, "current_rpm": 1}
    )

    await handler.async_log_success_event(
        kwargs={
            "call_type": CallTypes.aresponses.value,
            "litellm_params": {"metadata": {"user_api_key": api_key, "user_api_key_model_max_budget": {}}},
            "combined_usage_object": Usage(prompt_tokens=1407, completion_tokens=10, total_tokens=1417),
            SLOT_RELEASED_BEFORE_LOGGING: True,
        },
        response_obj=ResponsesAPIResponse(id="resp_usageless", created_at=0, output=[], status="completed"),
        start_time=FROZEN_INSTANT,
        end_time=FROZEN_INSTANT,
    )

    assert await handler.internal_usage_cache.async_get_cache(
        key=_minute_bucket(api_key), litellm_parent_otel_span=None
    ) == {"current_requests": 0, "current_tpm": 1417, "current_rpm": 1}


@pytest.mark.asyncio
async def test_a_pre_call_reports_the_tokens_and_requests_left_under_the_keys_model_limits():
    api_key: Final = hash_token("sk-model-remaining")
    handler: Final = await _handler_with_minute(
        _minute_bucket(f"{api_key}::{SOCKET_MODEL}"), {"current_requests": 0, "current_tpm": 500, "current_rpm": 3}
    )
    data: Final = {"model": SOCKET_MODEL}

    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=api_key,
            metadata={"model_tpm_limit": {SOCKET_MODEL: SOCKET_TPM_LIMIT}, "model_rpm_limit": {SOCKET_MODEL: 10}},
        ),
        cache=DualCache(),
        data=data,
        call_type="completion",
    )

    assert data["metadata"] == {
        f"litellm-key-remaining-tokens-{SOCKET_MODEL}": SOCKET_TPM_LIMIT - 500,
        f"litellm-key-remaining-requests-{SOCKET_MODEL}": 10 - 4,
    }


MODEL_LIMITS: Final = {"model_tpm_limit": {SOCKET_MODEL: SOCKET_TPM_LIMIT}, "model_rpm_limit": {SOCKET_MODEL: 10}}
MODEL_LIMITED_USER: Final = "user-model-limited"
MODEL_LIMITED_TEAM: Final = "team-model-limited"


async def _admit_a_model_limited_key_on_a_litellm_metadata_route(
    handler: PROXY_MaxParallelRequestsHandler, api_key: str
) -> Mapping[str, object]:
    litellm_metadata: Final = {
        "user_api_key": api_key,
        "user_api_key_user_id": MODEL_LIMITED_USER,
        "user_api_key_team_id": MODEL_LIMITED_TEAM,
        "user_api_key_metadata": MODEL_LIMITS,
        "user_api_key_model_max_budget": {},
        "model_group": SOCKET_MODEL,
    }
    data: Final = {"model": SOCKET_MODEL, "litellm_metadata": litellm_metadata}
    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=api_key, tpm_limit=SOCKET_TPM_LIMIT, metadata=MODEL_LIMITS),
        cache=DualCache(),
        data=data,
        call_type=CallTypes.aresponses.value,
    )
    return {"metadata": data["metadata"], "litellm_metadata": litellm_metadata}


@pytest.mark.asyncio
async def test_a_model_limited_key_on_a_litellm_metadata_route_counts_its_tokens_and_frees_its_slot():
    api_key: Final = hash_token("sk-model-limited-responses")
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    litellm_params: Final = await _admit_a_model_limited_key_on_a_litellm_metadata_route(handler, api_key)

    await handler.async_log_success_event(
        kwargs={"call_type": CallTypes.aresponses.value, "litellm_params": litellm_params},
        response_obj=_finished_response(background=False),
        start_time=FROZEN_INSTANT,
        end_time=FROZEN_INSTANT,
    )

    async def minute(scope_id: str) -> Mapping[str, int]:
        return await handler.internal_usage_cache.async_get_cache(
            key=_minute_bucket(scope_id), litellm_parent_otel_span=None
        )

    assert await minute(api_key) == {"current_requests": 0, "current_tpm": 1417, "current_rpm": 1}
    assert await minute(f"{api_key}::{SOCKET_MODEL}") == {"current_requests": 0, "current_tpm": 1417, "current_rpm": 1}
    assert [(await minute(scope_id))["current_tpm"] for scope_id in (MODEL_LIMITED_USER, MODEL_LIMITED_TEAM)] == [
        1417,
        1417,
    ]


@pytest.mark.asyncio
async def test_a_failed_call_from_a_model_limited_key_on_a_litellm_metadata_route_frees_its_slot():
    api_key: Final = hash_token("sk-model-limited-failure")
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    litellm_params: Final = await _admit_a_model_limited_key_on_a_litellm_metadata_route(handler, api_key)

    await handler.async_log_failure_event(
        kwargs={"litellm_params": litellm_params, "exception": Exception("upstream boom")},
        response_obj=None,
        start_time=FROZEN_INSTANT,
        end_time=FROZEN_INSTANT,
    )

    assert await handler.internal_usage_cache.async_get_cache(
        key=_minute_bucket(api_key), litellm_parent_otel_span=None
    ) == {"current_requests": 0, "current_tpm": 0, "current_rpm": 1}


@pytest.mark.asyncio
async def test_a_rejected_realtime_attempt_does_not_free_a_slot_it_never_took():
    api_key = hash_token("sk-at-limit")
    handler = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    bucket = f"{api_key}::{FROZEN_INSTANT.strftime('%Y-%m-%d-%H-%M')}::request_count"
    await handler.internal_usage_cache.async_set_cache(
        key=bucket,
        value={"current_requests": 1, "current_tpm": 0, "current_rpm": 1},
        litellm_parent_otel_span=None,
    )
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = handler
    auth = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1)

    await proxy_logging_obj.arelease_max_parallel_requests_on_disconnect(auth)
    after_rejection = await handler.internal_usage_cache.async_get_cache(key=bucket, litellm_parent_otel_span=None)
    assert after_rejection["current_requests"] == 1, after_rejection

    await proxy_logging_obj.arelease_responses_websocket_slot(auth)
    after_socket_close = await handler.internal_usage_cache.async_get_cache(key=bucket, litellm_parent_otel_span=None)
    assert after_socket_close["current_requests"] == 0, after_socket_close
