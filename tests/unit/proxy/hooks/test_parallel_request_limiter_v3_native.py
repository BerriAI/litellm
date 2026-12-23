import asyncio
import contextvars
import copy
import functools
import logging
import shutil
import socket
import subprocess
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Final, Literal

import httpx
import pytest
import redis
from fastapi import HTTPException
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.caching.redis_batch import request_redis_batch_scope
from litellm.caching.redis_cache import RedisCache
from litellm.constants import BATCH_ENQUEUED_TOKEN_TTL_SECONDS, REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD
from litellm.integrations.custom_logger_v2.call import CallContext, CallFacts, CallIds, CallKind, CallTarget, CallTiming
from litellm.integrations.custom_logger_v2.enforcement import FieldView
from litellm.integrations.custom_logger_v2.enums import Field, Hook
from litellm.integrations.custom_logger_v2.field_sources import FieldSource, HookArgs, with_sources
from litellm.integrations.custom_logger_v2.legacy import PROXY_REQUEST_KEYS, KwargsFields
from litellm.integrations.custom_logger_v2.outcomes import Abort, Patch
from litellm.integrations.custom_logger_v2.patches import apply_patch
from litellm.integrations.custom_logger_v2.rust import RustState
from litellm.litellm_core_utils.ptu_shares import PTUTeamCeiling
from litellm.llms.gemini.empty_image_response import ImageRefusalError
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import release_pre_call_hold
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.hooks import parallel_request_limiter_v3
from litellm.proxy.hooks.batch_enqueued_tokens import (
    BatchEnqueuedTokenOverLimit,
    BatchEnqueuedTokenReservation,
    BatchEnqueuedTokenScope,
    BatchEnqueuedTokenStore,
)
from litellm.proxy.hooks.parallel_request_limiter_v3 import (
    PARALLEL_REQUEST_SLOT_TTL_SECONDS,
    PROXY_MaxParallelRequestsHandler_v3,
    RateLimitDescriptor,
    RequestTokenEstimate,
    _request_stash,
    atomic_check_and_increment_by_n,
    current_time,
    estimate_input_and_output_tokens,
    estimate_tokens_and_unpriced_media,
    estimate_tokens_for_request,
    fallback_target_allowed,
    get_request_stash,
    increment_reservation_aware_tokens,
    raise_if_over_limit_before_body,
    request_capacity,
    run_scoped,
)
from litellm.proxy.hooks.parallel_request_limiter_v3_native import (
    ParallelRequestLimiterNativeLogger,
    PreCallAuthScope,
    _write_output_cap,  # pyright: ignore[reportPrivateUsage]  # the glue's cap write under test
    limiter_state,
    native_parallel_request_limiter,
)
from litellm.proxy.utils import InternalUsageCache, ProxyLogging
from litellm.proxy.v2_proxy_fields import DERIVED_POST_CALL_FAILURE_PROXY_FIELDS, PRE_CALL_SOURCES, proxy_call_facts
from litellm.redis.stores.rate_limits import RateLimitScope
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth, CustomerScopeAuth
from litellm.types.utils import CallTypes, ModelResponse, Usage
from tests._support.parallel_request_limiter_golden import Golden, Ttl
from tests._support.rust_parallel_request_limiter import declared_reads
from tests.unit.proxy.hooks.native_capacity_handler import NativeDynamicRateLimitHandler

pytest.importorskip("litellm.rust_bridge._rust")

if TYPE_CHECKING:
    from litellm.rust_bridge._rust import ParallelRequestLimiterState

_ADMIT_ERROR: Final[contextvars.ContextVar[str]] = contextvars.ContextVar("admit_error")
_NO_CALL_ID: Final = object()
_DESCRIPTORS: Final = TypeAdapter(list[RateLimitDescriptor])
_GOLDEN: Final = Golden()
_FIXED_START: Final = datetime(2026, 11, 13, 12, 0, 0, 250000, tzinfo=timezone.utc)


class Clock:
    def __init__(self, start: datetime = _FIXED_START) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)


def _clock(port: int | None) -> Clock:
    if port is None:
        clock = Clock()
    else:
        seconds, _ = redis.Redis(port=port).time()
        clock = Clock(datetime.fromtimestamp(seconds, timezone.utc).replace(microsecond=_FIXED_START.microsecond))
    _GOLDEN.anchor(clock.current)
    return clock


@pytest.fixture(autouse=True)
def golden_case(request: pytest.FixtureRequest) -> Iterator[None]:
    _GOLDEN.start(request.node.nodeid)
    yield
    _GOLDEN.finish_case()


@dataclass(frozen=True)
class Request:
    auth: UserAPIKeyAuth
    body: Mapping[str, object]
    end: str = "success"
    usage: Usage = field(default_factory=lambda: Usage(prompt_tokens=7, completion_tokens=5, total_tokens=12))
    held: bool = False
    call_type: str = "acompletion"
    fallback: str | None = None
    nested: bool = False
    response: object = None
    endpoint_type: EndpointType = EndpointType.GENERIC
    logged: Mapping[str, object] = field(default_factory=dict)
    logged_metadata: Mapping[str, object] = field(default_factory=dict)
    ceiling_raises_at_end: bool = False
    ended_offset: timedelta | None = None
    call_id: object = None


@dataclass
class Side:
    limiter: PROXY_MaxParallelRequestsHandler_v3
    native: ParallelRequestLimiterNativeLogger | None
    remote: "redis.Redis | None" = None
    contexts: dict[int, contextvars.Context] = field(default_factory=dict)
    datas: dict[int, dict[str, object]] = field(default_factory=dict)
    responses: dict[int, object] = field(default_factory=dict)
    states: dict[int, object] = field(default_factory=dict)
    dynamic: NativeDynamicRateLimitHandler | None = None
    logged_payloads: dict[int, object] = field(default_factory=dict)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextmanager
def _redis_server() -> Iterator[int]:
    port: Final = _free_port()
    server: Final = subprocess.Popen(
        ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        client: Final = redis.Redis(port=port)
        deadline: Final = time.monotonic() + 10
        while True:
            try:
                client.ping()
                break
            except redis.ConnectionError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        yield port
    finally:
        server.terminate()
        server.wait()


@pytest.fixture(params=("memory", "redis"))
def backend(request: pytest.FixtureRequest) -> Iterator[int | None]:
    if request.param == "memory":
        yield None
        return
    if shutil.which("redis-server") is None:
        _GOLDEN.skip_case()
        pytest.skip("redis-server is not installed")
    with _redis_server() as port:
        yield port


def _side(clock: Clock, port: int | None = None, ceiling: PTUTeamCeiling | None = None) -> Side:
    cache: Final = DualCache() if port is None else DualCache(redis_cache=RedisCache(host="127.0.0.1", port=port))
    limiter: Final = PROXY_MaxParallelRequestsHandler_v3(
        internal_usage_cache=InternalUsageCache(cache),
        time_provider=clock.now,
        ptu_team_ceiling_resolver=lambda team_id, group: ceiling,
    )
    assert limiter.rate_limits.has_redis == (port is not None)
    return Side(
        limiter=limiter,
        native=native_parallel_request_limiter(limiter),
        remote=None if port is None else redis.Redis(port=port, decode_responses=True),
    )


def _dynamic(monkeypatch: pytest.MonkeyPatch, clock: Clock, port: int | None) -> NativeDynamicRateLimitHandler:
    from litellm import Router
    from litellm.types.utils import PriorityReservationSettings

    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-4o",
                "litellm_params": {"model": "gpt-4o", "api_key": "k", "api_base": "b", "tpm": 400, "rpm": 6},
            }
        ]
    )
    monkeypatch.setenv("LITELLM_LICENSE", "test-license-key")
    monkeypatch.setattr("litellm.priority_reservation", {"high": 0.5, "low": 0.5})
    monkeypatch.setattr(
        "litellm.priority_reservation_settings",
        PriorityReservationSettings(saturation_threshold=0.3, saturation_check_cache_ttl=0),
    )
    monkeypatch.setattr("litellm.callbacks", ["dynamic_rate_limiter_v3"])
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    handler: Final = NativeDynamicRateLimitHandler(
        DualCache() if port is None else DualCache(redis_cache=RedisCache(host="127.0.0.1", port=port)),
        time_provider=clock.now,
    )
    assert handler.logger.delegate.post_call.native is not None
    handler.update_variables(llm_router=router)
    return handler


def _outcome(error: BaseException | None) -> object:
    if error is None:
        return None
    return (
        type(error).__name__,
        getattr(error, "status_code", None),
        getattr(error, "detail", None),
        list(dict(getattr(error, "headers", None) or {}).items()),
        getattr(error, "rate_limit_type", None),
        getattr(error, "descriptor_key", None),
        getattr(error, "model", None),
    )


def _data(index: int, request: Request) -> dict[str, object]:
    if request.call_id is _NO_CALL_ID:
        return {**request.body, "metadata": {"user_api_key_auth": request.auth}}
    if request.call_type == "pass_through_endpoint":
        return {**request.body, "litellm_logging_obj": SimpleNamespace(litellm_call_id=f"call-{index}")}
    if request.call_id is not None:
        return {
            **request.body,
            "litellm_call_id": request.call_id,
            "litellm_logging_obj": SimpleNamespace(litellm_call_id=f"call-{index}"),
            "metadata": {"user_api_key_auth": request.auth},
        }
    return {
        **request.body,
        "litellm_call_id": f"call-{index}",
        "metadata": {"user_api_key_auth": request.auth},
    }


def _ctx(side: Side, index: int, hook: Hook, request: Request) -> CallContext[object]:
    model: Final = request.body.get("model")
    state: Final = side.states.get(index)
    return CallContext(
        hook=hook,
        call=CallFacts(
            ids=CallIds(call_id=f"call-{index}"),
            kind=CallKind(call_type=request.call_type),
            target=CallTarget(model=model if isinstance(model, str) else ""),
            timing=CallTiming(start=0.0),
        ),
        state=state,
    )


def _proxy_ctx(side: Side, index: int, hook: Hook, request: Request, data: Mapping[str, object]) -> CallContext[object]:
    return CallContext(
        hook=hook,
        call=proxy_call_facts(data, request.call_type, request.auth, request.endpoint_type.value),
        state=side.states.get(index),
    )


def _proxy_view(request: Request, data: dict[str, object], sources: Mapping[Field, FieldSource]) -> FieldView:
    return FieldView(
        with_sources(
            KwargsFields(data, PROXY_REQUEST_KEYS),
            sources,
            HookArgs(auth=request.auth, request=data, call_type=request.call_type),
        )
    )


async def _admit(side: Side, index: int, request: Request) -> object:
    if not request.nested:
        _request_stash.set(None)
    data: Final = _data(index, request)
    side.datas[index] = data
    cache: Final = DualCache()
    try:
        if side.dynamic is not None:
            await side.dynamic.async_pre_call_hook(request.auth, cache, data, request.call_type)  # pyright: ignore[reportArgumentType]  # the call types are the CallTypesLiteral values
        if side.native is not None:
            request_state = side.native.request_state
            assert request_state is not None
            side.states[index] = request_state()
            with PreCallAuthScope(request.auth):
                outcome = await side.native.run_rust(
                    Hook.pre_call,
                    declared_reads(side.native, Hook.pre_call),
                    _proxy_view(request, data, PRE_CALL_SOURCES),
                    _proxy_ctx(side, index, Hook.pre_call, request, data),
                )
            state = side.states[index]
            assert isinstance(state, RustState)
            stash = get_request_stash()
            owner = (stash.native_state if stash is not None else None) if request.nested else state.handle
            assert owner is not None or request.nested
            assert owner is None or outcome is None or side.native.bridge.is_owned(owner)  # pyright: ignore[reportArgumentType]  # the handle is the bridge state
            if isinstance(outcome, Abort):
                assert outcome.exception is not None
                raise outcome.exception
        if request.fallback is not None:
            return ("fallback", await fallback_target_allowed(side.limiter, request.auth, request.fallback, data))
    except Exception as error:  # noqa: BLE001  # the refusal is the observable compared across sides
        _ADMIT_ERROR.set(str(error))
        return _outcome(error)
    return None


def _logging_kwargs(index: int, request: Request) -> dict[str, object]:
    auth: Final = request.auth
    return {
        "litellm_call_id": f"call-{index}",
        "call_type": request.call_type,
        "standard_logging_object": {
            "metadata": {
                "user_api_key_hash": auth.api_key,
                "user_api_key_user_id": auth.user_id,
                "user_api_key_team_id": auth.team_id,
                "user_api_key_org_id": auth.org_id,
                "user_api_key_project_id": auth.project_id,
                "user_api_key_end_user_id": auth.end_user_id,
                **request.logged_metadata,
            },
            "hidden_params": {},
        },
        "litellm_params": {"metadata": {"model_group": request.fallback or request.body.get("model")}},
        **({"combined_usage_object": request.usage} if request.end == "partial_failure" else {}),
        **request.logged,
    }


def _raising_ceiling(team_id: str, group: str) -> PTUTeamCeiling | None:
    raise RuntimeError(f"no ceiling for {team_id}:{group}")


async def _end(side: Side, index: int, request: Request) -> object:
    data: Final = side.datas[index]
    response: Final = (
        ModelResponse(model=str(request.body.get("model")), usage=request.usage)
        if request.response is None
        else request.response
    )
    side.responses[index] = response
    kwargs: Final = _logging_kwargs(index, request)
    resolver: Final = side.limiter.ptu_team_ceiling_resolver  # the resolver fails only while settling
    if request.ceiling_raises_at_end:
        side.limiter.ptu_team_ceiling_resolver = _raising_ceiling  # the resolver fails only while settling
    try:
        return await _ended(side, index, request, data, response, kwargs)
    finally:
        side.limiter.ptu_team_ceiling_resolver = resolver  # the resolver fails only while settling


async def _ended(
    side: Side, index: int, request: Request, data: dict[str, object], response: object, kwargs: dict[str, object]
) -> object:
    match request.end:
        case "success":
            if side.dynamic is not None:
                await side.dynamic.async_post_call_success_hook(data, request.auth, response)  # pyright: ignore[reportArgumentType]  # a batch object stands in for the response like the proxy passes it
            if side.native is not None:
                await side.native.run_rust(
                    Hook.post_call_success,
                    declared_reads(side.native, Hook.post_call_success),
                    SimpleNamespace(deprecated_kwargs=data, deprecated_response_obj=response),
                    _ctx(side, index, Hook.post_call_success, request),
                )
            await side.limiter.async_post_call_success_hook(data, request.auth, response)  # pyright: ignore[reportArgumentType]  # a batch object stands in for the response like the proxy passes it
            if side.native is not None:
                prepared = await side.native.run_rust(
                    Hook.log_prepare,
                    declared_reads(side.native, Hook.log_prepare),
                    SimpleNamespace(
                        deprecated_kwargs=kwargs, standard_logging_payload=kwargs["standard_logging_object"]
                    ),
                    _ctx(side, index, Hook.log_prepare, request),
                )
                side.logged_payloads[index] = (
                    apply_patch(
                        {Field.standard_logging_payload: copy.deepcopy(kwargs["standard_logging_object"])}, prepared
                    )[Field.standard_logging_payload]
                    if isinstance(prepared, Patch)
                    else kwargs["standard_logging_object"]
                )
            await side.limiter.async_logging_hook(kwargs, response, request.call_type)
            if side.native is None:
                side.logged_payloads[index] = copy.deepcopy(kwargs["standard_logging_object"])
            if side.dynamic is not None:
                await side.dynamic.async_log_success_event(kwargs, response, None, None)
            ended_at = None if request.ended_offset is None else current_time(side.limiter) + request.ended_offset
            await side.limiter.async_log_success_event(kwargs, response, None, ended_at)
        case "log_success":
            await side.limiter.async_logging_hook(kwargs, response, request.call_type)
            await side.limiter.async_log_success_event(kwargs, response, None, None)
        case "failure" | "partial_failure":
            if side.dynamic is not None:
                await side.dynamic.async_log_failure_event(kwargs, None, None, None)
            await side.limiter.async_log_failure_event(kwargs, None, None, None)
        case "proxy_failure":
            if side.native is not None:
                await side.native.run_rust(
                    Hook.post_call_failure,
                    declared_reads(side.native, Hook.post_call_failure),
                    _proxy_view(request, data, DERIVED_POST_CALL_FAILURE_PROXY_FIELDS),
                    _proxy_ctx(side, index, Hook.post_call_failure, request, data),
                )
            await side.limiter.async_post_call_failure_hook(data, Exception("guardrail"), request.auth)
        case "disconnect":
            await side.limiter.async_release_max_parallel_requests_on_disconnect(request.auth)
    stash: Final = get_request_stash()
    hidden: Final = getattr(response, "_hidden_params", {})
    return (
        hidden.get("additional_headers"),
        kwargs["standard_logging_object"],
        None if stash is None else stash.rate_limit_response,
    )


def _run(
    side: Side, index: int, step: Callable[[Side, int, Request], Coroutine[object, object, object]], request: Request
) -> "asyncio.Task[object]":
    context: Final = side.contexts.setdefault(index, contextvars.copy_context())
    return asyncio.get_running_loop().create_task(step(side, index, request), context=context)


def _ttl_bucket(pttl: object) -> int | Ttl:
    assert isinstance(pttl, int)
    return pttl if pttl < 0 else Ttl(pttl)


def _snapshot(side: Side, scopes: Sequence[tuple[str, str]]) -> object:
    rows: Final[list[object]] = []
    stores: Final = (side.limiter.rate_limits,) + (
        () if side.dynamic is None else (side.dynamic.v3_limiter.rate_limits,)
    )
    for (key, value), store in ((scope, store) for scope in scopes for store in stores):
        scope = RateLimitScope(key, value)
        local = store.local((scope.window, scope.counter("requests"), scope.counter("tokens"), scope.gauge))
        gauge = local[3]
        remote = (
            None
            if side.remote is None
            else (
                side.remote.get(f"{{{key}:{value}}}:requests"),
                side.remote.get(f"{{{key}:{value}}}:tokens"),
                side.remote.zcard(f"{{{key}:{value}}}:max_parallel_requests"),
                side.remote.exists(f"{{{key}:{value}}}:window"),
                tuple(
                    _ttl_bucket(side.remote.pttl(f"{{{key}:{value}}}:{suffix}"))
                    for suffix in ("requests", "tokens", "max_parallel_requests", "window")
                ),
            )
        )
        rows.append(
            (
                key,
                value,
                local[0],
                local[1],
                local[2],
                len(gauge) if isinstance(gauge, dict) else gauge,
                remote,
            )
        )
    return rows


async def _differential(
    requests: Sequence[Request],
    scopes: Sequence[tuple[str, str]],
    backend: int | None,
    between: Callable[[Clock], None] | None = None,
    ceiling: PTUTeamCeiling | None = None,
    dynamic: pytest.MonkeyPatch | None = None,
    probe: Callable[[Side], Awaitable[object]] | None = None,
) -> list[object]:
    clock: Final = _clock(backend)
    native: Final = _side(clock, port=backend, ceiling=ceiling)
    if dynamic is not None:
        native.dynamic = _dynamic(dynamic, clock, port=backend)
    observed: Final[list[object]] = []
    held: Final[list[tuple[int, Request]]] = []
    for index, request in enumerate(requests):
        admitted = [await _run(native, index, _admit, request)]
        _GOLDEN.agree(admitted[0], (index, admitted))
        _GOLDEN.agree(native.datas[index], index)
        observed.append(admitted[0])
        if admitted[0] is None or admitted[0][0] == "fallback":
            if request.held:
                held.append((index, request))
            else:
                ended = await _run(native, index, _end, request)
                _GOLDEN.agree(ended, (index, ended))
        _GOLDEN.agree(_snapshot(native, scopes), index)
        if probe is not None:
            _GOLDEN.agree(await probe(native), index)
        if between is not None:
            between(clock)
    for index, request in held:
        ended = await _run(native, index, _end, request)
        _GOLDEN.agree(ended, (index, ended))
        _GOLDEN.agree(_snapshot(native, scopes), index)
        if probe is not None:
            _GOLDEN.agree(await probe(native), index)
    _GOLDEN.agree(native.logged_payloads)
    return observed


_KEY: Final = "88dc28d0f030c55ed4ab77ed8faf098196cb1c05df778539800c9f1243fe6b4b"
_CHAT: Final = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello there, how are you today?"}]}


def _auth(**limits: object) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key=_KEY, **limits)  # pyright: ignore[reportArgumentType]  # pydantic fields by keyword


@pytest.mark.parametrize(
    ("auth", "claims_state"),
    [
        pytest.param(_auth(), False, id="a_key_with_no_limit"),
        pytest.param(_auth(rpm_limit=5), True, id="a_key_rpm_limit"),
        pytest.param(_auth(max_parallel_requests=5), True, id="a_key_parallel_limit"),
        pytest.param(_auth(metadata={"model_rpm_limit": {"gpt-4o": 5}}), True, id="a_key_model_limit"),
        pytest.param(
            _auth(team_id="team", team_metadata={"model_tpm_limit": {"gpt-4o": 500}}), True, id="a_team_model_limit"
        ),
        pytest.param(_auth(user_id="user", user_tpm_limit=500), True, id="a_user_limit"),
    ],
)
@pytest.mark.asyncio
async def test_pre_call_claims_limiter_state_only_for_a_request_something_limits(
    auth: UserAPIKeyAuth, claims_state: bool
) -> None:
    side: Final = _side(Clock())
    assert side.native is not None
    request: Final = Request(auth, _CHAT)
    data: Final = _data(0, request)
    side.datas[0] = data
    _request_stash.set(None)
    side.states[0] = side.native.request_state()
    with PreCallAuthScope(auth):
        outcome: Final = await side.native.run_rust(
            Hook.pre_call,
            declared_reads(side.native, Hook.pre_call),
            _proxy_view(request, data, PRE_CALL_SOURCES),
            _proxy_ctx(side, 0, Hook.pre_call, request, data),
        )
    state: Final = side.states[0]
    assert isinstance(state, RustState)
    assert outcome is None
    assert side.native.bridge.is_owned(state.handle) is claims_state  # pyright: ignore[reportArgumentType]  # the handle is the bridge state


@pytest.mark.asyncio
async def test_pre_call_claims_limiter_state_when_a_fallback_group_gives_keys_a_default_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm import Router

    router: Final = Router(
        model_list=[
            {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o", "api_key": "k", "api_base": "b"}},
            {
                "model_name": "gpt-4o-mini",
                "litellm_params": {
                    "model": "gpt-4o-mini",
                    "api_key": "k",
                    "api_base": "b",
                    "default_api_key_tpm_limit": 300,
                },
            },
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    side: Final = _side(Clock())
    assert side.native is not None
    auth: Final = _auth()
    request: Final = Request(auth, _CHAT)
    data: Final = _data(0, request)
    side.datas[0] = data
    _request_stash.set(None)
    side.states[0] = side.native.request_state()
    with PreCallAuthScope(auth):
        await side.native.run_rust(
            Hook.pre_call,
            declared_reads(side.native, Hook.pre_call),
            _proxy_view(request, data, PRE_CALL_SOURCES),
            _proxy_ctx(side, 0, Hook.pre_call, request, data),
        )
    state: Final = side.states[0]
    assert isinstance(state, RustState)
    assert side.native.bridge.is_owned(state.handle)  # pyright: ignore[reportArgumentType]  # the handle is the bridge state


@pytest.mark.asyncio
async def test_pre_call_records_the_socket_turn_owner_for_a_request_nothing_limits() -> None:
    side: Final = _side(Clock())
    assert side.native is not None
    auth: Final = _auth(agent_id="agent-1")
    request: Final = Request(auth, _CHAT)
    data: Final = _data(0, request)
    side.datas[0] = data
    _request_stash.set(None)
    side.states[0] = side.native.request_state()
    with PreCallAuthScope(auth):
        await side.native.run_rust(
            Hook.pre_call,
            declared_reads(side.native, Hook.pre_call),
            _proxy_view(request, data, PRE_CALL_SOURCES),
            _proxy_ctx(side, 0, Hook.pre_call, request, data),
        )
    state: Final = side.states[0]
    stash: Final = get_request_stash()
    assert isinstance(state, RustState)
    assert stash is not None
    assert not side.native.bridge.is_owned(state.handle)  # pyright: ignore[reportArgumentType]  # the handle is the bridge state
    assert stash.socket_turn_owner == {"agent_id": "agent-1"}


@pytest.mark.asyncio
async def test_rpm_refusal_matches_python(backend: int | None) -> None:
    observed: Final = await _differential(
        [Request(_auth(rpm_limit=2), _CHAT)] * 3,
        [("api_key", _KEY)],
        backend,
    )
    assert observed[:2] == [None, None]
    assert observed[2] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("max_tokens", (None, 40, 4000))
async def test_tpm_reservation_settles_to_usage_like_python(max_tokens: int | None, backend: int | None) -> None:
    body: Final = {**_CHAT, **({} if max_tokens is None else {"max_tokens": max_tokens})}
    observed: Final = await _differential(
        [Request(_auth(tpm_limit=500), body) for _ in range(6)],
        [("api_key", _KEY)],
        backend,
    )
    assert (observed[0] is None) == (max_tokens != 4000)


@pytest.mark.asyncio
async def test_parallel_slots_hold_and_release_like_python(backend: int | None) -> None:
    held: Final = Request(_auth(max_parallel_requests=2), _CHAT, held=True)
    observed: Final = await _differential(
        [held, held, held, Request(_auth(max_parallel_requests=2), _CHAT)], [("api_key", _KEY)], backend
    )
    assert observed[0] is None and observed[1] is None
    assert observed[2] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("failure", "proxy_failure", "disconnect"))
async def test_failures_release_and_refund_like_python(end: str, backend: int | None) -> None:
    auth: Final = _auth(tpm_limit=300, max_parallel_requests=1, rpm_limit=10)
    await _differential(
        [Request(auth, {**_CHAT, "max_tokens": 50}, end=end) for _ in range(4)],
        [("api_key", _KEY)],
        backend,
    )


@pytest.mark.asyncio
async def test_team_user_and_member_scopes_match_python(backend: int | None) -> None:
    auth: Final = _auth(
        user_id="u1",
        team_id="t1",
        user_rpm_limit=3,
        user_tpm_limit=400,
        team_rpm_limit=4,
        team_tpm_limit=600,
        team_member_rpm_limit=2,
        team_member_tpm_limit=350,
    )
    await _differential(
        [Request(auth, {**_CHAT, "max_tokens": 30}) for _ in range(5)],
        [("api_key", _KEY), ("user", "u1"), ("team", "t1"), ("team_member", "t1:u1")],
        backend,
    )


@pytest.mark.asyncio
async def test_model_per_key_limits_match_python(backend: int | None) -> None:
    auth: Final = _auth(metadata={"model_rpm_limit": {"gpt-4o": 2}, "model_tpm_limit": {"gpt-4o": 200}})
    await _differential(
        [Request(auth, {**_CHAT, "max_tokens": 20}) for _ in range(4)],
        [("model_per_key", f"{_KEY}:gpt-4o")],
        backend,
    )


_CUSTOMER_IDS: Final = {
    "user_api_key_customer_org_id": "org-1",
    "user_api_key_customer_team_id": "cteam-1",
    "user_api_key_customer_member_id": "member-1",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ("gpt-4o", "claude-sonnet-4-5"))
async def test_customer_hierarchy_limits_are_enforced_and_settled_like_python(model: str, backend: int | None) -> None:
    hierarchy: Final = CustomerHierarchyAuth(
        customer_org_id="org-1",
        customer_team_id="cteam-1",
        customer_member_id="member-1",
        scopes=(
            CustomerScopeAuth(
                key="customer_org", entity_id="org-1", rpm_limit=6, tpm_limit=900, model_tpm_limit={model: 240}
            ),
            CustomerScopeAuth(key="customer_team", entity_id="cteam-1", model_rpm_limit={model: 3}),
            CustomerScopeAuth(key="customer_member", entity_id="member-1", tpm_limit=400),
        ),
    )
    auth: Final = _auth(customer_hierarchy=hierarchy)
    observed: Final = await _differential(
        [Request(auth, {**_CHAT, "model": model, "max_tokens": 30}, logged_metadata=_CUSTOMER_IDS) for _ in range(5)],
        [
            ("customer_org", "org-1"),
            ("customer_team", "cteam-1"),
            ("customer_member", "member-1"),
            ("model_per_customer_org", f"org-1:{model}"),
            ("model_per_customer_team", f"cteam-1:{model}"),
        ],
        backend,
    )
    assert observed.count(None) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("with_dynamic", (False, True))
@pytest.mark.parametrize("fallback_admitted", (False, True))
async def test_the_fallback_walk_releases_a_refused_attempts_holds_like_python(
    fallback_admitted: bool, with_dynamic: bool, backend: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _clock(backend)
    built: Final = (_side(clock, port=backend),)
    sides: Final = _with_dynamic(built, monkeypatch, clock, backend) if with_dynamic else built
    auth: Final = UserAPIKeyAuth(
        api_key=_KEY,
        metadata={"priority": "high", "model_rpm_limit": {"gpt-4o-mini": 5 if fallback_admitted else 0}},
        max_parallel_requests=1,
        rpm_limit=10,
        tpm_limit=3000,
    )
    requested: Final = Request(auth, {**_CHAT, "max_tokens": 40})
    fallback: Final = Request(auth, {**_CHAT, "model": "gpt-4o-mini", "max_tokens": 20}, nested=True)
    replay: Final = Request(auth, {**_CHAT, "max_tokens": 40}, nested=True)
    scopes: Final = [*_DYNAMIC_SCOPES, ("model_per_key", f"{_KEY}:gpt-4o-mini")]
    refusal: Final = ProxyRateLimitError(detail="saturated", descriptor_key="model_saturation_fallback")

    async def walk(side: Side) -> object:
        proxy: Final = SimpleNamespace(get_proxy_hook=lambda name: side.limiter)
        await _admit(side, 0, requested)
        await release_pre_call_hold(proxy, side.datas[0], refusal, auth)  # pyright: ignore[reportArgumentType]  # only get_proxy_hook is read
        released: Final = _snapshot(side, scopes)
        attempt: Final = await _admit(side, 1, fallback)
        if attempt is None:
            return (released, attempt, _snapshot(side, scopes), await _end(side, 1, fallback))
        await release_pre_call_hold(proxy, side.datas[1], refusal, auth)  # pyright: ignore[reportArgumentType]  # only get_proxy_hook is read
        replayed: Final = await _admit(side, 2, replay)
        return (released, attempt, _snapshot(side, scopes), replayed, await _end(side, 2, replay))

    observed: Final = []
    for side in sides:
        context = contextvars.copy_context()
        side.contexts.update({0: context, 1: context, 2: context})
        observed.append(await asyncio.get_running_loop().create_task(walk(side), context=context))
    _GOLDEN.agree(observed[0])
    _GOLDEN.agree(_snapshot(sides[0], scopes))


@pytest.mark.asyncio
async def test_small_tpm_limit_writes_the_same_implicit_output_cap(backend: int | None) -> None:
    await _differential(
        [Request(_auth(tpm_limit=100), _CHAT) for _ in range(3)],
        [("api_key", _KEY)],
        backend,
    )


@pytest.mark.asyncio
async def test_windows_roll_over_with_the_clock_like_python(backend: int | None) -> None:
    def advance(clock: Clock) -> None:
        clock.advance(31)

    await _differential(
        [Request(_auth(rpm_limit=2, tpm_limit=1000), {**_CHAT, "max_tokens": 10}) for _ in range(6)],
        [("api_key", _KEY)],
        backend,
        advance,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("success", "log_success", "failure", "partial_failure"))
@pytest.mark.parametrize(
    "unusual",
    (
        Request(_auth(), _CHAT, logged={"user": 123}),
        Request(_auth(), _CHAT, logged={"user": 1.5}),
        Request(_auth(), _CHAT, logged={"user": True}),
        Request(_auth(), _CHAT, logged_metadata={"session_id": 7, "agent_id": "a1"}),
        Request(_auth(), _CHAT, logged_metadata={"agent_id": ["a1"]}),
        Request(_auth(project_id="p1"), _CHAT, logged_metadata={"user_api_key_project_id": 9}),
        Request(_auth(team_id="t1"), _CHAT, ceiling_raises_at_end=True),
    ),
)
async def test_a_settlement_that_cannot_be_built_still_frees_the_slot_like_python(
    unusual: Request, end: str, backend: int | None
) -> None:
    limits: Final = {"max_parallel_requests": 1, "tpm_limit": 5000, "rpm_limit": 50}
    auth: Final = unusual.auth.model_copy(update=limits)
    first: Final = Request(
        auth,
        {**_CHAT, "max_tokens": 40},
        end=end,
        usage=_CACHED_USAGE,
        logged=unusual.logged,
        logged_metadata=unusual.logged_metadata,
        ceiling_raises_at_end=unusual.ceiling_raises_at_end,
    )
    observed: Final = await _differential(
        [first, Request(auth, {**_CHAT, "max_tokens": 40})],
        [
            ("api_key", _KEY),
            ("team", "t1"),
            ("end_user", "123"),
            ("agent", "a1"),
            ("agent_session", "a1:7"),
            ("model_per_project", "9:gpt-4o"),
        ],
        backend,
    )
    assert observed == [None, None]


@pytest.mark.asyncio
async def test_slot_ttl_constant_is_shared() -> None:
    assert PARALLEL_REQUEST_SLOT_TTL_SECONDS == 3600


async def _pre_call_without_auth(call_type: str) -> object:
    native: Final = _side(Clock()).native
    assert native is not None
    data: Final = {**_CHAT, "litellm_call_id": "call-x"}
    _request_stash.set(None)
    request_state: Final = native.request_state
    assert request_state is not None
    state: Final = request_state()
    assert isinstance(state, RustState)
    return await native.run_rust(
        Hook.pre_call,
        declared_reads(native, Hook.pre_call),
        SimpleNamespace(deprecated_kwargs=data),
        CallContext(hook=Hook.pre_call, call=proxy_call_facts(data, call_type, None), state=state),
    )


@pytest.mark.asyncio
async def test_a_request_without_auth_is_refused_with_a_value_error() -> None:
    with pytest.raises(ValueError, match="got no key auth for a acompletion call"):
        await _pre_call_without_auth("acompletion")
    stash: Final = get_request_stash()
    assert stash is None or stash.native_state is None


@pytest.mark.asyncio
async def test_an_mcp_call_without_auth_is_not_limited() -> None:
    assert await _pre_call_without_auth(CallTypes.call_mcp_tool.value) is None
    stash: Final = get_request_stash()
    assert stash is None or stash.native_state is None


@pytest.mark.asyncio
async def test_router_fallback_targets_are_admitted_and_settled_like_python(
    backend: int | None,
) -> None:
    auth: Final = _auth(metadata={"model_tpm_limit": {"gpt-4o": 300, "gpt-4o-mini": 300}})
    observed: Final = await _differential(
        [Request(auth, {**_CHAT, "max_tokens": 20}, fallback="gpt-4o-mini") for _ in range(4)],
        [("model_per_key", f"{_KEY}:gpt-4o"), ("model_per_key", f"{_KEY}:gpt-4o-mini")],
        backend,
    )
    assert observed[0] == ("fallback", True)


@pytest.mark.asyncio
async def test_post_call_charging_without_reservation_matches_python(
    backend: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    await _differential(
        [Request(_auth(tpm_limit=30, rpm_limit=10), _CHAT) for _ in range(5)],
        [("api_key", _KEY)],
        backend,
    )


_CEILING: Final = PTUTeamCeiling(
    model_group="gpt-4o", tpm_limit=900, output_to_input_ratio=4.0, cached_input_ratio=0.25
)
_CACHED_USAGE: Final = Usage(
    prompt_tokens=30,
    completion_tokens=9,
    total_tokens=39,
    prompt_tokens_details={"cached_tokens": 12},  # pyright: ignore[reportArgumentType]  # pydantic coerces the details
)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("success", "failure", "partial_failure", "proxy_failure"))
async def test_team_ptu_reservation_settles_in_normalized_tokens_like_python(end: str, backend: int | None) -> None:
    auth: Final = _auth(team_id="t1", tpm_limit=5000)
    observed: Final = await _differential(
        [Request(auth, {**_CHAT, "max_tokens": 60}, end=end, usage=_CACHED_USAGE, held=True) for _ in range(5)],
        [("api_key", _KEY), ("model_per_team_ptu", "t1:gpt-4o")],
        backend,
        ceiling=_CEILING,
    )
    assert observed[0] is None
    assert observed[-1] is not None


@pytest.mark.asyncio
async def test_a_request_over_the_team_ptu_share_is_refused_like_python(
    backend: int | None,
) -> None:
    observed: Final = await _differential(
        [Request(_auth(team_id="t1", max_parallel_requests=1), {**_CHAT, "max_tokens": 400}) for _ in range(2)],
        [("api_key", _KEY), ("model_per_team_ptu", "t1:gpt-4o")],
        backend,
        ceiling=_CEILING,
    )
    assert isinstance(observed[0], tuple) and observed[0][1] == 400
    assert observed[1] == observed[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("max_tokens", (2**62, 10**30, 10**40))
async def test_a_ptu_refusal_names_the_exact_tokens_past_i64_like_python(max_tokens: int, backend: int | None) -> None:
    observed: Final = await _differential(
        [Request(_auth(team_id="t1"), {**_CHAT, "max_tokens": max_tokens})],
        [("api_key", _KEY), ("model_per_team_ptu", "t1:gpt-4o")],
        backend,
        ceiling=_CEILING,
    )
    assert isinstance(observed[0], tuple) and observed[0][1] == 400


@pytest.mark.asyncio
async def test_team_ptu_charges_after_the_call_without_reservation_like_python(
    backend: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    await _differential(
        [Request(_auth(team_id="t1"), _CHAT, usage=_CACHED_USAGE) for _ in range(4)],
        [("model_per_team_ptu", "t1:gpt-4o")],
        backend,
        ceiling=_CEILING,
    )


def _project_auth(itpm: int | None, otpm: int | None, **limits: object) -> UserAPIKeyAuth:
    metadata: Final = {
        **({} if itpm is None else {"model_itpm_limit": {"gpt-4o": itpm}}),
        **({} if otpm is None else {"model_otpm_limit": {"gpt-4o": otpm}}),
        "model_tpm_limit": {"gpt-4o": 4000},
    }
    return _auth(project_id="p1", project_metadata=metadata, **limits)


_PROJECT_SCOPES: Final = (
    ("model_per_project", "p1:gpt-4o"),
    ("model_per_project_itpm", "p1:gpt-4o"),
    ("model_per_project_otpm", "p1:gpt-4o"),
    ("api_key", _KEY),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("success", "failure", "partial_failure", "proxy_failure"))
@pytest.mark.parametrize(("itpm", "otpm"), ((60, 120), (60, None), (None, 70), (500, 25)))
async def test_project_io_reservations_match_python(
    end: str, itpm: int | None, otpm: int | None, backend: int | None
) -> None:
    await _differential(
        [
            Request(
                _project_auth(itpm, otpm, max_parallel_requests=3),
                {**_CHAT, "max_tokens": 20},
                end=end,
                usage=_CACHED_USAGE,
            )
            for _ in range(6)
        ],
        _PROJECT_SCOPES,
        backend,
    )


@pytest.mark.asyncio
async def test_an_otpm_refusal_refunds_the_tpm_and_ptu_reservations_like_python(
    backend: int | None,
) -> None:
    auth: Final = _project_auth(500, 10, team_id="t1", tpm_limit=5000)
    observed: Final = await _differential(
        [Request(auth, {**_CHAT, "max_tokens": 30}) for _ in range(2)],
        (*_PROJECT_SCOPES, ("model_per_team_ptu", "t1:gpt-4o")),
        backend,
        ceiling=_CEILING,
    )
    assert isinstance(observed[0], tuple) and observed[0][1] == 429


@pytest.mark.asyncio
async def test_project_io_without_reservation_still_reserves_like_python(
    backend: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    await _differential(
        [Request(_project_auth(80, 40), _CHAT, usage=_CACHED_USAGE) for _ in range(5)],
        _PROJECT_SCOPES,
        backend,
    )


_KEY_AND_TEAM_IO_SCOPES: Final = (
    ("model_per_key_itpm", f"{_KEY}:gpt-4o"),
    ("model_per_key_otpm", f"{_KEY}:gpt-4o"),
    ("model_per_team_itpm", "t1:gpt-4o"),
    ("model_per_team_otpm", "t1:gpt-4o"),
)


def _io_tokens(side: Side) -> list[int | None]:
    counters: Final = (RateLimitScope(key, value).counter("tokens") for key, value in _KEY_AND_TEAM_IO_SCOPES)
    stored: Final = (
        side.limiter.rate_limits.local(tuple(counters))
        if side.remote is None
        else [side.remote.get(f"{{{key}:{value}}}:tokens") for key, value in _KEY_AND_TEAM_IO_SCOPES]
    )
    return [None if tokens is None else int(tokens) for tokens in stored]


@pytest.mark.asyncio
@pytest.mark.parametrize(("limited", "built"), [("metadata", 0), ("team_metadata", 2)], ids=["key", "team"])
async def test_key_and_team_io_limits_reserve_the_requested_output_then_settle_to_the_usage_billed(
    backend: int | None, limited: str, built: int
) -> None:
    side: Final = _side(_clock(backend), port=backend)
    request: Final = Request(
        _auth(team_id="t1", **{limited: {"model_itpm_limit": {"gpt-4o": 400}, "model_otpm_limit": {"gpt-4o": 100}}}),
        {**_CHAT, "max_tokens": 20},
    )

    assert await _run(side, 0, _admit, request) is None
    reserved: Final = _io_tokens(side)
    await _run(side, 0, _end, request)

    assert reserved[built + 1] == 20
    assert _io_tokens(side)[built : built + 2] == [request.usage.prompt_tokens, request.usage.completion_tokens]


@pytest.mark.asyncio
async def test_a_key_with_its_own_output_limit_is_not_held_to_the_lower_team_output_limit(
    backend: int | None,
) -> None:
    side: Final = _side(_clock(backend), port=backend)
    request: Final = Request(
        _auth(
            team_id="t1",
            metadata={"model_otpm_limit": {"gpt-4o": 1000}},
            team_metadata={"model_otpm_limit": {"gpt-4o": 300}},
        ),
        {**_CHAT, "max_tokens": 500},
    )

    assert await _run(side, 0, _admit, request) is None

    assert _io_tokens(side) == [None, 500, None, None]


@pytest.mark.asyncio
@pytest.mark.parametrize("own", [{}, {"model_itpm_limit": {"gpt-4o": 400}}], ids=["no own limit", "own input limit"])
async def test_keys_without_their_own_output_limit_share_the_team_output_limit(
    backend: int | None, own: dict[str, object]
) -> None:
    side: Final = _side(_clock(backend), port=backend)
    team: Final = {"team_id": "t1", "team_metadata": {"model_otpm_limit": {"gpt-4o": 300}}}

    outcomes: Final = await _admitted(
        side,
        [
            Request(UserAPIKeyAuth(api_key=key, metadata=own, **team), {**_CHAT, "max_tokens": 200})  # pyright: ignore[reportArgumentType]  # pydantic fields by keyword
            for key in (_KEY, "another-key-of-the-team")
        ],
    )

    assert outcomes[0] is None
    assert outcomes[1] is not None and "model_per_team_otpm" in str(outcomes[1])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "second"),
    [("100", "model_per_key_otpm"), (100.9, "model_per_key_otpm"), (" 1_00 ", "model_per_key_otpm"), (True, None)],
    ids=["numeric text", "fractional number", "padded text", "boolean"],
)
async def test_a_key_output_limit_is_read_like_python_int_and_a_boolean_is_ignored(
    backend: int | None, configured: object, second: str | None
) -> None:
    request: Final = Request(_auth(metadata={"model_otpm_limit": {"gpt-4o": configured}}), {**_CHAT, "max_tokens": 60})

    outcomes: Final = await _admitted(_side(_clock(backend), port=backend), [request, request])

    assert outcomes[0] is None
    assert (outcomes[1] is None) if second is None else (second in str(outcomes[1]))


@pytest.mark.asyncio
async def test_a_key_without_a_team_gets_no_team_io_counter_from_its_own_metadata(backend: int | None) -> None:
    side: Final = _side(_clock(backend), port=backend)
    request: Final = Request(_auth(metadata={"model_otpm_limit": {"gpt-4o": 100}}), {**_CHAT, "max_tokens": 20})

    assert await _run(side, 0, _admit, request) is None

    assert _io_tokens(side) == [None, 20, None, None]


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["metadata", "team_metadata"], ids=["key", "team"])
@pytest.mark.parametrize(
    "malformed",
    [
        "abc",
        ["x"],
        {"gpt-4o": "abc"},
        {"gpt-4o": ["x"]},
        {"gpt-4o": True},
        {"gpt-4o": "100.0"},
        {"gpt-4o": float("nan")},
        {"gpt-4o": float("inf")},
    ],
    ids=[
        "text",
        "list",
        "text limit",
        "list limit",
        "boolean limit",
        "decimal text limit",
        "not a number limit",
        "infinite limit",
    ],
)
async def test_malformed_key_or_team_io_limit_metadata_is_ignored_and_the_request_is_admitted(
    backend: int | None, scope: str, malformed: object
) -> None:
    side: Final = _side(_clock(backend), port=backend)
    request: Final = Request(
        _auth(team_id="t1", **{scope: {"model_itpm_limit": malformed, "model_otpm_limit": malformed}}),
        {**_CHAT, "max_tokens": 20},
    )

    assert await _run(side, 0, _admit, request) is None

    assert _io_tokens(side) == [None, None, None, None]


@pytest.mark.asyncio
@pytest.mark.parametrize(("scope", "counter"), [("metadata", 1), ("team_metadata", 3)], ids=["key", "team"])
@pytest.mark.parametrize("other", [None, "abc"], ids=["unset", "text"])
async def test_a_malformed_io_limit_for_another_model_leaves_the_valid_limit_enforced(
    backend: int | None, scope: str, counter: int, other: object
) -> None:
    side: Final = _side(_clock(backend), port=backend)
    request: Final = Request(
        _auth(team_id="t1", **{scope: {"model_otpm_limit": {"gpt-4o": 20, "other": other}}}),
        {**_CHAT, "max_tokens": 20},
    )

    assert await _run(side, 0, _admit, request) is None

    assert _io_tokens(side)[counter] == 20


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limited", "built", "refusing"),
    [("metadata", 0, "model_per_key_otpm"), ("team_metadata", 2, "model_per_team_otpm")],
    ids=["key", "team"],
)
async def test_a_responses_websocket_frame_is_held_to_key_and_team_io_limits_and_refunded_when_refused(
    backend: int | None, limited: str, built: int, refusing: str
) -> None:
    side: Final = _side(_clock(backend), port=backend)
    auth: Final = _auth(
        team_id="t1", **{limited: {"model_itpm_limit": {"gpt-4o": 400}, "model_otpm_limit": {"gpt-4o": 100}}}
    )

    refund: Final = await side.limiter.enforce_project_io_token_quota_for_frame(auth, "gpt-4o", 30, 60)
    with pytest.raises(HTTPException) as refused:
        await side.limiter.enforce_project_io_token_quota_for_frame(auth, "gpt-4o", 30, 60)
    after_refusal: Final = _io_tokens(side)
    assert refund is not None
    await refund(0, 0)

    assert refusing in str(refused.value.detail)
    assert after_refusal[built : built + 2] == [30, 60]
    assert _io_tokens(side)[built : built + 2] == [0, 0]


@pytest.mark.asyncio
@pytest.mark.parametrize(("limited", "built"), [("metadata", 0), ("team_metadata", 2)], ids=["key", "team"])
async def test_a_responses_websocket_frame_hold_settles_to_the_usage_its_turn_reports(
    backend: int | None, limited: str, built: int
) -> None:
    side: Final = _side(_clock(backend), port=backend)
    auth: Final = _auth(
        team_id="t1", **{limited: {"model_itpm_limit": {"gpt-4o": 400}, "model_otpm_limit": {"gpt-4o": 100}}}
    )

    settle: Final = await side.limiter.enforce_project_io_token_quota_for_frame(auth, "gpt-4o", 30, 60)
    held: Final = _io_tokens(side)
    assert settle is not None
    await settle(18, 9)

    assert held[built : built + 2] == [30, 60]
    assert _io_tokens(side)[built : built + 2] == [18, 9]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("held_input", "used"),
    [(30, 5), (30, 80), (0, 80)],
    ids=["under-its-hold", "over-its-hold", "no-input-held"],
)
async def test_a_responses_websocket_turn_that_outlives_its_minute_leaves_the_next_minute_as_it_found_it(
    held_input: int,
    used: int,
) -> None:
    clock: Final = _clock(None)
    side: Final = _side(clock)
    auth: Final = _auth(metadata={"model_itpm_limit": {"gpt-4o": 400}, "model_otpm_limit": {"gpt-4o": 100}})

    settle: Final = await side.limiter.enforce_project_io_token_quota_for_frame(auth, "gpt-4o", held_input, 60)
    clock.advance(side.limiter.window_size + 1)
    await side.limiter.enforce_project_io_token_quota_for_frame(auth, "gpt-4o", 20, 10)
    next_minute: Final = _io_tokens(side)
    assert settle is not None
    await settle(used, used)

    assert next_minute[:2] == [20, 10]
    assert _io_tokens(side)[:2] == [20, 10]


@pytest.mark.asyncio
async def test_a_responses_websocket_turn_with_a_negative_estimate_settles_only_the_tokens_it_used() -> None:
    side: Final = _side(_clock(None))
    auth: Final = _auth(metadata={"model_itpm_limit": {"gpt-4o": 400}, "model_otpm_limit": {"gpt-4o": 1000}})

    settle: Final = await side.limiter.enforce_project_io_token_quota_for_frame(auth, "gpt-4o", -50, -200000)
    assert settle is not None
    await settle(1, 1)

    assert _io_tokens(side)[:2] == [1, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("held", "used", "frames_already_admitted", "admitted_while_settling"),
    [
        pytest.param(30, 30, 2, False, id="never-sees-room-the-turn-has-not-freed"),
        pytest.param(60, 30, 0, True, id="never-refused-for-the-turn-counted-twice"),
    ],
)
async def test_a_frame_checked_while_another_turn_settles_sees_that_turn_counted_once(
    backend: int | None, held: int, used: int, frames_already_admitted: int, admitted_while_settling: bool
) -> None:
    side: Final = _side(_clock(backend), port=backend)
    models: Final = tuple(f"gpt-4o-{attempt}" for attempt in range(20))
    auth: Final = _auth(metadata={"model_itpm_limit": dict.fromkeys(models, 100)})

    async def frame_admitted(model: str) -> bool:
        try:
            await side.limiter.enforce_project_io_token_quota_for_frame(auth, model, 30, 0)
        except HTTPException:
            return False
        return True

    async def admitted_while_a_turn_settles(model: str) -> bool:
        settle: Final = await side.limiter.enforce_project_io_token_quota_for_frame(auth, model, held, 0)
        assert settle is not None
        assert [await frame_admitted(model) for _ in range(frames_already_admitted)] == [True] * frames_already_admitted
        _, admitted = await asyncio.gather(settle(used, 0), frame_admitted(model))
        return admitted

    assert [await admitted_while_a_turn_settles(model) for model in models] == [admitted_while_settling] * len(models)


@pytest.mark.asyncio
@pytest.mark.parametrize(("limited", "built"), [("metadata", 0), ("team_metadata", 2)], ids=["key", "team"])
async def test_a_realtime_turn_charges_its_usage_to_key_and_team_io_counters(
    backend: int | None, limited: str, built: int
) -> None:
    side: Final = _side(_clock(backend), port=backend)
    auth: Final = _auth(
        team_id="t1", **{limited: {"model_itpm_limit": {"gpt-4o": 400}, "model_otpm_limit": {"gpt-4o": 100}}}
    )

    await run_scoped(
        side.limiter,
        auth,
        {"model": "gpt-4o"},
        {"kind": "project_io"},
        {"kind": "settle_io", "input_tokens": 18, "output_tokens": 9},
        batched=False,
    )

    assert _io_tokens(side)[built : built + 2] == [18, 9]


def _io_tokens_by_counter(side: Side) -> Mapping[str, int | None]:
    return dict(zip((key for key, _ in _KEY_AND_TEAM_IO_SCOPES), _io_tokens(side), strict=True))


_KEY_AND_LOWER_TEAM_IO_LIMITS: Final = MappingProxyType(
    {
        "team_id": "t1",
        "metadata": {"model_itpm_limit": {"gpt-4o": 400}, "model_otpm_limit": {"gpt-4o": 100}},
        "team_metadata": {"model_itpm_limit": {"gpt-4o": 20}, "model_otpm_limit": {"gpt-4o": 50}},
    }
)


@pytest.mark.asyncio
async def test_a_responses_websocket_frame_is_held_only_to_the_key_io_limits_when_key_and_team_both_limit_the_model(
    backend: int | None,
) -> None:
    side: Final = _side(_clock(backend), port=backend)
    auth: Final = _auth(**_KEY_AND_LOWER_TEAM_IO_LIMITS)

    refund: Final = await side.limiter.enforce_project_io_token_quota_for_frame(auth, "gpt-4o", 30, 60)
    with pytest.raises(HTTPException) as refused:
        await side.limiter.enforce_project_io_token_quota_for_frame(auth, "gpt-4o", 30, 60)
    after_refusal: Final = _io_tokens_by_counter(side)
    assert refund is not None
    await refund(0, 0)

    assert "model_per_key_otpm" in str(refused.value.detail)
    assert after_refusal == {
        "model_per_key_itpm": 30,
        "model_per_key_otpm": 60,
        "model_per_team_itpm": None,
        "model_per_team_otpm": None,
    }
    assert _io_tokens_by_counter(side) == {
        "model_per_key_itpm": 0,
        "model_per_key_otpm": 0,
        "model_per_team_itpm": None,
        "model_per_team_otpm": None,
    }


@pytest.mark.asyncio
async def test_a_realtime_turn_charges_only_the_key_io_counters_when_key_and_team_both_limit_the_model(
    backend: int | None,
) -> None:
    side: Final = _side(_clock(backend), port=backend)

    await run_scoped(
        side.limiter,
        _auth(**_KEY_AND_LOWER_TEAM_IO_LIMITS),
        {"model": "gpt-4o"},
        {"kind": "project_io"},
        {"kind": "settle_io", "input_tokens": 18, "output_tokens": 9},
        batched=False,
    )

    assert _io_tokens_by_counter(side) == {
        "model_per_key_itpm": 18,
        "model_per_key_otpm": 9,
        "model_per_team_itpm": None,
        "model_per_team_otpm": None,
    }


async def _guarded(call: Coroutine[object, object, object]) -> object:
    try:
        return await call
    except Exception as error:  # noqa: BLE001  # the refusal is the observable compared across sides
        return _outcome(error)


@pytest.mark.asyncio
async def test_body_free_checks_and_request_capacity_run_through_the_engine_like_python(
    backend: int | None,
) -> None:
    clock: Final = _clock(backend)
    sides: Final = (_side(clock, port=backend),)
    auth: Final = _auth(rpm_limit=3, max_parallel_requests=2)

    async def capacity(side: Side) -> object:
        async with request_capacity(side.limiter, auth, "gpt-4o"):
            return _snapshot(side, [("api_key", _KEY)])

    observed: Final[list[object]] = []
    for _ in range(4):
        checked = [await _guarded(raise_if_over_limit_before_body(side.limiter, auth)) for side in sides]
        _GOLDEN.agree(checked[0])
        held = [await _guarded(capacity(side)) for side in sides]
        _GOLDEN.agree(held[0])
        _GOLDEN.agree(_snapshot(sides[0], [("api_key", _KEY)]))
        observed.append((checked[0], held[0]))
    assert observed[-1][0] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "increments",
    (({"requests": 1, "tokens": 30},), ({"requests": 1, "tokens": 400},), ({"tokens": 0},), ({"tokens": -5},)),
)
async def test_atomic_checks_run_through_the_engine_like_python(
    increments: tuple[dict[str, int], ...], backend: int | None
) -> None:
    clock: Final = _clock(backend)
    sides: Final = (_side(clock, port=backend),)
    descriptors: Final = [
        {"key": "api_key", "value": _KEY, "rate_limit": {"requests_per_unit": 2, "tokens_per_unit": 100}}
    ]
    for _ in range(3):
        responses = [
            await _guarded(
                atomic_check_and_increment_by_n(
                    side.limiter,
                    descriptors,  # pyright: ignore[reportArgumentType]  # the typed dict as JSON callers build it
                    list(increments),  # pyright: ignore[reportArgumentType]  # the typed dict as JSON callers build it
                )
            )
            for side in sides
        ]
        _GOLDEN.agree(responses[0])
        _GOLDEN.agree(_snapshot(sides[0], [("api_key", _KEY)]))


@pytest.mark.asyncio
async def test_mcp_tool_calls_are_limited_natively_like_python(
    backend: int | None,
) -> None:
    observed: Final = await _differential(
        [Request(_auth(rpm_limit=2, max_parallel_requests=1), _CHAT, call_type="call_mcp_tool") for _ in range(3)],
        [("api_key", _KEY)],
        backend,
    )
    assert observed[2] is not None


@pytest.mark.asyncio
async def test_the_dynamic_limiters_private_limiter_runs_on_the_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.hooks.dynamic_rate_limiter_v3 import (
        _PROXY_DynamicRateLimitHandlerV3,  # pyright: ignore[reportPrivateUsage]  # the class has no public alias
    )

    handler: Final = _PROXY_DynamicRateLimitHandlerV3(DualCache())
    assert handler.delegate.post_call.native is not None


def _with_dynamic(
    sides: tuple[Side], monkeypatch: pytest.MonkeyPatch, clock: Clock, backend: int | None
) -> tuple[Side]:
    sides[0].dynamic = _dynamic(monkeypatch, clock, port=backend)
    return sides


_DYNAMIC_SCOPES: Final = [("api_key", _KEY), ("model_saturation_check", "gpt-4o"), ("priority_model", "gpt-4o:high")]


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("success", "failure", "partial_failure", "proxy_failure", "disconnect"))
async def test_with_the_dynamic_limiter_registered_the_native_owns_the_request_and_limits_like_python(
    end: str, backend: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    auth: Final = UserAPIKeyAuth(
        api_key=_KEY, metadata={"priority": "high"}, rpm_limit=20, tpm_limit=3000, max_parallel_requests=2
    )
    observed: Final = await _differential(
        [Request(auth, {**_CHAT, "max_tokens": 20}, end=end, held=index % 3 == 0) for index in range(7)],
        _DYNAMIC_SCOPES,
        backend,
        dynamic=monkeypatch,
    )
    assert observed.count(None) < len(observed)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_dynamic", (False, True))
@pytest.mark.parametrize("tool_limit", (5, 1))
async def test_a_nested_mcp_tool_call_reuses_the_requests_slot_like_python(
    tool_limit: int, with_dynamic: bool, backend: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _clock(backend)
    built: Final = (_side(clock, port=backend),)
    sides: Final = _with_dynamic(built, monkeypatch, clock, backend) if with_dynamic else built
    outer: Final = Request(
        UserAPIKeyAuth(
            api_key=_KEY, metadata={"priority": "high"}, max_parallel_requests=1, rpm_limit=tool_limit, tpm_limit=3000
        ),
        {**_CHAT, "max_tokens": 20},
    )
    tool: Final = Request(outer.auth, _CHAT, call_type="call_mcp_tool", nested=True)
    for side in sides:
        context = contextvars.copy_context()
        side.contexts[0] = context
        side.contexts[1] = context
    admitted: Final = [(await _run(side, 0, _admit, outer), await _run(side, 1, _admit, tool)) for side in sides]
    _GOLDEN.agree(admitted[0])
    assert (admitted[0][1] is None) == (tool_limit > 1)
    scopes: Final = _DYNAMIC_SCOPES
    _GOLDEN.agree(_snapshot(sides[0], scopes))
    ended: Final = [(await _run(side, 1, _end, tool), await _run(side, 0, _end, outer)) for side in sides]
    _GOLDEN.agree(ended[0])
    _GOLDEN.agree(_snapshot(sides[0], scopes))


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ("pass_through_endpoint", "_arealtime"))
@pytest.mark.parametrize("end", ("success", "failure", "proxy_failure"))
async def test_a_nested_pass_through_or_realtime_call_on_a_native_request_is_limited_like_python(
    call_type: str, end: str, backend: int | None
) -> None:
    clock: Final = _clock(backend)
    sides: Final = (_side(clock, port=backend),)
    auth: Final = _auth(max_parallel_requests=2, rpm_limit=4, tpm_limit=3000)
    outer: Final = Request(auth, {**_CHAT, "max_tokens": 20}, end=end)
    nested: Final = Request(auth, {**_CHAT, "max_tokens": 10}, call_type=call_type, nested=True, end=end)
    scopes: Final = [("api_key", _KEY)]
    for side in sides:
        context = contextvars.copy_context()
        side.contexts.update({0: context, 1: context, 2: context})
    admitted: Final = [
        (await _run(side, 0, _admit, outer), await _run(side, 1, _admit, nested), await _run(side, 2, _admit, nested))
        for side in sides
    ]
    _GOLDEN.agree(admitted[0])
    _GOLDEN.agree(_snapshot(sides[0], scopes))
    ended: Final = [(await _run(side, 1, _end, nested), await _run(side, 0, _end, outer)) for side in sides]
    _GOLDEN.agree(ended[0])
    _GOLDEN.agree(_snapshot(sides[0], scopes))


@pytest.mark.asyncio
async def test_callers_racing_on_the_memory_tier_lose_no_update() -> None:
    from litellm.proxy.hooks.parallel_request_limiter_v3 import WindowGuardedIncrement
    from litellm.redis.stores.rate_limits.types import CounterIncrement

    side: Final = _side(Clock())
    limiter: Final = side.limiter
    descriptor: Final = {"key": "api_key", "value": _KEY, "rate_limit": {"tokens_per_unit": 10**9}}
    seeded: Final = await atomic_check_and_increment_by_n(
        limiter,
        [descriptor],  # pyright: ignore[reportArgumentType]  # the typed dict as JSON callers build it
        [{"tokens": 1}],
    )
    window: Final = next(iter(seeded.get("reservation_windows", frozenset())))
    counter: Final = RateLimitScope("api_key", _KEY).counter("tokens")
    rounds: Final = 300

    async def rust_atomic() -> None:
        await atomic_check_and_increment_by_n(
            limiter,
            [descriptor],  # pyright: ignore[reportArgumentType]  # the typed dict as JSON callers build it
            [{"tokens": 1}],
        )

    async def store_increment() -> None:
        await limiter.rate_limits.increment(CounterIncrement(counter=counter, amount=1, ttl=60))

    async def window_guarded_settlement() -> None:
        await increment_reservation_aware_tokens(
            limiter, [WindowGuardedIncrement(CounterIncrement(counter=counter, amount=1, ttl=60), window[1], "local")]
        )

    await asyncio.gather(
        *(call() for _ in range(rounds) for call in (rust_atomic, store_increment, window_guarded_settlement))
    )
    final: Final = limiter.rate_limits.local((counter,))[0]
    assert isinstance(final, int | float)
    assert final == 1 + 3 * rounds


def _batch_usage(monkeypatch: pytest.MonkeyPatch, total_tokens: int, request_count: int) -> None:
    from litellm.proxy.hooks.batch_rate_limiter import BatchFileUsage, PROXY_BatchRateLimiter

    async def counted(*_: object, **__: object) -> BatchFileUsage:
        return BatchFileUsage(
            total_tokens=total_tokens,
            request_count=request_count,
            output_tokens=total_tokens // 6,
            per_model_usage={("gpt-4o",): {"total_tokens": total_tokens, "output_tokens": total_tokens // 6}},
        )

    monkeypatch.setattr(PROXY_BatchRateLimiter, "count_input_file_usage", counted)


_BATCH: Final = {"model": "gpt-4o", "input_file_id": "file-abc", "endpoint": "/v1/chat/completions"}


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("success", "failure", "proxy_failure"))
@pytest.mark.parametrize(
    "limits",
    (
        {"tpd_limit": 1500, "rpm_limit": 100},
        {"rpm_limit": 15, "tpm_limit": 100000},
        {"tpm_limit": 1300},
        {"project_id": "proj", "project_metadata": {"model_itpm_limit": {"gpt-4o": 1300}}},
    ),
)
async def test_a_batch_is_charged_and_refused_like_python(
    end: str,
    limits: dict[str, object],
    backend: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _batch_usage(monkeypatch, total_tokens=600, request_count=6)
    auth: Final = _auth(**limits)
    observed: Final = await _differential(
        [Request(auth, _BATCH, end=end, call_type="acreate_batch") for _ in range(3)],
        [("api_key", _KEY), ("api_key_tpd", _KEY), ("model_per_project_itpm", "proj:gpt-4o")],
        backend,
    )
    assert observed[0] is None
    assert observed[2] is not None or end == "proxy_failure"


@pytest.mark.asyncio
async def test_key_output_limit_still_refuses_a_batch_the_project_enqueued_token_limit_covers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _batch_usage(monkeypatch, total_tokens=600, request_count=6)
    auth: Final = _auth(
        metadata={"model_otpm_limit": {"gpt-4o": 150}},
        project_id="proj",
        project_metadata={"model_batch_enqueued_token_limit": {"gpt-4o": 1000000}},
    )

    outcomes: Final = await _admitted(
        _side(Clock()), [Request(auth, _BATCH, call_type="acreate_batch") for _ in range(2)]
    )

    assert outcomes[0] is None
    assert outcomes[1] is not None and "model_per_key_otpm" in str(outcomes[1])


@pytest.mark.asyncio
async def test_malformed_project_input_limit_leaves_the_key_daily_token_limit_enforced_under_a_covering_project_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _batch_usage(monkeypatch, total_tokens=600, request_count=6)
    auth: Final = _auth(
        tpd_limit=1000,
        project_id="proj",
        project_metadata={"model_batch_enqueued_token_limit": {"gpt-4o": 1000000}, "model_itpm_limit": [1]},
    )

    outcomes: Final = await _admitted(
        _side(Clock()), [Request(auth, _BATCH, call_type="acreate_batch") for _ in range(2)]
    )

    assert outcomes[0] is None
    assert outcomes[1] is not None and "api_key_tpd" in str(outcomes[1])


def _batch_object(batch_id: str, status: str) -> SimpleNamespace:
    return SimpleNamespace(id=batch_id, status=status, object="batch")


_TEAM_ENQUEUED: Final = "t-enqueued"
_RECORD: Final = TypeAdapter(dict[str, object])


def _enqueued_probe(batch_ids: Sequence[str]) -> Callable[[Side], Awaitable[object]]:
    scopes: Final = (
        BatchEnqueuedTokenScope(key="api_key", value=_KEY, limit=1),
        BatchEnqueuedTokenScope(key="team", value=_TEAM_ENQUEUED, limit=1),
    )

    async def probe(side: Side) -> object:
        store = side.limiter.batch_enqueued_token_store
        counters = [await store.reserve(10**15, (scope,)) for scope in scopes]
        remote = side.remote
        if remote is None:
            return counters
        records = []
        for batch_id in batch_ids:
            raw = remote.get(f"batch_enqueued_token_reservation:{batch_id}")
            record = {} if not raw else _RECORD.validate_json(str(raw))
            parsed = {
                name: value for name, value in record.items() if name not in ("reserved_at_monotonic", "reservation_id")
            }
            records.append((parsed, _ttl_bucket(remote.pttl(f"batch_enqueued_token_reservation:{batch_id}"))))
        keys = sorted(str(key) for key in remote.scan_iter("batch_enqueued_tokens:*"))
        return counters, records, [(key, remote.get(key), _ttl_bucket(remote.pttl(key))) for key in keys]

    return probe


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("success", "failure", "proxy_failure"))
@pytest.mark.parametrize(
    "limits",
    (
        {"metadata": {"batch_enqueued_token_limit": 1500}},
        {
            "metadata": {"batch_enqueued_token_limit": 3000},
            "team_id": _TEAM_ENQUEUED,
            "team_metadata": {"batch_enqueued_token_limit": 1000},
            "rpm_limit": 50,
        },
    ),
)
async def test_batch_enqueued_tokens_are_reserved_saved_and_refunded_like_python(
    end: str,
    limits: dict[str, object],
    backend: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _batch_usage(monkeypatch, total_tokens=600, request_count=6)
    auth: Final = _auth(**limits)

    def submit(batch_id: str) -> Request:
        return Request(auth, _BATCH, end=end, call_type="acreate_batch", response=_batch_object(batch_id, "validating"))

    def retrieve(batch_id: str, status: str) -> Request:
        return Request(
            auth, {"batch_id": batch_id}, call_type="aretrieve_batch", response=_batch_object(batch_id, status)
        )

    batch_ids: Final = ("batch_a", "batch_b", "batch_c", "batch_d")
    observed: Final = await _differential(
        [
            submit("batch_a"),
            submit("batch_b"),
            submit("batch_c"),
            retrieve("batch_a", "in_progress"),
            retrieve("batch_a", "Completed"),
            submit("batch_d"),
            retrieve("batch_a", "completed"),
            retrieve("batch_b", "cancelled"),
        ],
        [("api_key", _KEY)],
        backend,
        probe=_enqueued_probe(batch_ids),
    )
    assert observed[0] is None
    assert (observed[2] is not None) == (end != "proxy_failure")
    assert observed[2] is None or "enqueued token limit" in str(observed[2])


def _enqueued_store(side: Side, clock: Clock, engine: Literal["python", "rust"]) -> BatchEnqueuedTokenStore:
    if engine == "rust":
        return side.limiter.batch_enqueued_token_store
    return BatchEnqueuedTokenStore(
        internal_usage_cache=side.limiter.internal_usage_cache, clock=lambda: clock.now().timestamp()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ("model", "team_model"))
@pytest.mark.parametrize("engine", ("python", "rust"))
async def test_each_pool_and_team_allocation_reservation_expires_on_its_own_however_busy_the_scope_stays(
    engine: Literal["python", "rust"], key: Literal["model", "team_model"], backend: int | None
) -> None:
    clock: Final = _clock(backend)
    store: Final = _enqueued_store(_side(clock, port=backend), clock, engine)
    scope: Final = BatchEnqueuedTokenScope(key=key, value="team-1:gpt-5.5", limit=2000)

    assert isinstance(await store.reserve(1224, (scope,)), BatchEnqueuedTokenReservation)
    clock.advance(BATCH_ENQUEUED_TOKEN_TTL_SECONDS - 1)
    later: Final = await store.reserve(500, (scope,))
    assert isinstance(later, BatchEnqueuedTokenReservation)
    await store.refund(later)
    assert await store.reserve(1224, (scope,)) == BatchEnqueuedTokenOverLimit(scope=scope, enqueued=1224)

    clock.advance(2)
    assert isinstance(await store.reserve(1224, (scope,)), BatchEnqueuedTokenReservation)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ("model", "team_model"))
@pytest.mark.parametrize("engine", ("python", "rust"))
async def test_refunding_a_pool_reservation_twice_leaves_another_live_reservation_counted(
    engine: Literal["python", "rust"], key: Literal["model", "team_model"], backend: int | None
) -> None:
    clock: Final = _clock(backend)
    store: Final = _enqueued_store(_side(clock, port=backend), clock, engine)
    scope: Final = BatchEnqueuedTokenScope(key=key, value="team-1:gpt-5.5", limit=2000)

    refunded: Final = await store.reserve(500, (scope,))
    assert isinstance(refunded, BatchEnqueuedTokenReservation)
    assert isinstance(await store.reserve(1224, (scope,)), BatchEnqueuedTokenReservation)
    await store.refund(refunded)
    await store.refund(refunded)

    assert await store.reserve(1000, (scope,)) == BatchEnqueuedTokenOverLimit(scope=scope, enqueued=1224)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ("model", "team_model"))
@pytest.mark.parametrize("engine", ("python", "rust"))
async def test_refunding_a_pool_reservation_after_it_expired_frees_nothing_a_live_one_holds(
    engine: Literal["python", "rust"], key: Literal["model", "team_model"], backend: int | None
) -> None:
    clock: Final = _clock(backend)
    store: Final = _enqueued_store(_side(clock, port=backend), clock, engine)
    scope: Final = BatchEnqueuedTokenScope(key=key, value="team-1:gpt-5.5", limit=2000)

    expired: Final = await store.reserve(1224, (scope,))
    assert isinstance(expired, BatchEnqueuedTokenReservation)
    clock.advance(BATCH_ENQUEUED_TOKEN_TTL_SECONDS - 1)
    assert isinstance(await store.reserve(300, (scope,)), BatchEnqueuedTokenReservation)
    clock.advance(2)
    assert await store.reserve(1701, (scope,)) == BatchEnqueuedTokenOverLimit(scope=scope, enqueued=300)
    assert isinstance(await store.reserve(1500, (scope,)), BatchEnqueuedTokenReservation)
    await store.refund(expired)

    assert await store.reserve(201, (scope,)) == BatchEnqueuedTokenOverLimit(scope=scope, enqueued=1800)


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ("python", "rust"))
async def test_a_pool_keeps_counting_its_open_reservations_when_redis_evicts_its_running_total(
    engine: Literal["python", "rust"],
) -> None:
    if shutil.which("redis-server") is None:
        _GOLDEN.skip_case()
        pytest.skip("redis-server is not installed")
    with _redis_server() as port:
        clock: Final = _clock(port)
        side: Final = _side(clock, port=port)
        store: Final = _enqueued_store(side, clock, engine)
        scope: Final = BatchEnqueuedTokenScope(key="model", value="gpt-5.5", limit=2000)
        remote: Final = side.remote
        assert remote is not None

        assert isinstance(await store.reserve(1224, (scope,)), BatchEnqueuedTokenReservation)
        totals: Final = list(remote.scan_iter("batch_enqueued_reserved_tokens:*"))
        assert len(totals) == 1
        remote.delete(*totals)

        assert await store.reserve(1000, (scope,)) == BatchEnqueuedTokenOverLimit(scope=scope, enqueued=1224)
        assert isinstance(await store.reserve(776, (scope,)), BatchEnqueuedTokenReservation)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ("api_key", "team"))
@pytest.mark.parametrize("engine", ("python", "rust"))
async def test_key_and_team_reservations_keep_the_one_counter_older_pods_charge_and_refund(
    engine: Literal["python", "rust"], key: Literal["api_key", "team"], backend: int | None
) -> None:
    clock: Final = _clock(backend)
    side: Final = _side(clock, port=backend)
    store: Final = _enqueued_store(side, clock, engine)
    scope: Final = BatchEnqueuedTokenScope(key=key, value="shared", limit=2000)

    assert isinstance(await store.reserve(1224, (scope,)), BatchEnqueuedTokenReservation)
    clock.advance(BATCH_ENQUEUED_TOKEN_TTL_SECONDS + 1)
    assert isinstance(await store.reserve(500, (scope,)), BatchEnqueuedTokenReservation)
    assert await store.reserve(500, (scope,)) == BatchEnqueuedTokenOverLimit(scope=scope, enqueued=1724)

    remote: Final = side.remote
    if remote is None:
        return
    counter: Final = f"batch_enqueued_tokens:{key}:shared"
    assert remote.get(counter) == "1724"
    assert not list(remote.scan_iter("batch_enqueued_reservations:*"))
    remote.expire(counter, 60)
    assert isinstance(await store.reserve(1, (scope,)), BatchEnqueuedTokenReservation)
    assert remote.ttl(counter) > BATCH_ENQUEUED_TOKEN_TTL_SECONDS - 60


_PASS_THROUGH: Final = {"model": "gpt-4o", "messages": [{"role": "user", "content": "decide on this case please"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint_type", (EndpointType.GENERIC, EndpointType.DECISIONS))
@pytest.mark.parametrize("end", ("success", "failure", "proxy_failure"))
@pytest.mark.parametrize(
    "limits",
    (
        {"tpm_limit": 100, "rpm_limit": 3},
        {"max_parallel_requests": 1, "tpm_limit": 5000},
        {
            "project_id": "p1",
            "project_metadata": {"model_otpm_limit": {"gpt-4o": 600}, "model_tpm_limit": {"gpt-4o": 900}},
        },
    ),
)
async def test_pass_through_requests_are_limited_natively_like_python(
    endpoint_type: EndpointType,
    end: str,
    limits: dict[str, object],
    backend: int | None,
) -> None:
    auth: Final = _auth(**limits)
    observed: Final = await _differential(
        [
            Request(auth, _PASS_THROUGH, end=end, call_type="pass_through_endpoint", endpoint_type=endpoint_type)
            for _ in range(5)
        ],
        [("api_key", _KEY), *_PROJECT_SCOPES],
        backend,
    )
    assert observed[0] is None


_REALTIME_EVENTS: Final = [
    {"type": "session.created", "session": {"id": "sess_1"}},
    {
        "type": "response.done",
        "response": {"usage": {"input_tokens": 30, "output_tokens": 12, "total_tokens": 42}},
    },
]


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("success", "failure", "partial_failure", "proxy_failure", "disconnect"))
@pytest.mark.parametrize(
    "limits",
    (
        {"tpm_limit": 200, "rpm_limit": 4},
        {"max_parallel_requests": 1, "tpm_limit": 5000},
        {
            "project_id": "p1",
            "project_metadata": {"model_itpm_limit": {"gpt-4o": 400}, "model_tpm_limit": {"gpt-4o": 900}},
        },
    ),
)
async def test_realtime_sessions_are_limited_natively_like_python(
    end: str, limits: dict[str, object], backend: int | None
) -> None:
    auth: Final = _auth(**limits)
    observed: Final = await _differential(
        [
            Request(
                auth,
                {"model": "gpt-4o"},
                end=end,
                call_type="_arealtime",
                response=list(_REALTIME_EVENTS),
                held=index == 0,
            )
            for index in range(5)
        ],
        [("api_key", _KEY), *_PROJECT_SCOPES],
        backend,
    )
    assert observed[0] is None


_WS_EVENTS: Final = [
    {"type": "response.created", "response": {"id": "resp_1"}},
    {
        "type": "response.completed",
        "response": {"id": "resp_1", "usage": {"input_tokens": 30, "output_tokens": 12, "total_tokens": 42}},
    },
]


def _turn_kwargs(turn: int, auth: UserAPIKeyAuth, failed: bool) -> dict[str, object]:
    from litellm.constants import RESPONSES_WEBSOCKET_CALL_ID_METADATA_KEY

    return {
        "litellm_call_id": f"turn-{turn}",
        "call_type": CallTypes.aresponses_websocket.value,
        "litellm_params": {
            "metadata": {"model_group": "gpt-4o"},
            "litellm_metadata": {RESPONSES_WEBSOCKET_CALL_ID_METADATA_KEY: "call-0", "model_group": "gpt-4o"},
        },
        "standard_logging_object": {
            "metadata": {
                "user_api_key_hash": auth.api_key,
                "user_api_key_team_id": auth.team_id,
                "user_api_key_project_id": auth.project_id,
            },
            "hidden_params": {},
        },
        **({"combined_usage_object": _CACHED_USAGE} if failed else {}),
    }


async def _socket_turn(side: Side, turn: int, auth: UserAPIKeyAuth) -> object:
    frame = await _guarded(
        side.limiter.enforce_token_limits_for_frame(user_api_key_dict=auth, requested_model="gpt-4o")
    )
    failed = turn % 3 == 2
    kwargs = _turn_kwargs(turn, auth, failed)
    if failed:
        await side.limiter.async_log_failure_event(kwargs, None, None, None)
    else:
        await side.limiter.async_log_success_event(kwargs, list(_WS_EVENTS), None, None)
    return frame


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("success", "disconnect"))
@pytest.mark.parametrize(
    ("limits", "ceiling"),
    (
        ({"tpm_limit": 150, "rpm_limit": 20, "max_parallel_requests": 1}, None),
        ({"team_id": "t1", "tpm_limit": 5000}, _CEILING),
        (
            {
                "project_id": "p1",
                "project_metadata": {"model_itpm_limit": {"gpt-4o": 400}, "model_tpm_limit": {"gpt-4o": 120}},
            },
            None,
        ),
    ),
)
async def test_responses_websocket_turns_are_settled_natively_like_python(
    end: str,
    limits: dict[str, object],
    ceiling: PTUTeamCeiling | None,
    backend: int | None,
) -> None:
    clock: Final = _clock(backend)
    sides: Final = (_side(clock, port=backend, ceiling=ceiling),)
    auth: Final = _auth(**limits)
    connection: Final = Request(auth, {"model": "gpt-4o"}, call_type=CallTypes.aresponses_websocket.value, end=end)
    scopes: Final = [("api_key", _KEY), ("model_per_team_ptu", "t1:gpt-4o"), *_PROJECT_SCOPES]
    admitted: Final = [await _run(side, 0, _admit, connection) for side in sides]
    _GOLDEN.agree(admitted[0])
    assert admitted[0] is None
    _GOLDEN.agree(sides[0].datas[0])
    frames: Final[list[object]] = []
    for turn in range(6):
        outcomes = [
            await asyncio.get_running_loop().create_task(_socket_turn(side, turn, auth), context=side.contexts[0])
            for side in sides
        ]
        _GOLDEN.agree(outcomes[0], (turn, outcomes))
        _GOLDEN.agree(_snapshot(sides[0], scopes), turn)
        frames.append(outcomes[0])
    ended: Final = [await _run(side, 0, _end, connection) for side in sides]
    _GOLDEN.agree(ended[0])
    _GOLDEN.agree(_snapshot(sides[0], scopes))
    assert frames[0] is None


_AUTH_VARIANTS: Final[tuple[Mapping[str, object], ...]] = (
    {"rpm_limit": 10, "tpm_limit": 1000, "max_parallel_requests": 3},
    {"rpm_limit": 10, "tpm_limit": 1000, "budget_throttle_pct": 0.37},
    {"rpm_limit": 1, "tpm_limit": 2, "budget_throttle_pct": 0.01},
    {"max_parallel_requests": 0},
    {"api_key": "", "rpm_limit": 4, "user_id": "u1", "user_rpm_limit": 2},
    {"user_id": "u1", "user_tpm_limit": 300, "team_member_rpm_limit": 5},
    {"user_id": "", "team_member_rpm_limit": 5, "user_rpm_limit": 1},
    {"user_id": "u1", "team_id": "t1", "team_member_tpm_limit": 70, "team_rpm_limit": 9, "team_tpm_limit": 900},
    {"team_id": "t1", "team_tpm_limit": 0},
    {"end_user_id": "e1", "end_user_rpm_limit": 3, "end_user_tpm_limit": None},
    {"end_user_id": "", "end_user_rpm_limit": 3},
    {"org_id": "o1", "organization_rpm_limit": 8, "organization_tpm_limit": 800},
    {"org_id": "", "organization_tpm_limit": 50},
    {"org_id": "o1"},
    {},
)


async def _native_first_pass(side: Side, request: Request, data: dict[str, object]) -> "ParallelRequestLimiterState":
    native: Final = side.native
    assert native is not None
    request_state: Final = native.request_state
    assert request_state is not None
    _request_stash.set(None)
    side.states[0] = request_state()
    with PreCallAuthScope(request.auth):
        await native.run_rust(
            Hook.pre_call,
            declared_reads(native, Hook.pre_call),
            _proxy_view(request, data, PRE_CALL_SOURCES),
            _proxy_ctx(side, 0, Hook.pre_call, request, data),
        )
    state: Final[object] = side.states[0]
    assert isinstance(state, RustState)
    handle: Final = limiter_state(state.handle)
    assert handle is not None
    return handle


def _failures(model_has_failures: bool) -> Callable[..., Awaitable[bool]]:
    async def failures(**_: object) -> bool:
        return model_has_failures

    return failures


@pytest.mark.asyncio
@pytest.mark.parametrize("limits", _AUTH_VARIANTS)
@pytest.mark.parametrize("rpm_limit_type", (None, "dynamic", "guaranteed_throughput"))
@pytest.mark.parametrize("tpm_limit_type", (None, "dynamic"))
@pytest.mark.parametrize("model_has_failures", (False, True))
async def test_auth_descriptors_are_built_in_rust_like_python(
    limits: Mapping[str, object],
    rpm_limit_type: str | None,
    tpm_limit_type: str | None,
    model_has_failures: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    side: Final = _side(Clock())
    assert side.native is not None
    monkeypatch.setattr(parallel_request_limiter_v3, "model_has_recent_failures", _failures(model_has_failures))
    types: Final = {
        name: value
        for name, value in (("rpm_limit_type", rpm_limit_type), ("tpm_limit_type", tpm_limit_type))
        if value is not None
    }
    auth: Final = UserAPIKeyAuth(**{"api_key": _KEY, **limits, "metadata": types})  # pyright: ignore[reportArgumentType]  # pydantic fields by keyword
    request: Final = Request(auth, _CHAT)
    handle: Final = await _native_first_pass(side, request, _data(0, request))
    native: Final = _DESCRIPTORS.validate_python(side.native.bridge.descriptors(handle))
    _GOLDEN.agree(native)


_CAP_BODIES: Final[tuple[tuple[str, Mapping[str, object]], ...]] = (
    ("acompletion", _CHAT),
    ("acompletion", {**_CHAT, "max_tokens": 0}),
    ("acompletion", {**_CHAT, "max_completion_tokens": "12"}),
    ("aresponses", {"model": "gpt-4o", "input": "hi"}),
    ("aresponses", {"model": "gpt-4o", "input": "hi", "max_output_tokens": 3}),
    ("aembedding", {"model": "text-embedding-3-small", "input": "hi"}),
    ("agenerate_content", {"model": "gemini-2.5-pro", "contents": [{"parts": [{"text": "hi"}]}]}),
    ("agenerate_content", {"model": "gemini-2.5-pro", "contents": [], "generationConfig": {"temperature": 1}}),
    ("", {**_CHAT, "input": "x"}),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("call_type", "body"), _CAP_BODIES)
@pytest.mark.parametrize("min_limit", (None, 1, 40, 100, 4095, 100_000))
@pytest.mark.parametrize("configured_output_tokens", (None, 0, 60, 5000))
@pytest.mark.parametrize("endpoint_type", (EndpointType.GENERIC, EndpointType.DECISIONS))
async def test_the_implicit_output_cap_is_decided_in_rust_like_python(
    call_type: str,
    body: Mapping[str, object],
    min_limit: int | None,
    configured_output_tokens: int | None,
    endpoint_type: EndpointType,
) -> None:
    side: Final = _side(Clock())
    assert side.native is not None
    native: Final = dict(body)
    request: Final = Request(_auth(tpm_limit=10**9), body, call_type=call_type, endpoint_type=endpoint_type)
    handle: Final = await _native_first_pass(side, request, _data(0, request))
    _write_output_cap(
        native, call_type, side.native.bridge.implicit_output_cap(handle, min_limit, configured_output_tokens)
    )
    _GOLDEN.agree(native)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limits",
    (
        {"rpm_limit": 6, "tpm_limit": 900, "budget_throttle_pct": 0.5},
        {"rpm_limit": 3, "tpm_limit": 400, "metadata": {"rpm_limit_type": "dynamic", "tpm_limit_type": "dynamic"}},
        {"org_id": "o1", "organization_rpm_limit": 3, "organization_tpm_limit": 500, "end_user_id": "e1"},
        {"user_id": "u1", "team_member_tpm_limit": 120, "end_user_id": "e1", "end_user_rpm_limit": 2},
    ),
)
async def test_auth_descriptors_from_rust_limit_requests_like_python(
    limits: dict[str, object], backend: int | None
) -> None:
    auth: Final = _auth(**limits)
    observed: Final = await _differential(
        [Request(auth, _CHAT) for _ in range(4)],
        [("api_key", _KEY), ("organization", "o1"), ("team_member", "None:u1"), ("end_user", "e1")],
        backend,
    )
    assert observed[0] is None


async def _through_proxy_logging(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    monkeypatch.setattr(litellm, "callbacks", [])
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    proxy_logging._add_proxy_hooks()  # pyright: ignore[reportPrivateUsage]  # the startup registration under test
    proxy_logging._add_proxy_hooks()  # pyright: ignore[reportPrivateUsage]  # a second startup in one process
    natives: Final = [
        index
        for index, callback in enumerate(litellm.callbacks)
        if isinstance(callback, ParallelRequestLimiterNativeLogger)
    ]
    limiters: Final = [
        index
        for index, callback in enumerate(litellm.callbacks)
        if isinstance(callback, PROXY_MaxParallelRequestsHandler_v3)
    ]
    assert len(limiters) == 1
    assert natives == [limiters[0] - 1]
    auth: Final = _auth(max_parallel_requests=1, rpm_limit=4)
    observed: Final[list[object]] = []
    for index in range(5):
        data = {**_CHAT, "litellm_call_id": f"call-{index}"}
        context = contextvars.copy_context()
        try:
            await asyncio.create_task(proxy_logging.pre_call_hook(auth, data, "acompletion"), context=context)
        except Exception as refused:
            observed.append(
                (type(refused).__name__, getattr(refused, "status_code", None), str(refused).split(" Limit resets")[0])
            )
            continue
        stash = context.run(get_request_stash)
        observed.append(None)
        assert stash is not None
        assert stash.native_state is not None
        if index != 2:
            await asyncio.create_task(
                proxy_logging.post_call_failure_hook(data, RuntimeError("upstream"), auth), context=context
            )
    return observed


@pytest.mark.asyncio
async def test_the_real_dispatcher_registers_one_native_and_limits_like_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native: Final = await _through_proxy_logging(monkeypatch)
    _GOLDEN.agree(native)
    assert native[:3] == [None, None, None]
    assert native[3] == (
        "ProxyRateLimitError",
        429,
        f"429: Rate limit exceeded for api_key: {_KEY}. Limit type: max_parallel_requests. Current limit: 1, Remaining: 0.",
    )


@pytest.mark.asyncio
async def test_a_billed_image_refusal_without_output_keeps_its_tokens_on_the_key_through_the_real_dispatcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    proxy_logging._add_proxy_hooks()  # pyright: ignore[reportPrivateUsage]  # the startup registration under test
    limiter: Final = next(
        callback for callback in litellm.callbacks if isinstance(callback, PROXY_MaxParallelRequestsHandler_v3)
    )
    auth: Final = _auth(tpm_limit=10_000)
    data: Final = {**_CHAT, "litellm_call_id": "call-refused"}
    refusal: Final = ImageRefusalError(
        message="Gemini refused to return an image, finishReason=IMAGE_SAFETY",
        model="gemini-3.1-flash-image",
        llm_provider="gemini",
        response=httpx.Response(400, request=httpx.Request("POST", "https://generativelanguage.googleapis.com")),
        provider_specific_fields={},
        billed_answer=None,
    )
    context: Final = contextvars.copy_context()
    await asyncio.create_task(proxy_logging.pre_call_hook(auth, data, "acompletion"), context=context)
    await asyncio.create_task(
        proxy_logging.post_call_failure_hook(
            {**data, "combined_usage_object": Usage(prompt_tokens=777, completion_tokens=0, total_tokens=777)},
            refusal,
            auth,
        ),
        context=context,
    )

    tokens: Final = limiter.rate_limits.local((RateLimitScope("api_key", _KEY).counter("tokens"),))[0]
    assert int(tokens or 0) == 777


async def _capped_through_proxy_logging(monkeypatch: pytest.MonkeyPatch) -> object:
    monkeypatch.setattr(litellm, "callbacks", [])
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    proxy_logging._add_proxy_hooks()  # pyright: ignore[reportPrivateUsage]  # the startup registration under test
    data: Final = {**_CHAT, "litellm_call_id": "call-capped"}
    returned: Final = await asyncio.create_task(
        proxy_logging.pre_call_hook(_auth(tpm_limit=100), data, "acompletion"), context=contextvars.copy_context()
    )
    return (data, returned)


@pytest.mark.asyncio
async def test_the_output_cap_written_on_the_real_pre_call_line_matches_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native: Final = await _capped_through_proxy_logging(monkeypatch)
    _GOLDEN.agree(native)
    assert isinstance(native, tuple) and native[0]["max_tokens"] == 25


class _Unprintable:
    def __str__(self) -> str:
        raise ValueError("this value has no text")

    def __bool__(self) -> bool:
        raise ValueError("this value has no truth")


async def _refused_through_proxy_logging(monkeypatch: pytest.MonkeyPatch, member: str) -> object:
    monkeypatch.setattr(litellm, "callbacks", [])
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    proxy_logging._add_proxy_hooks()  # pyright: ignore[reportPrivateUsage]  # the startup registration under test
    auth: Final = _auth(tpm_limit=3000, user_id="u1", user_rpm_limit=3)
    object.__setattr__(auth, member, _Unprintable())
    context: Final = contextvars.copy_context()
    try:
        await asyncio.create_task(
            proxy_logging.pre_call_hook(auth, {**_CHAT, "litellm_call_id": "call-u"}, "acompletion"), context=context
        )
    except Exception as refused:  # noqa: BLE001  # the raise is the observable compared across sides
        stash = context.run(get_request_stash)
        return (type(refused).__name__, str(refused), stash is not None and stash.native_state is not None)
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("member", ("api_key", "user_id", "rpm_limit"))
async def test_a_key_member_python_raises_on_is_left_to_python_and_raises_the_same(
    member: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    native: Final = await _refused_through_proxy_logging(monkeypatch, member=member)
    _GOLDEN.agree(native)
    assert isinstance(native, tuple) and native[2] is False


async def _redis_events(
    monkeypatch: pytest.MonkeyPatch, port: int, requests: Sequence[Request]
) -> list[tuple[str, str | None]]:
    from litellm._internal_context import current_service_target
    from litellm.rust_bridge.host import redis_events

    seen: Final[list[tuple[str, str | None]]] = []

    def record(
        event_loop: asyncio.AbstractEventLoop | None,
        call_type: str,
        start_time: float,
        end_time: float,
        failure: redis_events.Failure | None,
    ) -> None:
        seen.append((call_type, current_service_target()))

    monkeypatch.setattr(redis_events, "record_redis_call", record)
    side: Final = _side(_clock(port), port=port)
    for index, request in enumerate(requests):
        await _run(side, index, _admit, request)
        await _run(side, index, _end, request)
    settled = -1
    while settled != len(seen):
        settled = len(seen)
        await asyncio.sleep(0.2)
    return sorted(seen)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ("success", "failure"))
async def test_native_redis_calls_report_the_rate_limit_target_and_call_types_like_python(
    end: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if shutil.which("redis-server") is None:
        _GOLDEN.skip_case()
        pytest.skip("redis-server is not installed")
    auth: Final = _auth(rpm_limit=5, tpm_limit=4000, max_parallel_requests=2)
    requests: Final = [Request(auth, {**_CHAT, "max_tokens": 30}, end=end, usage=_CACHED_USAGE) for _ in range(2)]
    with _redis_server() as port:
        native: Final = await _redis_events(monkeypatch, port, requests=requests)
    _GOLDEN.agree(native)
    assert native
    assert {target for _, target in native} == {"rate_limits"}


_PNG: Final = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
_IMAGE_CHAT: Final = {
    "model": "gpt-4o",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is in this picture?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_PNG}"}},
            ],
        }
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", (False, True))
async def test_tokens_are_estimated_only_after_the_first_pass_admits_like_python(
    raises: bool, backend: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(**kwargs: object) -> RequestTokenEstimate:
        if raises:
            raise RuntimeError("tokenizer failed")
        return estimate_tokens_and_unpriced_media(**kwargs)  # pyright: ignore[reportArgumentType]  # forwarded as the host passed them

    # An image's tokens are priced by the Python estimator the native's media host call runs.
    monkeypatch.setattr("litellm.proxy.hooks.parallel_request_limiter_v3.estimate_tokens_and_unpriced_media", failing)
    auth: Final = _auth(rpm_limit=2, tpm_limit=4000)
    observed: Final = await _differential(
        [Request(auth, {**_IMAGE_CHAT, "max_tokens": 30}) for _ in range(4)], [("api_key", _KEY)], backend
    )
    estimated: Final = _outcome(RuntimeError("tokenizer failed")) if raises else None
    assert observed[:2] == [estimated, estimated]
    assert observed[2:] == [observed[2], observed[2]]
    assert observed[2] is not None and observed[2][:2] == ("ProxyRateLimitError", 429), observed[2]  # pyright: ignore[reportIndexIssue]  # an outcome is the refusal tuple


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limits",
    (
        {"team_id": "t1", "team_metadata": {"model_rpm_limit": {"gpt-4o": "2"}}},
        {"team_id": "t1", "team_metadata": {"model_tpm_limit": {"gpt-4o": " 20 "}}},
        {"team_id": "t1", "team_metadata": {"model_rpm_limit": {"gpt-4o": "2.5"}}},
    ),
)
async def test_limits_stored_as_strings_are_enforced_like_python_int(
    limits: dict[str, object], backend: int | None
) -> None:
    observed: Final = await _differential(
        [Request(_auth(**limits), {**_CHAT, "max_tokens": 20}) for _ in range(3)],
        [("api_key", _KEY), ("model_per_team", "t1:gpt-4o")],
        backend,
    )
    assert any(outcome is not None for outcome in observed)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting", "refused"), (("yes", True), (True, True), (1, True), ("maybe", False), (None, False))
)
async def test_fail_closed_refuses_with_503_when_redis_is_down_like_python(
    setting: object, refused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"fail_closed_rate_limit_enforcement": setting})
    clock: Final = Clock()
    dead: Final = _free_port()
    request: Final = Request(_auth(rpm_limit=5, tpm_limit=4000), {**_CHAT, "max_tokens": 20})
    outcomes: Final = [await _run(side, 0, _admit, request) for side in (_side(clock, port=dead),)]
    _GOLDEN.agree(outcomes[0])
    assert (outcomes[0] is not None and outcomes[0][:2] == ("RateLimitUnverifiableError", 503)) == refused, outcomes


@pytest.mark.asyncio
async def test_fail_closed_refuses_in_a_request_batch_with_the_breaker_open_like_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"fail_closed_rate_limit_enforcement": True})
    clock: Final = Clock()
    request: Final = Request(_auth(rpm_limit=50, tpm_limit=100000), {**_CHAT, "max_tokens": 20})
    outcomes: Final[list[object]] = []
    for side in (_side(clock, port=_free_port()),):
        redis_cache = side.limiter.internal_usage_cache.dual_cache.redis_cache
        assert redis_cache is not None
        health = redis_cache._health  # pyright: ignore[reportPrivateUsage]  # the breaker every client on this Redis shares
        assert health is not None
        for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD):
            health.breaker.record_failure(False)
        assert health.breaker.state == "open"
        with request_redis_batch_scope():
            outcomes.append(await _run(side, 0, _admit, request))
    _GOLDEN.agree(outcomes[0])
    assert outcomes[0] is not None and outcomes[0][:2] == ("RateLimitUnverifiableError", 503), outcomes  # pyright: ignore[reportIndexIssue]  # an outcome is the refusal tuple


class _Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: Final[list[tuple[str, str]]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append((record.levelname, record.getMessage()))


async def _logged(handler: _Lines, step: Awaitable[object]) -> list[tuple[str, str]]:
    """The lines one step logs. A Rust record from a runtime task reaches Python's logging from a background
    queue, after the call that logged it has returned, so this waits for as many lines as were recorded."""
    recorded: Final = _GOLDEN.upcoming()
    assert isinstance(recorded, list)
    already: Final = len(handler.lines)
    await step
    for _ in range(500):
        if len(handler.lines) - already >= len(recorded):
            break
        await asyncio.sleep(0.01)
    return handler.lines[already:]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_closed", (False, True))
async def test_redis_failures_are_logged_like_python(fail_closed: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings", {"fail_closed_rate_limit_enforcement": fail_closed}
    )
    clock: Final = Clock()
    request: Final = Request(_auth(rpm_limit=5, tpm_limit=4000, max_parallel_requests=2), {**_CHAT, "max_tokens": 20})
    side: Final = _side(clock, port=_free_port())
    handler: Final = _Lines()
    verbose_proxy_logger.addHandler(handler)
    try:
        admitted: Final = await _logged(handler, _run(side, 0, _admit, request))
        _GOLDEN.agree(admitted)
        ended: Final = await _logged(handler, _run(side, 0, _end, request))
        _GOLDEN.agree(ended)
    finally:
        verbose_proxy_logger.removeHandler(handler)
    assert admitted != [] and ended != []


@pytest.mark.asyncio
@pytest.mark.parametrize("grouping", (True, "true", False))
async def test_forced_hash_tag_grouping_is_read_like_python(
    grouping: object, backend: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "force_redis_hash_tag_grouping", grouping)
    auth: Final = _auth(rpm_limit=3, tpm_limit=4000, user_id="u1", user_rpm_limit=2, team_id="t1", team_rpm_limit=4)
    observed: Final = await _differential(
        [Request(auth, {**_CHAT, "max_tokens": 20}) for _ in range(4)],
        [("api_key", _KEY), ("user", "u1"), ("team", "t1")],
        backend,
    )
    assert observed[3] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("token_rate_limit_type", ("input", "output", "total", "both"))
async def test_a_failed_call_charges_the_configured_token_type_like_python(
    token_rate_limit_type: str, backend: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"token_rate_limit_type": token_rate_limit_type})
    usage: Final = Usage(prompt_tokens=30, completion_tokens=20, total_tokens=50)
    observed: Final = await _differential(
        [
            Request(
                _auth(tpm_limit=120), {**_CHAT, "max_tokens": 5, "combined_usage_object": usage}, end="proxy_failure"
            )
            for _ in range(4)
        ],
        [("api_key", _KEY)],
        backend,
    )
    assert observed[0] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ("background_eval", "autorouter_compaction", None))
async def test_internal_calls_are_exempt_from_token_charges_like_python(
    origin: str | None, backend: int | None
) -> None:
    logged: Final = {"litellm_params": {"metadata": {"model_group": "gpt-4o", "internal_call_origin": origin}}}
    observed: Final = await _differential(
        [Request(_auth(tpm_limit=100), {**_CHAT, "max_tokens": 5}, logged=logged) for _ in range(5)],
        [("api_key", _KEY)],
        backend,
    )
    assert observed[0] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_offset", (timedelta(seconds=-1), timedelta(0), timedelta(seconds=1), None))
async def test_a_round_ended_before_the_slot_was_reused_keeps_the_slot_like_python(
    ended_offset: timedelta | None, backend: int | None
) -> None:
    clock: Final = _clock(backend)
    sides: Final = (_side(clock, port=backend),)
    auth: Final = _auth(max_parallel_requests=1, rpm_limit=10, tpm_limit=3000)
    outer: Final = Request(auth, {**_CHAT, "max_tokens": 20}, ended_offset=ended_offset)
    tool: Final = Request(auth, _CHAT, call_type="call_mcp_tool", nested=True)
    later: Final = Request(auth, {**_CHAT, "max_tokens": 20})
    scopes: Final = [("api_key", _KEY)]
    for side in sides:
        context = contextvars.copy_context()
        side.contexts[0] = context
        side.contexts[1] = context
    admitted: Final = [await _run(side, 0, _admit, outer) for side in sides]
    _GOLDEN.agree(admitted[0])
    assert admitted[0] is None
    clock.advance(2)
    reused: Final = [await _run(side, 1, _admit, tool) for side in sides]
    _GOLDEN.agree(reused[0])
    ended: Final = [await _run(side, 0, _end, outer) for side in sides]
    _GOLDEN.agree(ended[0])
    _GOLDEN.agree(_snapshot(sides[0], scopes))
    probed: Final = [await _run(side, 2, _admit, later) for side in sides]
    _GOLDEN.agree(probed[0])
    _GOLDEN.agree(_snapshot(sides[0], scopes))


@pytest.mark.asyncio
@pytest.mark.parametrize("call_id", (7, 2.5, ["call-0"], {"id": "call-0"}, b"call-0"))
async def test_a_call_id_that_is_not_a_string_is_no_call_id_like_python(call_id: object, backend: int | None) -> None:
    auth: Final = _auth(rpm_limit=5, tpm_limit=4000, max_parallel_requests=2)
    observed: Final = await _differential(
        [Request(auth, {**_CHAT, "max_tokens": 30}, call_id=call_id) for _ in range(3)],
        [("api_key", _KEY)],
        backend,
    )
    assert observed == [None, None, None]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limits",
    (
        {"metadata": {"model_tpm_limit": "gpt-4o"}},
        {"metadata": {"model_rpm_limit": [5]}},
        {"metadata": {"model_rpm_limit": 5}},
        {"team_id": "t1", "team_metadata": {"model_tpm_limit": ""}},
        {"team_id": "t1", "team_metadata": {"model_rpm_limit": 2.5}},
        {"org_id": "o1", "organization_metadata": {"model_rpm_limit": True}},
        {"project_id": "p1", "project_metadata": {"model_tpm_limit": "x"}},
        {"project_id": "p1", "project_metadata": {"model_itpm_limit": [1]}},
        {"metadata": {"model_tpm_limit": ""}, "team_id": "t1", "team_metadata": {"model_tpm_limit": {"gpt-4o": 50}}},
    ),
)
async def test_a_limit_map_that_is_not_a_dict_raises_like_python(
    limits: dict[str, object], backend: int | None
) -> None:
    clock: Final = _clock(backend)
    request: Final = Request(_auth(rpm_limit=5, **limits), {**_CHAT, "max_tokens": 20})
    sides: Final = (_side(clock, port=backend),)
    refusals: Final[list[tuple[str, str] | None]] = []
    for side in sides:
        context = contextvars.copy_context()
        side.contexts[0] = context
        outcome = await _run(side, 0, _admit, request)
        refusals.append(None if outcome is None else (str(outcome[0]), str(context.get(_ADMIT_ERROR, ""))))
    _GOLDEN.agree(refusals[0])
    _GOLDEN.agree(_snapshot(sides[0], [("api_key", _KEY)]))


class _Opaque:
    def __repr__(self) -> str:
        return "opaque"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rpm_limit",
    (
        Decimal("2.5"),
        Decimal(3),
        Decimal("25E-1"),
        Decimal("0.3E+1"),
        Decimal("-0.5"),
        Fraction(5, 2),
        Fraction(-7, 2),
        Decimal("NaN"),
        Decimal("-Infinity"),
        ("2",),
        _Opaque(),
    ),
    ids=repr,
)
async def test_a_limit_that_is_not_a_builtin_number_is_converted_like_python(
    rpm_limit: object, backend: int | None
) -> None:
    clock: Final = _clock(backend)
    auth: Final = _auth(tpm_limit=3000)
    object.__setattr__(auth, "rpm_limit", rpm_limit)
    request: Final = Request(auth, {**_CHAT, "max_tokens": 20})
    sides: Final = (_side(clock, port=backend),)
    refusals: Final[list[list[tuple[str, str] | None]]] = []
    for side in sides:
        outcomes: list[tuple[str, str] | None] = []
        for index in range(4):
            context = contextvars.copy_context()
            side.contexts[index] = context
            outcome = await _run(side, index, _admit, request)
            outcomes.append(None if outcome is None else (str(outcome[:3]), str(context.get(_ADMIT_ERROR, ""))))
        refusals.append(outcomes)
    _GOLDEN.agree(refusals[0])
    _GOLDEN.agree(_snapshot(sides[0], [("api_key", _KEY)]))


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_id", (["a1"], {"a": 1}, ("a1",)))
async def test_an_agent_id_python_cannot_hash_raises_like_python(agent_id: object, backend: int | None) -> None:
    auth: Final = _auth(rpm_limit=5)
    auth.agent_id = agent_id  # pyright: ignore[reportAttributeAccessIssue]  # a caller stored a value the field's type does not allow
    observed: Final = await _differential(
        [Request(auth, {**_CHAT, "max_tokens": 20}) for _ in range(2)], [("api_key", _KEY)], backend
    )
    raised: Final = [None if outcome is None else outcome[0] for outcome in observed]  # pyright: ignore[reportIndexIssue]  # an outcome is the refusal tuple
    assert raised == ([None, None] if isinstance(agent_id, tuple) else ["TypeError", "TypeError"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "body"),
    (
        ("acompletion", {**_CHAT, "max_tokens": 2**63}),
        ("acompletion", {**_CHAT, "max_completion_tokens": 1e30}),
        ("acompletion", {**_CHAT, "max_tokens": "-1e300"}),
        ("aresponses", {"model": "gpt-4o", "input": "hi", "max_output_tokens": 10**40}),
        ("agenerate_content", {"model": "gpt-4o", "contents": [], "config": {"maxOutputTokens": 2**64}}),
    ),
)
async def test_an_explicit_output_cap_beyond_i64_is_explicit_like_python(
    call_type: str, body: Mapping[str, object], backend: int | None
) -> None:
    observed: Final = await _differential(
        [Request(_auth(rpm_limit=10, tpm_limit=100_000), body, call_type=call_type, end="failure") for _ in range(2)],
        [("api_key", _KEY)],
        backend,
    )
    assert observed[0] == observed[1]


_ESTIMATE_MESSAGES: Final[tuple[object, ...]] = (
    [{"role": "user", "content": "hello there"}],
    [{"role": "user", "content": "héllo wörld ✓ 𝔘𝔫𝔦𝔠𝔬𝔡𝔢 😀😀"}],
    [{"role": "user", "content": ""}, {"role": "assistant", "content": None}],
    [{"role": "user", "content": [{"type": "text", "text": "abc"}, {"type": "text", "text": ""}]}],
    [{"role": "user", "content": [{"type": "text", "text": 5}]}],
    [{"role": "user", "content": ["plain"]}],
    [{"role": "user", "content": 42}],
    [{"role": "user", "content": {"text": "x"}}],
    ["not a message"],
    [None],
    [],
    "messages as text",
    [
        {
            "role": "tool",
            "content": "r",
            "search_results": [
                {"source": "s", "title": "t", "content": [{"text": "c"}, "x"], "citations": {"a": [1, 2.5, None, "é"]}}
            ],
        }
    ],
    [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
                {"type": "text", "text": "look"},
            ],
        }
    ],
    [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}],
    [{"role": "user", "content": "x" * 10_000}],
)
_ESTIMATE_INPUTS: Final[tuple[object, ...]] = (
    "short",
    "",
    "\x00\x7f\x85\xa0​\U000e0001 'q' \"d\" \\",
    ["a", "bb", 3, 2.5, 1e16, 1e-05, -0.0, True, None, [1, [2]], {"k": "v", "e": "é"}, "it's", '"both\' "'],
    [1, 2, 3],
    [[1, 2], [3]],
    [{"type": "message", "role": "user", "content": "hi"}, {"type": "function_call_output", "output": "ok"}],
    [{"type": "compaction", "encrypted_content": "x"}, {"role": "user", "content": "after"}],
    [
        {"type": "web_search_call", "id": "ws_gsearch_resp_1_0123abcd", "status": "completed"},
        {"type": "web_search_call", "id": "ws_67f0a1b2", "status": "completed"},
        {"role": "user", "content": "q"},
    ],
    [
        {"type": "web_search_call", "id": "ws_gsearch_resp_1_0123abcd", "cache_control": {"type": "ephemeral"}},
        {"type": "web_search_call", "id": "ws_gsearch_resp_1_4567cdef", "provider_specific_fields": {"k": "v"}},
        {"role": "user", "content": "q"},
    ],
    [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "persimmon " * 200},
        {"type": "web_search_call", "id": "ws_gsearch_resp_1_0123abcd", "status": "completed"},
        {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
        {"type": "compaction", "encrypted_content": '{"type": "compaction", "content": "summary"}'},
        {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        {"role": "user", "content": "next"},
    ],
    [{"type": "input_image", "image_url": "https://x/y.png"}],
    ["data:image/png;base64,AAAA"],
    {"a": 1},
    7,
    None,
    [float("nan"), float("inf"), 10**30, -(10**25)],
    ["\ud800"],
)
_ESTIMATE_CAPS: Final[tuple[Mapping[str, object], ...]] = (
    {},
    {"max_tokens": 0},
    {"max_tokens": 30, "max_completion_tokens": "45"},
    {"max_tokens": " 1_000 "},
    {"max_tokens": "1e3", "n": 3},
    {"max_tokens": "١٢"},
    {"max_tokens": True, "n": "2"},
    {"max_tokens": 2.9, "best_of": 4.7},
    {"max_tokens": float("inf"), "n": float("nan")},
    {"max_tokens": [5], "n": [2]},
    {"max_tokens": 10**30, "n": 10**20},
    {"max_tokens": "nan", "n": " 3_0 "},
    {"max_output_tokens": 7},
    {"max_tokens": -5, "n": -3},
    {"n": 0, "best_of": None},
    {"n": "2.5"},
)
_GENAI_CONTENTS: Final[tuple[Mapping[str, object], ...]] = (
    {"contents": [{"parts": [{"text": "hello"}]}]},
    {"contents": {"role": "user", "parts": {"text": "single"}}},
    {"contents": [{"role": "model", "parts": [{"text": "a"}, {"text": "b"}]}, {"parts": ["raw", {"text": 1}]}]},
    {"contents": [{"role": "user", "parts": [{"functionResponse": {"name": "f", "response": {"x": "é", "n": 1.5}}}]}]},
    {"contents": [{"role": "user", "parts": [{"function_response": {"name": 1}}, {"functionResponse": {}}]}]},
    {"contents": [{"role": "model", "parts": [{"functionCall": {"name": "f", "args": {"a": 1}}}]}]},
    {"contents": [{"parts": [{"inline_data": {"data": "AAAA", "mime_type": "image/png"}}]}]},
    {"contents": [{"parts": [{"file_data": {"file_uri": "gs://b/f.pdf", "mime_type": "application/pdf"}}]}]},
    {"contents": [{"role": 5, "parts": [{"text": "ignored"}]}, "not a content"]},
    {"contents": [], "systemInstruction": {"parts": [{"text": "be brief"}]}},
    {"contents": [], "system_instruction": {"parts": [{"text": ["x"]}]}},
    {"contents": [], "systemInstruction": "plain"},
    {"contents": [], "systemInstruction": {"parts": "text"}},
    {"contents": [], "systemInstruction": {"parts": ["contains text"]}},
    {"contents": [{"parts": [{"text": "q"}]}], "config": {"maxOutputTokens": 9, "candidateCount": 3}},
    {"contents": [{"parts": [{"text": "q"}]}], "generationConfig": {"max_output_tokens": "12", "candidate_count": 2}},
    {"contents": [{"parts": [{"text": "q"}]}], "config": None, "generationConfig": {"maxOutputTokens": 9}},
    {
        "contents": [{"parts": [{"text": "q"}]}],
        "config": {"responseMimeType": "application/json", "responseSchema": {"type": "OBJECT"}},
    },
    {"contents": [{"parts": [{"text": "q"}]}], "tools": [{"functionDeclarations": [{"name": "f"}]}]},
    {
        "contents": [{"parts": [{"text": "q"}]}],
        "tools": [{"other": 1}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
    },
    {"contents": [{"parts": [{"text": "q"}]}], "toolConfig": {"functionCallingConfig": {"mode": ["ANY"]}}},
    {"contents": [{"parts": [{"text": "q"}]}], "tool_config": "auto"},
    {"contents": "not contents"},
)


def _estimate_corpus() -> list[tuple[str, dict[str, object]]]:
    cases: Final[list[tuple[str, dict[str, object]]]] = []
    for call_type in ("acompletion", "completion", "", "some_other"):
        cases.extend((call_type, {"model": "gpt-4o", "messages": messages}) for messages in _ESTIMATE_MESSAGES)
        cases.extend((call_type, {"model": "gpt-4o", "messages": [], "prompt": prompt}) for prompt in _ESTIMATE_INPUTS)
        cases.extend((call_type, {"model": "gpt-4o", "input": value}) for value in _ESTIMATE_INPUTS)
        cases.extend((call_type, {"model": "gpt-4o", **_CHAT, **caps}) for caps in _ESTIMATE_CAPS)
    for call_type in ("aresponses", "responses", "aembedding", "embedding"):
        cases.extend((call_type, {"model": "m", "input": value}) for value in _ESTIMATE_INPUTS)
        cases.extend((call_type, {"model": "m", "input": "hi", **caps}) for caps in _ESTIMATE_CAPS)
        cases.append((call_type, {"model": "m"}))
    for call_type in ("atext_completion", "text_completion"):
        cases.extend((call_type, {"model": "m", "prompt": value}) for value in _ESTIMATE_INPUTS)
        cases.extend((call_type, {"model": "m", "prompt": "hi", **caps}) for caps in _ESTIMATE_CAPS)
    for call_type in ("extraction", "aextraction"):
        cases.append((call_type, {"model": "m", "state": "é state", "fields": {"a": [1, 2.5, " ", None, True]}}))
        cases.append((call_type, {"model": "m", "state": 3, "fields": [float("nan"), 10**30, "😀"]}))
        cases.append((call_type, {"model": "m"}))
    for call_type in ("agenerate_content", "generate_content_stream"):
        cases.extend((call_type, {"model": "gemini", **contents}) for contents in _GENAI_CONTENTS)
        cases.extend((call_type, {"model": "gemini", **_GENAI_CONTENTS[0], **caps}) for caps in _ESTIMATE_CAPS)
    cases.extend((call_type, {"model": "m", "query": "q", "documents": ["d"]}) for call_type in ("arerank", "rerank"))
    cases.append(("acompletion", {"model": "m", "messages": [{"role": "user", "content": "x"}], "extra": (1,)}))
    return cases


def _python_estimate(call: Callable[[], object]) -> object:
    try:
        return call()
    except Exception as error:  # noqa: BLE001  # a Python raise must leave the estimate to Python
        return type(error)


@pytest.mark.parametrize("include_media", (True, False))
@pytest.mark.parametrize("min_limit", (None, 1, 100, 1_000_000))
@pytest.mark.parametrize("configured", (None, 0, 60))
def test_the_token_estimate_is_computed_in_rust_like_python(
    include_media: bool, min_limit: int | None, configured: int | None
) -> None:
    side: Final = _side(Clock())
    assert side.native is not None
    bridge: Final = side.native.bridge
    answered: Final[list[str]] = []
    for call_type, body in _estimate_corpus():
        native = bridge.estimate_input_and_output_tokens(
            copy.deepcopy(body), call_type, min_limit, configured, include_media
        )
        if native is None:
            continue
        reference = _python_estimate(
            functools.partial(
                estimate_input_and_output_tokens,
                data=copy.deepcopy(body),
                min_configured_tpm_limit=min_limit,
                call_type=call_type,
                configured_output_tokens=configured,
                include_media=include_media,
            )
        )
        assert native == reference, (call_type, body)
        answered.append(call_type)
        if include_media:
            total = _python_estimate(
                functools.partial(
                    estimate_tokens_for_request,
                    data=copy.deepcopy(body),
                    min_configured_tpm_limit=min_limit,
                    call_type=call_type,
                    configured_output_tokens=configured,
                )
            )
            assert bridge.estimate_tokens_for_request(copy.deepcopy(body), call_type, min_limit, configured) == total
    assert len(answered) > len(_estimate_corpus()) * 3 // 4
    assert set(answered) >= {
        "acompletion",
        "",
        "aresponses",
        "aembedding",
        "atext_completion",
        "aextraction",
        "agenerate_content",
    }


async def _admitted(side: Side, requests: Sequence[Request]) -> list[object]:
    return [await _run(side, index, _admit, request) for index, request in enumerate(requests)]


@pytest.mark.asyncio
async def test_a_key_member_the_limiter_reads_is_re_raised_with_its_own_error() -> None:
    auth: Final = _auth(tpm_limit=3000)
    object.__setattr__(auth, "rpm_limit", _Unprintable())
    side: Final = _side(Clock())
    side.contexts[0] = contextvars.copy_context()
    outcomes: Final = await _admitted(side, [Request(auth, {**_CHAT, "max_tokens": 20})])
    assert outcomes[0] is not None and outcomes[0][0] == "ValueError"  # pyright: ignore[reportIndexIssue]  # an outcome is the refusal tuple
    assert side.contexts[0].get(_ADMIT_ERROR) == "this value has no truth"
    assert side.limiter.rate_limits.local((RateLimitScope("api_key", _KEY).counter("requests"),)) == (None,)


@pytest.mark.asyncio
async def test_a_key_member_the_limiter_never_reads_is_tolerated_and_limits_still_apply() -> None:
    auth: Final = _auth(rpm_limit=1)
    object.__setattr__(auth, "key_alias", _Unprintable())
    outcomes: Final = await _admitted(_side(Clock()), [Request(auth, _CHAT, held=True)] * 2)
    assert outcomes[0] is None
    assert outcomes[1] is not None and outcomes[1][:2] == ("ProxyRateLimitError", 429)  # pyright: ignore[reportIndexIssue]  # an outcome is the refusal tuple


@pytest.mark.asyncio
async def test_a_nested_mcp_call_without_a_call_id_reuses_the_outer_requests_slot() -> None:
    side: Final = _side(Clock())
    auth: Final = _auth(max_parallel_requests=1, rpm_limit=10, tpm_limit=3000)
    outer: Final = Request(auth, {**_CHAT, "max_tokens": 20})
    tool: Final = Request(auth, _CHAT, call_type=CallTypes.call_mcp_tool.value, nested=True, call_id=_NO_CALL_ID)
    other: Final = Request(auth, {**_CHAT, "max_tokens": 20})
    context: Final = contextvars.copy_context()
    side.contexts.update({0: context, 1: context})

    def in_flight() -> int:
        gauge = side.limiter.rate_limits.local((RateLimitScope("api_key", _KEY).gauge,))[0]
        if isinstance(gauge, dict):
            now = current_time(side.limiter).timestamp()
            return sum(1 for ts in gauge.values() if ts >= now - PARALLEL_REQUEST_SLOT_TTL_SECONDS)
        return 0 if gauge is None else max(0, int(gauge))

    assert await _run(side, 0, _admit, outer) is None
    assert await _run(side, 1, _admit, tool) is None
    assert "litellm_call_id" not in side.datas[1]
    assert in_flight() == 1
    stash: Final = context.run(get_request_stash)
    assert stash is not None and stash.native_state is not None
    assert side.native is not None and side.native.bridge.holds_parallel_slot(stash.native_state)
    refused: Final = await _run(side, 2, _admit, other)
    assert refused is not None and refused[:2] == ("ProxyRateLimitError", 429)  # pyright: ignore[reportIndexIssue]  # an outcome is the refusal tuple
    await _run(side, 0, _end, outer)
    assert in_flight() == 0


class _FailingStart:
    """The native bridge with its pre-call raising, as a failing Rust callback does."""

    def __init__(self, bridge: object) -> None:
        self._bridge: Final = bridge

    def __getattr__(self, name: str) -> object:
        return getattr(self._bridge, name)

    def start(self, *_: object, **__: object) -> object:
        raise RuntimeError("the native pre-call failed")


@pytest.mark.asyncio
async def test_a_rust_callback_exception_decides_the_pre_call_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    proxy_logging._add_proxy_hooks()  # pyright: ignore[reportPrivateUsage]  # the startup registration under test
    native: Final = next(
        callback for callback in litellm.callbacks if isinstance(callback, ParallelRequestLimiterNativeLogger)
    )
    monkeypatch.setattr(native, "bridge", _FailingStart(native.bridge))
    with pytest.raises(RuntimeError, match="the native pre-call failed"):
        await asyncio.create_task(
            proxy_logging.pre_call_hook(_auth(rpm_limit=5), {**_CHAT, "litellm_call_id": "call-f"}, "acompletion"),
            context=contextvars.copy_context(),
        )


@pytest.mark.parametrize("hook", (Hook.pre_call, Hook.post_call_failure))
def test_a_rust_callback_exception_is_treated_like_a_python_one(hook: Hook) -> None:
    from litellm.integrations.custom_logger_v2.dispatcher import (
        _decides,  # pyright: ignore[reportPrivateUsage]  # the dispatcher's decision under test
    )

    side: Final = _side(Clock())

    def entry(logger: object) -> object:
        return SimpleNamespace(subscription=SimpleNamespace(legacy=False), manifest=SimpleNamespace(logger=logger))

    assert _decides(hook, entry(side.native), RuntimeError("rust failed")) == (hook is Hook.pre_call)  # pyright: ignore[reportArgumentType]  # only the subscription and logger are read
    assert _decides(hook, entry(SimpleNamespace()), RuntimeError("python failed")) == (hook is Hook.pre_call)  # pyright: ignore[reportArgumentType]  # only the subscription and logger are read


@pytest.mark.asyncio
async def test_the_body_free_check_refuses_a_key_over_its_rpm_through_the_scoped_builder() -> None:
    side: Final = _side(Clock())
    auth: Final = _auth(rpm_limit=1)
    await raise_if_over_limit_before_body(side.limiter, auth)
    assert await _admitted(side, [Request(auth, _CHAT)]) == [None]
    with pytest.raises(ProxyRateLimitError) as refused:
        await raise_if_over_limit_before_body(side.limiter, auth)
    assert refused.value.status_code == 429
    assert side.limiter.rate_limits.local((RateLimitScope("api_key", _KEY).counter("requests"),)) == (1,)
