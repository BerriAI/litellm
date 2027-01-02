"""
Unit Tests for the max parallel request limiter v1 for the proxy
"""

import asyncio
import contextlib
import itertools
import json
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator, Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx
from fastapi import HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from starlette.types import Message

import litellm
from litellm import Router
from litellm.caching.caching import Cache, DualCache, LiteLLMCacheType
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.constants import (
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    MANAGED_BACKGROUND_RESPONSE_METADATA_KEY,
    REALTIME_SESSION_SLOT_RELEASED_KEY,
    USAGE_ONLY_SETTLEMENT_KEY,
)
from litellm.exceptions import RateLimitType
from litellm.integrations.custom_guardrail import CustomGuardrail, ModifyResponseException
from litellm.integrations.custom_logger import CustomLogger
from litellm.interactions.background_cost_polling import rebuild_logging_obj
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.anthropic.messages.native.handler import anthropic_messages as python_anthropic_messages
from litellm.proxy import proxy_server
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.anthropic_endpoints.endpoints import anthropic_response
from litellm.proxy.common_request_processing import release_pre_call_hold
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.hooks.parallel_request_limiter import (
    SLOT_RELEASED_BEFORE_LOGGING,
    PROXY_MaxParallelRequestsHandler,
)
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.proxy.proxy_server import chat_completion
from litellm.proxy.response_api_endpoints.endpoints import responses_api
from litellm.proxy.utils import InternalUsageCache, ProxyLogging, hash_token
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.utils import (
    BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN,
    CallTypes,
    EmbeddingResponse,
    ModelResponse,
    TextCompletionResponse,
    Usage,
)
from litellm.utils import Rules, function_setup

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


KEY_RPM_LIMIT: Final = 2


def _without_a_key(user_id: str, rpm_limit: int | None, **sign_in: object) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_id=user_id, rpm_limit=rpm_limit).model_copy(update=sign_in)


def _session_or_key(api_key: str, rpm_limit: int | None, **session: object) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key=api_key, user_id="alice", rpm_limit=rpm_limit, **session)


def _callers(rpm_limit: int | None) -> Mapping[str, UserAPIKeyAuth]:
    return {
        "jwt": _without_a_key("alice", rpm_limit, jwt_claims={"sub": "alice"}),
        "custom_auth": _without_a_key("alice", rpm_limit, authenticated_by_custom_auth=True),
        "trusted_header": _without_a_key("alice", rpm_limit, via_trusted_header=True),
        "lite_login": _session_or_key(
            "cli-session-Qm7xJ2kP9sLw4vT1nR8yAa", rpm_limit, key_alias="cli-session-alice", is_session_token=True
        ),
        "virtual_key": _session_or_key(hash_token("sk-limited"), rpm_limit),
    }


def _logged_metadata(caller: UserAPIKeyAuth) -> dict[str, object]:
    return LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data={"metadata": {}}, user_api_key_dict=caller, _metadata_variable_name="metadata"
    )["metadata"]


async def _is_admitted(handler: PROXY_MaxParallelRequestsHandler, caller: UserAPIKeyAuth, model: str) -> bool:
    metadata: Final = _logged_metadata(caller)
    try:
        await handler.async_pre_call_hook(
            user_api_key_dict=caller,
            cache=DualCache(),
            data={"model": model, "messages": [], "metadata": metadata},
            call_type="completion",
        )
    except ProxyRateLimitError:
        return False
    await handler.async_log_success_event(
        kwargs={"litellm_params": {"metadata": {**metadata, "model_group": model}}},
        response_obj=Usage(prompt_tokens=20, completion_tokens=30, total_tokens=50),
        start_time=FROZEN_INSTANT,
        end_time=FROZEN_INSTANT,
    )
    return True


@pytest.mark.parametrize("limited_by", ["the_callers_own_limit", "the_models_default_key_limit"])
@pytest.mark.parametrize(
    ("sign_in", "admitted"),
    [
        ("jwt", [True, True, True]),
        ("custom_auth", [True, True, True]),
        ("trusted_header", [True, True, True]),
        ("lite_login", [True, True, False]),
        ("virtual_key", [True, True, False]),
    ],
)
@pytest.mark.asyncio
async def test_a_session_key_adds_no_per_key_limit_to_a_caller_without_a_key(
    monkeypatch: pytest.MonkeyPatch, sign_in: str, admitted: list[bool], limited_by: str
) -> None:
    model: Final = "a-model-with-a-default-key-limit"
    default_limit: Final = (
        {"default_api_key_rpm_limit": KEY_RPM_LIMIT} if limited_by == "the_models_default_key_limit" else {}
    )
    router: Final = Router(
        model_list=[{"model_name": model, "litellm_params": {"model": f"openai/{SOCKET_MODEL}", **default_limit}}]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    caller: Final = _callers(KEY_RPM_LIMIT if limited_by == "the_callers_own_limit" else None)[sign_in]

    assert [await _is_admitted(handler, caller, model) for _ in range(3)] == admitted

    await handler.async_log_failure_event(
        kwargs={
            "litellm_params": {"metadata": _logged_metadata(caller)},
            "exception": Exception("upstream boom"),
        },
        response_obj=None,
        start_time=FROZEN_INSTANT,
        end_time=FROZEN_INSTANT,
    )
    response: Final = ModelResponse()
    await handler.async_post_call_success_hook(data={}, user_api_key_dict=caller, response=response)
    reported: Final = response._hidden_params.get("additional_headers", {}).get("x-ratelimit-limit-requests")
    assert reported == (KEY_RPM_LIMIT if limited_by == "the_callers_own_limit" and not all(admitted) else None)
    assert [
        await handler.internal_usage_cache.async_get_cache(key=_minute_bucket(counted), litellm_parent_otel_span=None)
        for counted in ("jwt-session-alice", f"jwt-session-alice::{model}")
    ] == [None, None]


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
async def test_a_realtime_slot_freed_at_hang_up_stays_free_for_the_reconnect_when_the_session_logs_its_usage():
    api_key: Final = hash_token("sk-realtime-hang-up")
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    auth: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1)

    async def admit() -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth, cache=DualCache(), data={"model": "gpt-realtime"}, call_type="_arealtime"
        )

    await admit()
    await handler.release_realtime_session_slot(auth)
    await admit()
    await handler.async_log_success_event(
        kwargs={
            "call_type": CallTypes.arealtime.value,
            "litellm_params": {"metadata": {"user_api_key": api_key, "user_api_key_model_max_budget": {}}},
            REALTIME_SESSION_SLOT_RELEASED_KEY: True,
        },
        response_obj=ModelResponse(usage=Usage(prompt_tokens=133, completion_tokens=49, total_tokens=182)),
        start_time=FROZEN_INSTANT,
        end_time=FROZEN_INSTANT,
    )

    minute: Final = await handler.internal_usage_cache.async_get_cache(
        key=_minute_bucket(api_key), litellm_parent_otel_span=None
    )
    assert (minute["current_requests"], minute["current_tpm"]) == (1, 182), minute
    with pytest.raises(ProxyRateLimitError):
        await admit()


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


async def _refusal(handler: PROXY_MaxParallelRequestsHandler, caller: UserAPIKeyAuth, model: str) -> str | None:
    try:
        await handler.async_pre_call_hook(
            user_api_key_dict=caller, cache=DualCache(), data={"model": model}, call_type="completion"
        )
    except ProxyRateLimitError as refused:
        return refused.descriptor_key
    return None


@pytest.mark.parametrize("zeroed_limit", ["model_rpm_limit", "model_tpm_limit"])
@pytest.mark.asyncio
async def test_a_key_whose_model_limit_is_zero_is_refused_on_that_model_and_admitted_on_the_others(zeroed_limit: str):
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    caller: Final = UserAPIKeyAuth(
        api_key=hash_token(f"sk-zero-{zeroed_limit}"), metadata={zeroed_limit: {SOCKET_MODEL: 0}}
    )

    assert {model: await _refusal(handler, caller, model) for model in (SOCKET_MODEL, "gpt-4o-mini")} == {
        SOCKET_MODEL: "model_per_key",
        "gpt-4o-mini": None,
    }


@pytest.mark.asyncio
async def test_a_socket_turn_is_refused_when_the_keys_model_tpm_limit_is_zero():
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    socket_key: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-zero-model-tpm-socket"), metadata={"model_tpm_limit": {SOCKET_MODEL: 0}}
    )

    with pytest.raises(ProxyRateLimitError) as refusal:
        await handler.enforce_token_limits_for_frame(user_api_key_dict=socket_key, requested_model=SOCKET_MODEL)

    assert (refusal.value.descriptor_key, refusal.value.rate_limit_type) == ("model_per_key", "tokens")


GLOBAL_PARALLEL_REQUEST_CAP: Final = 2
MESSAGES_MODEL: Final = "anthropic/claude-sonnet-5-6"
OPENAI_MODEL: Final = "openai/gpt-6.3-astra"
MODERATION_MODEL: Final = "openai/omni-moderation-latest"
GLOBALLY_CAPPED_CALLER: Final = UserAPIKeyAuth(api_key=hash_token("sk-global-cap"))
ONE_REQUEST_A_MINUTE_CALLER: Final = UserAPIKeyAuth(api_key=hash_token("sk-one-request-a-minute"), rpm_limit=1)
GLOBALLY_CAPPED_CALL_TYPES: Final = (
    CallTypes.anthropic_messages.value,
    CallTypes.aresponses.value,
    CallTypes.acompletion.value,
)
_PROXY_ROUTES: Final = MappingProxyType(
    {
        CallTypes.anthropic_messages.value: "/v1/messages",
        CallTypes.aresponses.value: "/v1/responses",
        CallTypes.acompletion.value: "/v1/chat/completions",
    }
)
_PROVIDER_MODELS: Final = MappingProxyType(
    {
        CallTypes.anthropic_messages.value: MESSAGES_MODEL,
        CallTypes.aresponses.value: OPENAI_MODEL,
        CallTypes.acompletion.value: OPENAI_MODEL,
    }
)
_PROVIDER_ROUTES: Final = MappingProxyType(
    {
        CallTypes.anthropic_messages.value: "https://api.anthropic.com/v1/messages",
        CallTypes.aresponses.value: "https://api.openai.com/v1/responses",
        CallTypes.acompletion.value: "https://api.openai.com/v1/chat/completions",
    }
)
_RESPONSES_ANSWER: Final = MappingProxyType(
    {
        "id": "resp_global_slot",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-6.3-astra",
        "output": [
            {
                "type": "message",
                "id": "msg_global_slot",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
    }
)
_PROVIDER_ANSWERS: Final = MappingProxyType(
    {
        CallTypes.anthropic_messages.value: {
            "id": "msg_global_slot",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-6",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 3, "output_tokens": 1},
        },
        CallTypes.aresponses.value: dict(_RESPONSES_ANSWER),
        CallTypes.acompletion.value: {
            "id": "chatcmpl_global_slot",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-6.3-astra",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        },
    }
)
_PROVIDER_REJECTION: Final = MappingProxyType(
    {"error": {"message": "rejected by the provider", "type": "invalid_request_error"}}
)
_PROVIDER_OUTAGE: Final = MappingProxyType({"error": {"message": "the provider is down", "type": "server_error"}})


def _sse_event(name: str | None, data: Mapping[str, object] | str) -> str:
    event_line: Final = "" if name is None else f"event: {name}\n"
    payload: Final = data if isinstance(data, str) else json.dumps(data)
    return f"{event_line}data: {payload}\n\n"


def _sse(*events: tuple[str | None, Mapping[str, object] | str]) -> str:
    return "".join(_sse_event(name, data) for name, data in events)


_CHAT_CHUNK: Final = MappingProxyType(
    {"id": "chatcmpl_global_slot", "object": "chat.completion.chunk", "created": 1, "model": "gpt-6.3-astra"}
)
_PROVIDER_STREAMS: Final = MappingProxyType(
    {
        CallTypes.anthropic_messages.value: _sse(
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_global_slot",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-5-6",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 3, "output_tokens": 0},
                    },
                },
            ),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 1},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ),
        CallTypes.aresponses.value: _sse(
            (
                "response.created",
                {
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": {**_RESPONSES_ANSWER, "status": "in_progress", "output": [], "usage": None},
                },
            ),
            (
                "response.completed",
                {"type": "response.completed", "sequence_number": 1, "response": dict(_RESPONSES_ANSWER)},
            ),
        ),
        CallTypes.acompletion.value: _sse(
            (
                None,
                {
                    **_CHAT_CHUNK,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": None}],
                },
            ),
            (None, {**_CHAT_CHUNK, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
            (None, "[DONE]"),
        ),
    }
)


def _proxy_stamped(
    bucket: str, *, caller: UserAPIKeyAuth = GLOBALLY_CAPPED_CALLER, global_cap: int = GLOBAL_PARALLEL_REQUEST_CAP
) -> dict[str, object]:
    stamped: Final = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data={bucket: {}}, user_api_key_dict=caller, _metadata_variable_name=bucket
    )[bucket]
    return {**stamped, "global_max_parallel_requests": global_cap}


def _request_body(call_type: str, *, caller: UserAPIKeyAuth, global_cap: int, stream: bool) -> dict[str, object]:
    call: Final = {
        "model": _PROVIDER_MODELS[call_type],
        "litellm_call_id": str(uuid.uuid4()),
        **({"stream": True} if stream else {}),
    }
    match call_type:
        case CallTypes.anthropic_messages.value:
            return {
                **call,
                "messages": [{"role": "user", "content": "hold a global slot"}],
                "max_tokens": 16,
                "metadata": {"user_id": "claude-code-user"},
                "litellm_metadata": _proxy_stamped("litellm_metadata", caller=caller, global_cap=global_cap),
            }
        case CallTypes.aresponses.value:
            return {
                **call,
                "input": "hold a global slot",
                "metadata": {"order": "o-1"},
                "litellm_metadata": _proxy_stamped("litellm_metadata", caller=caller, global_cap=global_cap),
            }
        case _:
            return {
                **call,
                "messages": [{"role": "user", "content": "hold a global slot"}],
                "metadata": _proxy_stamped("metadata", caller=caller, global_cap=global_cap),
            }


def _proxy_request(
    call_type: str,
    *,
    caller: UserAPIKeyAuth = GLOBALLY_CAPPED_CALLER,
    global_cap: int = GLOBAL_PARALLEL_REQUEST_CAP,
    stream: bool = False,
) -> dict[str, object]:
    logging_obj, request = function_setup(
        original_function=call_type,
        rules_obj=Rules(),
        start_time=FROZEN_INSTANT,
        **_request_body(call_type, caller=caller, global_cap=global_cap, stream=stream),
    )
    return {**request, "litellm_logging_obj": logging_obj}


def _logging_of(request: Mapping[str, object]) -> Logging:
    logging_obj: Final = request["litellm_logging_obj"]
    assert isinstance(logging_obj, Logging)
    return logging_obj


async def _finish(call_type: str, request: Mapping[str, object]) -> object:
    sent: Final = {**request, "api_key": "test-key", "caching": True}
    match call_type:
        case CallTypes.anthropic_messages.value:
            return await python_anthropic_messages(**sent)
        case CallTypes.aresponses.value:
            return await litellm.aresponses(**sent)
        case _:
            return await litellm.acompletion(**sent)


async def _routed(router: Router, call_type: str, request: Mapping[str, object]) -> object:
    match call_type:
        case CallTypes.anthropic_messages.value:
            return await router.aanthropic_messages(**request)
        case CallTypes.aresponses.value:
            return await router.aresponses(**request)
        case _:
            return await router.acompletion(**request)


async def _logged() -> None:
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    await drain_logging_tasks()
    await GLOBAL_LOGGING_WORKER.flush()


async def _as_its_own_request(request: Coroutine[object, object, int]) -> int:
    return await asyncio.create_task(request)


async def _admits(
    handler: PROXY_MaxParallelRequestsHandler, caller: UserAPIKeyAuth, call_type: str, request: dict[str, object]
) -> bool:
    try:
        await handler.async_pre_call_hook(
            user_api_key_dict=caller, cache=DualCache(), data=request, call_type=call_type
        )
    except ProxyRateLimitError:
        return False
    return True


async def _chat_calls_admitted_and_answered(handler: PROXY_MaxParallelRequestsHandler) -> int:
    calls: Final = tuple(_proxy_request(CallTypes.acompletion.value) for _ in range(GLOBAL_PARALLEL_REQUEST_CAP + 1))
    admitted: Final = tuple(
        [call for call in calls if await _admits(handler, GLOBALLY_CAPPED_CALLER, CallTypes.acompletion.value, call)]
    )
    for call in admitted:
        await handler.async_log_success_event(
            kwargs=_logging_of(call).model_call_details,
            response_obj=ModelResponse(),
            start_time=FROZEN_INSTANT,
            end_time=FROZEN_INSTANT,
        )
    return len(admitted)


async def _room_under_the_global_cap(handler: PROXY_MaxParallelRequestsHandler) -> int:
    return await _as_its_own_request(_chat_calls_admitted_and_answered(handler))


async def _log_the_proxy_failure(
    call_type: str, request: dict[str, object], failure: Exception, caller: UserAPIKeyAuth
) -> None:
    await ProxyLogging(user_api_key_cache=DualCache()).post_call_failure_hook(
        request_data=request,
        original_exception=failure,
        user_api_key_dict=caller.model_copy(update={"request_route": _PROXY_ROUTES[call_type]}),
        route=_PROXY_ROUTES[call_type],
    )
    await _logged()


class _RefusingHook(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        raise HTTPException(status_code=400, detail="refused by another pre-call hook")


@pytest.fixture
def logging_limiter(monkeypatch: pytest.MonkeyPatch) -> PROXY_MaxParallelRequestsHandler:
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "callbacks", [handler])
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    return handler


@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_miss_and_its_cache_hit_each_hold_a_global_slot_until_they_finish(
    logging_limiter: PROXY_MaxParallelRequestsHandler, respx_mock: respx.MockRouter, call_type: str
) -> None:
    provider: Final = respx_mock.post(_PROVIDER_ROUTES[call_type]).mock(
        return_value=httpx.Response(200, json=_PROVIDER_ANSWERS[call_type])
    )

    room_while_in_flight: Final[list[int]] = []
    for _ in ("miss", "cache hit"):
        request = _proxy_request(call_type)
        await logging_limiter.async_pre_call_hook(
            user_api_key_dict=GLOBALLY_CAPPED_CALLER, cache=DualCache(), data=request, call_type=call_type
        )
        room_while_in_flight.append(await _room_under_the_global_cap(logging_limiter))
        await _finish(call_type, request)
        await _logged()

    assert provider.call_count == 1
    assert room_while_in_flight == [GLOBAL_PARALLEL_REQUEST_CAP - 1, GLOBAL_PARALLEL_REQUEST_CAP - 1]
    assert await _room_under_the_global_cap(logging_limiter) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_call_the_provider_rejects_gives_back_the_global_slot_it_held(
    logging_limiter: PROXY_MaxParallelRequestsHandler, respx_mock: respx.MockRouter, call_type: str
) -> None:
    respx_mock.post(_PROVIDER_ROUTES[call_type]).mock(return_value=httpx.Response(400, json=dict(_PROVIDER_REJECTION)))
    request: Final = _proxy_request(call_type)
    await logging_limiter.async_pre_call_hook(
        user_api_key_dict=GLOBALLY_CAPPED_CALLER, cache=DualCache(), data=request, call_type=call_type
    )
    room_while_in_flight: Final = await _room_under_the_global_cap(logging_limiter)

    with pytest.raises(litellm.BadRequestError):
        await _finish(call_type, request)
    await _logged()

    assert room_while_in_flight == GLOBAL_PARALLEL_REQUEST_CAP - 1
    assert await _room_under_the_global_cap(logging_limiter) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_streamed_call_holds_its_global_slot_until_its_stream_ends_and_gives_it_back_once(
    logging_limiter: PROXY_MaxParallelRequestsHandler, respx_mock: respx.MockRouter, call_type: str
) -> None:
    respx_mock.post(_PROVIDER_ROUTES[call_type]).mock(
        return_value=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_PROVIDER_STREAMS[call_type].encode()
        )
    )
    request: Final = _proxy_request(call_type, stream=True)
    await logging_limiter.async_pre_call_hook(
        user_api_key_dict=GLOBALLY_CAPPED_CALLER, cache=DualCache(), data=request, call_type=call_type
    )
    stream: Final = await _finish(call_type, request)
    room_while_streaming: Final = await _room_under_the_global_cap(logging_limiter)

    assert isinstance(stream, AsyncIterator)
    chunks: Final = [chunk async for chunk in stream]
    await _logged()

    assert chunks
    assert room_while_streaming == GLOBAL_PARALLEL_REQUEST_CAP - 1
    assert await _room_under_the_global_cap(logging_limiter) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.parametrize("recovery", ["retry", "fallback"])
@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_call_the_router_recovers_after_one_failed_attempt_gives_back_one_global_slot(
    logging_limiter: PROXY_MaxParallelRequestsHandler,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    call_type: str,
    recovery: str,
) -> None:
    monkeypatch.setattr(litellm, "anthropic_messages", python_anthropic_messages)
    provider: Final = respx_mock.post(_PROVIDER_ROUTES[call_type]).mock(
        side_effect=[
            httpx.Response(500, json=dict(_PROVIDER_OUTAGE)),
            httpx.Response(200, json=_PROVIDER_ANSWERS[call_type]),
        ]
    )
    deployment: Final = {"model": _PROVIDER_MODELS[call_type], "api_key": "test-key"}
    router: Final = Router(
        model_list=[
            {"model_name": "capped-group", "litellm_params": deployment},
            {"model_name": "backup-group", "litellm_params": deployment},
        ],
        num_retries=1 if recovery == "retry" else 0,
        fallbacks=[{"capped-group": ["backup-group"]}] if recovery == "fallback" else [],
    )
    request: Final = {**_proxy_request(call_type), "model": "capped-group"}
    await logging_limiter.async_pre_call_hook(
        user_api_key_dict=GLOBALLY_CAPPED_CALLER, cache=DualCache(), data=request, call_type=call_type
    )

    await _routed(router, call_type, request)
    await _logged()

    assert provider.call_count == 2
    assert await _room_under_the_global_cap(logging_limiter) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_call_its_keys_rpm_limit_refuses_leaves_its_global_slot_free_for_the_next_call(
    logging_limiter: PROXY_MaxParallelRequestsHandler, respx_mock: respx.MockRouter, call_type: str
) -> None:
    respx_mock.post(_PROVIDER_ROUTES[call_type]).mock(
        return_value=httpx.Response(200, json=_PROVIDER_ANSWERS[call_type])
    )
    answered: Final = _proxy_request(call_type, caller=ONE_REQUEST_A_MINUTE_CALLER)
    await logging_limiter.async_pre_call_hook(
        user_api_key_dict=ONE_REQUEST_A_MINUTE_CALLER, cache=DualCache(), data=answered, call_type=call_type
    )
    await _finish(call_type, answered)
    await _logged()
    refused: Final = _proxy_request(call_type, caller=ONE_REQUEST_A_MINUTE_CALLER)

    with pytest.raises(ProxyRateLimitError) as refusal:
        await logging_limiter.async_pre_call_hook(
            user_api_key_dict=ONE_REQUEST_A_MINUTE_CALLER, cache=DualCache(), data=refused, call_type=call_type
        )
    await _log_the_proxy_failure(call_type, refused, refusal.value, ONE_REQUEST_A_MINUTE_CALLER)

    assert (refusal.value.descriptor_key, refusal.value.rate_limit_type) == ("key", "requests")
    assert await _room_under_the_global_cap(logging_limiter) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_call_a_hook_before_the_limiter_refuses_leaves_the_global_count_where_it_was(
    logging_limiter: PROXY_MaxParallelRequestsHandler, monkeypatch: pytest.MonkeyPatch, call_type: str
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RefusingHook(), logging_limiter])
    in_flight: Final = _proxy_request(CallTypes.acompletion.value)
    admitted: Final = await _admits(logging_limiter, GLOBALLY_CAPPED_CALLER, CallTypes.acompletion.value, in_flight)
    refused: Final = _proxy_request(call_type)

    with pytest.raises(HTTPException) as refusal:
        await ProxyLogging(user_api_key_cache=DualCache()).pre_call_hook(
            user_api_key_dict=GLOBALLY_CAPPED_CALLER, data=refused, call_type=call_type
        )
    await _log_the_proxy_failure(call_type, refused, refusal.value, GLOBALLY_CAPPED_CALLER)

    assert admitted
    assert await _room_under_the_global_cap(logging_limiter) == GLOBAL_PARALLEL_REQUEST_CAP - 1


@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_call_the_global_limit_refuses_frees_no_slot(
    logging_limiter: PROXY_MaxParallelRequestsHandler, call_type: str
) -> None:
    in_flight: Final = tuple(_proxy_request(CallTypes.acompletion.value) for _ in range(GLOBAL_PARALLEL_REQUEST_CAP))
    admitted: Final = [
        await _admits(logging_limiter, GLOBALLY_CAPPED_CALLER, CallTypes.acompletion.value, call) for call in in_flight
    ]
    refused: Final = _proxy_request(call_type)

    with pytest.raises(ProxyRateLimitError) as refusal:
        await logging_limiter.async_pre_call_hook(
            user_api_key_dict=GLOBALLY_CAPPED_CALLER, cache=DualCache(), data=refused, call_type=call_type
        )
    await _log_the_proxy_failure(call_type, refused, refusal.value, GLOBALLY_CAPPED_CALLER)

    assert admitted == [True] * GLOBAL_PARALLEL_REQUEST_CAP
    assert "Hit Global Limit" in str(refusal.value.detail)
    assert await _room_under_the_global_cap(logging_limiter) == 0


@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_call_a_hook_after_the_limiter_refuses_gives_back_its_global_slot_once(
    logging_limiter: PROXY_MaxParallelRequestsHandler, monkeypatch: pytest.MonkeyPatch, call_type: str
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [logging_limiter, _RefusingHook()])
    refused: Final = _proxy_request(call_type)

    with pytest.raises(HTTPException) as refusal:
        await ProxyLogging(user_api_key_cache=DualCache()).pre_call_hook(
            user_api_key_dict=GLOBALLY_CAPPED_CALLER, data=refused, call_type=call_type
        )
    room_before_the_refusal_is_logged: Final = await _room_under_the_global_cap(logging_limiter)
    await _log_the_proxy_failure(call_type, refused, refusal.value, GLOBALLY_CAPPED_CALLER)

    assert room_before_the_refusal_is_logged == GLOBAL_PARALLEL_REQUEST_CAP - 1
    assert await _room_under_the_global_cap(logging_limiter) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.asyncio
async def test_a_call_the_proxy_sets_up_without_a_logging_object_gives_back_its_global_slot_once_its_own_log_lands(
    logging_limiter: PROXY_MaxParallelRequestsHandler, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post("https://api.openai.com/v1/moderations").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "modr_global_slot",
                "model": "omni-moderation-latest",
                "results": [{"flagged": False, "categories": {}, "category_scores": {}}],
            },
        )
    )

    async def moderate() -> int:
        request: Final = {
            "model": MODERATION_MODEL,
            "input": "hold a global slot",
            "litellm_call_id": str(uuid.uuid4()),
            "metadata": _proxy_stamped("metadata"),
        }
        await logging_limiter.async_pre_call_hook(
            user_api_key_dict=GLOBALLY_CAPPED_CALLER,
            cache=DualCache(),
            data=request,
            call_type=CallTypes.moderation.value,
        )
        room_while_in_flight: Final = await _room_under_the_global_cap(logging_limiter)
        await litellm.amoderation(**request, api_key="test-key")
        await _logged()
        return room_while_in_flight

    assert await _as_its_own_request(moderate()) == GLOBAL_PARALLEL_REQUEST_CAP - 1
    assert await _room_under_the_global_cap(logging_limiter) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.asyncio
async def test_a_responses_websocket_holds_a_global_slot_until_it_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {})
    handler: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=_frozen_clock
    )
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = handler
    opened: Final = {
        "model": OPENAI_MODEL,
        "metadata": {"order": "o-1"},
        "litellm_metadata": _proxy_stamped("litellm_metadata"),
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=GLOBALLY_CAPPED_CALLER,
        cache=DualCache(),
        data=opened,
        call_type=CallTypes.aresponses_websocket.value,
    )
    room_while_open: Final = await _room_under_the_global_cap(handler)
    await proxy_logging_obj.arelease_responses_websocket_slot(GLOBALLY_CAPPED_CALLER)

    assert room_while_open == GLOBAL_PARALLEL_REQUEST_CAP - 1
    assert await _room_under_the_global_cap(handler) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_global_cap_of_one_admits_one_call_at_a_time_from_startup(
    logging_limiter: PROXY_MaxParallelRequestsHandler, respx_mock: respx.MockRouter, call_type: str
) -> None:
    respx_mock.post(_PROVIDER_ROUTES[call_type]).mock(
        return_value=httpx.Response(200, json=_PROVIDER_ANSWERS[call_type])
    )
    first: Final = _proxy_request(call_type, global_cap=1)
    while_first_in_flight: Final = (
        await _admits(logging_limiter, GLOBALLY_CAPPED_CALLER, call_type, first),
        await _admits(logging_limiter, GLOBALLY_CAPPED_CALLER, call_type, _proxy_request(call_type, global_cap=1)),
    )

    await _finish(call_type, first)
    await _logged()

    assert while_first_in_flight == (True, False)
    assert await _admits(logging_limiter, GLOBALLY_CAPPED_CALLER, call_type, _proxy_request(call_type, global_cap=1))


@pytest.mark.parametrize("sign_in", ["jwt", "custom_auth", "trusted_header"])
@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_call_the_provider_rejects_gives_back_its_global_slot_when_the_caller_has_no_api_key(
    logging_limiter: PROXY_MaxParallelRequestsHandler, respx_mock: respx.MockRouter, call_type: str, sign_in: str
) -> None:
    respx_mock.post(_PROVIDER_ROUTES[call_type]).mock(return_value=httpx.Response(400, json=dict(_PROVIDER_REJECTION)))
    caller: Final = _callers(None)[sign_in]
    rejected: Final = _proxy_request(call_type, caller=caller, global_cap=1)
    while_rejected_in_flight: Final = (
        await _admits(logging_limiter, caller, call_type, rejected),
        await _admits(logging_limiter, caller, call_type, _proxy_request(call_type, caller=caller, global_cap=1)),
    )

    with pytest.raises(litellm.BadRequestError):
        await _finish(call_type, rejected)
    await _logged()

    assert while_rejected_in_flight == (True, False)
    assert await _admits(logging_limiter, caller, call_type, _proxy_request(call_type, caller=caller, global_cap=1))


BLOCK_MESSAGE: Final = "blocked by the guardrail"
CAPPED_GROUP: Final = "capped-group"
PAUSED_GROUP: Final = "paused-group"
_ROUTE_HANDLERS: Final = MappingProxyType(
    {
        CallTypes.anthropic_messages.value: anthropic_response,
        CallTypes.aresponses.value: responses_api,
        CallTypes.acompletion.value: chat_completion,
    }
)


class _ParallelPassthroughGuardrail(CustomGuardrail):
    def __init__(self, *, logs_the_block: bool, answers_once: asyncio.Event | None = None) -> None:
        super().__init__(
            guardrail_name="parallel-passthrough",
            event_hook=GuardrailEventHooks.pre_call,
            default_on=True,
            run_in_parallel=True,
        )
        self.logs_the_block: Final = logs_the_block
        self.answers_once: Final = answers_once

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        if self.answers_once is not None:
            await self.answers_once.wait()
            self.answers_once.clear()
        if not self.logs_the_block:
            self.raise_passthrough_exception(violation_message=BLOCK_MESSAGE, request_data=data)
        raise ModifyResponseException(
            message=BLOCK_MESSAGE,
            model=CAPPED_GROUP,
            request_data=data,
            guardrail_name=self.guardrail_name,
            log_as_failure=True,
        )


def _client_body(call_type: str, model: str, *, stream: bool) -> dict[str, object]:
    call: Final = {"model": model, **({"stream": True} if stream else {})}
    match call_type:
        case CallTypes.anthropic_messages.value:
            return {**call, "max_tokens": 16, "messages": [{"role": "user", "content": "hold a global slot"}]}
        case CallTypes.aresponses.value:
            return {**call, "input": "hold a global slot"}
        case _:
            return {**call, "messages": [{"role": "user", "content": "hold a global slot"}]}


def _client_request(path: str, body: Mapping[str, object]) -> Request:
    async def receive() -> Message:
        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )


async def _read_to_the_end(response: StreamingResponse, reading: asyncio.Event) -> None:
    async for _ in response.body_iterator:
        reading.set()


async def _status_the_client_gets(call_type: str, body: Mapping[str, object], reading: asyncio.Event) -> int:
    path: Final = _PROXY_ROUTES[call_type]
    try:
        response: Final = await _ROUTE_HANDLERS[call_type](
            request=_client_request(path, body),
            fastapi_response=Response(),
            user_api_key_dict=GLOBALLY_CAPPED_CALLER.model_copy(update={"request_route": path}),
        )
    except ProxyException as refusal:
        return int(refusal.code)
    if isinstance(response, StreamingResponse):
        await _read_to_the_end(response, reading)
    return response.status_code if isinstance(response, Response) else 200


async def _sent_as_its_own_request(
    call_type: str, body: Mapping[str, object], reading: asyncio.Event | None = None
) -> int:
    status: Final = await _as_its_own_request(
        _status_the_client_gets(call_type, body, asyncio.Event() if reading is None else reading)
    )
    await _logged()
    return status


@pytest.fixture
def capped_proxy(
    logging_limiter: PROXY_MaxParallelRequestsHandler, monkeypatch: pytest.MonkeyPatch
) -> PROXY_MaxParallelRequestsHandler:
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = logging_limiter
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging_obj)
    monkeypatch.setattr(proxy_server, "general_settings", {"global_max_parallel_requests": GLOBAL_PARALLEL_REQUEST_CAP})
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                *(
                    {"model_name": CAPPED_GROUP, "litellm_params": {"model": model, "api_key": "test-key"}}
                    for model in (MESSAGES_MODEL, OPENAI_MODEL)
                ),
                *(
                    {
                        "model_name": PAUSED_GROUP,
                        "litellm_params": {"model": model, "api_key": "test-key"},
                        "model_info": {"blocked": True},
                    }
                    for model in (MESSAGES_MODEL, OPENAI_MODEL)
                ),
            ]
        ),
    )
    return logging_limiter


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_calls_a_parallel_guardrail_answers_give_back_their_global_slots_so_the_next_call_is_admitted(
    capped_proxy: PROXY_MaxParallelRequestsHandler, monkeypatch: pytest.MonkeyPatch, call_type: str, stream: bool
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [capped_proxy, _ParallelPassthroughGuardrail(logs_the_block=False)])

    answered_by_the_guardrail: Final = [
        await _sent_as_its_own_request(call_type, _client_body(call_type, CAPPED_GROUP, stream=stream))
        for _ in range(GLOBAL_PARALLEL_REQUEST_CAP)
    ]

    assert answered_by_the_guardrail == [200] * GLOBAL_PARALLEL_REQUEST_CAP
    assert await _room_under_the_global_cap(capped_proxy) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_calls_naming_a_paused_model_give_back_their_global_slots_so_the_next_call_is_admitted(
    capped_proxy: PROXY_MaxParallelRequestsHandler, call_type: str, stream: bool
) -> None:
    refused_as_paused: Final = [
        await _sent_as_its_own_request(call_type, _client_body(call_type, PAUSED_GROUP, stream=stream))
        for _ in range(GLOBAL_PARALLEL_REQUEST_CAP)
    ]

    assert refused_as_paused == [403] * GLOBAL_PARALLEL_REQUEST_CAP
    assert await _room_under_the_global_cap(capped_proxy) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_guardrail_answer_that_is_also_logged_gives_back_exactly_one_global_slot(
    capped_proxy: PROXY_MaxParallelRequestsHandler, monkeypatch: pytest.MonkeyPatch, call_type: str, stream: bool
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [capped_proxy, _ParallelPassthroughGuardrail(logs_the_block=True)])

    answered_by_the_guardrail: Final = await _sent_as_its_own_request(
        call_type, _client_body(call_type, CAPPED_GROUP, stream=stream)
    )

    assert answered_by_the_guardrail == 200
    assert await _room_under_the_global_cap(capped_proxy) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.parametrize("answered", ["before-the-first-ping", "after-a-ping"])
@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_streamed_calls_a_parallel_guardrail_answers_behind_an_sse_keepalive_give_back_their_global_slots(
    capped_proxy: PROXY_MaxParallelRequestsHandler, monkeypatch: pytest.MonkeyPatch, call_type: str, answered: str
) -> None:
    pinged: Final = asyncio.Event()
    after_a_ping: Final = answered == "after-a-ping"
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.01 if after_a_ping else 60.0)
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            capped_proxy,
            _ParallelPassthroughGuardrail(logs_the_block=False, answers_once=pinged if after_a_ping else None),
        ],
    )

    answered_by_the_guardrail: Final = [
        await _sent_as_its_own_request(call_type, _client_body(call_type, CAPPED_GROUP, stream=True), pinged)
        for _ in range(GLOBAL_PARALLEL_REQUEST_CAP)
    ]

    assert answered_by_the_guardrail == [200] * GLOBAL_PARALLEL_REQUEST_CAP
    assert await _room_under_the_global_cap(capped_proxy) == GLOBAL_PARALLEL_REQUEST_CAP


@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_streamed_call_gives_back_its_global_slot_when_the_proxy_cleans_up_its_stream_and_its_later_log_frees_nothing(
    capped_proxy: PROXY_MaxParallelRequestsHandler, call_type: str
) -> None:
    async def cleaned_up_before_its_log() -> int:
        request: Final = _proxy_request(call_type, stream=True)
        await capped_proxy.async_pre_call_hook(
            user_api_key_dict=GLOBALLY_CAPPED_CALLER, cache=DualCache(), data=request, call_type=call_type
        )
        await proxy_server.proxy_logging_obj.arelease_max_parallel_requests(GLOBALLY_CAPPED_CALLER)
        room_after_the_cleanup: Final = await _room_under_the_global_cap(capped_proxy)
        await capped_proxy.async_log_success_event(
            kwargs=_logging_of(request).model_call_details,
            response_obj=ModelResponse(),
            start_time=FROZEN_INSTANT,
            end_time=FROZEN_INSTANT,
        )
        return room_after_the_cleanup

    assert await _as_its_own_request(cleaned_up_before_its_log()) == GLOBAL_PARALLEL_REQUEST_CAP
    assert await _room_under_the_global_cap(capped_proxy) == GLOBAL_PARALLEL_REQUEST_CAP


class _LaterRateLimiter(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        raise ProxyRateLimitError(
            detail="rate limited by a later limiter", rate_limit_type=RateLimitType.REQUESTS, descriptor_key="team"
        )


@pytest.mark.parametrize("call_type", GLOBALLY_CAPPED_CALL_TYPES)
@pytest.mark.asyncio
async def test_a_model_the_fallback_walk_leaves_after_a_later_limiter_refused_it_gives_back_its_global_slot(
    capped_proxy: PROXY_MaxParallelRequestsHandler, monkeypatch: pytest.MonkeyPatch, call_type: str
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [capped_proxy, _LaterRateLimiter()])

    async def left_for_a_fallback() -> int:
        refused: Final = _proxy_request(call_type)
        with pytest.raises(ProxyRateLimitError) as refusal:
            await proxy_server.proxy_logging_obj.pre_call_hook(
                user_api_key_dict=GLOBALLY_CAPPED_CALLER, data=refused, call_type=call_type
            )
        await release_pre_call_hold(proxy_server.proxy_logging_obj, refused, refusal.value, GLOBALLY_CAPPED_CALLER)
        return await _room_under_the_global_cap(capped_proxy)

    assert await _as_its_own_request(left_for_a_fallback()) == GLOBAL_PARALLEL_REQUEST_CAP
