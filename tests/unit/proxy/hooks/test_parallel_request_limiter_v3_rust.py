"""
Unit Tests for the max parallel request limiter v3 for the proxy
"""

import asyncio
import contextvars
import logging
import socket
import threading
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Final
from unittest.mock import patch

import httpx
import pytest
import respx
from fastapi import HTTPException
from pydantic import TypeAdapter

import litellm
from litellm import Router
from litellm._internal_context import nested_tool_call_failure
from litellm.caching.caching import DualCache
from litellm.caching.redis_cache import RedisCache
from litellm.constants import (
    DYNAMIC_RATE_LIMIT_ERROR_THRESHOLD_PER_MINUTE,
    LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED,
    RESPONSES_WEBSOCKET_CALL_ID_METADATA_KEY,
)
from litellm.exceptions import ServiceUnavailableError
from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.litellm_core_utils import ptu_pricing
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.model_latest_aliases import get_model_latest_aliases
from litellm.litellm_core_utils.ptu_shares import PTUTeamCeiling
from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
from litellm.litellm_core_utils.total_deadline import TotalTimeoutExpired, total_deadline
from litellm.llms.azure.ptu_capacity import AZURE_PTU_CAPACITY
from litellm.llms.gemini.empty_image_response import ImageRefusalError
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.hooks.parallel_request_limiter_v3 import (
    PARALLEL_REQUEST_SLOT_TTL_SECONDS,
    RATE_LIMIT_UNVERIFIABLE_MESSAGE,
    ParallelSlotAcquisition,
    RateLimitDescriptor,
    RateLimitedModel,
    RateLimitStatus,
    ResponsesWebSocketClose,
    TagRateLimit,
    _merge_ratelimit_statuses_into_additional_headers,  # pyright: ignore[reportPrivateUsage]  # the header merge has no public entry point
    _request_stash,
    atomic_check_and_increment_by_n,
    borrowing_request_slot,
    charge_tag_object_limits,
    current_time,
    enforce_mcp_server_rate_limits,
    estimate_input_and_output_tokens,
    estimate_precise_input_tokens,
    fallback_target_allowed,
    get_or_create_request_stash,
    increment_reservation_aware_tokens,
    no_max_tokens_output_floor,
    raise_if_over_limit_before_body,
    request_capacity,
    resolve_deployment_id_group,
    should_rate_limit,
)
from litellm.proxy.hooks.parallel_request_limiter_v3_native import limiter_policy
from litellm.proxy.spend_tracking.ptu_feature_flag import PTU_COST_ATTRIBUTION_ENV_VAR
from litellm.proxy.utils import InternalUsageCache, ProxyLogging, hash_token
from litellm.redis.stores.rate_limits import (
    CounterIncrement,
    CounterKind,
    LocalValue,
    RateLimitCounter,
    RateLimitEntry,
    RateLimitGauge,
    RateLimitScope,
)
from litellm.responses.streaming_iterator import (
    ResponsesWsTokenLimits,
    _record_usage_for_failure,
    with_token_limit_checks,
)
from litellm.responses.utils import ResponseAPILoggingUtils
from litellm.types.extraction import ExtractionResponse
from litellm.types.responses.streaming_websocket import ResponsesWsTurnHistory
from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse
from litellm.types.mcp import MCPPreCallRequestObject, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth, CustomerScopeAuth
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem
from litellm.types.utils import (
    CallTypes,
    ModelResponse,
    PromptTokensDetailsWrapper,
    Usage,
)
from tests._support.clock_loops import AutojumpClockLoop
from tests._support.rust_parallel_request_limiter import (
    PROXY_MaxParallelRequestsHandler_v3,
    estimate_tokens_for_request,
    get_request_stash,
    rate_limit_descriptors,
)
from tests._support.rust_parallel_request_limiter import (
    PROXY_MaxParallelRequestsHandler_v3 as _PROXY_MaxParallelRequestsHandler,
)


class TimeController:
    def __init__(self):
        self._current = datetime.utcnow()

    def now(self) -> datetime:
        return self._current

    def advance(self, seconds: float) -> None:
        self._current += timedelta(seconds=seconds)


@pytest.fixture
def time_controller(monkeypatch):
    controller = TimeController()
    monkeypatch.setattr(time, "time", lambda: controller.now().timestamp())
    return controller


def _rate_limits_checked() -> bool:
    stash = get_request_stash()
    return stash is not None and stash.rate_limit_response is not None


def _counter(key: str, value: str, kind: CounterKind = "tokens") -> RateLimitCounter:
    return RateLimitScope(key, value).counter(kind)


def _local(handler: _PROXY_MaxParallelRequestsHandler, entry: RateLimitEntry) -> LocalValue | None:
    return handler.rate_limits.local((entry,))[0]


def _gauge_in_flight(handler: _PROXY_MaxParallelRequestsHandler, raw_value: LocalValue | None) -> int:
    """Unexpired slots in a cached gauge: a slot registry dict, or a mirrored integer count."""
    if raw_value is None:
        return 0
    if isinstance(raw_value, dict):
        cutoff: Final = current_time(handler).timestamp() - PARALLEL_REQUEST_SLOT_TTL_SECONDS
        return sum(1 for ts in raw_value.values() if ts >= cutoff)
    return max(0, int(raw_value))


@pytest.fixture(autouse=True)
def _isolated_request_stash():
    token = _request_stash.set(None)
    yield
    _request_stash.reset(token)


@pytest.fixture
def reservation() -> bool:
    return True


@pytest.fixture
def collision_limiter(
    reservation: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[DualCache, PROXY_MaxParallelRequestsHandler_v3, str, str]:
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", str(reservation).lower())
    alias: Final = "anthropic/claude-opus-latest"
    target: Final = f"anthropic/{get_model_latest_aliases()['anthropic']['claude-opus-latest']}"
    router: Final = Router(
        model_list=[{"model_name": "anthropic/*", "litellm_params": {"model": "anthropic/*"}}],
        model_group_alias={alias: target},
    )
    cache: Final = DualCache()
    handler: Final = PROXY_MaxParallelRequestsHandler_v3(
        internal_usage_cache=InternalUsageCache(cache),
        model_group_resolver=partial(resolve_model_group_alias, router.registry().aliases()),
        time_provider=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    return cache, handler, alias, target


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scope,metric",
    tuple(
        (scope, metric)
        for scope in ("key", "team", "project", "organization")
        for metric in ("model_rpm_limit", "model_tpm_limit")
    )
    + (("project", "model_itpm_limit"), ("project", "model_otpm_limit")),
)
@pytest.mark.parametrize("limit_alias", (False, True))
async def test_latest_alias_collision_keeps_the_stricter_limit(
    collision_limiter: tuple[DualCache, PROXY_MaxParallelRequestsHandler_v3, str, str],
    scope: str,
    metric: str,
    limit_alias: bool,
) -> None:
    cache, handler, alias, target = collision_limiter
    limits: Final = {metric: {alias: 0 if limit_alias else 100, target: 100 if limit_alias else 0}}
    auth: Final = UserAPIKeyAuth(
        api_key="collision-key",
        team_id="collision-team",
        project_id="collision-project",
        org_id="collision-org",
        **{("metadata" if scope == "key" else f"{scope}_metadata"): limits},
    )
    with pytest.raises(ProxyRateLimitError) as exc:
        await handler.async_pre_call_hook(
            auth,
            cache,
            {"model": alias, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
            "acompletion",
        )
    assert exc.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ("key", "team", "project", "organization"))
@pytest.mark.parametrize("reservation", (False, True))
@pytest.mark.parametrize("event", ("success", "failure", "partial"))
async def test_latest_alias_collision_charges_and_settles_one_counter_per_metric(
    collision_limiter: tuple[DualCache, PROXY_MaxParallelRequestsHandler_v3, str, str],
    scope: str,
    reservation: bool,
    event: str,
) -> None:
    cache, handler, alias, target = collision_limiter
    limits: Final = {"model_rpm_limit": {alias: 2}, "model_tpm_limit": {target: 10000}}
    auth: Final = UserAPIKeyAuth(
        api_key="collision-key",
        team_id="collision-team",
        project_id="collision-project",
        org_id="collision-org",
        **{("metadata" if scope == "key" else f"{scope}_metadata"): limits},
    )
    await handler.async_pre_call_hook(
        auth, cache, {"model": alias, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}, "acompletion"
    )
    entity: Final = {
        "key": auth.api_key,
        "team": auth.team_id,
        "project": auth.project_id,
        "organization": auth.org_id,
    }[scope]
    rpm_key: Final = _counter(f"model_per_{scope}", f"{entity}:{target}", "requests")
    tpm_key: Final = _counter(f"model_per_{scope}", f"{entity}:{target}", "tokens")
    stash: Final = get_request_stash()
    assert stash is not None
    assert await handler.rate_limits.get(rpm_key) == 1
    assert await handler.rate_limits.get(tpm_key) == (stash.reserved_tokens if reservation else 1)
    usage: Final = Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5)
    kwargs: Final = {
        "standard_logging_object": {
            "model_group": alias,
            "metadata": {
                "user_api_key_hash": auth.api_key,
                "user_api_key_team_id": auth.team_id,
                "user_api_key_project_id": auth.project_id,
                "user_api_key_org_id": auth.org_id,
            },
        },
        "litellm_params": {"metadata": {"model_group": alias, "user_api_key_metadata": auth.metadata}},
        **({"combined_usage_object": usage} if event == "partial" else {}),
    }
    if event == "success":
        await handler.async_log_success_event(kwargs, ModelResponse(model=target, usage=usage), None, None)
    else:
        await handler.async_log_failure_event(kwargs, None, None, None)
    actual_tokens: Final = 5 if event == "success" or (event == "partial" and reservation) else 0
    assert await handler.rate_limits.get(tpm_key) == actual_tokens + (0 if reservation else 1)
    alias_key: Final = _counter(f"model_per_{scope}", f"{entity}:{alias}", "tokens")
    assert await handler.rate_limits.get(alias_key) is None
    assert await handler.async_pre_call_hook(auth, cache, {"model": alias}, "acompletion") is None
    with pytest.raises(ProxyRateLimitError) as exc:
        await handler.async_pre_call_hook(auth, cache, {"model": alias}, "acompletion")
    assert exc.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ("success", "failure", "partial"))
async def test_latest_alias_collision_project_io_reservations_settle_once(
    collision_limiter: tuple[DualCache, PROXY_MaxParallelRequestsHandler_v3, str, str],
    event: str,
) -> None:
    cache, handler, alias, target = collision_limiter
    auth: Final = UserAPIKeyAuth(
        api_key="collision-io-key",
        project_id="collision-project",
        project_metadata={metric: {alias: 10000, target: 10000} for metric in ("model_itpm_limit", "model_otpm_limit")},
    )
    await handler.async_pre_call_hook(
        auth, cache, {"model": alias, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}, "acompletion"
    )
    stash: Final = get_request_stash()
    assert stash is not None
    for scope, reserved in (
        ("model_per_project_itpm", stash.itpm_reserved_tokens),
        ("model_per_project_otpm", stash.otpm_reserved_tokens),
    ):
        assert reserved > 0
        counter: Final = _counter(scope, f"{auth.project_id}:{target}", "tokens")
        assert await handler.rate_limits.get(counter) == reserved
    usage: Final = Usage(
        prompt_tokens=3, completion_tokens=2, total_tokens=5, prompt_tokens_details={"cached_tokens": 1}
    )
    kwargs: Final = {
        "standard_logging_object": {
            "model_group": alias,
            "metadata": {"user_api_key_hash": auth.api_key, "user_api_key_project_id": auth.project_id},
        },
        "litellm_params": {"metadata": {"model_group": alias}},
        **({"combined_usage_object": usage} if event == "partial" else {}),
    }
    if event == "success":
        await handler.async_log_success_event(kwargs, ModelResponse(model=target, usage=usage), None, None)
    else:
        await handler.async_log_failure_event(kwargs, None, None, None)
    for scope in ("model_per_project_itpm", "model_per_project_otpm"):
        counter: Final = _counter(scope, f"{auth.project_id}:{target}", "tokens")
        assert int(await handler.rate_limits.get(counter) or 0) == (0 if event == "failure" else 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("reservation", (False, True))
@pytest.mark.parametrize("event", ("success", "partial"))
async def test_latest_alias_collision_settles_the_target_team_limit_beside_the_key_alias_limit(
    collision_limiter: tuple[DualCache, PROXY_MaxParallelRequestsHandler_v3, str, str],
    reservation: bool,
    event: str,
) -> None:
    cache, handler, alias, target = collision_limiter
    auth: Final = UserAPIKeyAuth(
        api_key="collision-inherited-key",
        team_id="collision-team",
        metadata={"model_tpm_limit": {alias: 10000}},
        team_metadata={"model_tpm_limit": {target: 10000}},
    )
    await handler.async_pre_call_hook(
        auth, cache, {"model": alias, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}, "acompletion"
    )
    usage: Final = Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5)
    kwargs: Final = {
        "standard_logging_object": {
            "model_group": alias,
            "metadata": {"user_api_key_hash": auth.api_key, "user_api_key_team_id": auth.team_id},
        },
        "litellm_params": {"metadata": {"model_group": alias, "user_api_key_metadata": auth.metadata}},
        **({"combined_usage_object": usage} if event == "partial" else {}),
    }
    if event == "success":
        await handler.async_log_success_event(kwargs, ModelResponse(model=target, usage=usage), None, None)
    else:
        await handler.async_log_failure_event(kwargs, None, None, None)
    actual_tokens: Final = 5 if reservation or event == "success" else 0
    for scope, entity in (("model_per_key", auth.api_key), ("model_per_team", auth.team_id)):
        counter: Final = _counter(scope, f"{entity}:{target}", "tokens")
        assert await handler.rate_limits.get(counter) == actual_tokens + (0 if reservation else 1)


@pytest.mark.asyncio
async def test_latest_alias_collision_project_frames_charge_once_and_enforce_the_lower_cap(
    collision_limiter: tuple[DualCache, PROXY_MaxParallelRequestsHandler_v3, str, str],
) -> None:
    cache, handler, alias, target = collision_limiter
    auth: Final = UserAPIKeyAuth(
        api_key="collision-frame-key",
        project_id="collision-project",
        project_metadata={metric: {alias: 5, target: 100} for metric in ("model_itpm_limit", "model_otpm_limit")},
    )
    await handler.enforce_project_io_token_quota_for_frame(auth, alias, 3, 2)
    with pytest.raises(ProxyRateLimitError) as exc:
        await handler.enforce_project_io_token_quota_for_frame(auth, alias, 3, 2)
    assert exc.value.status_code == 429
    for scope, expected in (("model_per_project_itpm", 3), ("model_per_project_otpm", 2)):
        counter: Final = _counter(scope, f"{auth.project_id}:{target}", "tokens")
        assert await handler.rate_limits.get(counter) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ("key", "team", "project", "organization"))
@pytest.mark.parametrize("metric", ("model_rpm_limit", "model_tpm_limit"))
@pytest.mark.parametrize("budget_alias", (False, True))
async def test_latest_alias_is_blocked_by_either_rate_limit(scope: str, metric: str, budget_alias: bool) -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    target: Final = get_model_latest_aliases()["anthropic"]["claude-opus-latest"]
    limited_model: Final = "anthropic/claude-opus-latest" if budget_alias else f"anthropic/{target}"
    limits: Final = {metric: {limited_model: 0}}
    auth: Final = UserAPIKeyAuth(
        api_key="latest-rate-key",
        team_id="latest-rate-team",
        project_id="latest-rate-project",
        org_id="latest-rate-org",
        metadata=limits if scope == "key" else {},
        team_metadata=limits if scope == "team" else {},
        project_metadata=limits if scope == "project" else {},
        organization_metadata=limits if scope == "organization" else {},
    )
    with pytest.raises(ProxyRateLimitError) as exc:
        await handler.async_pre_call_hook(
            auth,
            cache,
            {"model": "anthropic/claude-opus-latest", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
            "acompletion",
        )
    assert exc.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ("key", "team", "project", "organization"))
@pytest.mark.parametrize("metric", ("model_rpm_limit", "model_tpm_limit"))
@pytest.mark.parametrize("model", ("anthropic/claude-opus-5-5", "anthropic/unknown-model", None))
async def test_latest_alias_rate_limit_does_not_govern_other_requests(
    scope: str, metric: str, model: str | None
) -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    limits: Final = {metric: {"anthropic/claude-opus-latest": 0}}
    auth: Final = UserAPIKeyAuth(
        api_key="latest-other-key",
        team_id="latest-other-team",
        project_id="latest-other-project",
        org_id="latest-other-org",
        metadata=limits if scope == "key" else {},
        team_metadata=limits if scope == "team" else {},
        project_metadata=limits if scope == "project" else {},
        organization_metadata=limits if scope == "organization" else {},
    )
    assert await handler.async_pre_call_hook(auth, cache, {"model": model}, "acompletion") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ("key", "team", "project", "organization"))
async def test_latest_alias_rpm_draws_from_both_model_counters(scope: str) -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    alias: Final = "anthropic/claude-opus-latest"
    target: Final = f"anthropic/{get_model_latest_aliases()['anthropic']['claude-opus-latest']}"
    limits: Final = {"model_rpm_limit": {alias: 2, target: 1}}
    auth: Final = UserAPIKeyAuth(
        api_key="latest-rpm-key",
        team_id="latest-rpm-team",
        project_id="latest-rpm-project",
        org_id="latest-rpm-org",
        organization_rpm_limit=10 if scope == "organization" else None,
        metadata=limits if scope == "key" else {},
        team_metadata=limits if scope == "team" else {},
        project_metadata=limits if scope == "project" else {},
        organization_metadata=limits if scope == "organization" else {},
    )
    assert await handler.async_pre_call_hook(auth, cache, {"model": alias}, "acompletion") is None
    descriptor: Final = f"model_per_{scope}"
    entity: Final = {
        "key": auth.api_key,
        "team": auth.team_id,
        "project": auth.project_id,
        "organization": auth.org_id,
    }[scope]
    for model in (alias, target):
        counter: Final = _counter(descriptor, f"{entity}:{model}", "requests")
        assert await handler.rate_limits.get(counter) == 1
    if scope == "organization":
        global_counter: Final = _counter("organization", str(auth.org_id), "requests")
        assert await handler.rate_limits.get(global_counter) == 1
    with pytest.raises(ProxyRateLimitError) as exc:
        await handler.async_pre_call_hook(auth, cache, {"model": alias}, "acompletion")
    assert exc.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ("key", "team", "project", "organization"))
@pytest.mark.parametrize("event", ("success", "failure", "partial"))
@pytest.mark.parametrize("reservation", (False, True))
async def test_latest_alias_tpm_settles_both_counters(
    scope: str, event: str, reservation: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", str(reservation).lower())
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache),
        time_provider=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    alias: Final = "anthropic/claude-opus-latest"
    target: Final = f"anthropic/{get_model_latest_aliases()['anthropic']['claude-opus-latest']}"
    limits: Final = {"model_tpm_limit": {alias: 10000, target: 10000}}
    auth: Final = UserAPIKeyAuth(
        api_key="latest-tpm-key",
        team_id="latest-tpm-team",
        project_id="latest-tpm-project",
        org_id="latest-tpm-org",
        tpm_limit=10000,
        metadata=limits if scope == "key" else {},
        team_metadata=limits if scope == "team" else {},
        project_metadata=limits if scope == "project" else {},
        organization_metadata=limits if scope == "organization" else {},
    )
    await handler.async_pre_call_hook(
        auth, cache, {"model": alias, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}, "acompletion"
    )
    stash: Final = get_request_stash()
    assert stash is not None
    descriptor: Final = f"model_per_{scope}"
    entity: Final = {
        "key": auth.api_key,
        "team": auth.team_id,
        "project": auth.project_id,
        "organization": auth.org_id,
    }[scope]
    keys: Final = tuple(_counter(descriptor, f"{entity}:{model}", "tokens") for model in (alias, target))
    for key in keys:
        assert int(await handler.rate_limits.get(key) or 0) == (stash.reserved_tokens if reservation else 1)
    kwargs: Final = {
        "standard_logging_object": {
            "model_group": alias,
            "metadata": {
                "user_api_key_hash": auth.api_key,
                "user_api_key_team_id": auth.team_id,
                "user_api_key_project_id": auth.project_id,
                "user_api_key_org_id": auth.org_id,
            },
        },
        "litellm_params": {"metadata": {"model_group": alias, "user_api_key_metadata": auth.metadata}},
        **(
            {"combined_usage_object": Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5)}
            if event == "partial"
            else {}
        ),
    }
    if event == "success":
        await handler.async_log_success_event(
            kwargs,
            ModelResponse(model=target, usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5)),
            None,
            None,
        )
    else:
        await handler.async_log_failure_event(kwargs, None, None, None)
    actual_tokens: Final = 5 if event == "success" or (event == "partial" and reservation) else 0
    for key in (*keys, _counter("api_key", auth.api_key, "tokens")):
        assert int(await handler.rate_limits.get(key) or 0) == actual_tokens + (0 if reservation else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ("key", "team", "project", "organization"))
@pytest.mark.parametrize("request_alias", (False, True))
@pytest.mark.parametrize("reservation_released", (False, True))
async def test_failed_latest_alias_without_open_reservation_matches_direct_model_accounting(
    scope: str,
    request_alias: bool,
    reservation_released: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", str(reservation_released).lower())
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache),
        time_provider=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    alias: Final = "anthropic/claude-opus-latest"
    target: Final = f"anthropic/{get_model_latest_aliases()['anthropic']['claude-opus-latest']}"
    model: Final = alias if request_alias else target
    limits: Final = {"model_tpm_limit": {alias: 10000, target: 10000}}
    auth: Final = UserAPIKeyAuth(
        api_key="failed-latest-key",
        team_id="failed-latest-team",
        project_id="failed-latest-project",
        org_id="failed-latest-org",
        tpm_limit=10000,
        metadata=limits if scope == "key" else {},
        team_metadata=limits if scope == "team" else {},
        project_metadata=limits if scope == "project" else {},
        organization_metadata=limits if scope == "organization" else {},
    )
    request_data: Final = {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
    await handler.async_pre_call_hook(auth, cache, request_data, "acompletion")
    if reservation_released:
        await handler.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("rejected"),
            user_api_key_dict=auth,
        )
    entity: Final = {
        "key": auth.api_key,
        "team": auth.team_id,
        "project": auth.project_id,
        "organization": auth.org_id,
    }[scope]
    models: Final = (alias, target) if request_alias else (target,)
    keys: Final = (
        _counter("api_key", auth.api_key, "tokens"),
        *(_counter(f"model_per_{scope}", f"{entity}:{name}", "tokens") for name in models),
    )
    await handler.async_log_failure_event(
        {
            "standard_logging_object": {
                "model_group": model,
                "metadata": {
                    "user_api_key_hash": auth.api_key,
                    "user_api_key_team_id": auth.team_id,
                    "user_api_key_project_id": auth.project_id,
                    "user_api_key_org_id": auth.org_id,
                },
            },
            "litellm_params": {"metadata": {"model_group": model, "user_api_key_metadata": auth.metadata}},
            "combined_usage_object": Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        },
        None,
        None,
        None,
    )
    for key in keys:
        assert int(await handler.rate_limits.get(key) or 0) == (0 if reservation_released else 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("metric", ("model_itpm_limit", "model_otpm_limit"))
@pytest.mark.parametrize("limit_alias", (False, True))
async def test_latest_alias_project_io_limits_block_either_name(metric: str, limit_alias: bool) -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    alias: Final = "anthropic/claude-opus-latest"
    target: Final = f"anthropic/{get_model_latest_aliases()['anthropic']['claude-opus-latest']}"
    auth: Final = UserAPIKeyAuth(
        api_key="latest-io-key",
        project_id="latest-io-project",
        project_metadata={metric: {alias if limit_alias else target: 0}},
    )
    with pytest.raises(ProxyRateLimitError) as exc:
        await handler.async_pre_call_hook(
            auth,
            cache,
            {"model": alias, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
            "acompletion",
        )
    assert exc.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("metric", ("model_itpm_limit", "model_otpm_limit"))
@pytest.mark.parametrize("model", ("anthropic/claude-opus-5-5", "anthropic/unknown-model", None))
async def test_latest_alias_project_io_limits_leave_other_requests_unchanged(metric: str, model: str | None) -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth: Final = UserAPIKeyAuth(
        api_key="latest-io-other-key",
        project_id="latest-io-other-project",
        project_metadata={metric: {"anthropic/claude-opus-latest": 0}},
    )
    assert await handler.async_pre_call_hook(auth, cache, {"model": model}, "acompletion") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ("success", "failure", "partial"))
async def test_latest_alias_project_io_reservations_settle_both_counters(event: str) -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache),
        time_provider=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    alias: Final = "anthropic/claude-opus-latest"
    target: Final = f"anthropic/{get_model_latest_aliases()['anthropic']['claude-opus-latest']}"
    auth: Final = UserAPIKeyAuth(
        api_key="latest-io-settle-key",
        project_id="latest-io-settle-project",
        project_metadata={metric: {alias: 10000, target: 10000} for metric in ("model_itpm_limit", "model_otpm_limit")},
    )
    await handler.async_pre_call_hook(
        auth, cache, {"model": alias, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}, "acompletion"
    )
    stash: Final = get_request_stash()
    assert stash is not None
    for scope, reserved in (
        ("model_per_project_itpm", stash.itpm_reserved_tokens),
        ("model_per_project_otpm", stash.otpm_reserved_tokens),
    ):
        assert reserved > 0
        for model in (alias, target):
            counter: Final = _counter(scope, f"{auth.project_id}:{model}", "tokens")
            assert await handler.rate_limits.get(counter) == reserved
    usage: Final = Usage(
        prompt_tokens=3, completion_tokens=2, total_tokens=5, prompt_tokens_details={"cached_tokens": 1}
    )
    kwargs: Final = {
        "standard_logging_object": {
            "model_group": alias,
            "metadata": {"user_api_key_hash": auth.api_key, "user_api_key_project_id": auth.project_id},
        },
        "litellm_params": {"metadata": {"model_group": alias}},
        **({"combined_usage_object": usage} if event == "partial" else {}),
    }
    if event == "success":
        await handler.async_log_success_event(kwargs, ModelResponse(model=target, usage=usage), None, None)
    else:
        await handler.async_log_failure_event(kwargs, None, None, None)
    for scope in ("model_per_project_itpm", "model_per_project_otpm"):
        for model in (alias, target):
            counter: Final = _counter(scope, f"{auth.project_id}:{model}", "tokens")
            assert int(await handler.rate_limits.get(counter) or 0) == (0 if event == "failure" else 2)


@pytest.mark.asyncio
async def test_latest_alias_project_io_frame_reservations_charge_both_names() -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    alias: Final = "anthropic/claude-opus-latest"
    target: Final = f"anthropic/{get_model_latest_aliases()['anthropic']['claude-opus-latest']}"
    auth: Final = UserAPIKeyAuth(
        api_key="latest-frame-key",
        project_id="latest-frame-project",
        project_metadata={metric: {alias: 20, target: 20} for metric in ("model_itpm_limit", "model_otpm_limit")},
    )
    await handler.enforce_project_io_token_quota_for_frame(auth, alias, 3, 2)
    for scope, expected in (("model_per_project_itpm", 3), ("model_per_project_otpm", 2)):
        for model in (alias, target):
            counter: Final = _counter(scope, f"{auth.project_id}:{model}", "tokens")
            assert await handler.rate_limits.get(counter) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "description", [None, "Gateway metadata, not caller input. " * 100], ids=["unlisted", "listed"]
)
@pytest.mark.parametrize("arguments_rewritten", [False, True])
async def test_mcp_description_does_not_change_admission_or_reserved_tokens(
    description: str | None, arguments_rewritten: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    schema: Final = {"type": "object", "properties": {"q": {"type": "string", "description": "Schema text " * 100}}}
    request: Final = MCPPreCallRequestObject(
        tool_name="echo", arguments={"q": "hello"}, tool_description=description, tool_input_schema=schema
    )
    data: Final = TypeAdapter(dict[str, object]).validate_python(logger._convert_mcp_to_llm_format(request, {}))
    messages: Final = data["messages"]
    caller: Final = UserAPIKeyAuth(api_key=hash_token("sk-mcp-description-reservation"), tpm_limit=64)

    if arguments_rewritten:
        data["mcp_arguments"] = {"q": "Transformed arguments " * 100}
    monkeypatch.setattr(litellm, "callbacks", [handler])
    await logger.pre_call_hook(user_api_key_dict=caller, data=data, call_type="call_mcp_tool")

    stash: Final = get_request_stash()
    assert stash is not None
    assert stash.reserved_tokens == 25
    assert _local(handler, _counter("api_key", caller.api_key)) == 25
    assert data["messages"] is messages
    assert data.get("mcp_tool_description") == description
    assert data["mcp_input_schema"] == schema
    assert messages == [
        {
            "role": "user",
            "content": "Tool: echo\nArguments: {'q': 'hello'}",
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "description", [None, "Gateway metadata, not caller input. " * 100], ids=["unlisted", "listed"]
)
@pytest.mark.parametrize("itpm_limit,otpm_limit", [(64, 4096), (4096, 64), (4096, 4096)])
@pytest.mark.parametrize("arguments_rewritten", [False, True])
async def test_mcp_description_preserves_project_input_and_output_reservations(
    description: str | None,
    itpm_limit: int,
    otpm_limit: int,
    arguments_rewritten: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    schema: Final = {"type": "object", "properties": {"q": {"type": "string", "description": "Schema text " * 100}}}
    request: Final = MCPPreCallRequestObject(
        tool_name="echo", arguments={"q": "hello"}, tool_description=description, tool_input_schema=schema
    )
    data: Final = TypeAdapter(dict[str, object]).validate_python(logger._convert_mcp_to_llm_format(request, {}))
    messages: Final = data["messages"]
    base_data: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": "Tool: echo\nArguments: {'q': 'hello'}"}]
    }
    expected_input: Final = estimate_precise_input_tokens(handler, base_data, "mcp-tool-call", "call_mcp_tool")
    expected_output: Final = no_max_tokens_output_floor(otpm_limit)
    expected_combined: Final = estimate_tokens_for_request(
        handler, base_data, min_configured_tpm_limit=4096, call_type="call_mcp_tool"
    )
    caller: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-mcp-project-reservation"),
        tpm_limit=4096,
        project_id="mcp-project-reservation",
        project_metadata={
            "model_itpm_limit": {"mcp-tool-call": itpm_limit},
            "model_otpm_limit": {"mcp-tool-call": otpm_limit},
        },
    )

    if arguments_rewritten:
        data["mcp_arguments"] = {"q": "Transformed arguments " * 100}
    monkeypatch.setattr(litellm, "callbacks", [handler])
    await logger.pre_call_hook(user_api_key_dict=caller, data=data, call_type="call_mcp_tool")

    stash: Final = get_request_stash()
    assert stash is not None
    assert (stash.reserved_tokens, stash.itpm_reserved_tokens, stash.otpm_reserved_tokens) == (
        expected_combined,
        expected_input,
        expected_output,
    )
    assert _local(handler, _counter("model_per_project_itpm", f"{caller.project_id}:mcp-tool-call")) == expected_input
    assert _local(handler, _counter("model_per_project_otpm", f"{caller.project_id}:mcp-tool-call")) == expected_output
    assert data["messages"] is messages
    assert data.get("mcp_tool_description") == description
    assert data["mcp_input_schema"] == schema
    assert messages == [
        {
            "role": "user",
            "content": "Tool: echo\nArguments: {'q': 'hello'}",
        }
    ]


def test_llm_tpm_estimation_still_counts_messages_with_mcp_metadata() -> None:
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    data: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": "x" * 400}],
        "max_tokens": 1,
        "mcp_tool_name": "echo",
        "mcp_arguments": {},
    }
    assert estimate_tokens_for_request(handler, data, call_type="acompletion") == 101


@pytest.mark.parametrize(
    ("instructions", "call_type"),
    [
        pytest.param({"system": "x" * 400}, "anthropic_messages", id="messages-system-string"),
        pytest.param(
            {"system": [{"type": "text", "text": "x" * 300}, {"type": "text", "text": "x" * 100}]},
            "anthropic_messages",
            id="messages-system-blocks",
        ),
        pytest.param({"instructions": "x" * 400}, "aresponses", id="responses-instructions"),
    ],
)
def test_tpm_reservation_counts_instruction_text_outside_the_messages(
    instructions: dict[str, object], call_type: str
) -> None:
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    conversation: Final[dict[str, object]] = (
        {"input": "x" * 40, "max_output_tokens": 16}
        if call_type == "aresponses"
        else {"messages": [{"role": "user", "content": "x" * 40}], "max_tokens": 16}
    )
    without: Final = estimate_tokens_for_request(handler, conversation, call_type=call_type)
    reserved: Final = estimate_tokens_for_request(handler, {**conversation, **instructions}, call_type=call_type)
    assert (without, reserved) == (10 + 16, 110 + 16), "400 characters of instructions are 100 more tokens"
    python_estimate: Final = estimate_input_and_output_tokens({**conversation, **instructions}, call_type=call_type)
    assert python_estimate == (110, 16), "the estimator that serves media requests counts the same text"


def test_itpm_reservation_counts_the_system_prompt_of_a_messages_request() -> None:
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), counted_models_resolver=lambda model, team_id: (model,)
    )
    system: Final = "Always answer in one short word. " * 50
    messages: Final = [{"role": "user", "content": "Say ok."}]
    as_messages_request: Final = estimate_precise_input_tokens(
        handler, {"system": system, "messages": messages}, "gpt-4o", "anthropic_messages"
    )
    as_chat_request: Final = estimate_precise_input_tokens(
        handler, {"messages": [{"role": "system", "content": system}, *messages]}, "gpt-4o", "acompletion"
    )
    assert as_messages_request == as_chat_request
    assert as_messages_request > estimate_precise_input_tokens(
        handler, {"messages": messages}, "gpt-4o", "anthropic_messages"
    )


@pytest.mark.asyncio
async def test_unconverted_mcp_request_keeps_its_reservation() -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    caller: Final = UserAPIKeyAuth(api_key=hash_token("sk-raw-mcp-request"), tpm_limit=64)
    data: Final[dict[str, object]] = {"name": "echo", "arguments": {"q": "hello"}, "server_id": "fixture"}

    await handler.async_pre_call_hook(user_api_key_dict=caller, cache=cache, data=data, call_type="call_mcp_tool")

    stash: Final = get_request_stash()
    assert stash is not None
    assert stash.reserved_tokens == 16
    assert _local(handler, _counter("api_key", caller.api_key)) == 16


@pytest.mark.asyncio
async def test_a_rest_mcp_tool_request_and_its_tool_call_spend_one_request_of_the_keys_rpm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.mcp_server.utils import build_synthetic_mcp_request
    from litellm.proxy.proxy_server import ProxyConfig

    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    logger: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    monkeypatch.setattr(litellm, "callbacks", [handler])
    caller: Final = UserAPIKeyAuth(api_key=hash_token("rest-mcp-rpm"), rpm_limit=2)

    await ProxyBaseLLMRequestProcessing(
        data={"name": "add", "arguments": {"a": 1}, "server_id": "math"}
    ).common_processing_pre_call_logic(
        request=build_synthetic_mcp_request(path="/mcp-rest/tools/call"),
        general_settings={},
        user_api_key_dict=caller,
        proxy_logging_obj=logger,
        proxy_config=ProxyConfig(),
        route_type="call_mcp_tool",
        skip_guardrails=True,
    )
    await logger.pre_call_hook(
        user_api_key_dict=caller,
        data=logger.convert_mcp_to_llm_format(MCPPreCallRequestObject(tool_name="add", arguments={"a": 1}), {}),
        call_type="call_mcp_tool",
    )

    assert _local(handler, _counter("api_key", caller.api_key, "requests")) == 1


@pytest.mark.asyncio
async def test_async_log_failure_event_v3():
    """
    async_log_failure_event releases exactly this request's slot id: the
    first release removes it, and repeated or unknown-slot releases are
    no-ops that can never free another request's slot (releasing more than
    was acquired is what previously let concurrency exceed the limit).
    """
    _api_key = hash_token("sk-98765")
    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(api_key=_api_key, max_parallel_requests=2)
    counter_key = RateLimitScope("api_key", _api_key).gauge
    kwargs = {"standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}}}
    requests = {name: contextvars.copy_context() for name in ("a", "b")}

    async def admit() -> None:
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=local_cache, data={"model": "gpt-3.5-turbo"}, call_type=""
        )

    async def fail() -> None:
        await parallel_request_handler.async_log_failure_event(
            kwargs=kwargs, response_obj=None, start_time=None, end_time=None
        )

    async def in_request(name: str, step) -> None:
        await asyncio.create_task(step(), context=requests[name])

    def in_flight() -> int:
        return _gauge_in_flight(parallel_request_handler, _local(parallel_request_handler, counter_key))

    await in_request("a", admit)
    await in_request("b", admit)
    assert in_flight() == 2

    await in_request("a", fail)
    assert requests["a"].run(get_request_stash).parallel_slot is None
    assert in_flight() == 1

    for _ in range(2):
        await in_request("a", fail)
    await fail()
    assert in_flight() == 1

    await in_request("b", fail)
    assert in_flight() == 0


@pytest.mark.asyncio
async def test_failure_event_without_acquired_slot_does_not_release_v3():
    """
    Failure callbacks also fire for requests rejected at pre-call, which never
    acquired a parallel slot. Releasing on those frees a slot still owned by
    another in-flight request, so every 429 would raise effective concurrency
    above the configured limit. Without the acquired-slot marker the gauge
    must stay untouched.
    """
    _api_key = hash_token("sk-98765")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    counter_key = RateLimitScope("api_key", _api_key).gauge

    _seed_max_parallel_requests_slots(handler, counter_key, ["slot-a", "slot-b", "slot-c"])

    await handler.async_log_failure_event(
        kwargs={"standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}}},
        response_obj=None,
        start_time=None,
        end_time=None,
    )
    assert _gauge_in_flight(handler, _local(handler, counter_key)) == 3


@pytest.mark.asyncio
async def test_max_parallel_requests_not_reset_by_window_roll_v3():
    """
    max_parallel_requests is a concurrency gauge, not a windowed counter: the
    rate-limit window rolling over must not reset it while requests are still
    in flight. Previously the gauge shared the sliding-window reset with
    RPM/TPM, so every window roll forgot all in-flight requests and admitted
    a fresh batch of `limit` on top of what was still running.
    """
    controller = TimeController()
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
        time_provider=controller.now,
    )
    _api_key = hash_token("sk-98765")
    user_api_key_dict = UserAPIKeyAuth(api_key=_api_key, max_parallel_requests=2)

    for _ in range(2):
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-3.5-turbo"},
            call_type="",
        )

    controller.advance(handler.window_size + 1)

    with pytest.raises(HTTPException) as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-3.5-turbo"},
            call_type="",
        )
    assert exc_info.value.status_code == 429
    assert "max_parallel_requests" in exc_info.value.detail


@pytest.mark.asyncio
async def test_rejected_request_does_not_consume_parallel_slot_v3():
    """
    A 429-rejected request must not occupy a parallel-request slot: nothing
    ever releases a slot for a request that was never admitted, so the old
    increment-then-check behavior wedged the gauge above the limit and
    rejected requests that should have been admitted after a release.
    """
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    _api_key = hash_token("sk-98765")
    user_api_key_dict = UserAPIKeyAuth(api_key=_api_key, max_parallel_requests=1)

    admitted_data: dict[str, Any] = {"model": "gpt-3.5-turbo"}
    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=admitted_data,
        call_type="",
    )
    assert "metadata" not in admitted_data
    acquisition = get_request_stash().parallel_slot
    assert acquisition is not None
    assert isinstance(acquisition["slot_id"], str) and acquisition["slot_id"]
    assert acquisition["gauges"] == (RateLimitScope("api_key", _api_key),)

    for _ in range(3):
        with pytest.raises(HTTPException):
            await handler.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                cache=local_cache,
                data={"model": "gpt-3.5-turbo"},
                call_type="",
            )
    assert get_request_stash().parallel_slot == acquisition

    await handler.async_log_failure_event(
        kwargs={
            "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )


# Redis Cluster Compatibility Tests


@pytest.mark.asyncio
async def test_should_rate_limit_only_called_when_limits_exist_v3():
    """
    Test that should_rate_limit is only called when actual rate limits are configured.
    This verifies the optimization that avoids unnecessary rate limit checks.
    """
    _api_key = "sk-98765"
    _api_key = hash_token(_api_key)
    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    should_rate_limit_called = False

    # Test 1: No rate limits configured - should_rate_limit should NOT be called
    should_rate_limit_called = False
    user_api_key_dict_no_limits = UserAPIKeyAuth(
        api_key=_api_key,
        user_id="test_user",
        team_id="test_team",
        end_user_id="test_end_user",
        # No rpm_limit, tpm_limit, max_parallel_requests, etc.
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict_no_limits,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )
    should_rate_limit_called = _rate_limits_checked()

    assert not should_rate_limit_called, "should_rate_limit should not be called when no rate limits are configured"

    # Test 2: API key rate limits configured - should_rate_limit SHOULD be called
    should_rate_limit_called = False
    user_api_key_dict_with_api_limits = UserAPIKeyAuth(
        api_key=_api_key,
        rpm_limit=100,  # Rate limit configured
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict_with_api_limits,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )
    should_rate_limit_called = _rate_limits_checked()

    assert should_rate_limit_called, "should_rate_limit should be called when API key rate limits are configured"

    # Test 3: User rate limits configured - should_rate_limit SHOULD be called
    should_rate_limit_called = False
    user_api_key_dict_with_user_limits = UserAPIKeyAuth(
        api_key=_api_key,
        user_id="test_user",
        user_tpm_limit=1000,  # User rate limit configured
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict_with_user_limits,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )
    should_rate_limit_called = _rate_limits_checked()

    assert should_rate_limit_called, "should_rate_limit should be called when user rate limits are configured"

    # Test 4: Team rate limits configured - should_rate_limit SHOULD be called
    should_rate_limit_called = False
    user_api_key_dict_with_team_limits = UserAPIKeyAuth(
        api_key=_api_key,
        team_id="test_team",
        team_rpm_limit=500,  # Team rate limit configured
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict_with_team_limits,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )
    should_rate_limit_called = _rate_limits_checked()

    assert should_rate_limit_called, "should_rate_limit should be called when team rate limits are configured"

    # Test 5: End user rate limits configured - should_rate_limit SHOULD be called
    should_rate_limit_called = False
    user_api_key_dict_with_end_user_limits = UserAPIKeyAuth(
        api_key=_api_key,
        end_user_id="test_end_user",
        end_user_rpm_limit=200,  # End user rate limit configured
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict_with_end_user_limits,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )
    should_rate_limit_called = _rate_limits_checked()

    assert should_rate_limit_called, "should_rate_limit should be called when end user rate limits are configured"

    # Test 6: Max parallel requests configured - should_rate_limit SHOULD be called
    should_rate_limit_called = False
    user_api_key_dict_with_parallel_limits = UserAPIKeyAuth(
        api_key=_api_key,
        max_parallel_requests=5,  # Max parallel requests configured
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict_with_parallel_limits,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )
    should_rate_limit_called = _rate_limits_checked()

    assert should_rate_limit_called, "should_rate_limit should be called when max parallel requests are configured"


@pytest.mark.asyncio
async def test_model_specific_rate_limits_only_called_when_configured_v3():
    """
    Test that model-specific rate limits only trigger should_rate_limit when actually configured for the requested model.
    """

    _api_key = "sk-98765"
    _api_key = hash_token(_api_key)
    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    should_rate_limit_called = False

    # Test 1: Model-specific rate limits configured but for different model - should NOT be called
    should_rate_limit_called = False
    user_api_key_dict_with_model_limits = UserAPIKeyAuth(
        api_key=_api_key,
        metadata={"model_tpm_limit": {"gpt-4": 1000}},  # Rate limit for gpt-4, not gpt-3.5-turbo
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict_with_model_limits,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},  # Requesting different model
        call_type="",
    )
    should_rate_limit_called = _rate_limits_checked()

    assert not should_rate_limit_called, (
        "should_rate_limit should not be called when model-specific limits don't match requested model"
    )

    # Test 2: Model-specific rate limits configured for requested model - SHOULD be called
    should_rate_limit_called = False
    user_api_key_dict_with_matching_model_limits = UserAPIKeyAuth(
        api_key=_api_key,
        metadata={"model_tpm_limit": {"gpt-3.5-turbo": 1000}},  # Rate limit for requested model
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict_with_matching_model_limits,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},  # Requesting same model
        call_type="",
    )
    should_rate_limit_called = _rate_limits_checked()

    assert should_rate_limit_called, (
        "should_rate_limit should be called when model-specific limits match requested model"
    )


@pytest.mark.asyncio
async def test_tpm_api_key_rate_limits_v3():

    _api_key = "sk-98765"
    _api_key_hash = hash_token(_api_key)
    model = "gpt-3.5-turbo"
    rpm_limit = 2
    tpm_limit = 2

    rpms = {model: rpm_limit}
    tpms = {model: tpm_limit}

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key_hash,
        key_alias=_api_key,
        rpm_limit_per_model=rpms,
        tpm_limit_per_model=tpms,
        models=[],
    )

    user_api_key_dict.metadata["model_tpm_limit"] = tpms
    user_api_key_dict.metadata["model_rpm_limit"] = rpms

    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": model},
        call_type="",
    )
    await parallel_request_handler.async_log_success_event(
        {
            "standard_logging_object": {"model_group": model, "metadata": {"user_api_key_hash": _api_key_hash}},
            "litellm_params": {"metadata": {"model_group": model, "user_api_key_metadata": user_api_key_dict.metadata}},
        },
        ModelResponse(model=model, usage=Usage(prompt_tokens=10, completion_tokens=10, total_tokens=20)),
        None,
        None,
    )

    # Test the pre-call hook
    error = None
    with pytest.raises(HTTPException) as exc_info:
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": model},
            call_type="",
        )
    captured_descriptors = rate_limit_descriptors()
    e = exc_info.value
    error = e
    assert e.status_code == 429
    assert "rate_limit_type" in e.headers
    assert e.headers.get("rate_limit_type") == "tokens"
    assert "retry-after" in e.headers

    assert error is not None, "An Exception must be thrown"
    assert captured_descriptors is not None, "Rate limit descriptors should be captured"

    model_per_key_descriptor = None
    for descriptor in captured_descriptors:
        if descriptor["key"] == "model_per_key":
            model_per_key_descriptor = descriptor
            break

    assert model_per_key_descriptor is not None, "Api-Key descriptor should be present"
    assert model_per_key_descriptor["value"] == f"{_api_key_hash}:{model}", (
        "Api-Key value should combine api_key and model"
    )
    assert model_per_key_descriptor["rate_limit"]["requests_per_unit"] == rpm_limit, "Api-Key RPM limit should be set"
    assert model_per_key_descriptor["rate_limit"]["tokens_per_unit"] == tpm_limit, "Api-Key TPM limit should be set"


@pytest.mark.asyncio
async def test_rpm_api_key_rate_limits_v3():

    _api_key = "sk-98765"
    _api_key_hash = hash_token(_api_key)
    model = "gpt-3.5-turbo"
    rpm_limit = 2
    tpm_limit = 2

    rpms = {model: rpm_limit}
    tpms = {model: tpm_limit}

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key_hash,
        key_alias=_api_key,
        rpm_limit_per_model=rpms,
        tpm_limit_per_model=tpms,
        models=[],
    )

    user_api_key_dict.metadata["model_tpm_limit"] = tpms
    user_api_key_dict.metadata["model_rpm_limit"] = rpms

    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    for _ in range(rpm_limit):
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": model},
            call_type="",
        )

    # Test the pre-call hook
    error = None
    with pytest.raises(HTTPException) as exc_info:
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": model},
            call_type="",
        )
    captured_descriptors = rate_limit_descriptors()
    e = exc_info.value
    error = e
    assert e.status_code == 429
    assert "rate_limit_type" in e.headers
    assert e.headers.get("rate_limit_type") == "requests"
    assert "retry-after" in e.headers

    assert error is not None, "An Exception must be thrown"
    assert captured_descriptors is not None, "Rate limit descriptors should be captured"

    model_per_key_descriptor = None
    for descriptor in captured_descriptors:
        if descriptor["key"] == "model_per_key":
            model_per_key_descriptor = descriptor
            break

    assert model_per_key_descriptor is not None, "Api-Key descriptor should be present"
    assert model_per_key_descriptor["value"] == f"{_api_key_hash}:{model}", (
        "Api-Key value should combine api_key and model"
    )
    assert model_per_key_descriptor["rate_limit"]["requests_per_unit"] == rpm_limit, "Api-Key RPM limit should be set"
    assert model_per_key_descriptor["rate_limit"]["tokens_per_unit"] == tpm_limit, "Api-Key TPM limit should be set"


@pytest.mark.asyncio
async def test_team_member_rate_limits_v3():
    """
    Test that team member RPM/TPM rate limits are properly applied for team member combinations.
    """
    _api_key = "sk-98765"
    _api_key = hash_token(_api_key)
    _team_id = "team_123"
    _user_id = "user_456"

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        team_id=_team_id,
        user_id=_user_id,
        team_member_rpm_limit=10,
        team_member_tpm_limit=1000,
    )

    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    # Test the pre-call hook

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )
    captured_descriptors = rate_limit_descriptors()

    # Verify team member descriptor was created
    assert captured_descriptors is not None, "Rate limit descriptors should be captured"

    team_member_descriptor = None
    for descriptor in captured_descriptors:
        if descriptor["key"] == "team_member":
            team_member_descriptor = descriptor
            break

    assert team_member_descriptor is not None, "Team member descriptor should be present"
    assert team_member_descriptor["value"] == f"{_team_id}:{_user_id}", (
        "Team member value should combine team_id and user_id"
    )
    assert team_member_descriptor["rate_limit"]["requests_per_unit"] == 10, "Team member RPM limit should be set"
    assert team_member_descriptor["rate_limit"]["tokens_per_unit"] == 1000, "Team member TPM limit should be set"


@pytest.mark.asyncio
async def test_team_member_rate_limits_v3_raises_429_when_over_limit(monkeypatch):
    """
    When should_rate_limit reports OVER_LIMIT for the team_member descriptor, the
    pre-call hook raises HTTP 429 with rate_limit headers — same contract as
    test_rpm_api_key_rate_limits_v3 / test_tpm_api_key_rate_limits_v3.
    """
    _api_key = hash_token("sk-98765")
    _team_id = "team_123"
    _user_id = "user_456"

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        team_id=_team_id,
        user_id=_user_id,
        team_member_rpm_limit=10,
        team_member_tpm_limit=1000,
    )

    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    for _ in range(10):
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-3.5-turbo"},
            call_type="",
        )

    error = None
    with pytest.raises(HTTPException) as exc_info:
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-3.5-turbo"},
            call_type="",
        )
    captured_descriptors = rate_limit_descriptors()
    e = exc_info.value
    error = e
    assert e.status_code == 429
    assert "rate_limit_type" in e.headers
    assert e.headers.get("rate_limit_type") == "requests"
    assert "retry-after" in e.headers

    assert error is not None, "An Exception must be thrown"
    assert captured_descriptors is not None, "Rate limit descriptors should be captured"
    team_member_descriptor = None
    for descriptor in captured_descriptors:
        if descriptor["key"] == "team_member":
            team_member_descriptor = descriptor
            break
    assert team_member_descriptor is not None
    assert team_member_descriptor["value"] == f"{_team_id}:{_user_id}"


@pytest.mark.asyncio
async def test_dynamic_rate_limiting_v3(monkeypatch):
    """
    Test that dynamic rate limiting only enforces limits when model has failures.

    When rpm_limit_type is set to "dynamic":
    - If model has no failures, rate limits should NOT be enforced (allow exceeding)
    - If model has failures above threshold, rate limits SHOULD be enforced
    """
    _api_key = "sk-98765"
    _api_key_hash = hash_token(_api_key)
    model = "gpt-3.5-turbo"

    # Set a low RPM limit to make testing easier
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key_hash,
        rpm_limit=2,
        metadata={"rpm_limit_type": "dynamic"},
    )

    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    router = Router(
        model_list=[
            {"model_name": model, "litellm_params": {"model": model}, "model_info": {"id": "dynamic-deployment"}}
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)

    # Test 1: No failures - rate limits should NOT be enforced (rpm_limit should be None)

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": model},
        call_type="",
    )
    captured_descriptors = rate_limit_descriptors() or []

    # Find the API key descriptor
    api_key_descriptor = None
    for descriptor in captured_descriptors:
        if descriptor["key"] == "api_key":
            api_key_descriptor = descriptor
            break

    assert api_key_descriptor is not None, "API key descriptor should be present"
    assert api_key_descriptor["rate_limit"]["requests_per_unit"] is None, (
        "RPM limit should be None when dynamic mode and no failures"
    )

    # Test 2: With failures - rate limits SHOULD be enforced (rpm_limit should be set)

    for _ in range(DYNAMIC_RATE_LIMIT_ERROR_THRESHOLD_PER_MINUTE + 1):
        router.health().record_failure("dynamic-deployment", Exception("deployment failure"), 500)
    captured_descriptors.clear()

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": model},
        call_type="",
    )
    captured_descriptors = rate_limit_descriptors() or []

    # Find the API key descriptor again
    api_key_descriptor = None
    for descriptor in captured_descriptors:
        if descriptor["key"] == "api_key":
            api_key_descriptor = descriptor
            break

    assert api_key_descriptor is not None, "API key descriptor should be present"
    assert api_key_descriptor["rate_limit"]["requests_per_unit"] == 2, (
        "RPM limit should be enforced when dynamic mode and failures detected"
    )


@pytest.mark.asyncio
async def test_multiple_rate_limits_per_descriptor():
    """
    Test that the IndexError fix works correctly when a descriptor has multiple rate limit types.

    This specifically tests the scenario where:
    1. A descriptor has multiple rate limit types (requests, tokens, max_parallel_requests)
    2. Multiple statuses are generated for a single descriptor
    3. The old floor(i / 2) mapping would fail with IndexError
    4. The new descriptor_key-based lookup works correctly
    """
    _api_key = "sk-98765"
    _api_key_hash = hash_token(_api_key)

    # Create a user with multiple rate limit types to trigger multiple statuses per descriptor
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key_hash,
        rpm_limit=2,  # requests limit
        tpm_limit=10,  # tokens limit
        max_parallel_requests=1,  # parallel requests limit
    )

    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    # This simulates the case where we have more statuses than descriptors due to multiple rate limit types

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )

    # Test the pre-call hook - this should raise HTTPException but NOT IndexError
    with pytest.raises(HTTPException) as exc_info:
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-3.5-turbo"},
            call_type="",
        )
    captured_descriptors = rate_limit_descriptors()
    assert captured_descriptors is not None
    assert len(captured_descriptors) == 1, "Should have exactly one api_key descriptor"
    assert captured_descriptors[0]["key"] == "api_key", "Descriptor should be for api_key"

    # Verify the exception details are correct and use the descriptor_key approach
    assert exc_info.value.status_code == 429
    assert "Rate limit exceeded for api_key:" in exc_info.value.detail
    assert "max_parallel_requests" in exc_info.value.detail
    assert "Current limit: 1" in exc_info.value.detail
    assert "Remaining: 0" in exc_info.value.detail  # max(0, -1) = 0

    # Verify headers are set correctly
    assert exc_info.value.headers.get("rate_limit_type") == "max_parallel_requests"
    assert "retry-after" in exc_info.value.headers
    assert "reset_at" in exc_info.value.headers


@pytest.mark.asyncio
async def test_tokens_charged_before_any_admission_count_against_the_next_request():
    api_key: Final = hash_token("sk-relay-first")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    await handler.async_log_success_event(
        {"standard_logging_object": {"metadata": {"user_api_key_hash": api_key}}},
        ModelResponse(usage=Usage(prompt_tokens=1092, completion_tokens=0, total_tokens=1092)),
        None,
        None,
    )

    with pytest.raises(HTTPException) as refused:
        await handler.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=api_key, tpm_limit=1000),
            cache=local_cache,
            data={"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "hi"}]},
            call_type="completion",
        )
    assert refused.value.status_code == 429
    assert refused.value.headers.get("rate_limit_type") == "tokens"


@pytest.mark.asyncio
async def test_agent_level_rate_limit_descriptors():
    """
    Test that agent-level rate limit descriptors are created when
    an agent has rpm_limit and/or tpm_limit configured.
    """
    from unittest.mock import patch

    from litellm.types.agents import AgentResponse

    _api_key = "sk-98765"
    _api_key = hash_token(_api_key)
    _agent_id = "agent_abc123"

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        agent_id=_agent_id,
    )

    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    mock_agent = AgentResponse(
        agent_id=_agent_id,
        agent_name="test-agent",
        agent_card_params={"name": "Test Agent"},
        rpm_limit=50,
        tpm_limit=5000,
    )

    with patch(
        "litellm.proxy.agent_endpoints.agent_registry.global_agent_registry.get_agent_by_id",
        return_value=mock_agent,
    ):
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-4"},
            call_type="",
        )
    captured_descriptors = rate_limit_descriptors()

    assert captured_descriptors is not None

    agent_descriptor = None
    for d in captured_descriptors:
        if d["key"] == "agent":
            agent_descriptor = d
            break

    assert agent_descriptor is not None, "Agent descriptor should be present"
    assert agent_descriptor["value"] == _agent_id
    assert agent_descriptor["rate_limit"]["requests_per_unit"] == 50
    assert agent_descriptor["rate_limit"]["tokens_per_unit"] == 5000


@pytest.mark.asyncio
async def test_agent_session_rate_limit_descriptors():
    """
    Test that session-level rate limit descriptors are created when
    an agent has session_rpm_limit/session_tpm_limit and a session_id is present.
    """
    from unittest.mock import patch

    from litellm.types.agents import AgentResponse

    _api_key = "sk-98765"
    _api_key = hash_token(_api_key)
    _agent_id = "agent_abc123"
    _session_id = "sess_xyz789"

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        agent_id=_agent_id,
    )

    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    mock_agent = AgentResponse(
        agent_id=_agent_id,
        agent_name="test-agent",
        agent_card_params={"name": "Test Agent"},
        session_rpm_limit=10,
        session_tpm_limit=1000,
    )

    with patch(
        "litellm.proxy.agent_endpoints.agent_registry.global_agent_registry.get_agent_by_id",
        return_value=mock_agent,
    ):
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={
                "model": "gpt-4",
                "metadata": {"session_id": _session_id},
            },
            call_type="",
        )
    captured_descriptors = rate_limit_descriptors()

    assert captured_descriptors is not None

    session_descriptor = None
    for d in captured_descriptors:
        if d["key"] == "agent_session":
            session_descriptor = d
            break

    assert session_descriptor is not None, "Agent session descriptor should be present"
    assert session_descriptor["value"] == f"{_agent_id}:{_session_id}"
    assert session_descriptor["rate_limit"]["requests_per_unit"] == 10
    assert session_descriptor["rate_limit"]["tokens_per_unit"] == 1000


@pytest.mark.asyncio
async def test_agent_session_rate_limit_skipped_without_session_id():
    """
    Test that session-level rate limit descriptors are NOT created
    when no session_id is available in the request.
    """
    from unittest.mock import patch

    from litellm.types.agents import AgentResponse

    _api_key = "sk-98765"
    _api_key = hash_token(_api_key)
    _agent_id = "agent_abc123"

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        agent_id=_agent_id,
    )

    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    mock_agent = AgentResponse(
        agent_id=_agent_id,
        agent_name="test-agent",
        agent_card_params={"name": "Test Agent"},
        session_rpm_limit=10,
        session_tpm_limit=1000,
    )

    with patch(
        "litellm.proxy.agent_endpoints.agent_registry.global_agent_registry.get_agent_by_id",
        return_value=mock_agent,
    ):
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-4"},
            call_type="",
        )
    captured_descriptors = rate_limit_descriptors()

    # should_rate_limit should not have been called (no agent-level limits, only session limits
    # but no session_id)
    assert captured_descriptors is None, (
        "No descriptors should be created when agent has only session limits but no session_id in request"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ("metadata", "litellm_metadata"))
async def test_agent_rate_limit_from_metadata_agent_id(metadata_field):
    """
    Test that agent rate limits work when agent_id comes from
    request metadata (header) rather than from the API key.
    """
    from unittest.mock import patch

    from litellm.types.agents import AgentResponse

    _api_key = "sk-98765"
    _api_key = hash_token(_api_key)
    _agent_id = "agent_from_header"

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
    )

    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    mock_agent = AgentResponse(
        agent_id=_agent_id,
        agent_name="header-agent",
        agent_card_params={"name": "Header Agent"},
        rpm_limit=25,
        tpm_limit=2500,
    )

    with patch(
        "litellm.proxy.agent_endpoints.agent_registry.global_agent_registry.get_agent_by_id",
        return_value=mock_agent,
    ):
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={
                "model": "gpt-4",
                metadata_field: {"agent_id": _agent_id},
            },
            call_type="",
        )
    captured_descriptors = rate_limit_descriptors()

    assert captured_descriptors is not None

    agent_descriptor = None
    for d in captured_descriptors:
        if d["key"] == "agent":
            agent_descriptor = d
            break

    assert agent_descriptor is not None, "Agent descriptor should be created from metadata agent_id"
    assert agent_descriptor["value"] == _agent_id
    assert agent_descriptor["rate_limit"]["requests_per_unit"] == 25


@pytest.mark.asyncio
async def test_agent_both_agent_and_session_rate_limits():
    """
    Test that both agent-level and session-level descriptors are created
    when both types of limits are configured on the agent.
    """
    from unittest.mock import patch

    from litellm.types.agents import AgentResponse

    _api_key = "sk-98765"
    _api_key = hash_token(_api_key)
    _agent_id = "agent_dual"
    _session_id = "sess_dual"

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        agent_id=_agent_id,
    )

    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    mock_agent = AgentResponse(
        agent_id=_agent_id,
        agent_name="dual-agent",
        agent_card_params={"name": "Dual Agent"},
        rpm_limit=100,
        tpm_limit=10000,
        session_rpm_limit=20,
        session_tpm_limit=2000,
    )

    with patch(
        "litellm.proxy.agent_endpoints.agent_registry.global_agent_registry.get_agent_by_id",
        return_value=mock_agent,
    ):
        await parallel_request_handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={
                "model": "gpt-4",
                "metadata": {"session_id": _session_id},
            },
            call_type="",
        )
    captured_descriptors = rate_limit_descriptors()

    assert captured_descriptors is not None

    agent_descriptor = None
    session_descriptor = None
    for d in captured_descriptors:
        if d["key"] == "agent":
            agent_descriptor = d
        elif d["key"] == "agent_session":
            session_descriptor = d

    assert agent_descriptor is not None, "Agent-level descriptor should be present"
    assert agent_descriptor["rate_limit"]["requests_per_unit"] == 100
    assert agent_descriptor["rate_limit"]["tokens_per_unit"] == 10000

    assert session_descriptor is not None, "Session-level descriptor should be present"
    assert session_descriptor["value"] == f"{_agent_id}:{_session_id}"
    assert session_descriptor["rate_limit"]["requests_per_unit"] == 20
    assert session_descriptor["rate_limit"]["tokens_per_unit"] == 2000


@pytest.mark.asyncio
async def test_project_model_rate_limits_enforced_v3():
    """
    Regression test: project-level model-specific rate limits must be enforced.

    Bug: When a key belongs to a project that has model_rpm_limit/model_tpm_limit
    in project_metadata, those limits were never checked — only model-level limits
    were applied. This test verifies the fix.
    """
    _api_key = hash_token("sk-project-test")
    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    # Key with project_metadata containing model-specific rate limits
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        project_id="proj-abc123",
        project_metadata={
            "model_rpm_limit": {"gpt-4": 5},
            "model_tpm_limit": {"gpt-4": 1000},
        },
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": "gpt-4"},
        call_type="",
    )
    captured_descriptors = rate_limit_descriptors() or []

    descriptor_keys = [d["key"] for d in captured_descriptors]
    assert "model_per_project" in descriptor_keys, f"Expected model_per_project descriptor, got: {descriptor_keys}"

    model_per_project = next(d for d in captured_descriptors if d["key"] == "model_per_project")
    assert model_per_project["value"] == "proj-abc123:gpt-4"
    assert model_per_project["rate_limit"]["requests_per_unit"] == 5
    assert model_per_project["rate_limit"]["tokens_per_unit"] == 1000


@pytest.mark.asyncio
async def test_project_model_rate_limits_not_triggered_for_other_model_v3():
    """Project model limits should not trigger for a model not in project_metadata."""
    _api_key = hash_token("sk-project-test-2")
    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        project_id="proj-abc123",
        project_metadata={
            "model_rpm_limit": {"gpt-4": 5},
        },
    )

    # Request for gpt-3.5-turbo — project only limits gpt-4
    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )
    captured_descriptors = rate_limit_descriptors() or []

    descriptor_keys = [d["key"] for d in captured_descriptors]
    assert "model_per_project" not in descriptor_keys, (
        f"model_per_project should not be added for unrelated model, got: {descriptor_keys}"
    )


@pytest.mark.asyncio
async def test_project_model_itpm_otpm_limits_enforced_v3():
    """
    Project-level model_itpm_limit/model_otpm_limit must produce distinct
    Bedrock Mantle-style input and output token descriptors.
    """
    _api_key = hash_token("sk-project-io-test")
    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        project_id="proj-mantle",
        project_metadata={
            "model_itpm_limit": {"bedrock_mantle/claude-opus": 20000000},
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 4000000},
        },
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": "bedrock_mantle/claude-opus"},
        call_type="",
    )
    captured_descriptors = rate_limit_descriptors() or []

    descriptor_keys = [d["key"] for d in captured_descriptors]
    assert "model_per_project_itpm" in descriptor_keys
    assert "model_per_project_otpm" in descriptor_keys
    assert "model_per_project" not in descriptor_keys

    itpm_descriptor = next(d for d in captured_descriptors if d["key"] == "model_per_project_itpm")
    otpm_descriptor = next(d for d in captured_descriptors if d["key"] == "model_per_project_otpm")
    assert itpm_descriptor["value"] == "proj-mantle:bedrock_mantle/claude-opus"
    assert itpm_descriptor["rate_limit"]["tokens_per_unit"] == 20000000
    assert otpm_descriptor["value"] == "proj-mantle:bedrock_mantle/claude-opus"
    assert otpm_descriptor["rate_limit"]["tokens_per_unit"] == 4000000


@pytest.mark.asyncio
async def test_project_model_itpm_otpm_limits_not_triggered_for_other_model_v3():
    """Split project limits must not apply to an unrelated model."""
    _api_key = hash_token("sk-project-io-test-2")
    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        project_id="proj-mantle",
        project_metadata={
            "model_itpm_limit": {"bedrock_mantle/claude-opus": 20000000},
        },
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": "gpt-4"},
        call_type="",
    )
    captured_descriptors = rate_limit_descriptors() or []

    descriptor_keys = [d["key"] for d in captured_descriptors]
    assert "model_per_project_itpm" not in descriptor_keys
    assert "model_per_project_otpm" not in descriptor_keys


@pytest.mark.asyncio
async def test_project_model_itpm_and_tpm_limits_coexist_v3():
    """Combined project TPM and split ITPM/OTPM limits are enforced together."""
    _api_key = hash_token("sk-project-io-test-3")
    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        project_id="proj-mantle",
        project_metadata={
            "model_tpm_limit": {"bedrock_mantle/claude-opus": 1000},
            "model_itpm_limit": {"bedrock_mantle/claude-opus": 20000000},
            "model_otpm_limit": {"bedrock_mantle/claude-opus": 4000000},
        },
    )

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": "bedrock_mantle/claude-opus"},
        call_type="",
    )
    captured_descriptors = rate_limit_descriptors() or []

    descriptor_keys = [d["key"] for d in captured_descriptors]
    assert "model_per_project" in descriptor_keys
    assert "model_per_project_itpm" in descriptor_keys
    assert "model_per_project_otpm" in descriptor_keys


@pytest.mark.asyncio
async def test_enforce_project_io_token_quota_for_frame_blocks_over_limit_otpm():
    """VERIA regression: the Responses WebSocket connection-level pre-call
    hook only runs once, but a connection accepts many response.create
    frames. enforce_project_io_token_quota_for_frame is the per-frame check
    that closes that gap; it must reserve against the caller's project OTPM
    limit and reject once a frame's estimated output tokens exceed it."""
    _api_key = hash_token("sk-ws-frame-otpm")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        project_id="proj-mantle-ws",
        project_metadata={"model_otpm_limit": {"gpt-4o": 50}},
    )

    await handler.enforce_project_io_token_quota_for_frame(
        user_api_key_dict=user_api_key_dict,
        requested_model="gpt-4o",
        estimated_input_tokens=1,
        estimated_output_tokens=30,
    )

    with pytest.raises(HTTPException) as exc:
        await handler.enforce_project_io_token_quota_for_frame(
            user_api_key_dict=user_api_key_dict,
            requested_model="gpt-4o",
            estimated_input_tokens=1,
            estimated_output_tokens=30,
        )

    assert exc.value.status_code == 429
    assert "model_per_project_otpm" in str(exc.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["model_itpm_limit", "model_otpm_limit"])
async def test_refunding_a_frame_charge_returns_exactly_that_charge(limit: str) -> None:
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token(f"sk-ws-frame-refund-{limit}"),
        project_id=f"proj-ws-refund-{limit}",
        project_metadata={limit: {"gpt-4o": 50}},
    )

    async def charge():
        return await handler.enforce_project_io_token_quota_for_frame(auth, "gpt-4o", 30, 30)

    refund: Final = await charge()
    assert refund is not None
    await refund(0, 0)

    await charge()
    with pytest.raises(HTTPException) as over_limit:
        await charge()

    assert over_limit.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["model_itpm_limit", "model_otpm_limit"])
async def test_refunding_more_than_was_counted_leaves_no_credit_against_the_limit(limit: str) -> None:
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token(f"sk-ws-frame-overrefund-{limit}"),
        project_id=f"proj-ws-overrefund-{limit}",
        project_metadata={limit: {"gpt-4o": 50}},
    )

    async def charge():
        return await handler.enforce_project_io_token_quota_for_frame(auth, "gpt-4o", 30, 30)

    refund: Final = await charge()
    assert refund is not None
    await refund(0, 0)
    await refund(0, 0)

    await charge()
    with pytest.raises(HTTPException) as over_limit:
        await charge()

    assert over_limit.value.status_code == 429


@pytest.mark.asyncio
async def test_enforce_project_io_token_quota_for_frame_noop_without_project_limits():
    """A key with no project ITPM/OTPM configured must never be blocked by
    the per-frame check (no descriptors to reserve against)."""
    _api_key = hash_token("sk-ws-frame-no-limits")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(api_key=_api_key)

    assert (
        await handler.enforce_project_io_token_quota_for_frame(
            user_api_key_dict=user_api_key_dict,
            requested_model="gpt-4o",
            estimated_input_tokens=10_000_000,
            estimated_output_tokens=10_000_000,
        )
        is None
    )


@pytest.mark.asyncio
async def test_pre_call_hook_keeps_internal_stash_out_of_request_body():
    """Regression for #27001 / #35197: the limiter's per-request bookkeeping
    must never touch the outgoing request body — no top-level keys and no
    created or mutated ``metadata`` / ``litellm_metadata`` buckets. The
    reservation must land on the ContextVar stash instead."""
    import copy

    _api_key = hash_token("sk-leak-regression")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        tpm_limit=1000,
        rpm_limit=5,
    )
    local_cache = DualCache()
    parallel_request_handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
    )

    data: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 10,
        "litellm_call_id": "stash-regression-call",
    }
    body_before = copy.deepcopy(data)

    await parallel_request_handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=data,
        call_type="completion",
    )

    assert data == body_before

    stash = get_request_stash()
    assert stash is not None
    assert stash.reserved_tokens > 0
    assert stash.reserved_model == RateLimitedModel(requested="gpt-4o-mini", group="gpt-4o-mini")
    assert stash.reserved_scopes == frozenset({("api_key", _api_key)})


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_metadata", [None, {"user_tag": "campaign-42"}])
async def test_responses_route_body_untouched_by_pre_call_hook(caller_metadata):
    """Regression for #35197: on routes where ``metadata`` is a provider
    request parameter (Responses API), the pre-call hook must forward the
    body byte-identical — creating or adding to ``metadata`` /
    ``litellm_metadata`` produced upstream HTTP 400s."""
    import copy

    _api_key = hash_token("sk-responses-regression")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        tpm_limit=100000,
        rpm_limit=5,
    )
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
    )

    data: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "input": "hello",
        "litellm_call_id": "responses-regression-call",
    }
    if caller_metadata is not None:
        data["metadata"] = dict(caller_metadata)
    body_before = copy.deepcopy(data)

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=data,
        call_type="aresponses",
    )

    assert data == body_before
    if caller_metadata is None:
        assert "metadata" not in data
    else:
        assert data["metadata"] == caller_metadata
    assert "litellm_metadata" not in data

    stash = get_request_stash()
    assert stash is not None
    assert stash.reserved_tokens > 0
    assert stash.rate_limit_response is not None


@pytest.mark.asyncio
async def test_chat_tpm_refund_and_slot_release_via_context_stash(monkeypatch):
    """
    Full chat lifecycle with no body stashing: pre-call reserves TPM tokens
    and acquires a parallel slot on the ContextVar stash; the failure
    callback refunds the reservation and frees the slot exactly once — a
    second failure callback for the same request must not double-refund the
    :tokens counter or double-release the gauge.
    """
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    _api_key = hash_token("sk-refund-lifecycle")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        tpm_limit=10_000,
        max_parallel_requests=2,
    )
    tokens_key = _counter("api_key", _api_key)
    parallel_key = RateLimitScope("api_key", _api_key).gauge

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 50,
        },
        call_type="completion",
    )

    reserved = get_request_stash().reserved_tokens
    assert reserved > 0
    assert int(_local(handler, tokens_key) or 0) == reserved
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 1

    kwargs = {"standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}}}
    await handler.async_log_failure_event(kwargs=kwargs, response_obj=None, start_time=None, end_time=None)

    assert int(_local(handler, tokens_key) or 0) == 0
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 0
    assert get_request_stash().reservation_released is True

    await handler.async_log_failure_event(kwargs=kwargs, response_obj=None, start_time=None, end_time=None)
    assert int(_local(handler, tokens_key) or 0) == 0
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 0


@pytest.mark.asyncio
async def test_pre_call_hook_ignores_caller_supplied_stash_values():
    """Caller-supplied bookkeeping lookalikes in the body must not drive a
    TPM refund against an arbitrary scope: the ContextVar stash is the only
    source the refund path reads."""
    user_api_key_dict = UserAPIKeyAuth(api_key=hash_token("sk-no-limits"))
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
    )

    victim_descriptors = [
        {
            "key": "api_key",
            "value": "victim-key-hash",
            "rate_limit": {"tokens_per_unit": 10000, "window_size": 60},
        }
    ]
    injected = {
        "_litellm_tpm_reserved_tokens": 9999,
        "_litellm_rate_limit_descriptors": victim_descriptors,
    }
    data: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": dict(injected),
        "litellm_metadata": dict(injected),
    }

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=data,
        call_type="completion",
    )

    await handler.async_post_call_failure_hook(
        request_data=data,
        original_exception=Exception("boom"),
        user_api_key_dict=user_api_key_dict,
    )

    assert _local(handler, _counter("api_key", "victim-key-hash")) is None
    stash = get_request_stash()
    assert stash is not None
    assert stash.reserved_tokens == 0


@pytest.mark.asyncio
async def test_log_events_from_nested_calls_leave_owner_stash_alone(monkeypatch):
    """
    A nested LiteLLM call made inside the request (LLM-judge guardrail,
    silent experiment) inherits the request context and fires the same global
    logging callbacks with a fresh ``litellm_call_id``. Those callbacks must
    not release the owning request's parallel slot or refund its TPM
    reservation; only events carrying the owner's call id may.
    """
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    _api_key = hash_token("sk-nested-guard")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        tpm_limit=10_000,
        max_parallel_requests=2,
    )
    tokens_key = _counter("api_key", _api_key)
    parallel_key = RateLimitScope("api_key", _api_key).gauge

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 50,
            "litellm_call_id": "owner-call-id",
        },
        call_type="completion",
    )

    stash = get_request_stash()
    assert stash is not None
    assert stash.owner_litellm_call_id == "owner-call-id"
    reserved = stash.reserved_tokens
    assert reserved > 0

    nested_kwargs = {
        "litellm_call_id": "nested-guardrail-call",
        "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
    }
    await handler.async_log_success_event(kwargs=nested_kwargs, response_obj=None, start_time=None, end_time=None)
    await handler.async_log_failure_event(kwargs=nested_kwargs, response_obj=None, start_time=None, end_time=None)

    untouched = get_request_stash()
    assert untouched is not None
    assert untouched.parallel_slot is not None
    assert untouched.reservation_released is False
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 1
    assert int(_local(handler, tokens_key) or 0) == reserved

    owner_kwargs = {
        "litellm_call_id": "owner-call-id",
        "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
    }
    await handler.async_log_failure_event(kwargs=owner_kwargs, response_obj=None, start_time=None, end_time=None)

    settled = get_request_stash()
    assert settled is not None
    assert settled.parallel_slot is None
    assert settled.reservation_released is True
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 0
    assert int(_local(handler, tokens_key) or 0) == 0


@pytest.mark.asyncio
async def test_stash_applies_when_owner_or_callback_call_id_missing():
    """
    The owner guard only rejects a positive mismatch. A stash never claimed
    by a pre-call hook (no owner id) must stay visible to any callback, and a
    claimed stash must stay visible to callbacks whose kwargs carry no call
    id — otherwise reservations and slots would strand on request paths that
    do not thread ``litellm_call_id`` into their logging kwargs.
    """
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    api_key = hash_token("sk-stash-owner")
    tokens_key = _counter("api_key", api_key)

    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=api_key, tpm_limit=10_000),
        cache=local_cache,
        data={"name": "echo", "arguments": {"q": "hello"}, "server_id": "fixture"},
        call_type=CallTypes.call_mcp_tool.value,
    )
    unclaimed = get_request_stash()
    assert unclaimed is not None and unclaimed.owner_litellm_call_id is None and unclaimed.reserved_tokens > 0
    await handler.async_log_failure_event(
        kwargs={"litellm_call_id": "any-id", "standard_logging_object": {}},
        response_obj=None,
        start_time=None,
        end_time=None,
    )
    assert get_request_stash().reservation_released is True
    assert int(_local(handler, tokens_key) or 0) == 0

    _request_stash.set(None)
    await _reserve_tpm_for_owner_call(handler, local_cache, api_key, "owner-1")
    await handler.async_log_failure_event(
        kwargs={"standard_logging_object": {}},
        response_obj=None,
        start_time=None,
        end_time=None,
    )
    assert get_request_stash().reservation_released is True
    assert int(_local(handler, tokens_key) or 0) == 0


async def _admit_owner_call(handler, local_cache, api_key: str, call_id: str) -> None:
    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=api_key, tpm_limit=10_000),
        cache=local_cache,
        data={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 50,
            "litellm_call_id": call_id,
        },
        call_type="completion",
    )


async def _reserve_tpm_for_owner_call(handler, local_cache, api_key: str, call_id: str) -> int:
    await _admit_owner_call(handler, local_cache, api_key, call_id)
    stash = get_request_stash()
    assert stash is not None and stash.reserved_tokens > 0
    return stash.reserved_tokens


@pytest.mark.asyncio
async def test_failure_event_settles_tpm_reservation_at_recovered_partial_usage_v3():
    """
    A stream that fails mid-way after the model already produced tokens is
    logged as a failure carrying the recovered partial usage. Those tokens
    were consumed, so the TPM window must settle at them instead of refunding
    the whole reservation (which would let repeated timeouts burn output
    tokens for free).
    """
    _api_key = hash_token("sk-partial-stream-failure")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    tokens_key = _counter("api_key", _api_key)
    await _reserve_tpm_for_owner_call(handler, local_cache, _api_key, "partial-call")

    await handler.async_log_failure_event(
        kwargs={
            "litellm_call_id": "partial-call",
            "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
            "combined_usage_object": Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert int(_local(handler, tokens_key) or 0) == 27
    stash = get_request_stash()
    assert stash is not None and stash.reservation_released is True


@pytest.mark.asyncio
async def test_failure_event_refunds_reservation_for_input_only_estimate_v3():
    """
    A failure with no recovered output carries only the input-token estimate
    the proxy lifts onto every failure; that is not consumed usage, so the
    reservation is still refunded in full.
    """
    _api_key = hash_token("sk-estimated-failure")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    tokens_key = _counter("api_key", _api_key)
    await _reserve_tpm_for_owner_call(handler, local_cache, _api_key, "estimate-call")

    await handler.async_log_failure_event(
        kwargs={
            "litellm_call_id": "estimate-call",
            "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
            "combined_usage_object": Usage(prompt_tokens=20, completion_tokens=0, total_tokens=20),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert int(_local(handler, tokens_key) or 0) == 0


def _billed_refusal() -> ImageRefusalError:
    return ImageRefusalError(
        message="Gemini refused to return an image, finishReason=IMAGE_SAFETY",
        model="gemini-3.1-flash-image",
        llm_provider="gemini",
        response=httpx.Response(400, request=httpx.Request("POST", "https://generativelanguage.googleapis.com")),
        provider_specific_fields={},
        billed_answer=None,
    )


@pytest.mark.asyncio
async def test_failure_event_settles_tpm_reservation_at_a_billed_image_refusal_without_output_v3():
    _api_key = hash_token("sk-billed-image-refusal")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    tokens_key = _counter("api_key", _api_key)
    await _reserve_tpm_for_owner_call(handler, local_cache, _api_key, "refusal-call")

    await handler.async_log_failure_event(
        kwargs={
            "litellm_call_id": "refusal-call",
            "exception": _billed_refusal(),
            "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
            "combined_usage_object": Usage(prompt_tokens=777, completion_tokens=0, total_tokens=777),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert int(_local(handler, tokens_key) or 0) == 777


_IMAGE_REFUSAL: Final = {
    "candidates": [{"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}],
    "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 7, "totalTokenCount": 16},
}


async def _key_tpm_after_refusals(monkeypatch, deployments: int, reservation: bool) -> int:
    api_key: Final = hash_token(f"sk-refused-by-{deployments}-deployments")
    call_id: Final = f"key-tpm-refusals-{deployments}"
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", str(reservation).lower())
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [handler])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    await _admit_owner_call(handler, local_cache, api_key, call_id)
    groups: Final = tuple(f"image-{index}" for index in range(deployments))
    router: Final = Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {
                    "model": "gemini/gemini-3.1-flash-image",
                    "api_key": "test-key",
                    "api_base": f"https://{group}.invalid/v1",
                },
            }
            for group in groups
        ],
        fallbacks=[{groups[0]: list(groups[1:])}],
        num_retries=0,
    )
    logging_obj, request = litellm.utils.function_setup(
        original_function="aimage_generation",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),
        model=groups[0],
        prompt="a single small red dot",
        litellm_call_id=call_id,
        metadata={"user_api_key_hash": api_key},
    )
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__regex=r"https://image-\d+\.invalid/").mock(
            return_value=httpx.Response(200, json=_IMAGE_REFUSAL)
        )
        with pytest.raises(litellm.ContentPolicyViolationError):
            await router.aimage_generation(**request, litellm_logging_obj=logging_obj)
    return int(_local(handler, _counter("api_key", api_key)) or 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("reservation", (True, False))
async def test_every_billed_image_refusal_of_a_fallback_chain_counts_toward_key_tpm_v3(monkeypatch, reservation):
    admitted: Final = 0 if reservation else 1
    one_refusal: Final = await _key_tpm_after_refusals(monkeypatch, deployments=1, reservation=reservation)
    refused_by_every_fallback: Final = await _key_tpm_after_refusals(
        monkeypatch, deployments=3, reservation=reservation
    )

    assert one_refusal > admitted
    assert refused_by_every_fallback - admitted == 3 * (one_refusal - admitted)


@pytest.mark.asyncio
@pytest.mark.parametrize("reservation", (True, False))
async def test_a_billed_refusal_on_a_fallback_hop_counts_toward_the_hops_model_tpm_on_the_key_v3(
    reservation: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", str(reservation).lower())
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth: Final = UserAPIKeyAuth(
        api_key="refused-hop-key",
        tpm_limit=10_000,
        metadata={"model_tpm_limit": {"image-primary": 10_000, "image-hop": 10_000}},
    )
    request: Final = {"model": "image-primary", "prompt": "a red dot", "litellm_call_id": "refused-hop"}
    await handler.async_pre_call_hook(auth, cache, dict(request), "aimage_generation")
    assert await fallback_target_allowed(handler, auth, "image-hop", request)

    async def model_tokens(model: str) -> int:
        return int(await handler.rate_limits.get(_counter("model_per_key", f"{auth.api_key}:{model}")) or 0)

    primary_before: Final = await model_tokens("image-primary")
    hop_before: Final = await model_tokens("image-hop")
    await handler.async_log_failure_event(
        kwargs={
            "litellm_call_id": "refused-hop",
            "exception": _billed_refusal(),
            "standard_logging_object": {"model_group": "image-hop", "metadata": {"user_api_key_hash": auth.api_key}},
            "litellm_params": {"metadata": {"model_group": "image-hop", "user_api_key_metadata": auth.metadata}},
            "combined_usage_object": Usage(prompt_tokens=900, completion_tokens=0, total_tokens=900),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert await model_tokens("image-hop") - hop_before == 900
    assert await model_tokens("image-primary") <= primary_before


@pytest.mark.asyncio
async def test_post_call_failure_hook_settles_reservation_at_a_billed_image_refusal_without_output_v3():
    _api_key = hash_token("sk-billed-image-refusal-post-call")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    tokens_key = _counter("api_key", _api_key)
    await _reserve_tpm_for_owner_call(handler, local_cache, _api_key, "refusal-post-call")

    await handler.async_post_call_failure_hook(
        request_data={
            "model": "gemini-3.1-flash-image",
            "litellm_call_id": "refusal-post-call",
            "combined_usage_object": Usage(prompt_tokens=777, completion_tokens=0, total_tokens=777),
        },
        original_exception=_billed_refusal(),
        user_api_key_dict=UserAPIKeyAuth(api_key=_api_key, tpm_limit=10_000),
    )

    assert int(_local(handler, tokens_key) or 0) == 777


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_hop_error", "first_hop_usage", "first_hop_tokens"),
    [
        (
            litellm.InternalServerError(message="upstream outage", llm_provider="gemini", model="gemini-3.1-flash-image"),
            None,
            0,
        ),
        (_billed_refusal(), Usage(prompt_tokens=777, completion_tokens=0, total_tokens=777), 777),
    ],
    ids=["5xx-then-refusal", "refusal-then-refusal"],
)
async def test_a_billed_refusal_after_an_earlier_hop_settled_the_reservation_still_counts_toward_key_tpm_v3(
    first_hop_error: Exception, first_hop_usage: Usage | None, first_hop_tokens: int
):
    _api_key: Final = hash_token("sk-billed-refusal-after-a-settled-hop")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    tokens_key: Final = _counter("api_key", _api_key)
    await _reserve_tpm_for_owner_call(handler, local_cache, _api_key, "settled-then-refused")
    hop_kwargs: Final = {
        "litellm_call_id": "settled-then-refused",
        "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
    }

    await handler.async_log_failure_event(
        kwargs={**hop_kwargs, "exception": first_hop_error, "combined_usage_object": first_hop_usage},
        response_obj=None,
        start_time=None,
        end_time=None,
    )
    await handler.async_log_failure_event(
        kwargs={
            **hop_kwargs,
            "exception": _billed_refusal(),
            "combined_usage_object": Usage(prompt_tokens=900, completion_tokens=0, total_tokens=900),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )
    await handler.async_log_success_event(
        kwargs=dict(hop_kwargs),
        response_obj=ModelResponse(usage=Usage(prompt_tokens=400, completion_tokens=600, total_tokens=1000)),
        start_time=datetime.now(),
        end_time=datetime.now(),
    )

    assert int(_local(handler, tokens_key) or 0) == first_hop_tokens + 900 + 1000


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_first", [True, False])
@pytest.mark.parametrize(
    ("response_obj", "used_tokens"),
    [
        ([], 0),
        (ModelResponse(usage=Usage(prompt_tokens=20, completion_tokens=10, total_tokens=30)), 30),
    ],
)
async def test_a_request_logging_a_failure_and_a_success_settles_its_reservation_once_v3(
    failure_first: bool, response_obj: object, used_tokens: int
) -> None:
    api_key: Final = hash_token("sk-failure-and-success")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    tokens_key: Final = _counter("api_key", api_key)
    await _reserve_tpm_for_owner_call(handler, local_cache, api_key, "dropped-call")
    kwargs: Final = {
        "litellm_call_id": "dropped-call",
        "standard_logging_object": {"metadata": {"user_api_key_hash": api_key}},
    }
    now: Final = datetime.now()
    log_failure: Final = partial(
        handler.async_log_failure_event, kwargs=dict(kwargs), response_obj=None, start_time=now, end_time=now
    )
    log_success: Final = partial(
        handler.async_log_success_event, kwargs=dict(kwargs), response_obj=response_obj, start_time=now, end_time=now
    )

    for log_event in (log_failure, log_success) if failure_first else (log_success, log_failure):
        await log_event()

    assert int(_local(handler, tokens_key) or 0) == used_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("second_call_type", "second_model"),
    [("call_mcp_tool", "mcp-tool-call"), ("completion", "gpt-4o-mini")],
)
async def test_a_pre_call_after_a_failure_leaves_the_success_charging_project_io_once_v3(
    second_call_type: str, second_model: str
) -> None:
    api_key: Final = hash_token("sk-retried-request-with-mcp-tool")
    model: Final = "gpt-4o-mini"
    project: Final = "proj-retried-mcp"
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    caller: Final = UserAPIKeyAuth(
        api_key=api_key,
        tpm_limit=100_000,
        project_id=project,
        project_metadata={"model_itpm_limit": {model: 10_000}, "model_otpm_limit": {model: 10_000}},
    )
    request: Final = {
        "model": model,
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 50,
        "litellm_call_id": "retried-call-with-mcp-tool",
    }
    kwargs: Final = {
        "litellm_call_id": "retried-call-with-mcp-tool",
        "model": model,
        "standard_logging_object": {"metadata": {"user_api_key_hash": api_key}},
    }
    now: Final = datetime.now()
    itpm_key: Final = _counter("model_per_project_itpm", f"{project}:{model}")
    otpm_key: Final = _counter("model_per_project_otpm", f"{project}:{model}")

    await handler.async_pre_call_hook(
        user_api_key_dict=caller, cache=local_cache, data=dict(request), call_type="completion"
    )
    await handler.async_log_failure_event(kwargs=dict(kwargs), response_obj=None, start_time=now, end_time=now)
    await handler.async_pre_call_hook(
        user_api_key_dict=caller,
        cache=local_cache,
        data={**request, "model": second_model},
        call_type=second_call_type,
    )
    await handler.async_log_success_event(
        kwargs=dict(kwargs),
        response_obj=ModelResponse(usage=Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27)),
        start_time=now,
        end_time=now,
    )

    assert (
        int(_local(handler, itpm_key) or 0),
        int(_local(handler, otpm_key) or 0),
    ) == (20, 7)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("steps", "key_tpm_limit", "expected_counters"),
    [
        (("failure", "mcp-tool-call", "failure"), 100_000, (0, 0, 0, 0)),
        (("failure", "tool-model-with-io-limit", "post_call_failure"), None, (0, 0, 0, 0)),
        (("failure", "mcp-tool-call", "post_call_failure", "success"), 100_000, (20, 7, 0, 0)),
        (("tool-model-over-io-limit", "success"), 100_000, (20, 7, 0, 0)),
    ],
)
async def test_a_nested_mcp_pre_call_is_checked_against_project_io_without_a_hold_of_its_own_v3(
    steps: tuple[str, ...], key_tpm_limit: int | None, expected_counters: tuple[int, int, int, int]
) -> None:
    api_key: Final = hash_token("sk-nested-mcp-hold-flags")
    model: Final = "gpt-4o-mini"
    tool_model: Final = "tool-model-with-io-limit"
    project: Final = "proj-nested-mcp-hold-flags"
    io_limits: Final = {model: 10_000, tool_model: 10_000, "tool-model-over-io-limit": 1}
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    caller: Final = UserAPIKeyAuth(
        api_key=api_key,
        tpm_limit=key_tpm_limit,
        project_id=project,
        project_metadata={"model_itpm_limit": io_limits, "model_otpm_limit": io_limits},
    )
    request: Final = {
        "model": model,
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 50,
        "litellm_call_id": "nested-mcp-hold-flags",
    }
    kwargs: Final = {
        "litellm_call_id": "nested-mcp-hold-flags",
        "model": model,
        "standard_logging_object": {"metadata": {"user_api_key_hash": api_key}},
    }
    now: Final = datetime.now()
    counter_keys: Final = tuple(
        _counter(f"model_per_project_{kind}", f"{project}:{scope}")
        for scope, kind in ((model, "itpm"), (model, "otpm"), (tool_model, "itpm"), (tool_model, "otpm"))
    )
    mcp_pre_call: Final = partial(
        handler.async_pre_call_hook, user_api_key_dict=caller, cache=local_cache, call_type="call_mcp_tool"
    )

    await handler.async_pre_call_hook(
        user_api_key_dict=caller, cache=local_cache, data=dict(request), call_type="completion"
    )
    for step in steps:
        match step:
            case "failure":
                await handler.async_log_failure_event(
                    kwargs=dict(kwargs), response_obj=None, start_time=now, end_time=now
                )
            case "post_call_failure":
                await handler.async_post_call_failure_hook(
                    request_data=dict(request),
                    original_exception=HTTPException(status_code=429, detail="upstream rate limited"),
                    user_api_key_dict=caller,
                )
            case "success":
                await handler.async_log_success_event(
                    kwargs=dict(kwargs),
                    response_obj=ModelResponse(usage=Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27)),
                    start_time=now,
                    end_time=now,
                )
            case "tool-model-over-io-limit":
                with pytest.raises(HTTPException) as refused:
                    await mcp_pre_call(data={**request, "model": step})
                assert refused.value.status_code == 429
            case _:
                await mcp_pre_call(data={**request, "model": step})

    assert tuple([int(_local(handler, key) or 0) for key in counter_keys]) == expected_counters


@pytest.mark.asyncio
async def test_post_call_failure_hook_settles_reservation_at_recovered_partial_usage_v3():
    """
    Pass-through streams report a mid-stream failure through the proxy-level
    failure hook first, with the recovered usage lifted onto request_data.
    That hook must settle at the partial usage too, and the later failure
    callback must not double-apply it.
    """
    _api_key = hash_token("sk-partial-post-call")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(api_key=_api_key, tpm_limit=10_000)
    tokens_key = _counter("api_key", _api_key)
    await _reserve_tpm_for_owner_call(handler, local_cache, _api_key, "post-call")

    await handler.async_post_call_failure_hook(
        request_data={
            "model": "gpt-4o-mini",
            "litellm_call_id": "post-call",
            "combined_usage_object": Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27),
        },
        original_exception=Exception("upstream dropped the stream"),
        user_api_key_dict=user_api_key_dict,
    )
    assert int(_local(handler, tokens_key) or 0) == 27

    await handler.async_log_failure_event(
        kwargs={
            "litellm_call_id": "post-call",
            "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
            "combined_usage_object": Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )
    assert int(_local(handler, tokens_key) or 0) == 27


@pytest.mark.parametrize("token_rate_limit_type, settled_tokens", [("output", 7), ("input", 20), ("total", 27)])
@pytest.mark.asyncio
async def test_post_call_failure_hook_settles_partial_usage_by_the_token_type_in_the_bound_settings_store(
    monkeypatch, token_rate_limit_type, settled_tokens
):
    from litellm.proxy import proxy_server
    from litellm.proxy.config_resolvers.settings_store import SettingsStore

    settings: Final = SettingsStore("general_settings")
    settings.load_yaml({"token_rate_limit_type": token_rate_limit_type})
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    _api_key = hash_token("sk-partial-post-call-store")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    tokens_key = _counter("api_key", _api_key)
    await _reserve_tpm_for_owner_call(handler, local_cache, _api_key, "post-call-store")

    await handler.async_post_call_failure_hook(
        request_data={
            "model": "gpt-4o-mini",
            "litellm_call_id": "post-call-store",
            "combined_usage_object": Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27),
        },
        original_exception=Exception("upstream dropped the stream"),
        user_api_key_dict=UserAPIKeyAuth(api_key=_api_key, tpm_limit=10_000),
    )

    assert int(_local(handler, tokens_key) or 0) == settled_tokens


def _responses_websocket_turn_events(total_tokens: int) -> list[dict[str, object]]:
    response: Final = {"id": "resp_ws_turn", "object": "response", "created_at": 1700000000, "model": "gpt-5.4"}
    return [
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {
            "type": "response.completed",
            "response": {
                **response,
                "status": "completed",
                "output": [],
                "usage": {"input_tokens": total_tokens - 10, "output_tokens": 10, "total_tokens": total_tokens},
            },
        },
    ]


def _tokens_counted(handler: _PROXY_MaxParallelRequestsHandler, key: str, value: str) -> int:
    return int(_local(handler, _counter(key, value)) or 0)


@pytest.mark.asyncio
async def test_responses_websocket_turns_charge_their_usage_to_the_key_and_the_sockets_tpm_limited_tags_v3():
    _api_key = hash_token("sk-responses-ws-turns")
    local_cache = DualCache()
    handler = _handler_with_socket_tag_limit(local_cache, 10**9)
    tag_tokens_at_open = await _open_socket_with_tpm_limited_tag(handler, local_cache)

    for turn_call_id in ("turn-1", "turn-2"):
        await handler.async_log_success_event(
            kwargs={
                "litellm_call_id": turn_call_id,
                "call_type": CallTypes.aresponses_websocket.value,
                "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
            },
            response_obj=_responses_websocket_turn_events(total_tokens=600),
            start_time=None,
            end_time=None,
        )

    assert _tokens_counted(handler, "api_key", _api_key) == 1200
    assert _tokens_counted(handler, "tag", _SOCKET_TURN_TAG) - tag_tokens_at_open == 1200


@pytest.mark.asyncio
async def test_a_nested_call_charges_its_own_usage_but_not_the_tags_of_the_request_it_runs_under_v3():
    _api_key = hash_token("sk-nested-call")
    local_cache = DualCache()
    resolver, _ = _static_tag_limits({"outer-tag": TagRateLimit(rpm_limit=None, tpm_limit=10**9)})
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache), tag_rate_limit_resolver=resolver
    )
    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-outer-call")),
        cache=local_cache,
        data={"model": "gpt-4o-mini", "litellm_call_id": "outer-call", "metadata": {"tags": ["outer-tag"]}},
        call_type=CallTypes.acompletion.value,
    )
    outer_tag_tokens = _tokens_counted(handler, "tag", "outer-tag")

    await handler.async_log_success_event(
        kwargs={
            "litellm_call_id": "nested-call",
            "call_type": CallTypes.acompletion.value,
            "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
        },
        response_obj=ModelResponse(usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)),
        start_time=None,
        end_time=None,
    )

    assert _tokens_counted(handler, "api_key", _api_key) == 15
    assert _tokens_counted(handler, "tag", "outer-tag") == outer_tag_tokens


def _socket_turn_kwargs(
    call_id: str, metadata: dict[str, object], call_type: str = CallTypes.aresponses_websocket.value
) -> dict[str, object]:
    return {
        "litellm_call_id": call_id,
        "call_type": call_type,
        "standard_logging_object": {"metadata": metadata},
    }


def _logged_http_responses_call(model: str, total_tokens: int) -> ResponsesAPIResponse:
    response: Final = ResponsesAPIResponse(
        id="resp_http_call",
        created_at=0,
        model=model,
        object="response",
        output=[],
        status="completed",
        usage=ResponseAPIUsage(input_tokens=total_tokens - 10, output_tokens=10, total_tokens=total_tokens),
    )
    return response.model_copy(
        update={"usage": ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(response.usage)}
    )


_SOCKET_TURN_TAG: Final = "ws-tag"
_SOCKET_TURN_TPM_LIMIT: Final = 1000


async def _open_socket_with_tpm_limited_tag(
    handler: PROXY_MaxParallelRequestsHandler_v3, local_cache: DualCache, auth: UserAPIKeyAuth | None = None
) -> int:
    """Open a Responses WebSocket tagged with the TPM-limited tag, and return the tag's tokens after the open."""
    await handler.async_pre_call_hook(
        user_api_key_dict=auth or UserAPIKeyAuth(api_key=hash_token("sk-socket-open")),
        cache=local_cache,
        data={"model": "gpt-5.4", "litellm_call_id": "socket-open", "metadata": {"tags": [_SOCKET_TURN_TAG]}},
        call_type=CallTypes.aresponses_websocket.value,
    )
    return _tokens_counted(handler, "tag", _SOCKET_TURN_TAG)


def _handler_with_socket_tag_limit(
    local_cache: DualCache, tag_tpm_limit: int | None
) -> PROXY_MaxParallelRequestsHandler_v3:
    resolver, _ = _static_tag_limits(
        {} if tag_tpm_limit is None else {_SOCKET_TURN_TAG: TagRateLimit(rpm_limit=None, tpm_limit=tag_tpm_limit)}
    )
    return _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache), tag_rate_limit_resolver=resolver
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth_limits", "tag_tpm_limit"),
    [
        ({"tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None),
        ({"team_id": "team-ws", "team_tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None),
        ({"user_id": "user-ws", "user_tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None),
        ({"org_id": "org-ws", "organization_tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None),
        ({"team_id": "team-ws", "user_id": "user-ws", "team_member_tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None),
        ({"end_user_id": "end-user-ws", "end_user_tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None),
        ({}, _SOCKET_TURN_TPM_LIMIT),
    ],
    ids=["key", "team", "user", "org", "team-member", "end-user", "tag"],
)
async def test_a_later_socket_turn_is_refused_once_a_tpm_window_it_counts_toward_has_no_tokens_left_v3(
    auth_limits: dict[str, object], tag_tpm_limit: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    api_key: Final = hash_token("sk-socket-turn-check")
    local_cache: Final = DualCache()
    handler: Final = _handler_with_socket_tag_limit(local_cache, tag_tpm_limit)
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key, **auth_limits)
    await _open_socket_with_tpm_limited_tag(handler, local_cache, user_api_key_dict)
    turn_metadata: Final = {
        "user_api_key_hash": api_key,
        "user_api_key_team_id": "team-ws",
        "user_api_key_user_id": "user-ws",
        "user_api_key_org_id": "org-ws",
        "user_api_key_end_user_id": "end-user-ws",
    }

    async def log_turn(call_id: str) -> None:
        await handler.async_log_success_event(
            kwargs=_socket_turn_kwargs(call_id, turn_metadata),
            response_obj=_responses_websocket_turn_events(total_tokens=_SOCKET_TURN_TPM_LIMIT // 2),
            start_time=None,
            end_time=None,
        )

    await log_turn("turn-1")
    await handler.enforce_token_limits_for_frame(user_api_key_dict=user_api_key_dict, requested_model="gpt-5.4")
    await log_turn("turn-2")
    tokens_before_check: Final = _tokens_counted(handler, "api_key", api_key)

    with pytest.raises(ProxyRateLimitError) as exc_info:
        await handler.enforce_token_limits_for_frame(user_api_key_dict=user_api_key_dict, requested_model="gpt-5.4")

    assert exc_info.value.status_code == 429
    assert _tokens_counted(handler, "api_key", api_key) == tokens_before_check


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_limits",
    [{"tpm_limit": _SOCKET_TURN_TPM_LIMIT}, {"session_tpm_limit": _SOCKET_TURN_TPM_LIMIT}],
    ids=["agent", "agent-session"],
)
async def test_a_later_socket_turn_is_refused_once_the_sockets_agent_tpm_window_has_no_tokens_left_v3(
    agent_limits: dict[str, int],
) -> None:
    from litellm.types.agents import AgentResponse

    api_key: Final = hash_token("sk-socket-agent-turn")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key)
    agent: Final = AgentResponse(
        agent_id="agent-ws", agent_name="ws-agent", agent_card_params={"name": "WS Agent"}, **agent_limits
    )
    turn_metadata: Final = {"user_api_key_hash": api_key, "agent_id": "agent-ws", "session_id": "sess-ws"}

    async def log_turn(call_id: str, total_tokens: int) -> None:
        await handler.async_log_success_event(
            kwargs=_socket_turn_kwargs(call_id, turn_metadata),
            response_obj=_responses_websocket_turn_events(total_tokens=total_tokens),
            start_time=None,
            end_time=None,
        )

    with patch(
        "litellm.proxy.agent_endpoints.agent_registry.global_agent_registry.get_agent_by_id",
        side_effect=lambda agent_id: agent if agent_id == "agent-ws" else None,
    ):
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={
                "model": "gpt-5.4",
                "litellm_call_id": "socket-open",
                "metadata": {"agent_id": "agent-ws", "session_id": "sess-ws"},
            },
            call_type=CallTypes.aresponses_websocket.value,
        )
        await log_turn("turn-1", _SOCKET_TURN_TPM_LIMIT // 10)
        await handler.enforce_token_limits_for_frame(user_api_key_dict=user_api_key_dict, requested_model="gpt-5.4")
        await log_turn("turn-2", _SOCKET_TURN_TPM_LIMIT)

        with pytest.raises(ProxyRateLimitError) as exc_info:
            await handler.enforce_token_limits_for_frame(user_api_key_dict=user_api_key_dict, requested_model="gpt-5.4")

    assert exc_info.value.status_code == 429


@pytest.mark.asyncio
async def test_a_later_socket_turn_is_refused_once_its_turns_spent_the_teams_ptu_share_v3() -> None:
    local_cache: Final = DualCache()
    resolve, _ = _ptu_ceiling_for("t", "test-model", tpm_limit=2000, ratio=4.0)
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache), ptu_team_ceiling_resolver=resolve
    )
    api_key: Final = hash_token("sk-socket-turn-ptu")
    auth: Final = UserAPIKeyAuth(api_key=api_key, team_id="t")
    await handler.async_pre_call_hook(
        user_api_key_dict=auth,
        cache=local_cache,
        data={"model": "test-model", "litellm_call_id": "socket-open"},
        call_type=CallTypes.aresponses_websocket.value,
    )

    async def log_turn(call_id: str) -> None:
        await handler.async_log_success_event(
            kwargs={
                **_socket_turn_kwargs(call_id, {"user_api_key_hash": api_key, "user_api_key_team_id": "t"}),
                "litellm_params": {"metadata": {"model_group": "test-model"}},
            },
            response_obj=_responses_websocket_turn_events(total_tokens=970),
            start_time=None,
            end_time=None,
        )

    async def check() -> None:
        await handler.enforce_token_limits_for_frame(user_api_key_dict=auth, requested_model="test-model")

    ptu_tokens_at_open: Final = _tokens_counted(handler, "model_per_team_ptu", "t:test-model")
    await log_turn("turn-1")
    await check()
    await log_turn("turn-2")
    ptu_tokens_before_check: Final = _tokens_counted(handler, "model_per_team_ptu", "t:test-model")

    with pytest.raises(ProxyRateLimitError) as exc_info:
        await check()

    assert ptu_tokens_before_check - ptu_tokens_at_open == 2 * (960 + 4 * 10)
    assert exc_info.value.status_code == 429
    assert exc_info.value.headers["rate_limited_by"] == "model_per_team_ptu"
    assert _tokens_counted(handler, "model_per_team_ptu", "t:test-model") == ptu_tokens_before_check


@pytest.mark.asyncio
async def test_the_socket_turn_check_ignores_request_limits_and_charges_nothing_v3(monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    api_key: Final = hash_token("sk-socket-turn-rpm")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key, rpm_limit=1, tpm_limit=_SOCKET_TURN_TPM_LIMIT)
    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": "gpt-5.4", "litellm_call_id": "socket-open"},
        call_type=CallTypes.aresponses_websocket.value,
    )
    tokens_after_open: Final = _tokens_counted(handler, "api_key", api_key)

    for _ in range(3):
        await handler.enforce_token_limits_for_frame(user_api_key_dict=user_api_key_dict, requested_model="gpt-5.4")

    assert _tokens_counted(handler, "api_key", api_key) == tokens_after_open



@pytest.mark.asyncio
async def test_a_socket_on_a_key_with_an_output_estimate_admits_a_turn_while_the_last_is_unsettled_v3() -> None:
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    api_key: Final = hash_token("socket-output-estimate")
    key: Final = UserAPIKeyAuth(api_key=api_key, tpm_limit=20000, metadata={"default_estimated_output_tokens": 8000})
    await handler.async_pre_call_hook(
        user_api_key_dict=key,
        cache=local_cache,
        data={"model": "gpt-5.4", "litellm_call_id": "socket-open"},
        call_type=CallTypes.aresponses_websocket.value,
    )
    admit: Final = with_token_limit_checks(
        None, ResponsesWsTokenLimits((handler,), key, "gpt-5.4"), ResponsesWsTurnHistory()
    )
    assert admit is not None
    hundred_token_turn: Final = {"input": "x" * 400}

    _ = await admit(hundred_token_turn)
    _ = await admit(hundred_token_turn)

    assert _tokens_counted(handler, "api_key", api_key) == 1 + 2 * (100 + 8000)

_REALTIME_MODEL: Final = "gpt-realtime"


async def _open_realtime_session(
    handler: PROXY_MaxParallelRequestsHandler_v3, local_cache: DualCache, auth: UserAPIKeyAuth
) -> None:
    await handler.async_pre_call_hook(
        user_api_key_dict=auth,
        cache=local_cache,
        data={
            "model": _REALTIME_MODEL,
            "litellm_call_id": "realtime-session",
            "metadata": {"tags": [_SOCKET_TURN_TAG]},
        },
        call_type=CallTypes.arealtime.value,
    )


def _realtime_turn_usage(total_tokens: int) -> Usage:
    return Usage(prompt_tokens=total_tokens - 10, completion_tokens=10, total_tokens=total_tokens)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("auth_limits", "tag_tpm_limit"),
    [
        ({"tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None),
        ({"team_id": "team-rt", "team_tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None),
        ({"user_id": "user-rt", "user_tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None),
        ({"end_user_id": "end-user-rt", "end_user_tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None),
        ({"metadata": {"model_tpm_limit": {_REALTIME_MODEL: _SOCKET_TURN_TPM_LIMIT}}}, None),
        ({}, _SOCKET_TURN_TPM_LIMIT),
    ],
    ids=["key", "team", "user", "end-user", "key-model", "tag"],
)
async def test_a_realtime_response_is_refused_once_its_session_turns_used_a_tpm_window_v3(
    auth_limits: dict[str, object], tag_tpm_limit: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    local_cache: Final = DualCache()
    handler: Final = _handler_with_socket_tag_limit(local_cache, tag_tpm_limit)
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-realtime-turns"), **auth_limits)
    await _open_realtime_session(handler, local_cache, auth)

    async def check() -> None:
        await handler.enforce_token_limits_for_frame(auth, _REALTIME_MODEL, call_type=CallTypes.arealtime.value)

    await handler.charge_realtime_turn_usage(auth, _REALTIME_MODEL, _realtime_turn_usage(_SOCKET_TURN_TPM_LIMIT // 2))
    await check()
    await handler.charge_realtime_turn_usage(auth, _REALTIME_MODEL, _realtime_turn_usage(_SOCKET_TURN_TPM_LIMIT // 2))

    with pytest.raises(ProxyRateLimitError) as exc_info:
        await check()

    assert exc_info.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_limits", "key_agent_id", "metadata_agent_id"),
    [
        ({"tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None, "agent-rt"),
        ({"session_tpm_limit": _SOCKET_TURN_TPM_LIMIT}, None, "agent-rt"),
        ({"tpm_limit": _SOCKET_TURN_TPM_LIMIT}, "agent-rt", None),
    ],
    ids=["agent", "agent-session", "key-owned-agent"],
)
async def test_a_realtime_response_is_refused_once_its_session_turns_used_the_agent_tpm_window_v3(
    agent_limits: dict[str, int], key_agent_id: str | None, metadata_agent_id: str | None
) -> None:
    from litellm.types.agents import AgentResponse

    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-realtime-agent-turns"), agent_id=key_agent_id)
    agent: Final = AgentResponse(
        agent_id="agent-rt", agent_name="rt-agent", agent_card_params={"name": "RT Agent"}, **agent_limits
    )

    async def check() -> None:
        await handler.enforce_token_limits_for_frame(auth, _REALTIME_MODEL, call_type=CallTypes.arealtime.value)

    with patch(
        "litellm.proxy.agent_endpoints.agent_registry.global_agent_registry.get_agent_by_id",
        side_effect=lambda agent_id: agent if agent_id == "agent-rt" else None,
    ):
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=local_cache,
            data={
                "model": _REALTIME_MODEL,
                "litellm_call_id": "realtime-agent-session",
                "metadata": {"agent_id": metadata_agent_id, "session_id": "sess-rt"},
            },
            call_type=CallTypes.arealtime.value,
        )
        await handler.charge_realtime_turn_usage(
            auth, _REALTIME_MODEL, _realtime_turn_usage(_SOCKET_TURN_TPM_LIMIT // 2)
        )
        await check()
        await handler.charge_realtime_turn_usage(
            auth, _REALTIME_MODEL, _realtime_turn_usage(_SOCKET_TURN_TPM_LIMIT // 2)
        )

        with pytest.raises(ProxyRateLimitError) as exc_info:
            await check()

    assert exc_info.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metric", "window", "turn_tokens"),
    [("model_itpm_limit", "model_per_project_itpm", 500), ("model_otpm_limit", "model_per_project_otpm", 450)],
    ids=["itpm", "otpm"],
)
async def test_a_realtime_response_is_refused_once_its_session_turns_used_the_project_io_quota_v3(
    metric: str, window: str, turn_tokens: int
) -> None:
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-realtime-project"),
        project_id="project-rt",
        project_metadata={metric: {_REALTIME_MODEL: 2 * turn_tokens}},
    )
    project_window: Final = f"project-rt:{_REALTIME_MODEL}"
    turn: Final = Usage(
        prompt_tokens=600, completion_tokens=450, total_tokens=1050, prompt_tokens_details={"cached_tokens": 100}
    )
    await _open_realtime_session(handler, local_cache, auth)
    tokens_at_open: Final = _tokens_counted(handler, window, project_window)

    async def check() -> None:
        await handler.enforce_token_limits_for_frame(auth, _REALTIME_MODEL, call_type=CallTypes.arealtime.value)

    await handler.charge_realtime_turn_usage(auth, _REALTIME_MODEL, turn)
    await check()
    await handler.charge_realtime_turn_usage(auth, _REALTIME_MODEL, turn)

    with pytest.raises(ProxyRateLimitError) as exc_info:
        await check()

    assert exc_info.value.status_code == 429
    assert _tokens_counted(handler, window, project_window) - tokens_at_open == 2 * turn_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(("counts_cached_tokens", "turn_tokens"), [(False, 950), (True, 1050)], ids=["off", "on"])
async def test_a_realtime_turn_counts_cached_tokens_against_the_team_model_limit_only_when_the_team_opts_in(
    counts_cached_tokens: bool, turn_tokens: int
) -> None:
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-realtime-team-cached"),
        team_id="team-rt-cached",
        team_metadata={
            "model_tpm_limit": {_REALTIME_MODEL: 10**9},
            "model_tpm_limit_counts_cached_tokens": {_REALTIME_MODEL: counts_cached_tokens},
        },
    )
    team_window: Final = f"team-rt-cached:{_REALTIME_MODEL}"
    await _open_realtime_session(handler, local_cache, auth)
    tokens_at_open: Final = _tokens_counted(handler, "model_per_team", team_window)

    await handler.charge_realtime_turn_usage(
        auth,
        _REALTIME_MODEL,
        Usage(
            prompt_tokens=600, completion_tokens=450, total_tokens=1050, prompt_tokens_details={"cached_tokens": 100}
        ),
    )

    assert _tokens_counted(handler, "model_per_team", team_window) - tokens_at_open == turn_tokens


@pytest.mark.asyncio
async def test_realtime_turns_charge_the_key_model_and_tag_windows_and_keep_the_session_slot_v3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    local_cache: Final = DualCache()
    handler: Final = _handler_with_socket_tag_limit(local_cache, 10**9)
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-realtime-windows"),
        max_parallel_requests=1,
        metadata={"model_tpm_limit": {_REALTIME_MODEL: 10**9}},
    )
    await _open_realtime_session(handler, local_cache, auth)
    slot: Final = RateLimitScope("api_key", auth.api_key).gauge
    slots_while_open: Final = _gauge_in_flight(handler, _local(handler, slot))
    windows: Final = (
        ("api_key", auth.api_key),
        ("model_per_key", f"{auth.api_key}:{_REALTIME_MODEL}"),
        ("tag", _SOCKET_TURN_TAG),
    )
    tokens_at_open: Final = tuple(_tokens_counted(handler, key, value) for key, value in windows)

    for total_tokens in (300, 450):
        await handler.charge_realtime_turn_usage(auth, _REALTIME_MODEL, _realtime_turn_usage(total_tokens))

    assert tuple(_tokens_counted(handler, key, value) for key, value in windows) == tuple(
        opened + 750 for opened in tokens_at_open
    )
    assert slots_while_open == 1
    assert _gauge_in_flight(handler, _local(handler, slot)) == slots_while_open


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_limits", "team_window_tokens"),
    [
        ({}, 300),
        ({"metadata": {"model_tpm_limit": {_REALTIME_MODEL: 10**9}}}, 0),
        ({"model_max_budget": {_REALTIME_MODEL: {"tpm_limit": 10**9}}}, 0),
    ],
    ids=["team-owned-model-limit", "key-owned-model-limit", "key-owned-model-budget-limit"],
)
async def test_a_realtime_turn_charges_the_team_model_window_unless_the_key_owns_the_model_limit_v3(
    key_limits: dict[str, object], team_window_tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    local_cache: Final = DualCache()
    handler: Final = _handler_with_socket_tag_limit(local_cache, None)
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-realtime-team-model"),
        team_id="team-rt",
        team_metadata={"model_tpm_limit": {_REALTIME_MODEL: 10**9}},
        **key_limits,
    )
    await _open_realtime_session(handler, local_cache, auth)
    team_window: Final = f"team-rt:{_REALTIME_MODEL}"
    tokens_at_open: Final = _tokens_counted(handler, "model_per_team", team_window)

    await handler.charge_realtime_turn_usage(auth, _REALTIME_MODEL, _realtime_turn_usage(300))

    assert _tokens_counted(handler, "model_per_team", team_window) - tokens_at_open == team_window_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("reservation", ("true", "false"))
async def test_a_realtime_session_close_charges_no_tokens_beyond_its_turns_v3(
    reservation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.cost.realtime.calculator import RealtimeAPITokenUsageProcessor

    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", reservation)
    local_cache: Final = DualCache()
    handler: Final = _handler_with_socket_tag_limit(local_cache, 10**9)
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-realtime-close"),
        tpm_limit=10**9,
        max_parallel_requests=1,
        project_id="project-close",
        project_metadata={"model_itpm_limit": {_REALTIME_MODEL: 10**9}},
    )
    project_window: Final = f"project-close:{_REALTIME_MODEL}"
    await _open_realtime_session(handler, local_cache, auth)
    session_stash: Final = get_request_stash()
    reserved_at_open: Final = session_stash.reserved_tokens if session_stash is not None else 0
    tokens_at_open: Final = _tokens_counted(handler, "api_key", auth.api_key)
    project_tokens_at_open: Final = _tokens_counted(handler, "model_per_project_itpm", project_window)
    turn_totals: Final = (320, 480)
    for total_tokens in turn_totals:
        await handler.charge_realtime_turn_usage(auth, _REALTIME_MODEL, _realtime_turn_usage(total_tokens))
    session_events: Final = [
        {
            "type": "response.done",
            "response": {
                "id": f"resp_{total_tokens}",
                "usage": {"input_tokens": total_tokens - 10, "output_tokens": 10, "total_tokens": total_tokens},
            },
        }
        for total_tokens in turn_totals
    ]
    logged_session: Final = RealtimeAPITokenUsageProcessor.create_logging_realtime_object(
        usage=RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(
            results=session_events  # pyright: ignore[reportArgumentType]  # response.done events as the relay stores them
        ),
        results=session_events,  # pyright: ignore[reportArgumentType]  # response.done events as the relay stores them
    )

    await handler.async_log_success_event(
        kwargs={
            "litellm_call_id": "realtime-session",
            "call_type": CallTypes.arealtime.value,
            "litellm_params": {"metadata": {"model_group": _REALTIME_MODEL}},
            "standard_logging_object": {"metadata": {"user_api_key_hash": auth.api_key}},
        },
        response_obj=logged_session,
        start_time=None,
        end_time=None,
    )

    assert (reserved_at_open > 0) == (reservation == "true")
    assert logged_session.usage.total_tokens == sum(turn_totals)
    assert _tokens_counted(handler, "api_key", auth.api_key) == tokens_at_open - reserved_at_open + sum(turn_totals)
    assert _tokens_counted(handler, "model_per_project_itpm", project_window) == project_tokens_at_open + sum(
        total_tokens - 10 for total_tokens in turn_totals
    )
    assert _gauge_in_flight(handler, _local(handler, RateLimitScope("api_key", auth.api_key).gauge)) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "socket_call_id, tag_tokens",
    [("socket-open", 600), ("another-socket", 0), (None, 0)],
    ids=["this-socket", "another-socket", "no-socket"],
)
async def test_a_managed_socket_turn_charges_the_sockets_tpm_limited_tags_v3(
    socket_call_id: str | None, tag_tokens: int
) -> None:
    api_key: Final = hash_token("sk-managed-socket-turn")
    local_cache: Final = DualCache()
    handler: Final = _handler_with_socket_tag_limit(local_cache, 10**9)
    tag_tokens_at_open: Final = await _open_socket_with_tpm_limited_tag(handler, local_cache)
    turn_metadata: Final = {} if socket_call_id is None else {RESPONSES_WEBSOCKET_CALL_ID_METADATA_KEY: socket_call_id}

    await handler.async_log_success_event(
        kwargs={
            **_socket_turn_kwargs("managed-turn", {"user_api_key_hash": api_key}, CallTypes.aresponses.value),
            "litellm_params": {"litellm_metadata": turn_metadata},
        },
        response_obj=_logged_http_responses_call("claude-opus-4-7", total_tokens=600),
        start_time=None,
        end_time=None,
    )

    assert _tokens_counted(handler, "api_key", api_key) == 600
    assert _tokens_counted(handler, "tag", _SOCKET_TURN_TAG) - tag_tokens_at_open == tag_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["socket", "http"])
async def test_a_socket_turn_reaches_the_team_tpm_window_as_an_http_call_does_v3(transport: str, monkeypatch) -> None:
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    api_key: Final = hash_token("sk-team-window")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key, team_id="team-ws", team_tpm_limit=500)

    async def pre_call() -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-5.4"},
            call_type=CallTypes.aresponses.value,
        )

    await pre_call()
    await handler.async_log_success_event(
        kwargs=_socket_turn_kwargs(
            f"{transport}-call",
            {"user_api_key_hash": api_key, "user_api_key_team_id": "team-ws"},
            CallTypes.aresponses_websocket.value if transport == "socket" else CallTypes.aresponses.value,
        ),
        response_obj=(
            _responses_websocket_turn_events(total_tokens=600)
            if transport == "socket"
            else _logged_http_responses_call("gpt-5.4", total_tokens=600)
        ),
        start_time=None,
        end_time=None,
    )

    with pytest.raises(HTTPException) as exc_info:
        await pre_call()
    assert exc_info.value.status_code == 429


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type, completion_tokens, counted",
    [
        (CallTypes.aresponses_websocket.value, 7, 27),
        (CallTypes.aresponses_websocket.value, 0, 0),
        (CallTypes.acompletion.value, 7, 0),
    ],
    ids=["socket-turn", "socket-turn-without-output", "unreserved-http-call"],
)
async def test_a_failed_socket_turn_counts_its_recorded_partial_usage_v3(
    call_type: str, completion_tokens: int, counted: int
) -> None:
    api_key: Final = hash_token("sk-failed-socket-turn")
    local_cache: Final = DualCache()
    handler: Final = _handler_with_socket_tag_limit(local_cache, 10**9)
    tag_tokens_at_open: Final = await _open_socket_with_tpm_limited_tag(handler, local_cache)

    await handler.async_log_failure_event(
        kwargs={
            **_socket_turn_kwargs("failed-turn", {"user_api_key_hash": api_key}, call_type),
            "combined_usage_object": Usage(
                prompt_tokens=27 - completion_tokens, completion_tokens=completion_tokens, total_tokens=27
            ),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert _tokens_counted(handler, "api_key", api_key) == counted
    assert _tokens_counted(handler, "tag", _SOCKET_TURN_TAG) - tag_tokens_at_open == counted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failed_usage, counted",
    [({"input_tokens": 20, "output_tokens": 7, "total_tokens": 27}, 27), (None, 0)],
    ids=["failed-response-reports-usage", "failed-response-without-usage"],
)
async def test_a_native_socket_turn_that_fails_counts_the_usage_its_failed_response_reports_v3(
    failed_usage: dict[str, int] | None, counted: int
) -> None:
    api_key: Final = hash_token("sk-native-failed-socket-turn")
    local_cache: Final = DualCache()
    handler: Final = _handler_with_socket_tag_limit(local_cache, 10**9)
    tag_tokens_at_open: Final = await _open_socket_with_tpm_limited_tag(handler, local_cache)
    turn_logging: Final = LiteLLMLoggingObj(
        model="gpt-5.6",
        messages=[],
        stream=True,
        call_type=CallTypes.aresponses_websocket.value,
        start_time=datetime.now(),
        litellm_call_id="native-failed-turn",
        function_id="native-failed-turn",
    )
    _record_usage_for_failure(
        turn_logging,
        (
            {"type": "response.created", "response": {"id": "resp_failed", "status": "in_progress"}},
            {
                "type": "response.failed",
                "response": {
                    "id": "resp_failed",
                    "status": "failed",
                    "error": {"code": "server_error", "message": "upstream failed mid-turn"},
                    "usage": failed_usage,
                },
            },
        ),
    )

    await handler.async_log_failure_event(
        kwargs={
            **_socket_turn_kwargs("native-failed-turn", {"user_api_key_hash": api_key}),
            "combined_usage_object": turn_logging.model_call_details.get("combined_usage_object"),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert _tokens_counted(handler, "api_key", api_key) == counted
    assert _tokens_counted(handler, "tag", _SOCKET_TURN_TAG) - tag_tokens_at_open == counted


@pytest.mark.asyncio
async def test_failure_event_settles_project_itpm_otpm_at_recovered_partial_usage_v3():
    """
    Project ITPM/OTPM reservations settle the same way: input at the billable
    prompt tokens and output at the completion tokens the failed stream
    actually produced.
    """
    _api_key = hash_token("sk-partial-project-io")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        project_id="proj-partial",
        project_metadata={
            "model_itpm_limit": {"gpt-4o-mini": 10_000},
            "model_otpm_limit": {"gpt-4o-mini": 10_000},
        },
    )
    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 50,
            "litellm_call_id": "project-call",
        },
        call_type="completion",
    )
    stash = get_request_stash()
    assert stash is not None and stash.itpm_reserved_tokens > 0 and stash.otpm_reserved_tokens > 0
    itpm_key = _counter("model_per_project_itpm", "proj-partial:gpt-4o-mini")
    otpm_key = _counter("model_per_project_otpm", "proj-partial:gpt-4o-mini")

    await handler.async_log_failure_event(
        kwargs={
            "litellm_call_id": "project-call",
            "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
            "combined_usage_object": Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert int(_local(handler, itpm_key) or 0) == 20
    assert int(_local(handler, otpm_key) or 0) == 7


@pytest.mark.asyncio
async def test_a_billed_refusal_after_a_5xx_settled_the_reservation_still_counts_toward_project_itpm_otpm_v3():
    _api_key: Final = hash_token("sk-project-io-5xx-then-refusal")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=_api_key,
            project_id="proj-refused",
            project_metadata={
                "model_itpm_limit": {"gpt-4o-mini": 10_000},
                "model_otpm_limit": {"gpt-4o-mini": 10_000},
            },
        ),
        cache=local_cache,
        data={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 50,
            "litellm_call_id": "project-refused-call",
        },
        call_type="completion",
    )
    itpm_key: Final = _counter("model_per_project_itpm", "proj-refused:gpt-4o-mini")
    otpm_key: Final = _counter("model_per_project_otpm", "proj-refused:gpt-4o-mini")
    hop_kwargs: Final = {
        "litellm_call_id": "project-refused-call",
        "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
    }

    await handler.async_log_failure_event(
        kwargs={
            **hop_kwargs,
            "exception": litellm.InternalServerError(
                message="upstream outage", llm_provider="gemini", model="gemini-3.1-flash-image"
            ),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )
    await handler.async_log_failure_event(
        kwargs={
            **hop_kwargs,
            "exception": _billed_refusal(),
            "combined_usage_object": Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert int(_local(handler, itpm_key) or 0) == 20
    assert int(_local(handler, otpm_key) or 0) == 7


@pytest.mark.asyncio
async def test_an_unbilled_image_refusal_gives_back_its_project_itpm_otpm_reservation_v3():
    _api_key: Final = hash_token("sk-project-io-recitation")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=_api_key,
            project_id="proj-recited",
            project_metadata={
                "model_itpm_limit": {"gpt-4o-mini": 10_000},
                "model_otpm_limit": {"gpt-4o-mini": 10_000},
            },
        ),
        cache=local_cache,
        data={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 50,
            "litellm_call_id": "project-recited-call",
        },
        call_type="completion",
    )
    stash: Final = get_request_stash()
    assert stash is not None and stash.itpm_reserved_tokens > 0 and stash.otpm_reserved_tokens > 0

    await handler.async_log_failure_event(
        kwargs={
            "litellm_call_id": "project-recited-call",
            "exception": _billed_refusal(),
            "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert int(_local(handler, _counter("model_per_project_itpm", "proj-recited:gpt-4o-mini")) or 0) == 0
    assert int(_local(handler, _counter("model_per_project_otpm", "proj-recited:gpt-4o-mini")) or 0) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_first", [True, False])
async def test_a_request_logging_a_failure_and_a_success_settles_its_project_itpm_otpm_once_v3(
    failure_first: bool,
) -> None:
    api_key: Final = hash_token("sk-failure-and-success-project-io")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=api_key,
            project_id="proj-dropped",
            project_metadata={
                "model_itpm_limit": {"gpt-4o-mini": 10_000},
                "model_otpm_limit": {"gpt-4o-mini": 10_000},
            },
        ),
        cache=local_cache,
        data={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 50,
            "litellm_call_id": "dropped-project-call",
        },
        call_type="completion",
    )
    itpm_key: Final = _counter("model_per_project_itpm", "proj-dropped:gpt-4o-mini")
    otpm_key: Final = _counter("model_per_project_otpm", "proj-dropped:gpt-4o-mini")
    kwargs: Final = {
        "litellm_call_id": "dropped-project-call",
        "model": "gpt-4o-mini",
        "standard_logging_object": {"metadata": {"user_api_key_hash": api_key}},
    }
    now: Final = datetime.now()
    log_failure: Final = partial(
        handler.async_log_failure_event, kwargs=dict(kwargs), response_obj=None, start_time=now, end_time=now
    )
    log_success: Final = partial(
        handler.async_log_success_event,
        kwargs=dict(kwargs),
        response_obj=ModelResponse(usage=Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27)),
        start_time=now,
        end_time=now,
    )

    for log_event in (log_failure, log_success) if failure_first else (log_success, log_failure):
        await log_event()

    assert int(_local(handler, itpm_key) or 0) == 20
    assert int(_local(handler, otpm_key) or 0) == 7


@pytest.mark.asyncio
async def test_a_reservation_made_after_a_released_one_in_the_same_context_settles_at_its_usage_v3() -> None:
    api_key: Final = hash_token("sk-second-reservation")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key=api_key,
        tpm_limit=10_000,
        project_id="proj-second",
        project_metadata={
            "model_itpm_limit": {"gpt-4o-mini": 10_000},
            "model_otpm_limit": {"gpt-4o-mini": 10_000},
        },
    )
    now: Final = datetime.now()

    async def reserve(call_id: str) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 50,
                "litellm_call_id": call_id,
            },
            call_type="completion",
        )

    def logged(call_id: str) -> dict[str, object]:
        return {
            "litellm_call_id": call_id,
            "model": "gpt-4o-mini",
            "standard_logging_object": {"metadata": {"user_api_key_hash": api_key}},
        }

    await reserve("first-call")
    await handler.async_log_failure_event(kwargs=logged("first-call"), response_obj=None, start_time=now, end_time=now)
    await reserve("second-call")
    await handler.async_log_success_event(
        kwargs=logged("second-call"),
        response_obj=ModelResponse(usage=Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27)),
        start_time=now,
        end_time=now,
    )

    counters: Final = {
        "tokens": ("api_key", api_key),
        "itpm": ("model_per_project_itpm", "proj-second:gpt-4o-mini"),
        "otpm": ("model_per_project_otpm", "proj-second:gpt-4o-mini"),
    }
    settled: Final = {name: int(_local(handler, _counter(key, value)) or 0) for name, (key, value) in counters.items()}
    assert settled == {"tokens": 27, "itpm": 20, "otpm": 7}


# ----------------------- Per-MCP-server rate limiting (v3) -----------------------


def _make_mcp_handler() -> tuple[PROXY_MaxParallelRequestsHandler_v3, DualCache]:
    local_cache: Final = DualCache()
    handler: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(local_cache))
    return handler, local_cache


@pytest.mark.asyncio
async def test_mcp_per_key_rate_limit_uses_trusted_server_alias_v3() -> None:
    handler, local_cache = _make_mcp_handler()
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-mcp-key"),
        metadata={"mcp_rpm_limit": {"github-alias": 1}},
    )
    server: Final = MCPServer(
        server_id="server-1",
        name="github",
        alias="github-alias",
        server_name="github",
        transport=MCPTransport.http,
    )

    await enforce_mcp_server_rate_limits(handler, user_api_key_dict, server)

    with pytest.raises(ProxyRateLimitError, match="mcp_per_key"):
        await enforce_mcp_server_rate_limits(handler, user_api_key_dict, server)

    assert _local(handler, _counter("mcp_per_key", f"{user_api_key_dict.api_key}:github-alias")) == 0


@pytest.mark.asyncio
async def test_mcp_per_key_rejection_does_not_consume_shared_server_rpm_v3() -> None:
    handler, _ = _make_mcp_handler()
    server: Final = MCPServer(
        server_id="server-shared",
        name="github",
        server_name="github",
        transport=MCPTransport.http,
        rpm=2,
    )
    first_key: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-mcp-limited"),
        metadata={"mcp_rpm_limit": {"github": 1}},
    )
    second_key: Final = UserAPIKeyAuth(api_key=hash_token("sk-mcp-unlimited"))

    await enforce_mcp_server_rate_limits(handler, first_key, server)
    with pytest.raises(ProxyRateLimitError, match="mcp_per_key") as key_rejected:
        await enforce_mcp_server_rate_limits(handler, first_key, server)

    assert key_rejected.value.headers is not None
    assert key_rejected.value.headers["retry-after"] == str(handler.window_size)
    assert key_rejected.value.headers["rate_limit_type"] == "requests"
    assert key_rejected.value.headers["rate_limited_by"] == "mcp_per_key"
    assert key_rejected.value.headers["reset_at"]
    await enforce_mcp_server_rate_limits(handler, second_key, server)

    with pytest.raises(ProxyRateLimitError, match="mcp_server") as server_rejected:
        await enforce_mcp_server_rate_limits(handler, second_key, server)

    assert server_rejected.value.headers is not None
    assert server_rejected.value.headers["retry-after"] == str(handler.window_size)
    assert server_rejected.value.headers["rate_limit_type"] == "requests"
    assert server_rejected.value.headers["reset_at"]


@pytest.mark.asyncio
async def test_mcp_per_key_rate_limit_is_scoped_to_server_identity_v3() -> None:
    handler, _ = _make_mcp_handler()
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-mcp-key"),
        metadata={"mcp_rpm_limit": {"github": 1}},
    )
    github: Final = MCPServer(
        server_id="server-github",
        name="github",
        server_name="github",
        transport=MCPTransport.http,
    )
    slack: Final = MCPServer(
        server_id="server-slack",
        name="slack",
        server_name="slack",
        transport=MCPTransport.http,
    )

    await enforce_mcp_server_rate_limits(handler, user_api_key_dict, github)
    await enforce_mcp_server_rate_limits(handler, user_api_key_dict, slack)

    with pytest.raises(ProxyRateLimitError, match="mcp_per_key"):
        await enforce_mcp_server_rate_limits(handler, user_api_key_dict, github)


@pytest.mark.asyncio
async def test_raw_mcp_server_name_does_not_create_mcp_descriptor_v3() -> None:
    handler, _ = _make_mcp_handler()
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-mcp-key"),
        metadata={"mcp_rpm_limit": {"github": 5}},
    )

    local_cache: Final = DualCache()
    await handler.async_pre_call_hook(
        user_api_key_dict,
        local_cache,
        {"model": "gpt-4o-mini", "mcp_server_name": "github"},
        "call_mcp_tool",
    )

    for kind in ("requests", "tokens"):
        assert _local(handler, _counter("mcp_per_key", f"{user_api_key_dict.api_key}:github", kind)) is None


@pytest.mark.asyncio
async def test_mcp_per_team_rate_limit_is_enforced_from_team_metadata_v3() -> None:
    handler, _ = _make_mcp_handler()
    server: Final = MCPServer(
        server_id="server-1",
        name="github",
        server_name="github",
        transport=MCPTransport.http,
    )
    first_key: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-mcp-first"),
        team_id="team-1",
        team_metadata={"mcp_rpm_limit": {"github": 1}},
    )
    second_key: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-mcp-second"),
        team_id="team-1",
        team_metadata={"mcp_rpm_limit": {"github": 1}},
    )

    await enforce_mcp_server_rate_limits(handler, first_key, server)

    with pytest.raises(ProxyRateLimitError, match="mcp_per_team"):
        await enforce_mcp_server_rate_limits(handler, second_key, server)


@pytest.mark.asyncio
async def test_mcp_server_rpm_is_shared_across_keys_v3() -> None:
    handler, _ = _make_mcp_handler()
    server: Final = MCPServer(
        server_id="server-1",
        name="github",
        server_name="github",
        transport=MCPTransport.http,
        rpm=2,
    )
    first_key: Final = UserAPIKeyAuth(api_key=hash_token("sk-mcp-first"))
    second_key: Final = UserAPIKeyAuth(api_key=hash_token("sk-mcp-second"))

    await enforce_mcp_server_rate_limits(handler, first_key, server)
    await enforce_mcp_server_rate_limits(handler, second_key, server)

    with pytest.raises(ProxyRateLimitError, match="mcp_server"):
        await enforce_mcp_server_rate_limits(handler, second_key, server)


@pytest.mark.asyncio
async def test_mcp_server_rpm_zero_rejects_first_request_v3() -> None:
    handler, _ = _make_mcp_handler()
    server: Final = MCPServer(
        server_id="server-zero",
        name="github",
        server_name="github",
        transport=MCPTransport.http,
        rpm=0,
    )

    with pytest.raises(ProxyRateLimitError, match="mcp_server"):
        await enforce_mcp_server_rate_limits(handler, None, server)


@pytest.mark.asyncio
async def test_mcp_server_without_any_rate_limits_skips_cache_v3() -> None:
    handler, local_cache = _make_mcp_handler()
    server: Final = MCPServer(
        server_id="server-unlimited",
        name="github",
        server_name="github",
        transport=MCPTransport.http,
    )

    await enforce_mcp_server_rate_limits(handler, None, server)

    assert _local(handler, _counter("mcp_server", server.server_id, "requests")) is None


def _seed_max_parallel_requests_slots(
    handler: _PROXY_MaxParallelRequestsHandler, gauge: RateLimitGauge, slot_ids: list[str]
) -> None:
    handler.rate_limits.set_local(
        gauge, {slot_id: time.time() for slot_id in slot_ids}, PARALLEL_REQUEST_SLOT_TTL_SECONDS
    )


@pytest.mark.asyncio
async def test_completed_responses_post_call_releases_parallel_slot() -> None:
    api_key = hash_token("sk-responses-post-call")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1)
    data = {
        "model": "gpt-4o-mini",
        "input": "hello",
        "litellm_call_id": "responses-owner",
    }
    parallel_key = RateLimitScope("api_key", api_key).gauge

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=data,
        call_type="aresponses",
    )
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 1

    await handler.async_post_call_success_hook(
        data=data,
        user_api_key_dict=user_api_key_dict,
        response=ResponsesAPIResponse(
            id="resp_parallel_slot",
            created_at=0,
            model="gpt-4o-mini",
            object="response",
            output=[],
            status="completed",
        ),
    )
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 0

    await handler.async_log_success_event(
        kwargs={"litellm_call_id": data["litellm_call_id"]},
        response_obj=None,
        start_time=None,
        end_time=None,
    )
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 0


@pytest.mark.asyncio
async def test_mcp_tool_call_inside_admitted_request_reuses_its_parallel_slot() -> None:
    api_key: Final = hash_token("sk-mcp-auto-execute")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1)
    parallel_key: Final = RateLimitScope("api_key", api_key).gauge
    owner_call_id: Final = "mcp-auto-execute-owner"

    async def in_flight() -> int:
        return _gauge_in_flight(handler, _local(handler, parallel_key))

    def mcp_tool_call() -> dict[str, object]:
        return {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Tool: add"}],
            "mcp_server_name": "math",
        }

    async def pre_call(data: dict[str, object], call_type: str) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data=data,
            call_type=call_type,
        )

    async def pre_call_from_another_request(data: dict[str, object], call_type: str) -> None:
        await contextvars.Context().run(asyncio.create_task, pre_call(data, call_type))

    await pre_call(
        {"model": "gpt-4o-mini", "input": "add 2 and 3", "litellm_call_id": owner_call_id},
        CallTypes.aresponses.value,
    )
    await pre_call(mcp_tool_call(), CallTypes.call_mcp_tool.value)
    await pre_call(mcp_tool_call(), CallTypes.call_mcp_tool.value)
    assert await in_flight() == 1

    with pytest.raises(HTTPException):
        await pre_call_from_another_request(mcp_tool_call(), CallTypes.call_mcp_tool.value)

    await handler.async_log_success_event(
        kwargs={"litellm_call_id": owner_call_id},
        response_obj=None,
        start_time=None,
        end_time=None,
    )
    assert await in_flight() == 0
    await pre_call_from_another_request(
        {"model": "gpt-4o-mini", "input": "next request"},
        CallTypes.aresponses.value,
    )
    assert await in_flight() == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("sampling_succeeds", "tokens_added"), [(True, 15), (False, 0)], ids=["succeeds", "fails"])
async def test_sampling_inside_a_tool_call_runs_on_the_tool_calls_slot_and_settles_its_own_tokens(
    sampling_succeeds: bool, tokens_added: int
) -> None:
    api_key: Final = hash_token("mcp-sampling-key")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1, tpm_limit=10**6)
    parallel_key: Final = RateLimitScope("api_key", api_key).gauge
    tool_request_state: Final = handler.native_logger.request_state()

    def in_flight() -> int:
        return _gauge_in_flight(handler, _local(handler, parallel_key))

    async def pre_call(data: dict[str, object], call_type: str, request_state: object = tool_request_state) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data=data,
            call_type=call_type,
            request_state=request_state,
        )

    await pre_call(
        {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Tool: sample"}]},
        CallTypes.call_mcp_tool.value,
    )
    tokens_before_sampling: Final = _tokens_counted(handler, "api_key", api_key)
    sampling_kwargs: Final = {
        "litellm_call_id": "sampling",
        "call_type": CallTypes.acompletion.value,
        "standard_logging_object": {"metadata": {"user_api_key_hash": api_key}},
    }
    async with borrowing_request_slot(get_request_stash()):
        await pre_call(
            {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "summarize"}],
                "litellm_call_id": "sampling",
            },
            CallTypes.acompletion.value,
        )
        assert in_flight() == 1
        assert _rate_limits_checked(), "sampling on a borrowed slot must keep its own rate-limit snapshot"
        if sampling_succeeds:
            await handler.async_log_success_event(
                kwargs=sampling_kwargs,
                response_obj=ModelResponse(usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)),
                start_time=None,
                end_time=None,
            )
        else:
            await handler.async_log_failure_event(
                kwargs=sampling_kwargs, response_obj=None, start_time=None, end_time=None
            )
    assert _tokens_counted(handler, "api_key", api_key) == tokens_before_sampling + tokens_added
    assert in_flight() == 1
    with pytest.raises(HTTPException):
        await contextvars.Context().run(
            asyncio.create_task,
            pre_call(
                {"model": "gpt-4o-mini", "input": "other"},
                CallTypes.aresponses.value,
                handler.native_logger.request_state(),
            ),
        )

    await handler.async_log_success_event(
        kwargs={"litellm_call_id": "tool"}, response_obj=None, start_time=None, end_time=None
    )
    assert in_flight() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("sampling_succeeds", [True, False], ids=["succeeds", "fails"])
async def test_sampling_outside_a_tool_call_takes_and_gives_back_a_slot_of_its_own(sampling_succeeds: bool) -> None:
    api_key: Final = hash_token("mcp-listing-sampling-key")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=2)
    parallel_key: Final = RateLimitScope("api_key", api_key).gauge
    outer_request_state: Final = handler.native_logger.request_state()

    def in_flight() -> int:
        return _gauge_in_flight(handler, _local(handler, parallel_key))

    async def pre_call(data: dict[str, object]) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data=data,
            call_type=CallTypes.acompletion.value,
            request_state=outer_request_state,
        )

    await pre_call(
        {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "list tools"}],
            "litellm_call_id": "listing-outer",
        }
    )
    async with borrowing_request_slot(None):
        await pre_call(
            {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "sampled while listing tools"}],
                "litellm_call_id": "listing-sampling",
            }
        )
        assert in_flight() == 2
        sampling_kwargs: Final = {"litellm_call_id": "listing-sampling", "call_type": CallTypes.acompletion.value}
        if sampling_succeeds:
            await handler.async_log_success_event(
                kwargs=sampling_kwargs, response_obj=None, start_time=None, end_time=None
            )
        else:
            await handler.async_log_failure_event(
                kwargs=sampling_kwargs, response_obj=None, start_time=None, end_time=None
            )
    assert in_flight() == 1

    await handler.async_log_success_event(
        kwargs={"litellm_call_id": "listing-outer"}, response_obj=None, start_time=None, end_time=None
    )
    assert in_flight() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tools_reached_their_pre_calls",
    [True, False],
    ids=["tools_failed_after_their_pre_calls", "tools_failed_before_their_pre_calls"],
)
@pytest.mark.parametrize(
    ("request_succeeds", "tokens_counted_at_the_end"),
    [(False, 0), (True, 15)],
    ids=["request_fails", "request_succeeds"],
)
async def test_failed_mcp_tool_calls_keep_their_requests_parallel_slot_and_reservation(
    tools_reached_their_pre_calls: bool,
    request_succeeds: bool,
    tokens_counted_at_the_end: int,
) -> None:
    api_key: Final = hash_token("sk-mcp-tool-failure")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1, tpm_limit=10_000)
    parallel_key: Final = RateLimitScope("api_key", api_key).gauge
    owner_call_id: Final = "mcp-tool-failure-owner"

    async def in_flight() -> int:
        return _gauge_in_flight(handler, _local(handler, parallel_key))

    async def pre_call(data: dict[str, object], call_type: str) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data=data,
            call_type=call_type,
        )

    async def pre_call_from_another_request() -> None:
        await contextvars.Context().run(
            asyncio.create_task,
            pre_call({"model": "gpt-4o-mini", "input": "next request"}, CallTypes.aresponses.value),
        )

    async def post_call_failure(request_data: dict[str, object]) -> None:
        await handler.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("call failed"),
            user_api_key_dict=user_api_key_dict,
        )

    await pre_call(
        {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "add 2 and 3"}],
            "max_tokens": 50,
            "litellm_call_id": owner_call_id,
        },
        CallTypes.acompletion.value,
    )
    request_reservation: Final = _tokens_counted(handler, "api_key", api_key)

    for tool_call_id in ("call_1", "call_2"):
        if tools_reached_their_pre_calls:
            await pre_call(
                {"model": "MCP: add", "messages": [{"role": "user", "content": "Tool: add"}], "mcp_server_name": "math"},
                CallTypes.call_mcp_tool.value,
            )
        with nested_tool_call_failure():
            await post_call_failure(
                {"call_type": CallTypes.call_mcp_tool.value, "litellm_call_id": f"{owner_call_id}_{tool_call_id}"}
            )

    assert request_reservation > 0
    assert _tokens_counted(handler, "api_key", api_key) == request_reservation
    assert await in_flight() == 1
    with pytest.raises(HTTPException):
        await pre_call_from_another_request()

    if request_succeeds:
        await handler.async_log_success_event(
            {"litellm_call_id": owner_call_id, "standard_logging_object": {"metadata": {"user_api_key_hash": api_key}}},
            ModelResponse(model="gpt-4o-mini", usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)),
            None,
            None,
        )
    else:
        await post_call_failure({"call_type": CallTypes.acompletion.value, "litellm_call_id": owner_call_id})

    assert _tokens_counted(handler, "api_key", api_key) == tokens_counted_at_the_end
    assert await in_flight() == 0
    await pre_call_from_another_request()


@pytest.mark.asyncio
async def test_failed_standalone_mcp_tool_call_frees_its_own_parallel_slot() -> None:
    api_key: Final = hash_token("sk-standalone-mcp-tool-failure")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1)
    parallel_key: Final = RateLimitScope("api_key", api_key).gauge

    call_id: Final = "standalone-mcp-tool-call"

    async def pre_call() -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={
                "model": "MCP: add",
                "messages": [{"role": "user", "content": "Tool: add"}],
                "mcp_server_name": "math",
                "litellm_call_id": call_id,
            },
            call_type=CallTypes.call_mcp_tool.value,
        )

    await pre_call()
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 1

    await handler.async_post_call_failure_hook(
        request_data={"call_type": CallTypes.call_mcp_tool.value, "litellm_call_id": call_id},
        original_exception=Exception("tool failed"),
        user_api_key_dict=user_api_key_dict,
    )

    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 0
    await contextvars.Context().run(asyncio.create_task, pre_call())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream", "in_flight_after_first_round_logs"),
    [(False, 1), (True, 0)],
    ids=["non_stream_round_logged_late_keeps_slot", "stream_logged_at_its_end_releases_slot"],
)
async def test_first_round_logged_after_tool_call_reuse_releases_only_at_request_end(
    stream: bool, in_flight_after_first_round_logs: int
) -> None:
    reused_at: Final = datetime(2026, 1, 5, 12, 0, 0)
    api_key: Final = hash_token(f"sk-mcp-late-round-log-{stream}")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
        time_provider=lambda: reused_at,
    )
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1)
    parallel_key: Final = RateLimitScope("api_key", api_key).gauge
    owner_call_id: Final = f"mcp-late-round-log-{stream}"

    async def in_flight() -> int:
        return _gauge_in_flight(handler, _local(handler, parallel_key))

    async def pre_call(data: dict[str, object], call_type: str) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data=data,
            call_type=call_type,
        )

    async def round_logged(ended_at: datetime) -> None:
        await handler.async_log_success_event(
            kwargs={"litellm_call_id": owner_call_id, "stream": stream},
            response_obj=None,
            start_time=None,
            end_time=ended_at,
        )

    await pre_call(
        {
            "model": "claude-haiku-5-5",
            "messages": [{"role": "user", "content": "add 2 and 3"}],
            "litellm_call_id": owner_call_id,
        },
        CallTypes.anthropic_messages.value,
    )
    await pre_call(
        {"model": "MCP: add", "messages": [{"role": "user", "content": "Tool: add"}], "mcp_server_name": "math"},
        CallTypes.call_mcp_tool.value,
    )

    await round_logged(reused_at - timedelta(seconds=1))
    assert await in_flight() == in_flight_after_first_round_logs

    await round_logged(reused_at + timedelta(seconds=1))
    assert await in_flight() == 0


@pytest.mark.asyncio
async def test_completed_mcp_replay_stream_frees_slot_its_logged_first_round_kept() -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.anthropic.messages.native.fake_stream_iterator import (
        FakeAnthropicMessagesStreamIterator,
    )
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    reused_at: Final = datetime(2026, 1, 5, 12, 0, 0)
    api_key: Final = hash_token("sk-mcp-replayed-stream")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
        time_provider=lambda: reused_at,
    )
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = handler
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1)
    parallel_key: Final = RateLimitScope("api_key", api_key).gauge
    owner_call_id: Final = "mcp-replayed-stream-owner"
    messages: Final = [{"role": "user", "content": "add 2 and 3"}]

    async def in_flight() -> int:
        return _gauge_in_flight(handler, _local(handler, parallel_key))

    async def pre_call(data: dict[str, object], call_type: str) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data=data,
            call_type=call_type,
        )

    await pre_call(
        {"model": "claude-haiku-5-5", "messages": messages, "stream": True, "litellm_call_id": owner_call_id},
        CallTypes.anthropic_messages.value,
    )
    await pre_call(
        {"model": "MCP: add", "messages": [{"role": "user", "content": "Tool: add"}], "mcp_server_name": "math"},
        CallTypes.call_mcp_tool.value,
    )
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-haiku-5-5",
        messages=messages,
        stream=True,
        call_type=CallTypes.anthropic_messages.value,
        start_time=None,
        litellm_call_id=owner_call_id,
        function_id="mcp-replayed-stream",
    )
    assert logging_obj.claim_async_success_log()
    await handler.async_log_success_event(
        kwargs={"litellm_call_id": owner_call_id, "stream": False},
        response_obj=None,
        start_time=None,
        end_time=reused_at - timedelta(seconds=1),
    )
    assert await in_flight() == 1

    replay: Final = FakeAnthropicMessagesStreamIterator(
        response={
            "id": "msg_replayed",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": "2 + 3 = 5"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 20, "output_tokens": 8},
        }
    )
    with _override_litellm_callbacks([]):
        streamed: Final = [
            chunk
            async for chunk in ProxyBaseLLMRequestProcessing.async_sse_data_generator(
                response=replay,
                user_api_key_dict=user_api_key_dict,
                request_data={
                    "model": "claude-haiku-5-5",
                    "litellm_call_id": owner_call_id,
                    "litellm_logging_obj": logging_obj,
                },
                proxy_logging_obj=proxy_logging_obj,
            )
        ]

    assert b"event: message_stop" in streamed[-1]
    assert await in_flight() == 0


@pytest.mark.asyncio
async def test_mcp_tool_call_reusing_request_slot_keeps_request_max_parallel_headers() -> None:
    api_key: Final = hash_token("sk-mcp-reuse-headers")
    local_cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=2)
    data: Final[dict[str, object]] = {
        "model": "gpt-4o-mini",
        "input": "add 2 and 3",
        "litellm_call_id": "mcp-reuse-headers-owner",
    }
    for request_data, call_type in (
        (data, CallTypes.aresponses.value),
        (
            {"model": "MCP: add", "messages": [{"role": "user", "content": "Tool: add"}], "mcp_server_name": "math"},
            CallTypes.call_mcp_tool.value,
        ),
    ):
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data=request_data,
            call_type=call_type,
        )
    response: Final = ModelResponse(
        id="mcp-reuse-headers",
        object="chat.completion",
        created=0,
        model="gpt-4o-mini",
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        choices=[],
    )
    response._hidden_params = {}

    await handler.async_post_call_success_hook(data=data, user_api_key_dict=user_api_key_dict, response=response)

    headers: Final = response._hidden_params["additional_headers"]
    assert headers["x-ratelimit-api_key-limit-max_parallel_requests"] == 2
    assert headers["x-ratelimit-api_key-remaining-max_parallel_requests"] == 1


async def _build_admitted_limiter():
    """Build a v3 limiter with one admitted request holding its api-key parallel slot."""
    api_key = hash_token("sk-disconnect")
    cache = DualCache()
    limiter = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    counter_key = RateLimitScope("api_key", api_key).gauge
    user_api_key_dict = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=2)
    await limiter.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict, cache=cache, data={"model": "gpt-test"}, call_type=""
    )
    return limiter, cache, counter_key, user_api_key_dict


@contextmanager
def _override_litellm_callbacks(new_callbacks):
    """Swap litellm.callbacks so _callback_capabilities recomputes deterministically."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(litellm, "callbacks", new_callbacks)
        yield


async def _drain_release_task():
    # The disconnect release is scheduled fire-and-forget via create_task.
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_release_max_parallel_requests_on_disconnect_v3():
    """
    Regression for issue #27955: a stream cancelled mid-flight must release the
    pre-call +1 reservation. The success/failure logging callbacks never fire
    on cancellation, so without an explicit release the api-key counter climbs
    by one per cancelled request until the key wedges at its limit. The release
    must decrement the api-key max_parallel_requests counter by exactly one.
    """
    _api_key = hash_token("sk-98765")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(api_key=_api_key, max_parallel_requests=2)
    counter_key = RateLimitScope("api_key", _api_key).gauge

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict, cache=local_cache, data={"model": "gpt-3.5-turbo"}, call_type=""
    )
    assert _gauge_in_flight(handler, _local(handler, counter_key)) == 1

    await handler.async_release_max_parallel_requests_on_disconnect(user_api_key_dict)

    assert get_request_stash().parallel_slot is None
    assert _gauge_in_flight(handler, _local(handler, counter_key)) == 0


@pytest.mark.asyncio
async def test_a_realtime_slot_freed_at_hang_up_admits_a_reconnect_the_hung_up_sessions_log_cannot_free_v3():
    api_key: Final = hash_token("sk-realtime-hang-up")
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1)
    hung_up: Final = contextvars.Context()

    async def admit() -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=auth, cache=cache, data={"model": "gpt-realtime"}, call_type="_arealtime"
        )

    async def log_session() -> None:
        await handler.async_log_success_event(
            kwargs={"standard_logging_object": {"metadata": {"user_api_key_hash": api_key}}},
            response_obj=ModelResponse(usage=Usage(prompt_tokens=133, completion_tokens=49, total_tokens=182)),
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

    await asyncio.create_task(admit(), context=hung_up)
    await asyncio.create_task(handler.release_realtime_session_slot(auth), context=hung_up)
    await asyncio.create_task(admit(), context=contextvars.Context())
    await asyncio.create_task(log_session(), context=hung_up)

    with pytest.raises(HTTPException) as refused:
        await asyncio.create_task(admit(), context=contextvars.Context())
    assert refused.value.status_code == 429


@pytest.mark.asyncio
async def test_release_on_disconnect_works_when_key_config_changed_v3():
    """
    The disconnect release must be driven by the stashed acquisition, not the
    key object's current max_parallel_requests configuration: if the limit is
    cleared on the key while a request is in flight, the acquired slot still
    has to be released or it lingers until TTL pruning.
    """
    _api_key = hash_token("sk-98765")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    counter_key = RateLimitScope("api_key", _api_key).gauge
    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=_api_key, max_parallel_requests=2),
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )
    assert _gauge_in_flight(handler, _local(handler, counter_key)) == 1

    await handler.async_release_max_parallel_requests_on_disconnect(
        UserAPIKeyAuth(api_key=_api_key, max_parallel_requests=None)
    )
    assert _gauge_in_flight(handler, _local(handler, counter_key)) == 0


@pytest.mark.asyncio
async def test_post_call_failure_hook_releases_parallel_slot_v3():
    """
    A proxy-level rejection raised by a downstream hook after the rate
    limiter's pre-call hook acquired a slot (guardrail, budget check) must
    release that slot via async_post_call_failure_hook:
    async_log_failure_event never fires for proxy-side rejections, so
    without this the slot lingers for the full slot TTL and moderate
    rejection rates wedge the key at its limit. The release must also be
    idempotent with a later failure callback in the same flow.
    """
    _api_key = hash_token("sk-98765")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(api_key=_api_key, max_parallel_requests=1)
    counter_key = RateLimitScope("api_key", _api_key).gauge

    admitted_data: dict[str, Any] = {"model": "gpt-3.5-turbo"}
    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=admitted_data,
        call_type="",
    )
    assert _gauge_in_flight(handler, _local(handler, counter_key)) == 1

    await handler.async_post_call_failure_hook(
        request_data=admitted_data,
        original_exception=Exception("guardrail rejected the request"),
        user_api_key_dict=user_api_key_dict,
    )
    assert _gauge_in_flight(handler, _local(handler, counter_key)) == 0

    await handler.async_log_failure_event(
        kwargs={
            "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )
    assert _gauge_in_flight(handler, _local(handler, counter_key)) == 0

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )


@pytest.mark.asyncio
async def test_success_event_releases_parallel_slot_v3(monkeypatch):
    """
    A successful completion must release exactly the slot its pre-call
    acquired, freeing capacity for the next request; without it every
    completed request would keep occupying the gauge until TTL pruning.
    """
    _api_key = hash_token("sk-98765")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(api_key=_api_key, max_parallel_requests=1)
    counter_key = RateLimitScope("api_key", _api_key).gauge

    admitted_data: dict[str, Any] = {"model": "gpt-3.5-turbo"}
    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=admitted_data,
        call_type="",
    )
    assert _gauge_in_flight(handler, _local(handler, counter_key)) == 1

    await handler.async_log_success_event(
        kwargs={
            "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
        },
        response_obj=ModelResponse(usage=Usage(prompt_tokens=5, completion_tokens=5, total_tokens=10)),
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert _gauge_in_flight(handler, _local(handler, counter_key)) == 0

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data={"model": "gpt-3.5-turbo"},
        call_type="",
    )


_SSE_KEEPALIVE_CALLBACK_TIME: Final = datetime(2026, 1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("after_ping", [False, True], ids=["fast", "pinged"])
@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
@pytest.mark.parametrize("preadmitted", [False, True], ids=["producer-admission", "existing-admission"])
async def test_sse_keepalive_releases_parallel_capacity(after_ping: bool, fails: bool, preadmitted: bool) -> None:
    from fastapi.responses import StreamingResponse

    from litellm.proxy.common_request_processing import open_sse_before_first_byte
    from litellm.proxy.common_utils.sse_keepalive import SSE_COMMENT_PING_BYTES

    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    api_key: Final = hash_token("sk-keepalive-release")
    auth: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1)
    counter: Final = RateLimitScope("api_key", api_key).gauge

    async def request(call_id: str) -> None:
        data: Final = {"model": "test-model", "litellm_call_id": call_id}
        upstream_answers: Final = asyncio.Event()
        if not after_ping:
            upstream_answers.set()

        async def admit() -> None:
            await handler.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=data, call_type="acompletion")

        async def failure(exc: Exception) -> None:
            await handler.async_post_call_failure_hook(
                request_data=data, original_exception=exc, user_api_key_dict=auth
            )

        async def stream() -> AsyncGenerator[bytes, None]:
            yield b"data: [DONE]\n\n"
            await handler.async_log_success_event(
                kwargs={
                    "litellm_call_id": call_id,
                    "standard_logging_object": {"metadata": {"user_api_key_hash": api_key}},
                },
                response_obj=ModelResponse(usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2)),
                start_time=_SSE_KEEPALIVE_CALLBACK_TIME,
                end_time=_SSE_KEEPALIVE_CALLBACK_TIME,
            )

        async def produce() -> StreamingResponse:
            if not preadmitted:
                await admit()
            await upstream_answers.wait()
            if fails:
                raise HTTPException(status_code=502, detail="upstream failed")
            return StreamingResponse(stream())

        if preadmitted:
            await admit()
        response_call: Final = open_sse_before_first_byte(
            produce(), 0.001 if after_ping else 60.0, on_late_failure=failure
        )
        if fails and not after_ping:
            with pytest.raises(HTTPException) as rejected:
                await response_call
            assert rejected.value.status_code == 502
            await failure(rejected.value)
            return
        response: Final = await response_call
        first: Final = await anext(response.body_iterator)
        if after_ping:
            upstream_answers.set()
        rest: Final = tuple([chunk async for chunk in response.body_iterator])
        assert first == (SSE_COMMENT_PING_BYTES if after_ping else b"data: [DONE]\n\n")
        if fails:
            error_frame: Final = rest[-2]
            assert isinstance(error_frame, bytes) and b"upstream failed" in error_frame
            assert rest[-1] == b"data: [DONE]\n\n"
        elif after_ping:
            assert rest[-1] == b"data: [DONE]\n\n"
        else:
            assert rest == ()

    for index in range(3):
        await contextvars.Context().run(asyncio.create_task, request(f"keepalive-{index}"))
        assert _gauge_in_flight(handler, _local(handler, counter)) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("leaves_by", ["close", "cancel"])
@pytest.mark.parametrize("preadmitted", [False, True], ids=["producer-admission", "existing-admission"])
async def test_sse_keepalive_releases_parallel_capacity_when_the_reader_leaves_during_pings(
    leaves_by: str, preadmitted: bool
) -> None:
    from fastapi.responses import StreamingResponse

    from litellm.proxy.common_request_processing import open_sse_before_first_byte
    from litellm.proxy.common_utils.sse_keepalive import SSE_COMMENT_PING_BYTES

    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    api_key: Final = hash_token("sk-keepalive-reader-leaves")
    auth: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1)
    counter: Final = RateLimitScope("api_key", api_key).gauge

    async def request(call_id: str) -> None:
        data: Final = {"model": "test-model", "litellm_call_id": call_id}
        admitted: Final = asyncio.Event()
        never_answers: Final = asyncio.Event()
        upstream_cancelled: Final = asyncio.Event()
        reported: Final = asyncio.Queue[Exception]()

        async def admit() -> None:
            await handler.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=data, call_type="acompletion")

        async def failure(exc: Exception) -> None:
            await reported.put(exc)
            await handler.async_post_call_failure_hook(
                request_data=data, original_exception=exc, user_api_key_dict=auth
            )

        async def produce() -> StreamingResponse:
            if not preadmitted:
                await admit()
            admitted.set()
            try:
                await never_answers.wait()
            except asyncio.CancelledError:
                upstream_cancelled.set()
                raise
            return StreamingResponse(iter(()))

        if preadmitted:
            await admit()
        response: Final = await open_sse_before_first_byte(produce(), 0.001, on_late_failure=failure)
        assert isinstance(response, StreamingResponse)
        assert await anext(response.body_iterator) == SSE_COMMENT_PING_BYTES
        await admitted.wait()

        reading: Final = asyncio.Event()

        async def read_until_cancelled() -> None:
            async for _ in response.body_iterator:
                reading.set()

        if leaves_by == "close":
            body: Final = response.body_iterator
            assert isinstance(body, AsyncGenerator)
            await body.aclose()
        else:
            reader: Final = asyncio.ensure_future(read_until_cancelled())
            await reading.wait()
            reader.cancel()
            with pytest.raises(asyncio.CancelledError):
                await reader
        assert upstream_cancelled.is_set()
        left: Final = reported.get_nowait()
        assert isinstance(left, HTTPException) and left.status_code == LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
        assert reported.empty()

    for index in range(3):
        await contextvars.Context().run(asyncio.create_task, request(f"keepalive-left-{index}"))
        assert _gauge_in_flight(handler, _local(handler, counter)) == 0


@pytest.mark.asyncio
async def test_sse_keepalive_rejects_overlap_and_reuses_completed_capacity() -> None:
    from fastapi.responses import StreamingResponse

    from litellm.proxy.common_request_processing import open_sse_before_first_byte

    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    api_key: Final = hash_token("sk-keepalive-overlap")
    auth: Final = UserAPIKeyAuth(api_key=api_key, max_parallel_requests=1)
    admitted: Final = asyncio.Event()
    finish: Final = asyncio.Event()

    async def request(call_id: str) -> None:
        async def stream() -> AsyncGenerator[bytes, None]:
            await finish.wait()
            yield b"data: [DONE]\n\n"
            await handler.async_post_call_success_hook(
                data={"litellm_call_id": call_id}, user_api_key_dict=auth, response=ModelResponse()
            )

        async def produce() -> StreamingResponse:
            await handler.async_pre_call_hook(
                user_api_key_dict=auth,
                cache=cache,
                data={"model": "test-model", "litellm_call_id": call_id},
                call_type="acompletion",
            )
            admitted.set()
            return StreamingResponse(stream())

        response: Final = await open_sse_before_first_byte(produce(), 60.0)
        assert tuple([chunk async for chunk in response.body_iterator]) == (b"data: [DONE]\n\n",)

    first: Final = contextvars.Context().run(asyncio.create_task, request("first"))
    await admitted.wait()
    try:
        with pytest.raises(HTTPException) as rejected:
            await contextvars.Context().run(asyncio.create_task, request("overlapping"))
        assert rejected.value.status_code == 429
    finally:
        finish.set()
        await first
    await contextvars.Context().run(asyncio.create_task, request("after-completion"))


@pytest.mark.asyncio
async def test_release_max_parallel_requests_on_disconnect_noop_v3():
    """
    The release must be a no-op when the key never reserved a parallel slot
    (no api_key, or max_parallel_requests unset). Otherwise a cancelled
    no-limit request would drive an unrelated counter negative.
    """
    _api_key = hash_token("sk-98765")
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    counter_key = RateLimitScope("api_key", _api_key).gauge

    await handler.async_release_max_parallel_requests_on_disconnect(
        UserAPIKeyAuth(api_key=_api_key, max_parallel_requests=None)
    )
    assert _local(handler, counter_key) is None

    await handler.async_release_max_parallel_requests_on_disconnect(
        UserAPIKeyAuth(api_key=None, max_parallel_requests=5)
    )
    assert _local(handler, counter_key) is None


@pytest.mark.parametrize("disconnect", ["cancel", "aclose"])
@pytest.mark.asyncio
async def test_async_streaming_data_generator_releases_counter_on_disconnect_v3(
    disconnect,
):
    """
    Regression for issue #27955 on the outer SSE generator (used by /v1/messages
    and other event-stream routes). A client that disconnects mid-stream raises
    GeneratorExit (aclose) or CancelledError into async_streaming_data_generator;
    both are BaseException and bypass the success/failure logging callbacks, so
    the generator itself must refund the pre-call max_parallel_requests +1.
    Releasing inside the nested iterator hook does not work because that
    generator is only closed on garbage collection, which is non-deterministic.
    """
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    limiter, cache, counter_key, user_api_key_dict = await _build_admitted_limiter()
    assert _gauge_in_flight(limiter, _local(limiter, counter_key)) == 1

    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = limiter

    async def upstream():
        yield ModelResponse()
        if disconnect == "cancel":
            raise asyncio.CancelledError()
        while True:
            yield ModelResponse()

    with _override_litellm_callbacks([]):
        gen = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
            response=upstream(),
            user_api_key_dict=user_api_key_dict,
            request_data={"model": "claude-test"},
            proxy_logging_obj=proxy_logging_obj,
        )
        await gen.__anext__()
        if disconnect == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await gen.__anext__()
        else:
            await gen.aclose()
        await _drain_release_task()

    assert _gauge_in_flight(limiter, _local(limiter, counter_key)) == 0


@pytest.mark.parametrize("disconnect", ["cancel", "aclose"])
@pytest.mark.asyncio
async def test_async_data_generator_releases_counter_on_disconnect_v3(disconnect):
    """
    Regression for issue #27955 on the chat-completions outer generator
    (proxy_server.async_data_generator). With only the v3 parallel limiter
    enabled, needs_iterator_wrap() is False, so this generator iterates the
    upstream response directly and the iterator hook is bypassed entirely -- the
    gap that let a disconnect leak the slot in the default limiter-only config.
    A mid-stream disconnect must still refund the pre-call +1.
    """
    from litellm.proxy import proxy_server

    limiter, cache, counter_key, user_api_key_dict = await _build_admitted_limiter()
    proxy_logging_obj = proxy_server.proxy_logging_obj
    saved_hook = proxy_logging_obj.proxy_hook_mapping.get("parallel_request_limiter")
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = limiter

    async def upstream():
        yield ModelResponse()
        if disconnect == "cancel":
            raise asyncio.CancelledError()
        while True:
            yield ModelResponse()

    try:
        with _override_litellm_callbacks([]):
            assert proxy_logging_obj.needs_iterator_wrap() is False
            gen = proxy_server.async_data_generator(
                response=upstream(),
                user_api_key_dict=user_api_key_dict,
                request_data={"model": "gpt-test"},
            )
            await gen.__anext__()
            if disconnect == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await gen.__anext__()
            else:
                await gen.aclose()
            await _drain_release_task()
        assert _gauge_in_flight(limiter, _local(limiter, counter_key)) == 0
    finally:
        if saved_hook is not None:
            proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = saved_hook
        else:
            proxy_logging_obj.proxy_hook_mapping.pop("parallel_request_limiter", None)


@pytest.mark.asyncio
async def test_async_data_generator_releases_counter_when_wrapped_v3():
    """
    Companion to the no-wrap case for issue #27955. With an iterator-override
    callback active, needs_iterator_wrap() is True and async_data_generator
    drives the chained iterator hook. The refund must still fire exactly once
    from the outer generator: the counter returns to 0 (not -1), proving the
    nested hook does not also refund and there is no double decrement.
    """
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.proxy import proxy_server

    class _PassthroughIteratorOverride(CustomLogger):
        async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
            async for chunk in response:
                yield chunk

    limiter, cache, counter_key, user_api_key_dict = await _build_admitted_limiter()
    proxy_logging_obj = proxy_server.proxy_logging_obj
    saved_hook = proxy_logging_obj.proxy_hook_mapping.get("parallel_request_limiter")
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = limiter

    async def upstream():
        while True:
            yield ModelResponse()

    try:
        with _override_litellm_callbacks([_PassthroughIteratorOverride()]):
            assert proxy_logging_obj.needs_iterator_wrap() is True
            gen = proxy_server.async_data_generator(
                response=upstream(),
                user_api_key_dict=user_api_key_dict,
                request_data={"model": "gpt-test"},
            )
            await gen.__anext__()
            await gen.aclose()
            await _drain_release_task()
        assert _gauge_in_flight(limiter, _local(limiter, counter_key)) == 0
    finally:
        if saved_hook is not None:
            proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = saved_hook
        else:
            proxy_logging_obj.proxy_hook_mapping.pop("parallel_request_limiter", None)


@pytest.mark.asyncio
async def test_per_tag_rate_limit_independent_counters_v3(monkeypatch):
    """
    A single key with per-tag RPM limits tracks each tag independently: a tag
    at its limit returns 429 while a different (unlimited) tag keeps flowing,
    governed only by the generous key-level limit.
    """
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    _api_key = hash_token("sk-per-tag-rpm")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        rpm_limit=100,
        metadata={"tag_rpm_limit": {"cell-1": 2}},
    )
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    async def call(tag: str) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-3.5-turbo", "metadata": {"tags": [tag]}},
            call_type="",
        )

    await call("cell-1")
    await call("cell-1")
    with pytest.raises(HTTPException) as exc_info:
        await call("cell-1")
    assert exc_info.value.status_code == 429
    assert "tag_per_key" in str(exc_info.value.detail)

    # cell-2 has no configured tag limit, so cell-1's exhausted counter must
    # not block it; only the generous key-level limit applies.
    for _ in range(5):
        await call("cell-2")


@pytest.mark.asyncio
async def test_per_tag_untagged_request_governed_by_key_limit_v3(monkeypatch):
    """
    Per-tag limits are opt-in sub-limits under the key-level ceiling, not a
    standalone enforcement boundary: a request that carries no tag (or a tag
    without a configured limit) is not rejected by any tag counter, but it is
    still bounded by the key-level rpm_limit. This pins the documented
    untagged-fallback behavior so a future "fail closed on missing tag" change
    would fail here instead of silently breaking it.
    """
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    _api_key = hash_token("sk-untagged-fallback")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        rpm_limit=3,
        metadata={"tag_rpm_limit": {"cell-1": 2}},
    )
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    async def call(metadata: dict) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-3.5-turbo", "metadata": metadata},
            call_type="",
        )

    # Untagged and unconfigured-tag requests share the key-level budget of 3
    # and never hit a tag_per_key counter.
    await call({})
    await call({"tags": ["cell-99"]})
    await call({})
    with pytest.raises(HTTPException) as exc_info:
        await call({"tags": ["cell-99"]})
    assert exc_info.value.status_code == 429
    assert "tag_per_key" not in str(exc_info.value.detail)


def _static_tag_limits(limits: dict[str, TagRateLimit]):
    calls: list[tuple[str, ...]] = []

    async def resolver(tag_names: Sequence[str]):
        calls.append(tuple(tag_names))
        return {name: limits[name] for name in tag_names if name in limits}

    return resolver, calls


@pytest.mark.asyncio
async def test_tag_object_rpm_limit_enforced_v3(monkeypatch):
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    _request_stash.set(None)
    resolver, calls = _static_tag_limits({"cell-1": TagRateLimit(rpm_limit=2, tpm_limit=None)})
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
        tag_rate_limit_resolver=resolver,
    )

    async def call(api_key: str, tags: list[str]) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token(api_key)),
            cache=local_cache,
            data={"model": "gpt-3.5-turbo", "metadata": {"tags": tags}},
            call_type="",
        )

    await call("sk-a", ["cell-1"])
    await call("sk-b", ["cell-1", "cell-2"])
    with pytest.raises(HTTPException) as exc_info:
        await call("sk-a", ["cell-1"])
    assert exc_info.value.status_code == 429
    assert "tag" in str(exc_info.value.detail)

    for _ in range(3):
        await call("sk-a", ["cell-2"])
        await call("sk-a", [])
    assert calls == [("cell-1",), ("cell-1", "cell-2"), ("cell-1",), ("cell-2",), ("cell-2",), ("cell-2",)]


@pytest.mark.asyncio
async def test_tag_429_names_the_tag_that_is_over_its_limit(monkeypatch):
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    _request_stash.set(None)
    resolver, _ = _static_tag_limits(
        {
            "cell-ok": TagRateLimit(rpm_limit=100, tpm_limit=None),
            "cell-blocked": TagRateLimit(rpm_limit=1, tpm_limit=None),
        }
    )
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
        tag_rate_limit_resolver=resolver,
    )
    user_api_key_dict = UserAPIKeyAuth(api_key=hash_token("sk-tag-order"))

    async def call(tags: list[str]) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-3.5-turbo", "metadata": {"tags": tags}},
            call_type="",
        )

    await call(["cell-blocked"])
    with pytest.raises(HTTPException) as exc_info:
        await call(["cell-ok", "cell-blocked"])
    assert exc_info.value.status_code == 429
    assert "cell-blocked" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_tag_object_tpm_limit_enforced_v3(monkeypatch):
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    _request_stash.set(None)
    resolver, _ = _static_tag_limits({"cell-1": TagRateLimit(rpm_limit=None, tpm_limit=100)})
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
        tag_rate_limit_resolver=resolver,
    )
    user_api_key_dict = UserAPIKeyAuth(api_key=hash_token("sk-tag-tpm"))

    async def call(tags: list[str]) -> None:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data={"model": "gpt-3.5-turbo", "metadata": {"tags": tags}},
            call_type="",
        )

    await call(["cell-1"])
    tokens_before_success = _local(handler, _counter("tag", "cell-1")) or 0
    await handler.async_log_success_event(
        kwargs={
            "standard_logging_object": {"metadata": {"user_api_key_hash": user_api_key_dict.api_key}},
            "model": "gpt-3.5-turbo",
        },
        response_obj=ModelResponse(usage=Usage(prompt_tokens=60, completion_tokens=60, total_tokens=120)),
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert _local(handler, _counter("tag", "cell-1")) == tokens_before_success + 120

    with pytest.raises(HTTPException) as exc_info:
        await call(["cell-1"])
    assert exc_info.value.status_code == 429
    await call([])


_TAGGED_REQUEST: Final = {"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 60}


@pytest.mark.asyncio
async def test_charging_tag_objects_shares_the_tag_window_with_direct_calls_but_not_the_key_limits(monkeypatch):
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    _request_stash.set(None)
    resolver, _ = _static_tag_limits(
        {"cell-1": TagRateLimit(rpm_limit=2, tpm_limit=None), "cell-3": TagRateLimit(rpm_limit=10, tpm_limit=None)}
    )
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
        tag_rate_limit_resolver=resolver,
    )
    batch_key: Final = UserAPIKeyAuth(api_key=hash_token("sk-batch-rows"), rpm_limit=1)

    await handler.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-direct")),
        cache=local_cache,
        data={"model": "gpt-3.5-turbo", "metadata": {"tags": ["cell-1"]}},
        call_type="",
    )
    await charge_tag_object_limits(handler, batch_key, ["cell-1"], _TAGGED_REQUEST, "acompletion")
    await charge_tag_object_limits(handler, batch_key, ["cell-3"], _TAGGED_REQUEST, "acompletion")
    with pytest.raises(ProxyRateLimitError) as refused:
        await charge_tag_object_limits(handler, batch_key, ["cell-3", "cell-1"], _TAGGED_REQUEST, "acompletion")

    assert refused.value.status_code == 429
    assert "Rate limit exceeded for tag: cell-1" in str(refused.value.detail)


@pytest.mark.parametrize(
    "token_rate_limit_type, usage, call_type, settled_tokens",
    [
        ("output", Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15), "acompletion", 5),
        ("input", Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15), "acompletion", 10),
        ("total", Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15), "acompletion", 15),
        (
            "input",
            Usage(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=4),
            ),
            "acompletion",
            6,
        ),
        (
            "total",
            Usage(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=4),
            ),
            "acompletion",
            11,
        ),
        ("input", Usage(prompt_tokens=0, completion_tokens=0, total_tokens=30), "acompletion", 30),
        ("total", Usage(prompt_tokens=12, completion_tokens=0, total_tokens=0), "aembedding", 12),
    ],
)
@pytest.mark.asyncio
async def test_a_tag_object_charge_settles_the_used_tokens_on_its_tpm_limited_tags_only(
    monkeypatch, token_rate_limit_type, usage, call_type, settled_tokens
):
    from litellm.proxy import proxy_server
    from litellm.proxy.config_resolvers.settings_store import SettingsStore

    settings: Final = SettingsStore("general_settings")
    settings.load_yaml({"token_rate_limit_type": token_rate_limit_type})
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    _request_stash.set(None)
    resolver, _ = _static_tag_limits(
        {
            "tpm-tag": TagRateLimit(rpm_limit=None, tpm_limit=100),
            "rpm-tag": TagRateLimit(rpm_limit=5, tpm_limit=None),
        }
    )
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), tag_rate_limit_resolver=resolver
    )

    admission: Final = await charge_tag_object_limits(
        handler,
        UserAPIKeyAuth(api_key=hash_token("sk-batch-tokens")),
        ["tpm-tag", "rpm-tag"],
        _TAGGED_REQUEST,
        call_type,
    )
    tpm_tag_before: Final = _tokens_counted(handler, "tag", "tpm-tag")
    await admission.settle(usage)

    assert _tokens_counted(handler, "tag", "tpm-tag") - tpm_tag_before == settled_tokens
    assert _tokens_counted(handler, "tag", "rpm-tag") == 0


@pytest.mark.asyncio
async def test_a_tag_object_charge_settled_after_its_window_rolls_over_counts_in_the_next_window(monkeypatch):
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "false")
    _request_stash.set(None)
    controller = TimeController()
    resolver, _ = _static_tag_limits({"tpm-tag": TagRateLimit(rpm_limit=None, tpm_limit=100)})
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()),
        tag_rate_limit_resolver=resolver,
        time_provider=controller.now,
    )
    batch_key: Final = UserAPIKeyAuth(api_key=hash_token("sk-batch-rollover"))

    admission: Final = await charge_tag_object_limits(handler, batch_key, ["tpm-tag"], _TAGGED_REQUEST, "acompletion")
    controller.advance(handler.window_size + 1)
    await admission.settle(Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150))

    with pytest.raises(ProxyRateLimitError) as refused:
        await charge_tag_object_limits(handler, batch_key, ["tpm-tag"], _TAGGED_REQUEST, "acompletion")
    assert "Limit type: tokens" in str(refused.value.detail)


@pytest.mark.asyncio
async def test_a_tag_object_charge_reserves_its_estimated_tokens_and_gives_back_what_it_did_not_use(monkeypatch):
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "true")
    _request_stash.set(None)
    resolver, _ = _static_tag_limits({"tpm-tag": TagRateLimit(rpm_limit=None, tpm_limit=100)})
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), tag_rate_limit_resolver=resolver
    )
    batch_key: Final = UserAPIKeyAuth(api_key=hash_token("sk-batch-reservation"))

    first: Final = await charge_tag_object_limits(handler, batch_key, ["tpm-tag"], _TAGGED_REQUEST, "acompletion")
    with pytest.raises(ProxyRateLimitError) as refused:
        await charge_tag_object_limits(handler, batch_key, ["tpm-tag"], _TAGGED_REQUEST, "acompletion")
    await first.settle(None)
    await charge_tag_object_limits(handler, batch_key, ["tpm-tag"], _TAGGED_REQUEST, "acompletion")

    assert "Limit type: tokens" in str(refused.value.detail)


@pytest.mark.asyncio
async def test_a_tag_with_both_limits_admits_as_many_requests_as_its_rpm_limit_under_token_reservation(monkeypatch):
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "true")
    _request_stash.set(None)
    resolver, _ = _static_tag_limits({"both-tag": TagRateLimit(rpm_limit=2, tpm_limit=100_000)})
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), tag_rate_limit_resolver=resolver
    )
    batch_key: Final = UserAPIKeyAuth(api_key=hash_token("sk-batch-both-limits"))

    for _ in range(2):
        await charge_tag_object_limits(handler, batch_key, ["both-tag"], _TAGGED_REQUEST, "acompletion")
    with pytest.raises(ProxyRateLimitError) as refused:
        await charge_tag_object_limits(handler, batch_key, ["both-tag"], _TAGGED_REQUEST, "acompletion")

    assert "Limit type: requests" in str(refused.value.detail)


@pytest.mark.parametrize("outcome", ["succeeded reporting no tokens", "failed"])
@pytest.mark.asyncio
async def test_an_embedding_keeps_its_reserved_tokens_only_when_it_succeeds_reporting_none(monkeypatch, outcome):
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "true")
    _request_stash.set(None)
    resolver, _ = _static_tag_limits({"tpm-tag": TagRateLimit(rpm_limit=None, tpm_limit=10_000)})
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), tag_rate_limit_resolver=resolver
    )

    admission: Final = await charge_tag_object_limits(
        handler,
        UserAPIKeyAuth(api_key=hash_token("sk-batch-embeddings")),
        ["tpm-tag"],
        {"model": "text-embedding-3-small", "input": "some text to embed"},
        CallTypes.aembedding.value,
    )
    reserved: Final = _tokens_counted(handler, "tag", "tpm-tag")
    if outcome == "failed":
        await admission.release()
    else:
        await admission.settle(Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0))

    assert reserved > 0
    assert _tokens_counted(handler, "tag", "tpm-tag") == (0 if outcome == "failed" else reserved)


# --------------------------------------------------------------------------
# Streaming success logging mirrors x-ratelimit-* remaining values into
# standard_logging_object.hidden_params.additional_headers so Prometheus /
# logging callbacks see them for streams too (non-streaming already gets
# them via async_post_call_success_hook, which the streaming path skips).
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_streaming_end_to_end_populates_slp_ratelimit_headers(monkeypatch):
    """
    End-to-end regression: on a streaming request, the same pre-call +
    success-callback pair the proxy uses must land ``x-ratelimit-*``
    remaining/limit values in
    ``kwargs["standard_logging_object"]["hidden_params"]["additional_headers"]``.
    """
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    _api_key = hash_token("sk-stream-e2e")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        rpm_limit=100,
        tpm_limit=10000,
    )
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    # Real pre-call: populates data and stashes the response into metadata
    # so the success callback can find it via litellm_params.metadata.
    data: dict[str, Any] = {
        "model": "gpt-4o-mini",
        "metadata": {},
        "stream": True,
    }
    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=data,
        call_type="",
    )

    # Simulate the wrapper handing the pre-call metadata dict to the
    # completion() call: it becomes kwargs["litellm_params"]["metadata"] by
    # the time the success callback fires.
    mock_response = ModelResponse(
        id="mock-stream-e2e",
        object="chat.completion",
        created=int(datetime.now().timestamp()),
        model="gpt-4o-mini",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        choices=[],
    )
    mock_kwargs: dict[str, Any] = {
        "standard_logging_object": {
            "metadata": {
                "user_api_key_hash": _api_key,
                "user_api_key_user_id": None,
                "user_api_key_team_id": None,
                "user_api_key_end_user_id": None,
            }
        },
        "litellm_params": {"metadata": data["metadata"]},
        "model": "gpt-4o-mini",
    }

    # async_logging_hook runs before async_log_success_event, so any
    # downstream callback that reads the SLP sees the mirrored values.
    await handler.async_logging_hook(
        kwargs=mock_kwargs,
        result=mock_response,
        call_type="acompletion",
    )

    additional_headers = mock_kwargs["standard_logging_object"].get("hidden_params", {}).get("additional_headers", {})

    # api_key-scoped remaining/limit values are the baseline every request
    # emits and must always reach the SLP.
    remaining_keys = [k for k in additional_headers if "-remaining-" in k]
    assert remaining_keys, f"streaming success must populate remaining values, got {additional_headers!r}"
    limit_keys = [k for k in additional_headers if "-limit-" in k]
    assert limit_keys, "streaming success must also populate limit values"
    assert additional_headers.get("x-ratelimit-api_key-remaining-requests") == 99, (
        f"api_key remaining requests should reflect the just-consumed slot; got {additional_headers!r}"
    )


@pytest.mark.asyncio
async def test_streaming_populates_model_per_key_ratelimit_headers(monkeypatch):
    """
    Streaming must land the per-(key, model) remaining/limit values in the
    SLP under ``x-ratelimit-model_per_key-{remaining|limit}-{requests,tokens}``.
    """
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    _api_key = hash_token("sk-stream-mirror")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        metadata={
            "model_rpm_limit": {"gpt-4o-mini": 100},
            "model_tpm_limit": {"gpt-4o-mini": 10000},
        },
    )
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    data: dict[str, Any] = {"model": "gpt-4o-mini", "metadata": {}, "stream": True}
    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=data,
        call_type="",
    )

    mock_response = ModelResponse(
        id="mock-stream",
        object="chat.completion",
        created=int(datetime.now().timestamp()),
        model="gpt-4o-mini",
        usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        choices=[],
    )

    mock_kwargs: dict[str, Any] = {
        "standard_logging_object": {
            "metadata": {
                "user_api_key_hash": _api_key,
                "user_api_key_user_id": None,
                "user_api_key_team_id": None,
                "user_api_key_end_user_id": None,
            }
        },
        "litellm_params": {"metadata": data["metadata"]},
        "model": "gpt-4o-mini",
    }

    await handler.async_logging_hook(
        kwargs=mock_kwargs,
        result=mock_response,
        call_type="acompletion",
    )

    hidden_params = mock_kwargs["standard_logging_object"].get("hidden_params") or {}
    additional_headers = hidden_params.get("additional_headers") or {}

    assert additional_headers.get("x-ratelimit-model_per_key-remaining-requests") == 99, f"got {additional_headers!r}"
    assert additional_headers.get("x-ratelimit-model_per_key-limit-requests") == 100

    # response._hidden_params is also updated for late readers.
    response_hidden = getattr(mock_response, "_hidden_params", None) or {}
    response_headers = response_hidden.get("additional_headers") or {}
    assert response_headers.get("x-ratelimit-model_per_key-remaining-requests") == 99


@pytest.mark.asyncio
async def test_async_log_success_event_no_mirror_when_no_snapshot(monkeypatch):
    """
    No pre-call snapshot (no descriptors matched) -> no fabricated
    ``x-ratelimit-*`` headers.
    """
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    _api_key = hash_token("sk-stream-no-mirror")
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))

    mock_response = ModelResponse(
        id="mock-stream-none",
        object="chat.completion",
        created=int(datetime.now().timestamp()),
        model="gpt-4o-mini",
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        choices=[],
    )

    mock_kwargs: dict[str, Any] = {
        "standard_logging_object": {
            "metadata": {
                "user_api_key_hash": _api_key,
                "user_api_key_user_id": None,
                "user_api_key_team_id": None,
                "user_api_key_end_user_id": None,
            }
        },
        "litellm_params": {"metadata": {}},
        "model": "gpt-4o-mini",
    }

    await handler.async_logging_hook(
        kwargs=mock_kwargs,
        result=mock_response,
        call_type="acompletion",
    )

    hidden_params = mock_kwargs["standard_logging_object"].get("hidden_params") or {}
    additional_headers = hidden_params.get("additional_headers") or {}
    ratelimit_keys = [k for k in additional_headers if k.startswith("x-ratelimit-")]
    assert not ratelimit_keys, f"no snapshot must produce no rate-limit headers, got {ratelimit_keys}"


@pytest.mark.asyncio
async def test_streaming_mirror_matches_non_streaming_header_shape(monkeypatch):
    """
    Given the same pre-call state, streaming and non-streaming must write
    the identical ``x-ratelimit-*`` key/value shape to their respective
    ``additional_headers`` slots.
    """
    monkeypatch.setenv("LITELLM_RATE_LIMIT_WINDOW_SIZE", "60")
    _api_key = hash_token("sk-shape")
    user_api_key_dict = UserAPIKeyAuth(
        api_key=_api_key,
        metadata={
            "model_rpm_limit": {"gpt-4o-mini": 50},
            "model_tpm_limit": {"gpt-4o-mini": 5000},
        },
    )
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    # Drive pre-call once so both paths have the same authoritative snapshot.
    data: dict[str, Any] = {"model": "gpt-4o-mini", "metadata": {}}
    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=data,
        call_type="",
    )

    # Non-streaming path: async_post_call_success_hook mutates response._hidden_params.
    non_stream_response = ModelResponse(
        id="mock-non-stream",
        object="chat.completion",
        created=int(datetime.now().timestamp()),
        model="gpt-4o-mini",
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        choices=[],
    )
    non_stream_response._hidden_params = {}
    await handler.async_post_call_success_hook(
        data=data,
        user_api_key_dict=user_api_key_dict,
        response=non_stream_response,
    )
    non_stream_headers = non_stream_response._hidden_params.get("additional_headers", {})

    # Streaming path: async_logging_hook mirrors into standard_logging_object.
    stream_kwargs: dict[str, Any] = {
        "standard_logging_object": {"metadata": {"user_api_key_hash": _api_key}},
        "litellm_params": {"metadata": data["metadata"]},
        "model": "gpt-4o-mini",
    }
    stream_response = ModelResponse(
        id="mock-stream",
        object="chat.completion",
        created=int(datetime.now().timestamp()),
        model="gpt-4o-mini",
        usage=Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        choices=[],
    )
    await handler.async_logging_hook(
        kwargs=stream_kwargs,
        result=stream_response,
        call_type="acompletion",
    )
    stream_slp_headers = stream_kwargs["standard_logging_object"].get("hidden_params", {}).get("additional_headers", {})

    def _rl_only(headers: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in headers.items() if k.startswith("x-ratelimit-")}

    assert _rl_only(stream_slp_headers) == _rl_only(non_stream_headers), (
        f"streaming={_rl_only(stream_slp_headers)} non_streaming={_rl_only(non_stream_headers)}"
    )
    assert "x-ratelimit-model_per_key-remaining-requests" in stream_slp_headers


@pytest.mark.asyncio
async def test_atomic_check_with_zero_increment_still_enforces_token_limit():
    """Regression: a zero token increment must still CHECK the token limit.

    The dynamic rate limiter calls atomic_check_and_increment_by_n with
    {"requests": 1, "tokens": 0} because tokens land on the counter post-call.
    The payload builder used to skip any counter whose increment was <= 0, so a
    TPM-only descriptor produced zero counters to evaluate and the call
    returned OK with empty statuses; TPM limits were never enforced at all.
    """
    from litellm.proxy.hooks.parallel_request_limiter_v3 import RateLimitDescriptor

    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    descriptor = RateLimitDescriptor(
        key="model_saturation_check",
        value="tpm-only-model",
        rate_limit={"tokens_per_unit": 100, "window_size": 60},
    )
    zero_token_increment: dict[str, int] = {"requests": 1, "tokens": 0}

    under_limit = await atomic_check_and_increment_by_n(
        handler,
        descriptors=[descriptor],
        increments=[zero_token_increment],
    )
    assert under_limit["overall_code"] == "OK"
    assert [s["rate_limit_type"] for s in under_limit["statuses"]] == ["tokens"]

    counter_key = _counter("model_saturation_check", "tpm-only-model")
    await increment_reservation_aware_tokens(handler, [CounterIncrement(counter_key, 100, 60)])

    at_limit = await atomic_check_and_increment_by_n(
        handler,
        descriptors=[descriptor],
        increments=[zero_token_increment],
    )
    assert at_limit["overall_code"] == "OVER_LIMIT", (
        "a check-only pass must block once recorded usage reaches the limit, "
        "matching RPM's >= semantics; > would leak one extra request"
    )
    blocked = at_limit["statuses"][0]
    assert blocked["rate_limit_type"] == "tokens"
    assert blocked["current_limit"] == 100

    assert _local(handler, counter_key) == 100

    negative_increment: dict[str, int] = {"requests": -1, "tokens": -50}
    refund_attempt = await atomic_check_and_increment_by_n(
        handler,
        descriptors=[descriptor],
        increments=[negative_increment],
    )
    assert refund_attempt["overall_code"] == "OK"
    assert refund_attempt["statuses"] == []
    assert _local(handler, counter_key) == 100


@pytest.mark.asyncio
async def test_in_memory_checks_and_increments_finish_before_another_concurrent_caller_runs():
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    descriptor = RateLimitDescriptor(
        key="api_key",
        value="in-memory-arrival-order",
        rate_limit={"requests_per_unit": 3, "window_size": 60},
    )
    outcomes: list[tuple[int, str, str | None]] = []

    async def caller(index: int) -> None:
        checked = await should_rate_limit(handler, descriptors=[descriptor], read_only=True)
        if checked["overall_code"] != "OK":
            outcomes.append((index, checked["overall_code"], None))
            return
        admitted = await atomic_check_and_increment_by_n(
            handler, descriptors=[descriptor], increments=[{"requests": 1, "tokens": 0}]
        )
        outcomes.append((index, checked["overall_code"], admitted["overall_code"]))

    await asyncio.gather(*(caller(index) for index in range(5)))

    assert outcomes == [
        (0, "OK", "OK"),
        (1, "OK", "OK"),
        (2, "OK", "OK"),
        (3, "OVER_LIMIT", None),
        (4, "OVER_LIMIT", None),
    ]


@pytest.mark.asyncio
async def test_in_memory_admission_does_not_let_a_concurrent_task_run_before_it_returns():
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    descriptor = RateLimitDescriptor(
        key="api_key",
        value="in-memory-no-yield",
        rate_limit={"requests_per_unit": 10, "max_parallel_requests": 10, "window_size": 60},
    )
    events: list[str] = []

    async def admit() -> None:
        events.append("admit started")
        await should_rate_limit(handler, descriptors=[descriptor], parallel_slot_id="slot-1")
        events.append("admitted")
        await atomic_check_and_increment_by_n(handler, descriptors=[descriptor], increments=[{"requests": 1}])
        events.append("incremented")

    async def bystander() -> None:
        events.append("bystander ran")

    await asyncio.gather(admit(), bystander())

    assert events == ["admit started", "admitted", "incremented", "bystander ran"]


STATIC_OUTPUT_FLOOR = 1024
ONE_TOKEN_PROMPT = [{"role": "user", "content": "hello"}]
ONE_TOKEN_PROMPT_INPUT_ESTIMATE = 1


async def _reserved_tokens_for(
    handler,
    local_cache,
    user_api_key_dict,
    data,
    call_type="completion",
):
    """Drive the pre-call hook and read back what landed on the :tokens counter."""
    tokens_key = _counter("api_key", user_api_key_dict.api_key)
    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=data,
        call_type=call_type,
    )
    return int(_local(handler, tokens_key) or 0)


@pytest.mark.asyncio
async def test_tpm_reservation_resets_sibling_tokens_with_request_window(monkeypatch):
    monkeypatch.setenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", "true")
    time_controller = TimeController()
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(local_cache),
        time_provider=time_controller.now,
    )
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-window-reset-siblings"),
        tpm_limit=1000,
        rpm_limit=1000,
    )

    async def request(call_id):
        data = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 200,
            "litellm_call_id": call_id,
            "metadata": {
                "user_api_key": user_api_key_dict.api_key,
                "user_api_key_user_id": user_api_key_dict.user_id,
            },
        }
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data=data,
            call_type="completion",
        )
        await handler.async_log_success_event(
            kwargs={
                "litellm_call_id": call_id,
                "litellm_params": {
                    "metadata": {
                        "user_api_key": user_api_key_dict.api_key,
                        "user_api_key_user_id": user_api_key_dict.user_id,
                        "model_group": "gpt-4o",
                    }
                },
                "standard_logging_object": {
                    "metadata": {
                        "user_api_key_hash": user_api_key_dict.api_key,
                        "user_api_key_user_id": user_api_key_dict.user_id,
                    }
                },
            },
            response_obj=ModelResponse(
                model="gpt-4o",
                usage=Usage(prompt_tokens=100, completion_tokens=200, total_tokens=300),
            ),
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

    tokens_key = _counter("api_key", user_api_key_dict.api_key)
    for index in range(3):
        await request(f"call-{index}")
        assert _local(handler, tokens_key) == (index + 1) * 300

    time_controller.advance(61)
    await request("call-after-window-reset")
    assert _local(handler, tokens_key) == 300


@pytest.mark.asyncio
async def test_atomic_tpm_reservation_rollover_resets_sibling_requests_counter():
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    window_size = 60
    now_int = int(time.time())
    window_key = RateLimitScope("api_key", "atomic-rollover").window
    requests_key = _counter("api_key", "atomic-rollover", "requests")
    tokens_key = _counter("api_key", "atomic-rollover")
    for key, value in ((window_key, str(now_int - window_size - 1)), (requests_key, 3), (tokens_key, 900)):
        handler.rate_limits.set_local(key, value, window_size)

    tpm_pass = await atomic_check_and_increment_by_n(
        handler,
        descriptors=[
            RateLimitDescriptor(
                key="api_key",
                value="atomic-rollover",
                rate_limit={"tokens_per_unit": 1000, "window_size": window_size},
            )
        ],
        increments=[{"tokens": 200}],
    )
    assert tpm_pass["overall_code"] == "OK"
    assert _local(handler, tokens_key) == 200

    rpm_pass = await should_rate_limit(
        handler,
        descriptors=[
            RateLimitDescriptor(
                key="api_key",
                value="atomic-rollover",
                rate_limit={"requests_per_unit": 5, "window_size": window_size},
            )
        ],
        skip_tpm_check=True,
    )
    assert rpm_pass["overall_code"] == "OK"
    assert [status["limit_remaining"] for status in rpm_pass["statuses"]] == [4]
    assert _local(handler, requests_key) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_metadata, team_metadata, expected_output_estimate, tier",
    [
        (
            {
                "default_estimated_output_tokens_per_model": {"gpt-4o-mini": 3001},
                "default_estimated_output_tokens": 2002,
            },
            {
                "default_estimated_output_tokens_per_model": {"gpt-4o-mini": 1503},
                "default_estimated_output_tokens": 777,
            },
            3001,
            "key per-model wins over every other tier",
        ),
        (
            {"default_estimated_output_tokens": 2002},
            {
                "default_estimated_output_tokens_per_model": {"gpt-4o-mini": 1503},
                "default_estimated_output_tokens": 777,
            },
            2002,
            "key global wins over team config",
        ),
        (
            {"default_estimated_output_tokens_per_model": {"some-other-model": 9999}},
            {
                "default_estimated_output_tokens_per_model": {"gpt-4o-mini": 1503},
                "default_estimated_output_tokens": 777,
            },
            1503,
            "team per-model wins when the key has no applicable entry",
        ),
        (
            {},
            {"default_estimated_output_tokens": 777},
            777,
            "team global is the last configured tier",
        ),
        ({}, {}, STATIC_OUTPUT_FLOOR, "unconfigured falls back to the static floor"),
        (
            {"unrelated": "value"},
            {"unrelated": "value"},
            STATIC_OUTPUT_FLOOR,
            "unrelated metadata changes nothing",
        ),
        (
            {"default_estimated_output_tokens": "not-a-number"},
            {},
            STATIC_OUTPUT_FLOOR,
            "malformed config falls back to the static floor instead of erroring",
        ),
        (
            {"default_estimated_output_tokens": 0},
            {},
            STATIC_OUTPUT_FLOOR,
            "a non-positive estimate is rejected, not reserved",
        ),
    ],
)
async def test_estimated_output_tokens_resolution_precedence(
    monkeypatch, key_metadata, team_metadata, expected_output_estimate, tier
):
    """The no-max_tokens output reservation resolves per key / team / model.

    Every configured value here is distinct from the static 1024 floor and
    from the input estimate, so the reserved amount identifies which tier the
    resolver picked.
    """
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token(f"sk-estimate-{expected_output_estimate}-{tier}"),
        tpm_limit=1_000_000,
        metadata=key_metadata,
        team_metadata=team_metadata,
    )

    reserved = await _reserved_tokens_for(
        handler,
        local_cache,
        user_api_key_dict,
        {"model": "gpt-4o-mini", "messages": ONE_TOKEN_PROMPT},
    )

    assert reserved == ONE_TOKEN_PROMPT_INPUT_ESTIMATE + expected_output_estimate, tier


@pytest.mark.asyncio
async def test_request_max_tokens_outranks_configured_estimate(monkeypatch):
    """An explicit request-level max_tokens stays the top of the precedence order."""
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-estimate-explicit-max-tokens"),
        tpm_limit=1_000_000,
        metadata={"default_estimated_output_tokens": 2002},
    )

    reserved = await _reserved_tokens_for(
        handler,
        local_cache,
        user_api_key_dict,
        {"model": "gpt-4o-mini", "messages": ONE_TOKEN_PROMPT, "max_tokens": 42},
    )

    assert reserved == ONE_TOKEN_PROMPT_INPUT_ESTIMATE + 42


@pytest.mark.asyncio
async def test_configured_estimate_does_not_apply_to_embeddings(monkeypatch):
    """Embeddings generate no output, so a declared output estimate must not be reserved."""
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token("sk-estimate-embeddings"),
        tpm_limit=1_000_000,
        metadata={"default_estimated_output_tokens": 2002},
    )

    reserved = await _reserved_tokens_for(
        handler,
        local_cache,
        user_api_key_dict,
        {"model": "text-embedding-3-small", "input": "hello"},
        call_type="embedding",
    )

    assert reserved == ONE_TOKEN_PROMPT_INPUT_ESTIMATE


@pytest.mark.asyncio
async def test_configured_estimate_applies_to_contentless_requests(monkeypatch):
    """A declared estimate describes generation, so it holds even with no prompt body.

    Without config such a request reserves the 1-token floor only; the
    declaration is what makes concurrent tool-call continuations countable.
    """
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    configured = UserAPIKeyAuth(
        api_key=hash_token("sk-estimate-contentless-configured"),
        tpm_limit=1_000_000,
        metadata={"default_estimated_output_tokens": 2002},
    )
    unconfigured = UserAPIKeyAuth(
        api_key=hash_token("sk-estimate-contentless-plain"),
        tpm_limit=1_000_000,
    )

    assert (
        await _reserved_tokens_for(handler, local_cache, configured, {"model": "gpt-4o-mini", "messages": []}) == 2002
    )
    assert await _reserved_tokens_for(handler, local_cache, unconfigured, {"model": "gpt-4o-mini", "messages": []}) == 1


@pytest.mark.asyncio
async def test_declared_estimate_never_tightens_the_small_tpm_clamp(monkeypatch):
    """The small-TPM clamp can only be loosened by a declaration, never tightened.

    That clamp is the one place the proxy rewrites the caller's generation
    budget, and it only fires below a 4096 TPM limit. A declaration above it
    raises it, so the tenant is not truncated below what they said their
    model emits; a declaration below it changes nothing, because an estimate
    describes the typical response and must not become a hard cap that
    truncates the tail. The reservation tracks whatever the clamp settles on,
    so a small tenant can never generate more than was reserved.
    """
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    raised_data: dict[str, Any] = {"model": "gpt-4o-mini", "messages": ONE_TOKEN_PROMPT}
    raised_reserved = await _reserved_tokens_for(
        handler,
        local_cache,
        UserAPIKeyAuth(
            api_key=hash_token("sk-estimate-hard-cap-raised"),
            tpm_limit=2000,
            metadata={"default_estimated_output_tokens": 900},
        ),
        raised_data,
    )
    assert raised_data["max_tokens"] == 900
    assert raised_reserved == ONE_TOKEN_PROMPT_INPUT_ESTIMATE + 900

    lowered_data: dict[str, Any] = {"model": "gpt-4o-mini", "messages": ONE_TOKEN_PROMPT}
    lowered_reserved = await _reserved_tokens_for(
        handler,
        local_cache,
        UserAPIKeyAuth(
            api_key=hash_token("sk-estimate-hard-cap-lowered"),
            tpm_limit=2000,
            metadata={"default_estimated_output_tokens": 120},
        ),
        lowered_data,
    )
    assert lowered_data["max_tokens"] == 500
    assert lowered_reserved == ONE_TOKEN_PROMPT_INPUT_ESTIMATE + 500

    unconfigured_data: dict[str, Any] = {"model": "gpt-4o-mini", "messages": ONE_TOKEN_PROMPT}
    unconfigured_reserved = await _reserved_tokens_for(
        handler,
        local_cache,
        UserAPIKeyAuth(
            api_key=hash_token("sk-estimate-hard-cap-plain"),
            tpm_limit=2000,
        ),
        unconfigured_data,
    )
    assert unconfigured_data["max_tokens"] == 500
    assert unconfigured_reserved == ONE_TOKEN_PROMPT_INPUT_ESTIMATE + 500


@pytest.mark.asyncio
async def test_one_malformed_estimate_field_does_not_discard_the_other(monkeypatch):
    """Each declared field is validated on its own.

    A per-model map with a bad entry must not take a valid global estimate
    down with it, and a bad global must not hide a valid per-model entry.
    """
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    broken_map = await _reserved_tokens_for(
        handler,
        local_cache,
        UserAPIKeyAuth(
            api_key=hash_token("sk-estimate-broken-map"),
            tpm_limit=1_000_000,
            metadata={
                "default_estimated_output_tokens_per_model": {"gpt-4o-mini": "huge"},
                "default_estimated_output_tokens": 2002,
            },
        ),
        {"model": "gpt-4o-mini", "messages": ONE_TOKEN_PROMPT},
    )
    assert broken_map == ONE_TOKEN_PROMPT_INPUT_ESTIMATE + 2002

    broken_global = await _reserved_tokens_for(
        handler,
        local_cache,
        UserAPIKeyAuth(
            api_key=hash_token("sk-estimate-broken-global"),
            tpm_limit=1_000_000,
            metadata={
                "default_estimated_output_tokens_per_model": {"gpt-4o-mini": 3001},
                "default_estimated_output_tokens": -5,
            },
        ),
        {"model": "gpt-4o-mini", "messages": ONE_TOKEN_PROMPT},
    )
    assert broken_global == ONE_TOKEN_PROMPT_INPUT_ESTIMATE + 3001


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [100_000, 5000])
async def test_declared_estimate_over_the_tpm_budget_is_honored_and_explained(monkeypatch, caplog, declared):
    """A declaration bigger than the budget must not be silently shrunk.

    Capping it against the TPM limit would re-admit exactly the traffic this
    feature exists to hold back, so the request is refused instead and the
    reservation is explained rather than leaving an unexplained 429 loop.

    ``declared == tpm_limit`` is the boundary case: the declaration alone
    equals the limit, so only adding the input estimate tips the reservation
    over. Comparing the declaration against the limit rather than the
    reservation would refuse this request while saying nothing.
    """
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(
        api_key=hash_token(f"sk-estimate-over-budget-{declared}"),
        tpm_limit=5000,
        metadata={"default_estimated_output_tokens": declared},
    )

    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        with pytest.raises(HTTPException) as exc_info:
            await handler.async_pre_call_hook(
                user_api_key_dict=user_api_key_dict,
                cache=local_cache,
                data={"model": "gpt-4o-mini", "messages": ONE_TOKEN_PROMPT},
                call_type="completion",
            )

    assert exc_info.value.status_code == 429
    explained = [
        record.getMessage()
        for record in caplog.records
        if "cannot be admitted even against an empty window" in record.getMessage()
    ]
    assert len(explained) == 1, f"expected exactly one explanation, got {explained}"
    assert str(declared) in explained[0]
    assert str(ONE_TOKEN_PROMPT_INPUT_ESTIMATE + declared) in explained[0]
    assert "5000" in explained[0]


@pytest.mark.asyncio
async def test_a_key_that_declared_nothing_is_never_blamed_for_a_declaration(monkeypatch, caplog):
    """A request can outgrow its budget on prompt size alone, with no declaration.

    The heuristic path reserves input plus the injected clamp, so a long
    prompt against a small limit is refused without anyone having declared
    anything. Blaming the declared field there would point an operator at a
    setting they never set, to fix a 429 whose real cause is prompt size.
    """
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        with pytest.raises(HTTPException) as exc_info:
            await handler.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(
                    api_key=hash_token("sk-undeclared-long-prompt"),
                    tpm_limit=1000,
                ),
                cache=local_cache,
                data={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "x" * 3600}]},
                call_type="completion",
            )

    assert exc_info.value.status_code == 429
    assert not [
        record for record in caplog.records if "cannot be admitted even against an empty window" in record.getMessage()
    ]


@pytest.mark.asyncio
async def test_declared_estimate_inside_the_tpm_budget_is_not_explained(monkeypatch, caplog):
    """The explanation is for requests that cannot fit, not for every request.

    Without this, a correctly configured key would emit one line per call.
    """
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))

    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        await handler.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(
                api_key=hash_token("sk-estimate-within-budget"),
                tpm_limit=5000,
                metadata={"default_estimated_output_tokens": 1000},
            ),
            cache=local_cache,
            data={"model": "gpt-4o-mini", "messages": ONE_TOKEN_PROMPT},
            call_type="completion",
        )

    assert not [
        record for record in caplog.records if "cannot be admitted even against an empty window" in record.getMessage()
    ]


@pytest.mark.asyncio
async def test_configured_estimate_blocks_the_overrun_the_static_floor_admits(monkeypatch):
    """Concurrent unbounded requests must stop at the declared budget.

    A key with tpm_limit=8000 whose model really emits ~3000 output tokens
    admits 7 concurrent requests under the 1024 floor (7 * 1025 <= 8000), so
    once they all report actual usage the window carries ~21000 tokens
    against an 8000 limit. Declaring the real output size admits only the two
    requests the budget actually covers.
    """
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)

    async def admitted(metadata):
        local_cache = DualCache()
        handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
        user_api_key_dict = UserAPIKeyAuth(
            api_key=hash_token(f"sk-overrun-{metadata}"),
            tpm_limit=8000,
            metadata=metadata,
        )
        accepted = 0
        for _ in range(10):
            try:
                await handler.async_pre_call_hook(
                    user_api_key_dict=user_api_key_dict,
                    cache=local_cache,
                    data={"model": "gpt-4o-mini", "messages": ONE_TOKEN_PROMPT},
                    call_type="completion",
                )
            except HTTPException:
                break
            accepted += 1
        return accepted

    assert await admitted({}) == 7
    assert await admitted({"default_estimated_output_tokens": 3000}) == 2


def _conflicting_budget_bodies() -> dict[str, dict[str, object]]:
    """The same request, three ways of declaring the output budget."""
    base = {"model": "gpt-5-chat", "messages": [{"role": "user", "content": "hi"}]}
    return {
        "both": {**base, "max_tokens": 1, "max_completion_tokens": 10000},
        "only_large": {**base, "max_completion_tokens": 10000},
        "only_small": {**base, "max_tokens": 1},
    }


def test_conflicting_token_limits_reserve_the_larger_declared_budget():
    """Both spellings together must reserve the larger budget, not whichever is read first.

    A request declaring max_tokens=1 alongside max_completion_tokens=10000 previously
    reserved one output token while the provider stayed free to emit ten thousand.
    """
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    bodies = _conflicting_budget_bodies()

    reserved = {label: estimate_tokens_for_request(handler, data=body) for label, body in bodies.items()}

    assert reserved["both"] == reserved["only_large"]
    assert reserved["both"] > reserved["only_small"]


@pytest.mark.parametrize("declared", [10000, 10000.0, "10000"])
def test_non_integer_output_budgets_still_reserve_their_declared_size(declared):
    """A budget litellm cannot read is a budget it cannot reserve against.

    A float or numeric-string max_tokens is explicit enough to suppress the capped
    output floor, so dropping it from the estimate under-reserves and reopens the
    same TPM bypass that reading both spellings was meant to close.
    """
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    base = {"model": "gpt-5-chat", "messages": [{"role": "user", "content": "hi"}]}

    reserved = estimate_tokens_for_request(handler, data={**base, "max_tokens": declared})
    reserved_int = estimate_tokens_for_request(handler, data={**base, "max_tokens": 10000})

    assert reserved == reserved_int


@pytest.mark.asyncio
async def test_conflicting_token_limits_cannot_bypass_tpm_reservation():
    """The pre-call hook must refuse a request whose larger declared budget exceeds the TPM limit."""
    local_cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(local_cache))
    user_api_key_dict = UserAPIKeyAuth(api_key=hash_token("sk-conflicting-budgets"), tpm_limit=100, models=[])
    bodies = _conflicting_budget_bodies()

    await handler.async_pre_call_hook(
        user_api_key_dict=user_api_key_dict,
        cache=local_cache,
        data=dict(bodies["only_small"]),
        call_type="",
    )

    with pytest.raises(HTTPException) as exc_info:
        await handler.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            cache=local_cache,
            data=dict(bodies["both"]),
            call_type="",
        )

    assert exc_info.value.status_code == 429


# ---------------------------------------------------------------------------
# LIT-5273: batch enqueued-token reservations in the post-call hooks
# ---------------------------------------------------------------------------


def _enqueued_test_handler() -> _PROXY_MaxParallelRequestsHandler:
    return PROXY_MaxParallelRequestsHandler_v3(
        internal_usage_cache=InternalUsageCache(DualCache(default_in_memory_ttl=60))
    )


def _batch_response(batch_id: str, status: str):
    from types import SimpleNamespace

    return SimpleNamespace(id=batch_id, status=status, object="batch")


@pytest.mark.asyncio
async def test_success_hook_persists_batch_enqueued_reservation_and_refunds_on_completion():
    from litellm.proxy.hooks.batch_enqueued_tokens import (
        BatchEnqueuedTokenOverLimit,
        BatchEnqueuedTokenReservation,
        BatchEnqueuedTokenScope,
    )

    handler = _enqueued_test_handler()
    store = handler.batch_enqueued_token_store
    scope = BatchEnqueuedTokenScope(key="api_key", value="hashed-enqueued-key", limit=100)
    user = UserAPIKeyAuth(api_key="hashed-enqueued-key")

    reservation = await store.reserve(tokens=60, scopes=(scope,))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    get_or_create_request_stash().batch_enqueued_reservation = reservation

    await handler.async_post_call_success_hook(
        data={}, user_api_key_dict=user, response=_batch_response("batch_enq_1", "validating")
    )
    assert get_request_stash().batch_enqueued_reservation is None
    assert isinstance(await store.reserve(tokens=50, scopes=(scope,)), BatchEnqueuedTokenOverLimit)

    await handler.async_post_call_success_hook(
        data={}, user_api_key_dict=user, response=_batch_response("batch_enq_1", "completed")
    )
    refill = await store.reserve(tokens=40, scopes=(scope,))
    assert isinstance(refill, BatchEnqueuedTokenReservation)

    await handler.async_post_call_success_hook(
        data={}, user_api_key_dict=user, response=_batch_response("batch_enq_1", "completed")
    )
    assert isinstance(await store.reserve(tokens=70, scopes=(scope,)), BatchEnqueuedTokenOverLimit)


@pytest.mark.asyncio
async def test_success_hook_refunds_batch_enqueued_reservation_on_cancellation():
    from litellm.proxy.hooks.batch_enqueued_tokens import (
        BatchEnqueuedTokenReservation,
        BatchEnqueuedTokenScope,
    )

    handler = _enqueued_test_handler()
    store = handler.batch_enqueued_token_store
    scope = BatchEnqueuedTokenScope(key="team", value="team-enqueued", limit=100)
    user = UserAPIKeyAuth(api_key="hashed-enqueued-key", team_id="team-enqueued")

    reservation = await store.reserve(tokens=90, scopes=(scope,))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    get_or_create_request_stash().batch_enqueued_reservation = reservation
    await handler.async_post_call_success_hook(
        data={}, user_api_key_dict=user, response=_batch_response("batch_enq_2", "validating")
    )

    await handler.async_post_call_success_hook(
        data={}, user_api_key_dict=user, response=_batch_response("batch_enq_2", "cancelling")
    )
    assert isinstance(await store.reserve(tokens=100, scopes=(scope,)), BatchEnqueuedTokenReservation)


@pytest.mark.asyncio
async def test_success_hook_refunds_on_provider_cased_terminal_status():
    from litellm.proxy.hooks.batch_enqueued_tokens import (
        BatchEnqueuedTokenOverLimit,
        BatchEnqueuedTokenReservation,
        BatchEnqueuedTokenScope,
    )

    handler = _enqueued_test_handler()
    store = handler.batch_enqueued_token_store
    scope = BatchEnqueuedTokenScope(key="api_key", value="hashed-enqueued-key", limit=100)
    user = UserAPIKeyAuth(api_key="hashed-enqueued-key")

    reservation = await store.reserve(tokens=90, scopes=(scope,))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    get_or_create_request_stash().batch_enqueued_reservation = reservation
    await handler.async_post_call_success_hook(
        data={}, user_api_key_dict=user, response=_batch_response("batch_enq_cased", "InProgress")
    )
    assert isinstance(await store.reserve(tokens=100, scopes=(scope,)), BatchEnqueuedTokenOverLimit)

    await handler.async_post_call_success_hook(
        data={}, user_api_key_dict=user, response=_batch_response("batch_enq_cased", "Completed")
    )
    assert isinstance(await store.reserve(tokens=100, scopes=(scope,)), BatchEnqueuedTokenReservation)


@pytest.mark.asyncio
async def test_failure_hook_refunds_stashed_batch_enqueued_reservation(monkeypatch):
    from litellm.proxy.hooks.batch_enqueued_tokens import (
        BatchEnqueuedTokenOverLimit,
        BatchEnqueuedTokenReservation,
        BatchEnqueuedTokenScope,
    )
    from litellm.proxy.hooks.batch_rate_limiter import BatchFileUsage, PROXY_BatchRateLimiter

    async def counted(*_: object, **__: object) -> BatchFileUsage:
        return BatchFileUsage(
            total_tokens=80,
            request_count=1,
            output_tokens=10,
            per_model_usage={("gpt-4o",): {"total_tokens": 80, "output_tokens": 10}},
        )

    monkeypatch.setattr(PROXY_BatchRateLimiter, "count_input_file_usage", counted)
    handler = _enqueued_test_handler()
    store = handler.batch_enqueued_token_store
    scope = BatchEnqueuedTokenScope(key="api_key", value="hashed-failing-key", limit=100)
    user = UserAPIKeyAuth(api_key="hashed-failing-key", metadata={"batch_enqueued_token_limit": 100})
    data = {"model": "gpt-4o", "input_file_id": "file-abc", "endpoint": "/v1/chat/completions"}

    await handler.async_pre_call_hook(
        user_api_key_dict=user, cache=handler.internal_usage_cache.dual_cache, data=data, call_type="acreate_batch"
    )
    assert get_request_stash().batch_enqueued_reservation is not None
    assert isinstance(await store.reserve(tokens=100, scopes=(scope,)), BatchEnqueuedTokenOverLimit)

    await handler.async_post_call_failure_hook(
        request_data=data, original_exception=Exception("guardrail rejected"), user_api_key_dict=user
    )
    assert get_request_stash().batch_enqueued_reservation is None
    assert isinstance(await store.reserve(tokens=100, scopes=(scope,)), BatchEnqueuedTokenReservation)


@pytest.mark.asyncio
async def test_success_hook_leaves_stash_untouched_for_non_batch_responses():
    from litellm.proxy.hooks.batch_enqueued_tokens import (
        BatchEnqueuedTokenReservation,
        BatchEnqueuedTokenScope,
    )

    handler = _enqueued_test_handler()
    store = handler.batch_enqueued_token_store
    scope = BatchEnqueuedTokenScope(key="api_key", value="hashed-chat-key", limit=100)
    user = UserAPIKeyAuth(api_key="hashed-chat-key")

    reservation = await store.reserve(tokens=10, scopes=(scope,))
    assert isinstance(reservation, BatchEnqueuedTokenReservation)
    get_or_create_request_stash().batch_enqueued_reservation = reservation

    await handler.async_post_call_success_hook(
        data={}, user_api_key_dict=user, response=ModelResponse(usage=Usage(total_tokens=5))
    )
    assert get_request_stash().batch_enqueued_reservation == reservation


_GROUPING_COUNTERS: Final = (
    _counter("api_key", "sk-abc", "requests"),
    _counter("team", "t1", "requests"),
    _counter("end_user", "u28551", "requests"),
)


async def _admit(handler, auth, data=None):
    await handler.async_pre_call_hook(
        user_api_key_dict=auth,
        cache=handler.internal_usage_cache.dual_cache,
        data=data if data is not None else {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
        call_type="acompletion",
    )


def test_a_total_timeout_never_interrupts_the_pre_call_so_its_counters_land_and_the_failure_path_refunds_them() -> None:
    async def tag_limits_outlasting_the_budget(tags: Sequence[str]) -> Mapping[str, TagRateLimit]:
        await asyncio.sleep(120)
        return {}

    api_key: Final = hash_token("sk-total-timeout-pre-call")
    requests_key: Final = _counter("api_key", api_key, "requests")
    tokens_key: Final = _counter("api_key", api_key, "tokens")
    auth: Final = UserAPIKeyAuth(api_key=api_key, rpm_limit=50, tpm_limit=100000)
    data: Final = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 10,
        "metadata": {"tags": ["slow-tag"]},
    }

    async def admit_under_a_total_timeout() -> tuple[bool, int, object, object, object, object]:
        handler: Final = PROXY_MaxParallelRequestsHandler_v3(
            internal_usage_cache=InternalUsageCache(DualCache()),
            tag_rate_limit_resolver=tag_limits_outlasting_the_budget,
        )
        expired = False
        try:
            async with total_deadline(60, from_body=False):
                await _admit(handler, auth, data)
                await asyncio.sleep(3600)
        except TotalTimeoutExpired as timeout:
            expired = True
            stash = get_request_stash()
            reserved = 0 if stash is None else stash.reserved_tokens
            admitted = (_local(handler, requests_key), _local(handler, tokens_key))
            await handler.async_post_call_failure_hook(
                request_data=data, original_exception=timeout, user_api_key_dict=auth
            )
            return expired, reserved, *admitted, _local(handler, requests_key), _local(handler, tokens_key)
        return expired, 0, None, None, None, None

    loop: Final = AutojumpClockLoop()
    try:
        expired, reserved, admitted_requests, admitted_tokens, settled_requests, settled_tokens = (
            loop.run_until_complete(admit_under_a_total_timeout())
        )
    finally:
        loop.close()

    assert expired
    assert reserved > 0
    assert admitted_requests == 1
    assert admitted_tokens == reserved
    assert settled_requests == 1
    assert settled_tokens == 0


def _handler_with_unreachable_redis(fail_closed: bool | None = None):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    cache = InternalUsageCache(DualCache(redis_cache=RedisCache(host="127.0.0.1", port=port)))
    handler = (
        PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=cache)
        if fail_closed is None
        else PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=cache, fail_closed_resolver=lambda: fail_closed)
    )
    assert handler.rate_limits.has_redis
    return handler


@pytest.mark.parametrize(
    "limits",
    [{"rpm_limit": 2}, {"max_parallel_requests": 1}, {"tpm_limit": 1000}],
    ids=["rpm_window", "parallel_gauge", "tpm_reservation"],
)
@pytest.mark.asyncio
async def test_fail_closed_rejects_with_503_when_redis_counters_are_unreachable(limits):
    handler = _handler_with_unreachable_redis(fail_closed=True)
    auth = UserAPIKeyAuth(api_key=hash_token("sk-fail-closed"), **limits)

    with pytest.raises(HTTPException) as exc:
        await _admit(handler, auth)

    assert exc.value.status_code == 503
    assert not isinstance(exc.value, ProxyRateLimitError)
    assert "fail_closed_rate_limit_enforcement" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_fail_open_default_keeps_enforcing_per_pod_from_memory_when_redis_counters_are_unreachable():
    handler = _handler_with_unreachable_redis(fail_closed=False)
    auth = UserAPIKeyAuth(api_key=hash_token("sk-fail-open"), rpm_limit=2)

    await _admit(handler, auth)
    await _admit(handler, auth)
    with pytest.raises(ProxyRateLimitError) as exc:
        await _admit(handler, auth)

    assert exc.value.status_code == 429


@pytest.mark.parametrize(
    "limits",
    [{"rpm_limit": 2}, {"max_parallel_requests": 1}],
    ids=["rpm_window", "parallel_gauge"],
)
@pytest.mark.asyncio
async def test_fail_closed_read_only_check_rejects_with_503_when_redis_counters_are_unreachable(limits):
    auth = UserAPIKeyAuth(api_key=hash_token("sk-fail-closed-read-only"), **limits)

    with pytest.raises(HTTPException) as exc:
        await raise_if_over_limit_before_body(_handler_with_unreachable_redis(fail_closed=True), auth)
    assert exc.value.status_code == 503

    await raise_if_over_limit_before_body(_handler_with_unreachable_redis(fail_closed=False), auth)


@pytest.mark.asyncio
async def test_fail_closed_socket_turn_check_refuses_with_503_when_redis_counters_are_unreachable():
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-fail-closed-socket-turn"), tpm_limit=1000)

    with pytest.raises(ServiceUnavailableError) as exc:
        await _handler_with_unreachable_redis(fail_closed=True).enforce_token_limits_for_frame(
            user_api_key_dict=auth, requested_model="gpt-5.4"
        )
    assert exc.value.status_code == 503
    assert "fail_closed_rate_limit_enforcement" in str(exc.value)

    await _handler_with_unreachable_redis(fail_closed=False).enforce_token_limits_for_frame(
        user_api_key_dict=auth, requested_model="gpt-5.4"
    )


@pytest.mark.asyncio
async def test_fail_closed_socket_turn_reservation_refuses_with_503_when_redis_counters_are_unreachable():
    auth: Final = UserAPIKeyAuth(api_key=hash_token("fail-closed-socket-turn-reservation"), tpm_limit=1000)
    get_or_create_request_stash().owner_litellm_call_id = "responses-websocket-open"

    with pytest.raises(ServiceUnavailableError) as exc:
        await _handler_with_unreachable_redis(fail_closed=True).reserve_token_limits_for_turn(
            user_api_key_dict=auth, requested_model="gpt-5.4", turn={"input": "hi"}, history=ResponsesWsTurnHistory()
        )
    assert exc.value.status_code == 503
    assert "fail_closed_rate_limit_enforcement" in str(exc.value)


@pytest.mark.asyncio
async def test_fail_closed_rate_limit_enforcement_is_read_from_general_settings(monkeypatch):
    from litellm.proxy import proxy_server

    auth = UserAPIKeyAuth(api_key=hash_token("sk-fail-closed-settings"), rpm_limit=2)

    monkeypatch.setitem(proxy_server.general_settings, "fail_closed_rate_limit_enforcement", True)
    with pytest.raises(HTTPException) as exc:
        await _admit(_handler_with_unreachable_redis(), auth)
    assert exc.value.status_code == 503

    monkeypatch.delitem(proxy_server.general_settings, "fail_closed_rate_limit_enforcement")
    await _admit(_handler_with_unreachable_redis(), auth)


@pytest.mark.parametrize(
    "configured_value, rejects",
    [(True, True), ("true", True), (False, False), ("false", False), ("sometimes", False)],
    ids=["bool_true", "string_true", "bool_false", "string_false", "not_a_boolean"],
)
@pytest.mark.asyncio
async def test_fail_closed_rate_limit_enforcement_coerces_the_general_settings_value(
    monkeypatch, configured_value, rejects
):
    from litellm.proxy import proxy_server

    auth = UserAPIKeyAuth(api_key=hash_token("sk-fail-closed-coerced"), rpm_limit=2)
    monkeypatch.setitem(proxy_server.general_settings, "fail_closed_rate_limit_enforcement", configured_value)

    if not rejects:
        await _admit(_handler_with_unreachable_redis(), auth)
        return
    with pytest.raises(HTTPException) as exc:
        await _admit(_handler_with_unreachable_redis(), auth)
    assert exc.value.status_code == 503


@contextmanager
def _redis_that_breaks_the_pipe() -> Iterator[int]:
    listener: Final = socket.create_server(("127.0.0.1", 0))
    stopped: Final = threading.Event()

    def serve() -> None:
        while not stopped.is_set():
            try:
                connection, _ = listener.accept()
            except OSError:
                return
            with connection:
                connection.settimeout(1)
                try:
                    connection.recv(65536)
                except OSError:
                    pass

    server: Final = threading.Thread(target=serve, daemon=True)
    server.start()
    try:
        yield listener.getsockname()[1]
    finally:
        stopped.set()
        listener.close()
        server.join(timeout=5)


@pytest.mark.asyncio
async def test_fail_closed_read_from_the_bound_settings_store_rejects_a_limited_key_when_redis_breaks_mid_request(
    monkeypatch, caplog
):
    from litellm.proxy import proxy_server
    from litellm.proxy.config_resolvers.settings_store import SettingsStore

    settings: Final = SettingsStore("general_settings")
    settings.load_yaml({"fail_closed_rate_limit_enforcement": True})
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    limited: Final = UserAPIKeyAuth(api_key=hash_token("sk-fail-closed-store"), rpm_limit=50, tpm_limit=100000)
    unlimited: Final = UserAPIKeyAuth(api_key=hash_token("sk-fail-closed-store-plain"))

    rejection: Final = (
        "fail_closed_rate_limit_enforcement: rejecting request, batch_rate_limiter_script could not verify the "
        "counters against Redis"
    )

    def rejections() -> list[str]:
        return [record.getMessage() for record in caplog.records if rejection in record.getMessage()]

    with _redis_that_breaks_the_pipe() as port:
        handler: Final = PROXY_MaxParallelRequestsHandler_v3(
            internal_usage_cache=InternalUsageCache(DualCache(redis_cache=RedisCache(host="127.0.0.1", port=port)))
        )
        assert handler.rate_limits.has_redis
        with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
            with pytest.raises(HTTPException) as exc:
                await _admit(handler, limited)
            await _admit(handler, unlimited)
            # The Rust limiter's record reaches Python's logging from a background queue, after the call returned
            for _ in range(500):
                if rejections():
                    break
                await asyncio.sleep(0.01)

    assert exc.value.status_code == 503
    assert exc.value.detail == {"error": RATE_LIMIT_UNVERIFIABLE_MESSAGE}
    assert len(rejections()) == 1, [record.getMessage() for record in caplog.records]


def test_default_hash_tag_grouping_resolver_uses_litellm_setting(monkeypatch: pytest.MonkeyPatch):
    handler: Final = _handler_with_unreachable_redis()
    scopes: Final = tuple(counter.scope for counter in _GROUPING_COUNTERS)

    def slot_groups() -> tuple[tuple[int, ...], ...]:
        force: Final = limiter_policy(handler)["force_grouping"]
        assert isinstance(force, bool)
        return handler.rate_limits.slot_groups(scopes, force)

    monkeypatch.setattr(litellm, "force_redis_hash_tag_grouping", True)
    assert slot_groups() == ((0, 2), (1,))

    monkeypatch.setattr(litellm, "force_redis_hash_tag_grouping", False)
    assert slot_groups() == ((0, 1, 2),)


@pytest.mark.parametrize(
    "limits, request_data, counter_scope",
    [
        ({"rpm_limit": 1}, {}, "api_key"),
        ({"user_id": "u", "user_rpm_limit": 1}, {}, "user"),
        ({"team_id": "t", "team_rpm_limit": 1}, {}, "team"),
        (
            {"team_id": "t", "user_id": "u", "team_member_rpm_limit": 1},
            {},
            "team_member",
        ),
        ({"end_user_id": "e", "end_user_rpm_limit": 1}, {}, "end_user"),
        (
            {"metadata": {"model_rpm_limit": {"test-model": 1}}},
            {},
            "model_per_key",
        ),
        (
            {"metadata": {"tag_rpm_limit": {"test-tag": 1}}},
            {"metadata": {"tags": ["test-tag"]}},
            "tag_per_key",
        ),
        (
            {
                "team_id": "t",
                "metadata": {"model_rpm_limit": {"other-model": 100}},
                "team_metadata": {"model_rpm_limit": {"test-model": 1}},
            },
            {},
            "model_per_team",
        ),
        (
            {"project_id": "p", "project_metadata": {"model_rpm_limit": {"test-model": 1}}},
            {},
            "model_per_project",
        ),
        ({"org_id": "o", "organization_rpm_limit": 1}, {}, "organization"),
        (
            {"org_id": "o", "organization_metadata": {"model_rpm_limit": {"test-model": 1}}},
            {},
            "model_per_organization",
        ),
        (
            {"end_user_id": "customer", "end_user_model_rpm_limit": {"test-model": 1}},
            {},
            "model_per_end_user",
        ),
    ],
)
@pytest.mark.parametrize("request_kind", ["count", "generation"])
@pytest.mark.asyncio
async def test_request_capacity_enforces_shared_rpm_scopes(limits, request_data, counter_scope, request_kind):
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth = UserAPIKeyAuth(api_key=hash_token("sk-count-rpm"), **limits)

    async def request():
        if request_kind == "generation":
            await handler.async_pre_call_hook(
                user_api_key_dict=auth,
                cache=cache,
                data={**request_data, "model": "test-model"},
                call_type="acompletion",
            )
            return
        async with request_capacity(handler, auth, "test-model", request_data=request_data):
            pass

    await request()
    with pytest.raises(HTTPException) as exc:
        await request()
    assert exc.value.status_code == 429
    assert counter_scope in str(exc.value.detail)


@pytest.mark.asyncio
async def test_request_capacity_keeps_dynamic_rpm_policy(monkeypatch):
    from litellm.proxy import proxy_server

    router = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "openai/gpt-test", "api_key": "test-key"},
                "model_info": {"id": "test-deployment"},
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(DualCache()))
    auth = UserAPIKeyAuth(
        api_key=hash_token("sk-count-dynamic"),
        rpm_limit=1,
        metadata={"rpm_limit_type": "dynamic"},
    )
    for _ in range(2):
        async with request_capacity(handler, auth, "test-model"):
            pass
    router.cache.set_cache("test-deployment:fails", 100, ttl=60, local_only=True)
    async with request_capacity(handler, auth, "test-model"):
        pass
    with pytest.raises(HTTPException) as exc:
        async with request_capacity(handler, auth, "test-model"):
            pytest.fail("dynamic RPM must enforce after deployment failures")
    assert exc.value.status_code == 429


@pytest.mark.asyncio
async def test_request_capacity_skips_tokens_and_preserves_parent_stash():
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth = UserAPIKeyAuth(
        api_key=hash_token("sk-count-tpm"),
        rpm_limit=5,
        tpm_limit=1,
        max_parallel_requests=1,
        project_id="p",
        project_metadata={
            "model_tpm_limit": {"test-model": 1},
            "model_itpm_limit": {"test-model": 1},
            "model_otpm_limit": {"test-model": 1},
        },
    )
    token_scopes = (
        ("api_key", auth.api_key),
        ("model_per_project", "p:test-model"),
        ("model_per_project_itpm", "p:test-model"),
        ("model_per_project_otpm", "p:test-model"),
    )
    for scope, value in token_scopes:
        token_key = _counter(scope, value)
        handler.rate_limits.set_local(token_key, 100, 60)
        handler.rate_limits.set_local(token_key.window, str(int(time.time())), 60)
    parent = get_or_create_request_stash()
    parent.reserved_tokens = 123
    parent.parallel_slot = ParallelSlotAcquisition(slot_id="parent", gauges=(RateLimitScope("parent", "gauge"),))
    for _ in range(2):
        async with request_capacity(handler, auth, "test-model"):
            assert get_request_stash() is parent
            assert parent.parallel_slot["slot_id"] == "parent"
    assert parent.reserved_tokens == 123
    for scope, value in token_scopes:
        assert _local(handler, _counter(scope, value)) == 100


@pytest.mark.parametrize("exit_mode", ["success", "failure", "cancel"])
@pytest.mark.asyncio
async def test_request_capacity_releases_exact_parallel_slot(exit_mode):
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth = UserAPIKeyAuth(api_key=hash_token("sk-count-parallel"), max_parallel_requests=1)
    entered = asyncio.Event()
    finish = asyncio.Event()

    async def provider():
        async with request_capacity(handler, auth, "test-model"):
            entered.set()
            await finish.wait()
            if exit_mode == "failure":
                raise RuntimeError("provider failed")

    task = asyncio.create_task(provider())
    await asyncio.wait_for(entered.wait(), timeout=2)
    try:
        for _ in range(2):
            with pytest.raises(HTTPException) as exc:
                async with request_capacity(handler, auth, "test-model"):
                    pytest.fail("rejected request freed the occupied slot")
            assert exc.value.status_code == 429
    finally:
        if exit_mode == "cancel":
            task.cancel()
        else:
            finish.set()
    if exit_mode == "success":
        await task
    else:
        with pytest.raises(asyncio.CancelledError if exit_mode == "cancel" else RuntimeError):
            await task
    async with request_capacity(handler, auth, "test-model"):
        pass


@pytest.mark.asyncio
async def test_request_capacity_rejection_keeps_existing_redis_mirror():
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth = UserAPIKeyAuth(api_key=hash_token("sk-count-mirror"), max_parallel_requests=1)
    counter_key = RateLimitScope("api_key", auth.api_key).gauge
    handler.rate_limits.set_local(counter_key, 1, 60)
    for _ in range(2):
        with pytest.raises(HTTPException) as exc:
            async with request_capacity(handler, auth, "test-model"):
                pytest.fail("rejection released another request's mirrored slot")
        assert exc.value.status_code == 429
        assert _local(handler, counter_key) == 1


@pytest.mark.parametrize(
    "key_limits",
    [
        {"metadata": {"model_rpm_limit": {"test-model": 3}}},
        {"model_max_budget": {"test-model": {"rpm_limit": 3}}},
    ],
)
@pytest.mark.asyncio
async def test_key_model_rpm_override_takes_precedence_over_team_model_rpm_limit(key_limits):
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth = UserAPIKeyAuth(
        api_key=hash_token("sk-key-override"),
        team_id="t",
        team_metadata={"model_rpm_limit": {"test-model": 1}},
        **key_limits,
    )

    async def request():
        await handler.async_pre_call_hook(
            user_api_key_dict=auth, cache=cache, data={"model": "test-model"}, call_type="acompletion"
        )

    for _ in range(3):
        await request()
    with pytest.raises(HTTPException) as exc:
        await request()
    assert exc.value.status_code == 429
    assert "model_per_key" in str(exc.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("counts_cached_tokens", "team_model_tokens"),
    [(None, 250), ({"test-model": False}, 250), ({"test-model": True}, 1050), ({"other-model": True}, 250)],
    ids=["unset", "off", "on", "on_for_another_model"],
)
@pytest.mark.parametrize("event", ("success", "partial"))
async def test_team_model_tpm_limit_counts_cached_tokens_only_for_models_the_team_opts_in(
    counts_cached_tokens: dict[str, bool] | None, team_model_tokens: int, event: str
) -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    team_metadata: Final = {
        "model_tpm_limit": {"test-model": 100000},
        **({} if counts_cached_tokens is None else {"model_tpm_limit_counts_cached_tokens": counts_cached_tokens}),
    }
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-cached"), team_id="cached-team", tpm_limit=100000, team_metadata=team_metadata
    )
    await handler.async_pre_call_hook(
        auth,
        cache,
        {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64},
        "acompletion",
    )
    usage: Final = Usage(
        prompt_tokens=1000, completion_tokens=50, total_tokens=1050, prompt_tokens_details={"cached_tokens": 800}
    )
    kwargs: Final = {
        "standard_logging_object": {
            "model_group": "test-model",
            "metadata": {"user_api_key_hash": auth.api_key, "user_api_key_team_id": auth.team_id},
        },
        "litellm_params": {"metadata": {"model_group": "test-model", "user_api_key_team_metadata": team_metadata}},
        **({"combined_usage_object": usage} if event == "partial" else {}),
    }
    if event == "success":
        await handler.async_log_success_event(kwargs, ModelResponse(model="test-model", usage=usage), None, None)
    else:
        await handler.async_log_failure_event(kwargs, None, None, None)

    assert await handler.rate_limits.get(_counter("model_per_team", "cached-team:test-model")) == team_model_tokens
    assert await handler.rate_limits.get(_counter("api_key", auth.api_key)) == 250


@pytest.mark.parametrize(
    "key_limits, override_key_gets_through",
    [
        ({"model_rpm_limit": {"test-model": 10}}, False),
        ({"model_rpm_limit": {"test-model": 10}, "model_tpm_limit": {"test-model": 5000}}, True),
    ],
    ids=["rpm_only_override_still_shares_team_tpm", "rpm_and_tpm_override_leaves_team_tpm"],
)
@pytest.mark.asyncio
async def test_key_model_rpm_override_keeps_team_model_tpm_limit(key_limits, override_key_gets_through):
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    team_metadata = {"model_rpm_limit": {"test-model": 5}, "model_tpm_limit": {"test-model": 500}}
    sibling_key = UserAPIKeyAuth(api_key=hash_token("sk-sibling"), team_id="t", team_metadata=team_metadata)
    override_key = UserAPIKeyAuth(
        api_key=hash_token("sk-key-override"), team_id="t", metadata=key_limits, team_metadata=team_metadata
    )

    async def request(auth):
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 300},
            call_type="acompletion",
        )

    await request(sibling_key)
    if override_key_gets_through:
        await request(override_key)
        return
    with pytest.raises(HTTPException) as exc:
        await request(override_key)
    assert exc.value.status_code == 429
    assert "model_per_team" in str(exc.value.detail)
    assert exc.value.headers["rate_limit_type"] == "tokens"


@pytest.fixture(params=["Europe/Paris", "Asia/Kolkata", "America/Los_Angeles"])
def process_timezone(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("TZ", request.param)
    time.tzset()
    yield request.param
    monkeypatch.undo()
    time.tzset()


def _resolve_alias_to_target(model: str) -> str | None:
    return "target" if model == "alias" else None


async def _rpm_request(
    handler: _PROXY_MaxParallelRequestsHandler, cache: DualCache, auth: UserAPIKeyAuth, model: str
) -> None:
    await handler.async_pre_call_hook(
        user_api_key_dict=auth, cache=cache, data={"model": model}, call_type="acompletion"
    )


def _customer_hierarchy(
    *,
    org_rpm: int | None = None,
    team_rpm: int | None = None,
    member_rpm: int | None = None,
    org_model_rpm: Mapping[str, int] | None = None,
    team_model_rpm: Mapping[str, int] | None = None,
    member_model_rpm: Mapping[str, int] | None = None,
) -> CustomerHierarchyAuth:
    return CustomerHierarchyAuth(
        customer_member_id="member-1",
        customer_team_id="team-1",
        customer_org_id="org-1",
        scopes=(
            CustomerScopeAuth(key="customer_org", entity_id="org-1", rpm_limit=org_rpm, model_rpm_limit=org_model_rpm),
            CustomerScopeAuth(
                key="customer_team", entity_id="team-1", rpm_limit=team_rpm, model_rpm_limit=team_model_rpm
            ),
            CustomerScopeAuth(
                key="customer_member", entity_id="member-1", rpm_limit=member_rpm, model_rpm_limit=member_model_rpm
            ),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hierarchy, limited_scope",
    [
        (_customer_hierarchy(org_rpm=1, team_rpm=5, member_rpm=5), "customer_org"),
        (_customer_hierarchy(org_rpm=5, team_rpm=1, member_rpm=5), "customer_team"),
        (_customer_hierarchy(org_rpm=5, team_rpm=5, member_rpm=1), "customer_member"),
    ],
    ids=["org", "team", "member"],
)
async def test_customer_hierarchy_rpm_limits_apply_at_every_level_and_name_the_exhausted_one(
    hierarchy: CustomerHierarchyAuth, limited_scope: str
) -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-customer-hierarchy"), customer_hierarchy=hierarchy)

    await _rpm_request(handler, cache, auth, "target")
    with pytest.raises(HTTPException) as exc:
        await _rpm_request(handler, cache, auth, "target")

    assert exc.value.status_code == 429
    assert exc.value.headers["rate_limited_by"] == limited_scope
    assert f"{limited_scope}: {limited_scope.split('_')[-1]}-1" in str(exc.value.detail), exc.value.detail


@pytest.mark.asyncio
async def test_two_members_of_one_customer_team_share_the_team_bucket_but_not_each_others_member_bucket() -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    first: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-first"), customer_hierarchy=_customer_hierarchy(team_rpm=2, member_rpm=1)
    )
    second: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-second"),
        customer_hierarchy=_customer_hierarchy(team_rpm=2, member_rpm=1).model_copy(
            update={
                "customer_member_id": "member-2",
                "scopes": tuple(
                    scope.model_copy(update={"entity_id": "member-2"}) if scope.key == "customer_member" else scope
                    for scope in _customer_hierarchy(team_rpm=2, member_rpm=1).scopes
                ),
            }
        ),
    )

    await _rpm_request(handler, cache, first, "target")
    await _rpm_request(handler, cache, second, "target")
    with pytest.raises(HTTPException) as exc:
        await _rpm_request(handler, cache, second, "target")
    assert exc.value.headers["rate_limited_by"] in {"customer_team", "customer_member"}
    assert "team-1" in str(exc.value.detail) or "member-2" in str(exc.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("first_name, second_name", [("target", "alias"), ("alias", "target")])
async def test_model_group_alias_shares_deployment_default_rpm_bucket_with_its_target(
    monkeypatch: pytest.MonkeyPatch, first_name: str, second_name: str
) -> None:
    from litellm.proxy import proxy_server

    router: Final = Router(
        model_list=[
            {
                "model_name": "target",
                "litellm_params": {"model": "openai/gpt-test", "api_key": "test-key", "default_api_key_rpm_limit": 2},
                "model_info": {"id": "target-deployment"},
            }
        ],
        model_group_alias={"alias": "target"},
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-alias-default"))

    await _rpm_request(handler, cache, auth, first_name)
    await _rpm_request(handler, cache, auth, first_name)
    with pytest.raises(HTTPException) as exc:
        await _rpm_request(handler, cache, auth, second_name)

    assert exc.value.status_code == 429
    assert "model_per_key" in str(exc.value.detail)
    assert f"{auth.api_key}:target" in str(exc.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize("first_name, second_name", [("target", "alias"), ("alias", "target")])
@pytest.mark.parametrize(
    "limits, counter_scope",
    [
        ({"metadata": {"model_rpm_limit": {"target": 1}}}, "model_per_key"),
        (
            {
                "team_id": "t",
                "metadata": {"model_rpm_limit": {"other-model": 100}},
                "team_metadata": {"model_rpm_limit": {"target": 1}},
            },
            "model_per_team",
        ),
        ({"org_id": "o", "organization_metadata": {"model_rpm_limit": {"target": 1}}}, "model_per_organization"),
        ({"project_id": "p", "project_metadata": {"model_rpm_limit": {"target": 1}}}, "model_per_project"),
        ({"end_user_id": "customer", "end_user_model_rpm_limit": {"target": 1}}, "model_per_end_user"),
        ({"customer_hierarchy": _customer_hierarchy(member_model_rpm={"target": 1})}, "model_per_customer_member"),
        ({"customer_hierarchy": _customer_hierarchy(team_model_rpm={"target": 1})}, "model_per_customer_team"),
        ({"customer_hierarchy": _customer_hierarchy(org_model_rpm={"target": 1})}, "model_per_customer_org"),
    ],
    ids=[
        "key_metadata",
        "team_metadata",
        "organization_metadata",
        "project_metadata",
        "end_user_budget",
        "customer_member_budget",
        "customer_team_budget",
        "customer_org_budget",
    ],
)
async def test_model_group_alias_shares_metadata_model_rpm_bucket_with_its_target(
    limits: dict[str, object], counter_scope: str, first_name: str, second_name: str
) -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache), model_group_resolver=_resolve_alias_to_target
    )
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-alias-metadata"), **limits)

    await _rpm_request(handler, cache, auth, first_name)
    with pytest.raises(HTTPException) as exc:
        await _rpm_request(handler, cache, auth, second_name)

    assert exc.value.status_code == 429
    assert counter_scope in str(exc.value.detail)
    assert ":target" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_model_rpm_limit_keyed_by_the_alias_name_still_limits_alias_requests_only() -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache), model_group_resolver=_resolve_alias_to_target
    )
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-alias-keyed"), metadata={"model_rpm_limit": {"alias": 1}})

    await _rpm_request(handler, cache, auth, "alias")
    with pytest.raises(HTTPException) as exc:
        await _rpm_request(handler, cache, auth, "alias")
    assert exc.value.status_code == 429
    assert "model_per_key" in str(exc.value.detail)

    await _rpm_request(handler, cache, auth, "target")


def _deployment_id_handler(cache: DualCache) -> _PROXY_MaxParallelRequestsHandler:
    router: Final = Router(
        model_list=[
            {
                "model_name": "group",
                "litellm_params": {"model": "openai/gpt-5", "api_key": "sk-unused"},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in ("deployment-id", "other-deployment-id")
        ]
    )
    return _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache),
        model_group_resolver=lambda _model: None,
        deployment_id_group_resolver=partial(resolve_deployment_id_group, router),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limits, counter_scope",
    [
        ({"metadata": {"model_rpm_limit": {"group": 1}}}, "model_per_key"),
        ({"team_id": "t", "team_metadata": {"model_rpm_limit": {"group": 1}}}, "model_per_key"),
        ({"org_id": "o", "organization_metadata": {"model_rpm_limit": {"group": 1}}}, "model_per_organization"),
        ({"project_id": "p", "project_metadata": {"model_rpm_limit": {"group": 1}}}, "model_per_project"),
    ],
    ids=["key_metadata", "team_metadata", "organization_metadata", "project_metadata"],
)
@pytest.mark.parametrize(
    "first_name, second_name",
    [("group", "deployment-id"), ("deployment-id", "group"), ("deployment-id", "deployment-id")],
    ids=["group_then_id", "id_then_group", "id_twice"],
)
async def test_deployment_id_shares_model_rpm_bucket_with_its_model_group(
    limits: dict[str, object], counter_scope: str, first_name: str, second_name: str
) -> None:
    cache: Final = DualCache()
    handler: Final = _deployment_id_handler(cache)
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-deployment-id"), **limits)

    await _rpm_request(handler, cache, auth, first_name)
    with pytest.raises(HTTPException) as exc:
        await _rpm_request(handler, cache, auth, second_name)

    assert exc.value.status_code == 429
    assert counter_scope in str(exc.value.detail)
    assert ":group" in str(exc.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_rpm_limit, allowed",
    [({"group": 1, "deployment-id": 3}, 1), ({"group": 3, "deployment-id": 1}, 1), ({"deployment-id": 2}, 2)],
    ids=["group_limit_is_lower", "id_limit_is_lower", "id_limit_only"],
)
async def test_deployment_id_requests_get_the_lower_of_the_id_and_model_group_rpm_limits(
    model_rpm_limit: dict[str, int], allowed: int
) -> None:
    cache: Final = DualCache()
    handler: Final = _deployment_id_handler(cache)
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-deployment-id-lower"), metadata={"model_rpm_limit": model_rpm_limit}
    )

    await asyncio.gather(*(_rpm_request(handler, cache, auth, "deployment-id") for _ in range(allowed)))
    with pytest.raises(HTTPException) as exc:
        await _rpm_request(handler, cache, auth, "deployment-id")

    assert exc.value.status_code == 429


# --- a team's PTU share on a shared Azure provisioned deployment ---------------------------


def _ptu_ceiling_for(team_id: str, model_group: str, tpm_limit: int, ratio: float, cached_ratio: float = 0.0):
    calls: list[tuple[str, str]] = []

    def resolve(requested_team: str, requested_group: str) -> PTUTeamCeiling | None:
        calls.append((requested_team, requested_group))
        if (requested_team, requested_group) != (team_id, model_group):
            return None
        return PTUTeamCeiling(
            model_group=model_group, tpm_limit=tpm_limit, output_to_input_ratio=ratio, cached_input_ratio=cached_ratio
        )

    return resolve, calls


def _ptu_request(model: str = "test-model") -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 300}


@pytest.mark.asyncio
async def test_a_teams_ptu_share_is_a_hard_tpm_ceiling_on_the_shared_model():
    cache = DualCache()
    resolve, _ = _ptu_ceiling_for("t", "test-model", tpm_limit=2000, ratio=4.0)
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache), ptu_team_ceiling_resolver=resolve
    )
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")

    await handler.async_pre_call_hook(user_api_key_dict=key, cache=cache, data=_ptu_request(), call_type="acompletion")
    with pytest.raises(HTTPException) as exc:
        await handler.async_pre_call_hook(
            user_api_key_dict=key, cache=cache, data=_ptu_request(), call_type="acompletion"
        )

    assert exc.value.status_code == 429
    assert "model_per_team_ptu" in str(exc.value.detail)
    assert exc.value.headers["rate_limit_type"] == "tokens"


@pytest.mark.asyncio
async def test_a_ptu_ceiling_on_one_model_leaves_the_teams_other_models_alone():
    cache = DualCache()
    resolve, calls = _ptu_ceiling_for("t", "test-model", tpm_limit=500, ratio=4.0)
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache), ptu_team_ceiling_resolver=resolve
    )
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")

    for _ in range(3):
        await handler.async_pre_call_hook(
            user_api_key_dict=key, cache=cache, data=_ptu_request("other-model"), call_type="acompletion"
        )

    assert calls == [("t", "other-model")] * 3


@pytest.mark.asyncio
async def test_a_team_without_a_share_and_a_key_without_a_team_get_no_ptu_ceiling():
    cache = DualCache()
    resolve, calls = _ptu_ceiling_for("t", "test-model", tpm_limit=500, ratio=4.0)
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache), ptu_team_ceiling_resolver=resolve
    )
    other_team = UserAPIKeyAuth(api_key=hash_token("sk-other"), team_id="u")
    no_team = UserAPIKeyAuth(api_key=hash_token("sk-no-team"))

    for _ in range(3):
        for caller in (other_team, no_team):
            await handler.async_pre_call_hook(
                user_api_key_dict=caller, cache=cache, data=_ptu_request(), call_type="acompletion"
            )

    assert set(calls) == {("u", "test-model")}


def _shared_ptu_router(model_group: str) -> Router:
    return Router(
        model_list=[
            {
                "model_name": model_group,
                "litellm_params": {"model": "azure/gpt-4.1", "api_key": "sk-ptu", "api_base": "https://ptu.example"},
                "model_info": {
                    "id": "shared-ptu",
                    "base_model": "azure/gpt-4.1",
                    "ptu_count": 1,
                    "cost_per_ptu_per_hour": 1.0,
                    "ptu_effective_from": "2026-01-01T00:00:00Z",
                    "ptu_shares": {"t": 1},
                },
            }
        ],
        model_group_alias={f"{model_group}-alias": model_group},
    )


def _two_thirds_of_a_ptu_minute() -> dict:
    """An output budget worth two thirds of a gpt-4.1 PTU minute once weighted at the model's
    output-to-input ratio, the way the ceiling counts it."""
    capacity = AZURE_PTU_CAPACITY["gpt-4.1"]
    return {**_ptu_request(), "max_tokens": int(capacity.input_tpm_per_ptu * 2 / 3 / capacity.output_to_input_ratio)}


@pytest.mark.asyncio
async def test_the_reservation_weighs_output_the_way_the_ceiling_does():
    """300 output tokens are 1200 normalized tokens at 4:1, more than a 1000-token ceiling the raw
    301-token estimate would clear, so the request is refused as one no minute can admit; the same
    request at 1:1 is admitted."""
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")
    unweighted_cache = DualCache()
    unweighted = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(unweighted_cache),
        ptu_team_ceiling_resolver=_ptu_ceiling_for("t", "test-model", tpm_limit=1000, ratio=1.0)[0],
    )
    await unweighted.async_pre_call_hook(
        user_api_key_dict=key, cache=unweighted_cache, data=_ptu_request(), call_type="acompletion"
    )

    weighted_cache = DualCache()
    weighted = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(weighted_cache),
        ptu_team_ceiling_resolver=_ptu_ceiling_for("t", "test-model", tpm_limit=1000, ratio=4.0)[0],
    )
    with pytest.raises(HTTPException) as rejected:
        await weighted.async_pre_call_hook(
            user_api_key_dict=key, cache=weighted_cache, data=_ptu_request(), call_type="acompletion"
        )
    assert rejected.value.status_code == 400
    assert "needs 1201 normalized tokens" in str(rejected.value.detail)


@pytest.mark.asyncio
async def test_a_one_ptu_share_admits_four_uncapped_requests_a_minute_and_rejects_the_fifth():
    """One PTU of gpt-4.1 is 3,000 normalized tokens a minute. A request without max_tokens gets the
    proxy's output floor measured against the share in output tokens (750), so its cap costs at most
    a quarter of the share once weighted 4:1 and four such requests fit before the fifth is refused."""
    cache = DualCache()
    resolve, _ = _ptu_ceiling_for("t", "test-model", tpm_limit=3000, ratio=4.0)
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache), ptu_team_ceiling_resolver=resolve
    )
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")
    uncapped = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}

    admitted = [dict(uncapped) for _ in range(4)]
    for data in admitted:
        await handler.async_pre_call_hook(user_api_key_dict=key, cache=cache, data=data, call_type="acompletion")
    with pytest.raises(HTTPException) as fifth:
        await handler.async_pre_call_hook(
            user_api_key_dict=key, cache=cache, data=dict(uncapped), call_type="acompletion"
        )

    assert fifth.value.status_code == 429
    assert "model_per_team_ptu" in str(fifth.value.detail)
    assert all(data["max_tokens"] * 4 <= 3000 // 4 for data in admitted)


@pytest.mark.asyncio
async def test_a_request_whose_own_cap_outgrows_the_share_is_refused_as_invalid_and_charges_nothing():
    """A 429 would tell the client to retry a call no empty minute can ever admit."""
    cache = DualCache()
    resolve, _ = _ptu_ceiling_for("t", "test-model", tpm_limit=3000, ratio=4.0)
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache), ptu_team_ceiling_resolver=resolve
    )
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")
    oversized = {**_ptu_request(), "max_tokens": 750}

    with pytest.raises(HTTPException) as refused:
        await handler.async_pre_call_hook(user_api_key_dict=key, cache=cache, data=oversized, call_type="acompletion")
    for _ in range(2):
        await handler.async_pre_call_hook(
            user_api_key_dict=key, cache=cache, data={**_ptu_request(), "max_tokens": 360}, call_type="acompletion"
        )

    assert refused.value.status_code == 400
    assert "max_tokens" in str(refused.value.detail)
    assert refused.value.headers is None or "retry-after" not in refused.value.headers


@pytest.mark.asyncio
async def test_an_uncapped_prompt_longer_than_the_output_floor_reserves_the_cap_the_proxy_writes():
    """Without a cap the output budget defaults to the prompt's own length, so a long prompt would be
    reserved twice, weighted 4:1, and refused on an empty window. The ceiling counts the cap the proxy
    writes into the request instead, the same output the deployment can produce."""
    cache = DualCache()
    resolve, _ = _ptu_ceiling_for("t", "test-model", tpm_limit=3000, ratio=4.0)
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache), ptu_team_ceiling_resolver=resolve
    )
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")
    data = {"model": "test-model", "messages": [{"role": "user", "content": "word " * 1200}]}

    await handler.async_pre_call_hook(user_api_key_dict=key, cache=cache, data=data, call_type="acompletion")

    stash = get_request_stash()
    assert stash is not None
    assert data["max_tokens"] * 4 <= 3000 // 4
    assert stash.ptu_reserved_tokens == stash.reserved_tokens + 3 * data["max_tokens"]
    assert stash.ptu_reserved_tokens <= 3000


@pytest.mark.asyncio
async def test_the_ptu_counter_holds_the_normalized_reservation_beside_the_raw_one():
    cache = DualCache()
    resolve, _ = _ptu_ceiling_for("t", "test-model", tpm_limit=2000, ratio=4.0)
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache), ptu_team_ceiling_resolver=resolve
    )
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")

    await handler.async_pre_call_hook(user_api_key_dict=key, cache=cache, data=_ptu_request(), call_type="acompletion")

    stash = get_request_stash()
    assert stash is not None
    assert stash.ptu_reserved_tokens == stash.reserved_tokens + 3 * 300
    ptu_key = _counter("model_per_team_ptu", "t:test-model")
    assert int(_local(handler, ptu_key) or 0) == stash.ptu_reserved_tokens


@pytest.mark.asyncio
async def test_the_proxy_router_turns_a_teams_share_into_its_ceiling_when_attribution_is_on(monkeypatch):
    """With no resolver injected the ceiling comes from the proxy router's own deployments: one
    PTU of gpt-4.1 a minute, so two requests each reserving two thirds of it are one too many."""
    monkeypatch.setenv(PTU_COST_ATTRIBUTION_ENV_VAR, "true")
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")

    with patch("litellm.proxy.proxy_server.llm_router", _shared_ptu_router("test-model")):
        await handler.async_pre_call_hook(
            user_api_key_dict=key, cache=cache, data=_two_thirds_of_a_ptu_minute(), call_type="acompletion"
        )
        with pytest.raises(HTTPException) as exc:
            await handler.async_pre_call_hook(
                user_api_key_dict=key, cache=cache, data=_two_thirds_of_a_ptu_minute(), call_type="acompletion"
            )

    assert exc.value.status_code == 429
    assert "model_per_team_ptu" in str(exc.value.detail)


class _SecretManagerHoldingThePTUFlag(CustomSecretManager):
    def __init__(self) -> None:
        super().__init__(secret_manager_name="ptu_flag_holder")
        self.flag_reads = 0

    async def async_read_secret(
        self,
        secret_name: str,
        optional_params: dict | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> str | None:
        return self.sync_read_secret(secret_name, optional_params, timeout)

    def sync_read_secret(
        self,
        secret_name: str,
        optional_params: dict | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> str | None:
        if secret_name != PTU_COST_ATTRIBUTION_ENV_VAR:
            return None
        self.flag_reads += 1
        return "true"


@pytest.fixture
def ptu_flag_in_secret_manager(monkeypatch: pytest.MonkeyPatch) -> Iterator[_SecretManagerHoldingThePTUFlag]:
    manager = _SecretManagerHoldingThePTUFlag()
    monkeypatch.delenv(PTU_COST_ATTRIBUTION_ENV_VAR, raising=False)
    monkeypatch.setattr(litellm, "secret_manager_client", manager)
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
    ptu_pricing._enabled_in_secret_manager.cache_clear()
    yield manager
    ptu_pricing._enabled_in_secret_manager.cache_clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(("team_id", "reads_the_flag"), [("u", False), ("t", True)], ids=["no-share", "share-holder"])
async def test_only_a_share_holders_request_asks_the_secret_manager_for_the_ptu_flag(
    ptu_flag_in_secret_manager: _SecretManagerHoldingThePTUFlag, team_id: str, reads_the_flag: bool
):
    """A proxy keeping its secrets in a secret manager pays for a flag read only on the requests a
    PTU share could limit, so every other team's traffic never reaches the manager."""
    router: Final = _shared_ptu_router("test-model")
    ptu_pricing._enabled_in_secret_manager.cache_clear()
    reads_at_boot: Final = ptu_flag_in_secret_manager.flag_reads
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id=team_id)

    with patch("litellm.proxy.proxy_server.llm_router", router):
        await handler.async_pre_call_hook(
            user_api_key_dict=key, cache=cache, data=_ptu_request(), call_type="acompletion"
        )

    assert (ptu_flag_in_secret_manager.flag_reads > reads_at_boot) is reads_the_flag


@pytest.mark.asyncio
@pytest.mark.parametrize("deployment_name", ["shared-ptu", "azure/gpt-4.1"])
async def test_naming_the_shared_deployment_directly_draws_on_the_same_ceiling_as_its_group(
    monkeypatch, deployment_name
):
    """The router also serves a deployment named by its id or its provider model, so a team that
    spent its share by group name cannot keep going under the deployment's other names, even
    though the router lists the deployment's alias copy ahead of it."""
    monkeypatch.setenv(PTU_COST_ATTRIBUTION_ENV_VAR, "true")
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")

    with patch("litellm.proxy.proxy_server.llm_router", _shared_ptu_router("test-model")):
        await handler.async_pre_call_hook(
            user_api_key_dict=key, cache=cache, data=_two_thirds_of_a_ptu_minute(), call_type="acompletion"
        )
        with pytest.raises(HTTPException) as exc:
            await handler.async_pre_call_hook(
                user_api_key_dict=key,
                cache=cache,
                data={**_two_thirds_of_a_ptu_minute(), "model": deployment_name},
                call_type="acompletion",
            )

    assert exc.value.status_code == 429
    assert "model_per_team_ptu" in str(exc.value.detail)
    assert _local(handler, _counter("model_per_team_ptu", "t:test-model"))
    assert _local(handler, _counter("model_per_team_ptu", f"t:{deployment_name}")) is None


@pytest.mark.asyncio
async def test_naming_the_shared_deployment_by_id_draws_on_its_ceiling_beside_a_catch_all_wildcard(monkeypatch):
    """The router serves a deployment id before any wildcard, so a proxy-wide `*` route that also
    matches the id string does not let a team that spent its share keep going under the id."""
    monkeypatch.setenv(PTU_COST_ATTRIBUTION_ENV_VAR, "true")
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")
    catch_all = {
        "model_name": "*",
        "litellm_params": {"model": "azure/*", "api_key": "sk-open", "api_base": "https://open.example"},
        "model_info": {"id": "open-catch-all"},
    }
    router = Router(model_list=[*_shared_ptu_router("test-model").model_list, catch_all])

    with patch("litellm.proxy.proxy_server.llm_router", router):
        await handler.async_pre_call_hook(
            user_api_key_dict=key, cache=cache, data=_two_thirds_of_a_ptu_minute(), call_type="acompletion"
        )
        with pytest.raises(HTTPException) as exc:
            await handler.async_pre_call_hook(
                user_api_key_dict=key,
                cache=cache,
                data={**_two_thirds_of_a_ptu_minute(), "model": "shared-ptu"},
                call_type="acompletion",
            )

    assert exc.value.status_code == 429
    assert "model_per_team_ptu" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_every_name_a_wildcard_route_serves_draws_on_its_shared_deployments_ceiling(monkeypatch):
    """A shared deployment listed under a wildcard serves every name the pattern matches, so a
    team that spent its share under one of those names cannot keep going under another."""
    monkeypatch.setenv(PTU_COST_ATTRIBUTION_ENV_VAR, "true")
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")

    with patch("litellm.proxy.proxy_server.llm_router", _shared_ptu_router("ptu-*")):
        await handler.async_pre_call_hook(
            user_api_key_dict=key,
            cache=cache,
            data={**_two_thirds_of_a_ptu_minute(), "model": "ptu-chat"},
            call_type="acompletion",
        )
        with pytest.raises(HTTPException) as exc:
            await handler.async_pre_call_hook(
                user_api_key_dict=key,
                cache=cache,
                data={**_two_thirds_of_a_ptu_minute(), "model": "ptu-summarize"},
                call_type="acompletion",
            )

    assert exc.value.status_code == 429
    assert "model_per_team_ptu" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_the_proxy_router_sets_no_ceiling_while_attribution_is_off(monkeypatch):
    monkeypatch.delenv(PTU_COST_ATTRIBUTION_ENV_VAR, raising=False)
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")

    with patch("litellm.proxy.proxy_server.llm_router", _shared_ptu_router("test-model")):
        for _ in range(3):
            await handler.async_pre_call_hook(
                user_api_key_dict=key, cache=cache, data=_two_thirds_of_a_ptu_minute(), call_type="acompletion"
            )

    assert _local(handler, _counter("model_per_team_ptu", "t:test-model")) is None


def _ptu_success_kwargs() -> dict:
    return {
        "standard_logging_object": {
            "metadata": {"user_api_key_hash": hash_token("sk-ptu"), "user_api_key_team_id": "t"}
        },
        "litellm_params": {
            "metadata": {"model_group": "test-model", "user_api_key_metadata": {}, "user_api_key_team_metadata": {}}
        },
        "model": "test-model",
    }


def _ptu_response(usage: Usage) -> ModelResponse:
    return ModelResponse(
        id="ptu-share",
        object="chat.completion",
        created=1_760_000_000,
        model="test-model",
        usage=usage,
        choices=[],
    )


async def _reserve_a_ptu_minute(
    cache: DualCache, call_id: str, clock: list[datetime] | None = None
) -> tuple[_PROXY_MaxParallelRequestsHandler, str]:
    resolve, _ = _ptu_ceiling_for("t", "test-model", tpm_limit=2000, ratio=4.0)
    handler = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache),
        ptu_team_ceiling_resolver=resolve,
        time_provider=(lambda: clock[-1]) if clock is not None else None,
    )
    key = UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t")
    await handler.async_pre_call_hook(
        user_api_key_dict=key,
        cache=cache,
        data={**_ptu_request(), "litellm_call_id": call_id},
        call_type="acompletion",
    )
    stash = get_request_stash()
    assert stash is not None and stash.ptu_reserved_tokens > 0
    return handler, _counter("model_per_team_ptu", "t:test-model")


@pytest.mark.asyncio
async def test_a_failed_stream_settles_the_ptu_counter_in_normalized_tokens():
    """The partial usage a failed stream recovered is 20 input and 7 output tokens: 48 normalized
    at 4:1, which is what stays in the window instead of the raw 27 or the whole reservation."""
    cache = DualCache()
    handler, ptu_key = await _reserve_a_ptu_minute(cache, "ptu-partial")

    await handler.async_log_failure_event(
        kwargs={
            "litellm_call_id": "ptu-partial",
            "standard_logging_object": {
                "metadata": {"user_api_key_hash": hash_token("sk-ptu"), "user_api_key_team_id": "t"}
            },
            "combined_usage_object": Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert int(_local(handler, ptu_key) or 0) == 20 + 4 * 7


@pytest.mark.asyncio
async def test_a_billed_refusal_after_a_5xx_settled_the_ptu_reservation_still_counts_in_normalized_tokens():
    cache: Final = DualCache()
    handler, ptu_key = await _reserve_a_ptu_minute(cache, "ptu-5xx-then-refusal")
    hop_kwargs: Final = {
        "litellm_call_id": "ptu-5xx-then-refusal",
        "standard_logging_object": {
            "metadata": {"user_api_key_hash": hash_token("sk-ptu"), "user_api_key_team_id": "t"}
        },
    }

    await handler.async_log_failure_event(
        kwargs={
            **hop_kwargs,
            "exception": litellm.InternalServerError(
                message="upstream outage", llm_provider="gemini", model="gemini-3.1-flash-image"
            ),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )
    await handler.async_log_failure_event(
        kwargs={
            **hop_kwargs,
            "exception": _billed_refusal(),
            "combined_usage_object": Usage(prompt_tokens=20, completion_tokens=7, total_tokens=27),
        },
        response_obj=None,
        start_time=None,
        end_time=None,
    )

    assert int(_local(handler, ptu_key) or 0) == 20 + 4 * 7


@pytest.mark.asyncio
async def test_a_proxy_side_rejection_refunds_the_whole_normalized_ptu_reservation():
    cache = DualCache()
    handler, ptu_key = await _reserve_a_ptu_minute(cache, "ptu-rejected")

    await handler.async_post_call_failure_hook(
        request_data={**_ptu_request(), "litellm_call_id": "ptu-rejected"},
        original_exception=Exception("guardrail rejected the request"),
        user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t"),
    )

    assert int(_local(handler, ptu_key) or 0) == 0


async def _settle_a_ptu_request(handler: _PROXY_MaxParallelRequestsHandler, call_id: str, outcome: str) -> None:
    team_metadata = {"metadata": {"user_api_key_hash": hash_token("sk-ptu"), "user_api_key_team_id": "t"}}
    if outcome == "success":
        await handler.async_log_success_event(
            kwargs={**_ptu_success_kwargs(), "litellm_call_id": call_id},
            response_obj=_ptu_response(Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)),
            start_time=None,
            end_time=None,
        )
    elif outcome == "upstream_failure":
        await handler.async_log_failure_event(
            kwargs={"litellm_call_id": call_id, "standard_logging_object": team_metadata},
            response_obj=None,
            start_time=None,
            end_time=None,
        )
    else:
        await handler.async_post_call_failure_hook(
            request_data={**_ptu_request(), "litellm_call_id": call_id},
            original_exception=Exception("guardrail rejected the request"),
            user_api_key_dict=UserAPIKeyAuth(api_key=hash_token("sk-ptu"), team_id="t"),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "upstream_failure", "proxy_rejection"])
async def test_a_ptu_reservation_settled_after_its_minute_rolled_leaves_the_next_minute_alone(outcome: str):
    """A request admitted in one minute that settles after the next minute opened must not move
    the new minute's PTU counter: its reservation already expired with the window it was taken in."""
    cache = DualCache()
    clock = [datetime(2026, 10, 14, 12, 0, 0)]
    handler, ptu_key = await _reserve_a_ptu_minute(cache, "ptu-late", clock)

    clock.append(clock[-1] + timedelta(seconds=handler.window_size + 1))
    await atomic_check_and_increment_by_n(
        handler,
        descriptors=[
            {
                "key": "model_per_team_ptu",
                "value": "t:test-model",
                "rate_limit": {"tokens_per_unit": 2000, "window_size": handler.window_size},
            }
        ],
        increments=[{"tokens": 20}],
    )

    await _settle_a_ptu_request(handler, "ptu-late", outcome)

    assert int(_local(handler, ptu_key) or 0) == 20


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "settled_tokens"), [("success", 100 + 4 * 50), ("upstream_failure", 0), ("proxy_rejection", 0)]
)
async def test_a_ptu_reservation_settled_inside_its_minute_lands_at_the_normalized_usage(
    outcome: str, settled_tokens: int
):
    cache = DualCache()
    handler, ptu_key = await _reserve_a_ptu_minute(cache, "ptu-on-time")

    await _settle_a_ptu_request(handler, "ptu-on-time", outcome)

    assert int(_local(handler, ptu_key) or 0) == settled_tokens


@pytest.mark.parametrize("route", ["/a2a/expensive", "/a2a/expensive/message/send", "/v1/a2a/expensive/message/send"])
async def test_a2a_url_target_owns_invocation_fee_and_request_limit(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy import proxy_server
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy.agent_endpoints.auth.managed_authorization import invocation_target, prepare_agent_invocation
    from litellm.proxy.agent_endpoints.identity_store import AgentIdentityStore
    from litellm.types.agents import AgentResponse

    expensive: Final = AgentResponse(
        agent_id="expensive",
        agent_name="Expensive",
        agent_card_params={},
        rpm_limit=1,
        litellm_params={"cost_per_query": 0.25},
    )
    cheap: Final = AgentResponse(
        agent_id="cheap",
        agent_name="Cheap",
        agent_card_params={},
        rpm_limit=100,
        litellm_params={"cost_per_query": 0.01},
    )
    registry: Final = agent_registry.AgentRegistry()
    registry.register_agent(expensive)
    registry.register_agent(cheap)
    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)
    database: Final = MagicMock()
    database.writer_db.litellm_agentstable.find_unique = AsyncMock(
        side_effect=lambda where, include: {"expensive": expensive, "cheap": cheap}[where["agent_id"]]
    )
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    auth: Final = UserAPIKeyAuth(agent_id="caller")
    auth.managed_agent_policy = AgentResponse(
        agent_id="caller",
        agent_name="Caller",
        agent_card_params={},
        object_permission={"object_permission_id": "both-targets", "agents": ["expensive", "cheap"]},
    )
    body: Final = {"model": "a2a/cheap"}
    target: Final = invocation_target(route, body)
    assert target is not None
    await prepare_agent_invocation(auth, target, AgentIdentityStore.from_client(database))
    assert auth.invoked_agent_id == "expensive"
    assert auth.invoked_agent_policy == expensive
    assert auth.agent_invocation_cost == pytest.approx(0.25)
    cache: Final = DualCache()
    limiter: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    await _rpm_request(limiter, cache, auth, "a2a/cheap")
    with pytest.raises(HTTPException) as denied:
        await _rpm_request(limiter, cache, auth, "a2a/cheap")
    assert denied.value.status_code == 429
    assert "expensive" in str(denied.value.detail)


@pytest.mark.asyncio
async def test_project_itpm_reserves_a_pdf_at_the_largest_count_of_the_group_deployments() -> None:
    from tests.unit.proxy.spend_tracking.test_input_tokens import _one_page_pdf_message

    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache),
        counted_models_resolver=lambda model, team_id: ("claude-haiku-5-5", "gpt-5.6-sol"),
    )
    messages: Final = _one_page_pdf_message()
    caller: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-pdf-itpm"),
        project_id="pdf-itpm",
        project_metadata={"model_itpm_limit": {"gpt-4o": 1_000_000}, "model_otpm_limit": {"gpt-4o": 1_000_000}},
    )

    await handler.async_pre_call_hook(
        user_api_key_dict=caller,
        cache=cache,
        data={"model": "gpt-4o", "messages": messages, "max_tokens": 10},
        call_type="acompletion",
    )

    stash: Final = get_request_stash()
    assert stash is not None
    by_name: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), counted_models_resolver=lambda model, team_id: (model,)
    )
    claude_count: Final = estimate_precise_input_tokens(by_name, {"messages": messages}, "claude-haiku-5-5")
    assert claude_count > estimate_precise_input_tokens(by_name, {"messages": messages}, "gpt-4o")
    assert stash.itpm_reserved_tokens == claude_count


def _extraction_request(state: str, call_id: str) -> dict[str, object]:
    return {
        "model": "invoice-reader",
        "state": state,
        "fields": {"vendor": {"type": "text", "instructions": "Who sent the invoice"}},
        "litellm_call_id": call_id,
    }


@pytest.mark.asyncio
async def test_an_extraction_request_passes_a_tpm_limited_key_without_an_injected_output_cap():
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    key: Final = UserAPIKeyAuth(api_key=hash_token("sk-extraction-cap"), tpm_limit=2000)
    data: Final = _extraction_request("Invoice from Acme Tools", "extraction-cap")
    sent: Final = dict(data)

    await handler.async_pre_call_hook(user_api_key_dict=key, cache=cache, data=data, call_type="aextraction")

    assert data == sent


@pytest.mark.asyncio
async def test_an_extraction_request_reserves_its_state_and_no_output_budget(monkeypatch):
    monkeypatch.delenv("LITELLM_TPM_TOKEN_RESERVATION_ENABLED", raising=False)
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    key: Final = UserAPIKeyAuth(api_key=hash_token("sk-extraction-estimate"), tpm_limit=1_000_000)
    state_tokens: Final = 500

    reserved: Final = await _reserved_tokens_for(
        handler, cache, key, _extraction_request("word" * state_tokens, "extraction-estimate"), call_type="aextraction"
    )

    assert state_tokens <= reserved < 2 * state_tokens


@pytest.mark.asyncio
async def test_a_successful_extraction_counts_its_input_tokens_toward_the_key_tpm_limit(monkeypatch):
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    api_key: Final = hash_token("sk-extraction-usage")
    key: Final = UserAPIKeyAuth(api_key=api_key, tpm_limit=500)
    await handler.async_pre_call_hook(
        user_api_key_dict=key, cache=cache, data=_extraction_request("Invoice", "extraction-1"), call_type="aextraction"
    )

    await handler.async_log_success_event(
        kwargs={
            "litellm_call_id": "extraction-1",
            "standard_logging_object": {"metadata": {"user_api_key_hash": api_key}},
        },
        response_obj=ExtractionResponse.model_validate(
            {
                "model": "invoice-reader",
                "answers": {"vendor": {"type": "text", "value": "Acme Tools"}},
                "truncated": False,
                "usage": {"input_tokens": 480, "output_tokens": 0},
            }
        ),
        start_time=datetime.now(),
        end_time=datetime.now(),
    )

    with pytest.raises(HTTPException) as refused:
        await handler.async_pre_call_hook(
            user_api_key_dict=key,
            cache=cache,
            data=_extraction_request("Invoice " * 40, "extraction-2"),
            call_type="aextraction",
        )
    assert refused.value.status_code == 429


@pytest.mark.asyncio
async def test_end_user_model_rpm_limit_is_shared_across_keys_and_isolated_per_customer() -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    acme_via_key_one: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-acme-1"), end_user_id="acme", end_user_model_rpm_limit={"target": 1}
    )
    acme_via_key_two: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-acme-2"), end_user_id="acme", end_user_model_rpm_limit={"target": 1}
    )
    globex: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-globex"), end_user_id="globex", end_user_model_rpm_limit={"target": 1}
    )

    await _rpm_request(handler, cache, acme_via_key_one, "target")
    with pytest.raises(HTTPException) as exc:
        await _rpm_request(handler, cache, acme_via_key_two, "target")
    assert exc.value.status_code == 429
    assert "model_per_end_user: acme:target" in str(exc.value.detail), exc.value.detail
    assert exc.value.headers is not None
    assert exc.value.headers["rate_limited_by"] == "model_per_end_user"

    await _rpm_request(handler, cache, globex, "target")
    await _rpm_request(handler, cache, acme_via_key_one, "other-model")


@pytest.mark.parametrize(
    "rate_limit_type, team_limits, data",
    [
        (
            "tokens",
            {"model_tpm_limit": {"test-model": 500}},
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 200},
        ),
        ("requests", {"model_rpm_limit": {"test-model": 2}}, {"model": "test-model"}),
    ],
    ids=["model_tpm_limit", "model_rpm_limit"],
)
@pytest.mark.parametrize(
    "borrows, third_request_passes",
    [(False, False), (True, True)],
    ids=["by_default_the_team_limit_stays_a_ceiling", "with_borrowing_on_the_dynamic_limiter_takes_over_the_limit"],
)
@pytest.mark.asyncio
async def test_team_model_limits_stop_being_hard_caps_when_borrowing_is_on(
    monkeypatch: pytest.MonkeyPatch,
    borrows: bool,
    third_request_passes: bool,
    rate_limit_type: str,
    team_limits: dict[str, dict[str, int]],
    data: dict[str, object],
):
    from litellm.types.utils import ModelLimitBorrowingConfig, PriorityReservationSettings

    monkeypatch.setattr(
        litellm,
        "priority_reservation_settings",
        PriorityReservationSettings(
            model_limit_borrowing_config=ModelLimitBorrowingConfig(borrow_idle_capacity=("team",) if borrows else ())
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", ["dynamic_rate_limiter_v3"])
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {
                    "model_name": "test-model",
                    "litellm_params": {"model": "gpt-3.5-turbo", "api_key": "k", "api_base": "b", "tpm": 1000},
                }
            ]
        ),
    )
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth = UserAPIKeyAuth(
        api_key=hash_token("sk-borrow"),
        team_id="t",
        team_metadata=team_limits,
    )

    async def request():
        await handler.async_pre_call_hook(user_api_key_dict=auth, cache=cache, data=dict(data), call_type="acompletion")

    await request()
    await request()
    if third_request_passes:
        await request()
        return
    with pytest.raises(HTTPException) as exc:
        await request()
    assert exc.value.status_code == 429
    assert exc.value.headers is not None
    assert exc.value.headers["rate_limit_type"] == rate_limit_type


@pytest.mark.parametrize(
    "setting, auth_fields, rate_limited_by",
    [
        (
            "key",
            {"metadata": {"model_rpm_limit": {"test-model": 2}}},
            "model_per_key",
        ),
        (
            "customer_organization",
            {
                "customer_hierarchy": CustomerHierarchyAuth(
                    customer_org_id="org-1",
                    scopes=(
                        CustomerScopeAuth(key="customer_org", entity_id="org-1", model_rpm_limit={"test-model": 2}),
                    ),
                )
            },
            "model_per_customer_org",
        ),
    ],
    ids=["key", "customer_org"],
)
@pytest.mark.parametrize(
    "borrows", [False, True], ids=["by_default_the_limit_stays_a_ceiling", "with_borrowing_on_it_is_not_a_ceiling"]
)
@pytest.mark.asyncio
async def test_key_and_customer_org_model_limits_stop_being_hard_caps_when_their_borrowing_is_on(
    monkeypatch: pytest.MonkeyPatch,
    borrows: bool,
    setting: str,
    auth_fields: dict[str, object],
    rate_limited_by: str,
):
    from litellm.types.utils import ModelLimitBorrowingConfig, PriorityReservationSettings

    monkeypatch.setattr(
        litellm,
        "priority_reservation_settings",
        PriorityReservationSettings(
            model_limit_borrowing_config=ModelLimitBorrowingConfig(borrow_idle_capacity=(setting,) if borrows else ())
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", ["dynamic_rate_limiter_v3"])
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {
                    "model_name": "test-model",
                    "litellm_params": {"model": "gpt-3.5-turbo", "api_key": "k", "api_base": "b", "tpm": 1000},
                }
            ]
        ),
    )
    cache = DualCache()
    handler = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth = UserAPIKeyAuth(api_key=hash_token("sk-borrow"), **auth_fields)

    async def request():
        await handler.async_pre_call_hook(
            user_api_key_dict=auth, cache=cache, data={"model": "test-model"}, call_type="acompletion"
        )

    await request()
    await request()
    if borrows:
        await request()
        return
    with pytest.raises(HTTPException) as exc:
        await request()
    assert exc.value.status_code == 429
    assert exc.value.headers is not None
    assert exc.value.headers["rate_limited_by"] == rate_limited_by


@pytest.mark.asyncio
async def test_raise_if_over_limit_before_body_refuses_an_exhausted_key_without_charging_it() -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-exhausted"), rpm_limit=1)
    requests: Final = _counter("api_key", auth.api_key, "requests")

    assert await raise_if_over_limit_before_body(handler, auth) is None
    await handler.async_pre_call_hook(auth, cache, {"model": "gpt-5.6", "messages": []}, "acompletion")
    charged: Final = _local(handler, requests)

    with pytest.raises(ProxyRateLimitError) as exc:
        await raise_if_over_limit_before_body(handler, auth)
    assert exc.value.status_code == 429
    assert exc.value.headers["rate_limited_by"] == "api_key"
    assert _local(handler, requests) == charged, "the headers-only refusal must not count as a request"


@pytest.mark.asyncio
async def test_raise_if_over_limit_before_body_skips_limits_that_need_the_model() -> None:
    cache: Final = DualCache()
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    auth: Final = UserAPIKeyAuth(api_key=hash_token("sk-per-model"), metadata={"model_rpm_limit": {"gpt-5.6": 1}})

    await handler.async_pre_call_hook(auth, cache, {"model": "gpt-5.6", "messages": []}, "acompletion")

    assert await raise_if_over_limit_before_body(handler, auth) is None


async def _admit_responses_websocket(
    handler: PROXY_MaxParallelRequestsHandler_v3, cache: DualCache, auth: UserAPIKeyAuth, call_id: str
) -> None:
    _request_stash.set(None)
    await handler.async_pre_call_hook(
        user_api_key_dict=auth,
        cache=cache,
        data={"model": "gpt-4o-mini", "litellm_call_id": call_id},
        call_type=CallTypes.aresponses_websocket.value,
    )


def _responses_websocket_limiter(cache: DualCache) -> tuple[PROXY_MaxParallelRequestsHandler_v3, ProxyLogging]:
    handler: Final = _PROXY_MaxParallelRequestsHandler(internal_usage_cache=InternalUsageCache(cache))
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = handler
    return handler, proxy_logging_obj


@pytest.mark.asyncio
async def test_a_closed_responses_websocket_gives_back_its_slot_and_tpm_reservation_to_the_next_socket() -> None:
    cache: Final = DualCache()
    handler, proxy_logging_obj = _responses_websocket_limiter(cache)
    api_key: Final = hash_token("sk-responses-websocket-close")
    auth: Final = UserAPIKeyAuth(api_key=api_key, tpm_limit=1, max_parallel_requests=1)
    tokens_key: Final = _counter("api_key", api_key)
    parallel_key: Final = RateLimitScope("api_key", api_key).gauge

    await _admit_responses_websocket(handler, cache, auth, "first-socket")
    reserved: Final = int(_local(handler, tokens_key) or 0)
    assert 2 * reserved > 1
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 1

    async with _background_work_awaited():
        await proxy_logging_obj.arelease_responses_websocket_slot(auth, "turns_finished")

    assert int(_local(handler, tokens_key) or 0) == 0
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 0
    await _admit_responses_websocket(handler, cache, auth, "second-socket")
    assert int(_local(handler, tokens_key) or 0) == reserved


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settles", ["close_twice", "close_then_failure_row", "failure_row_then_close", "failure_row_while_closing"]
)
async def test_a_responses_websocket_admission_reservation_is_refunded_exactly_once(settles: str) -> None:
    cache: Final = DualCache()
    handler, proxy_logging_obj = _responses_websocket_limiter(cache)
    api_key: Final = hash_token("sk-responses-websocket-refund-once")
    auth: Final = UserAPIKeyAuth(api_key=api_key, tpm_limit=1_000, metadata={"default_estimated_output_tokens": 60})
    tokens_key: Final = _counter("api_key", api_key)
    await _admit_responses_websocket(handler, cache, auth, "socket")
    assert int(_local(handler, tokens_key) or 0) > 0

    def close() -> Awaitable[None]:
        return proxy_logging_obj.arelease_responses_websocket_slot(auth, "turns_finished")

    def failure_row() -> Awaitable[None]:
        return handler.async_post_call_failure_hook(
            request_data={"model": "gpt-4o-mini", "litellm_call_id": "socket"},
            original_exception=RuntimeError("relay crashed"),
            user_api_key_dict=auth,
        )

    async with _background_work_awaited():
        match settles:
            case "close_twice":
                await close()
                await close()
            case "close_then_failure_row":
                await close()
                await failure_row()
            case "failure_row_then_close":
                await failure_row()
                await close()
            case _:
                await asyncio.gather(close(), failure_row())

    assert int(_local(handler, tokens_key) or 0) == 0


@pytest.mark.asyncio
async def test_a_closed_responses_websocket_gives_back_its_project_token_reservations() -> None:
    cache: Final = DualCache()
    handler, proxy_logging_obj = _responses_websocket_limiter(cache)
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-responses-websocket-project"),
        project_id="proj-socket",
        project_metadata={"model_itpm_limit": {"gpt-4o-mini": 10_000}, "model_otpm_limit": {"gpt-4o-mini": 10_000}},
        metadata={"default_estimated_output_tokens": 60},
    )
    project_keys: Final = tuple(
        _counter(scope, "proj-socket:gpt-4o-mini") for scope in ("model_per_project_itpm", "model_per_project_otpm")
    )
    await _admit_responses_websocket(handler, cache, auth, "project-socket")
    assert int(_local(handler, project_keys[1]) or 0) > 0

    async with _background_work_awaited():
        await proxy_logging_obj.arelease_responses_websocket_slot(auth, "turns_finished")

    assert [int(_local(handler, key) or 0) for key in project_keys] == [0, 0]


@pytest.mark.asyncio
async def test_a_responses_websocket_closed_mid_turn_keeps_its_tpm_reservation_but_frees_its_slot() -> None:
    cache: Final = DualCache()
    handler, proxy_logging_obj = _responses_websocket_limiter(cache)
    api_key: Final = hash_token("sk-responses-websocket-cut-turn")
    auth: Final = UserAPIKeyAuth(
        api_key=api_key, tpm_limit=100, max_parallel_requests=1, metadata={"default_estimated_output_tokens": 60}
    )
    tokens_key: Final = _counter("api_key", api_key)
    await _admit_responses_websocket(handler, cache, auth, "cut-socket")
    reserved: Final = int(_local(handler, tokens_key) or 0)

    await proxy_logging_obj.arelease_responses_websocket_slot(auth, "turn_unfinished")
    await handler.async_post_call_failure_hook(
        request_data={"model": "gpt-4o-mini", "litellm_call_id": "cut-socket"},
        original_exception=RuntimeError("client left mid-turn"),
        user_api_key_dict=auth,
    )

    assert reserved > 0
    assert int(_local(handler, tokens_key) or 0) == reserved
    assert _gauge_in_flight(handler, _local(handler, RateLimitScope("api_key", api_key).gauge)) == 0


@pytest.mark.asyncio
async def test_a_cut_responses_websocket_keeps_its_tpm_when_its_failure_row_races_the_close() -> None:
    cache: Final = DualCache()
    handler, proxy_logging_obj = _responses_websocket_limiter(cache)
    api_key: Final = hash_token("sk-responses-websocket-cut-turn-race")
    auth: Final = UserAPIKeyAuth(api_key=api_key, tpm_limit=100, metadata={"default_estimated_output_tokens": 60})
    tokens_key: Final = _counter("api_key", api_key)
    await _admit_responses_websocket(handler, cache, auth, "cut-socket")
    proxy_logging_obj.leave_responses_websocket_reservation_to_close()
    reserved: Final = int(_local(handler, tokens_key) or 0)

    await asyncio.gather(
        handler.async_post_call_failure_hook(
            request_data={"model": "gpt-4o-mini", "litellm_call_id": "cut-socket"},
            original_exception=RuntimeError("client left mid-turn"),
            user_api_key_dict=auth,
        ),
        proxy_logging_obj.arelease_responses_websocket_slot(auth, "turn_unfinished"),
    )

    assert reserved > 0
    assert int(_local(handler, tokens_key) or 0) == reserved


@pytest.mark.asyncio
async def test_a_responses_websocket_close_refunds_its_tpm_only_once_its_turns_logged() -> None:
    cache: Final = DualCache()
    handler, proxy_logging_obj = _responses_websocket_limiter(cache)
    api_key: Final = hash_token("sk-responses-websocket-turns-logging")
    auth: Final = UserAPIKeyAuth(
        api_key=api_key, tpm_limit=1_000, max_parallel_requests=1, metadata={"default_estimated_output_tokens": 60}
    )
    tokens_key: Final = _counter("api_key", api_key)
    parallel_key: Final = RateLimitScope("api_key", api_key).gauge
    await _admit_responses_websocket(handler, cache, auth, "socket")
    reserved: Final = int(_local(handler, tokens_key) or 0)
    while_turns_logged: Final[list[tuple[int, int]]] = []

    async def turns_logged() -> bool:
        while_turns_logged.append(
            (
                int(_local(handler, tokens_key) or 0),
                _gauge_in_flight(handler, _local(handler, parallel_key)),
            )
        )
        return True

    async with _background_work_awaited():
        await proxy_logging_obj.arelease_responses_websocket_slot(auth, "turns_finished", turns_logged)

    assert reserved > 0
    assert while_turns_logged == [(reserved, 0)]
    assert int(_local(handler, tokens_key) or 0) == 0


@pytest.mark.asyncio
async def test_a_responses_websocket_whose_turns_are_still_logging_after_the_wait_keeps_its_tpm() -> None:
    cache: Final = DualCache()
    handler, proxy_logging_obj = _responses_websocket_limiter(cache)
    api_key: Final = hash_token("sk-responses-websocket-logging-backlog")
    auth: Final = UserAPIKeyAuth(
        api_key=api_key, tpm_limit=1_000, max_parallel_requests=1, metadata={"default_estimated_output_tokens": 60}
    )
    tokens_key: Final = _counter("api_key", api_key)
    parallel_key: Final = RateLimitScope("api_key", api_key).gauge
    await _admit_responses_websocket(handler, cache, auth, "socket")
    reserved: Final = int(_local(handler, tokens_key) or 0)

    async def turns_logged() -> bool:
        return False

    async with _background_work_awaited():
        await proxy_logging_obj.arelease_responses_websocket_slot(auth, "turns_finished", turns_logged)

    assert reserved > 0
    assert int(_local(handler, tokens_key) or 0) == reserved
    assert _gauge_in_flight(handler, _local(handler, parallel_key)) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("close", [(), ("settled_by_its_log",)], ids=["one_argument_caller", "settled_by_its_log"])
async def test_a_responses_websocket_its_own_row_settles_frees_its_slot_and_leaves_the_reservation_to_that_row(
    close: tuple[str, ...],
) -> None:
    cache: Final = DualCache()
    handler, proxy_logging_obj = _responses_websocket_limiter(cache)
    api_key: Final = hash_token("sk-responses-websocket-session-row")
    auth: Final = UserAPIKeyAuth(
        api_key=api_key, tpm_limit=1_000, max_parallel_requests=1, metadata={"default_estimated_output_tokens": 60}
    )
    tokens_key: Final = _counter("api_key", api_key)
    await _admit_responses_websocket(handler, cache, auth, "session-row-socket")
    reserved: Final = int(_local(handler, tokens_key) or 0)

    await proxy_logging_obj.arelease_responses_websocket_slot(auth, *close)

    assert reserved > 0
    assert int(_local(handler, tokens_key) or 0) == reserved
    assert _gauge_in_flight(handler, _local(handler, RateLimitScope("api_key", api_key).gauge)) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("close", ["refused_at_open", "turns_finished", "turn_unfinished"])
async def test_closing_a_responses_websocket_the_limiter_never_admitted_reports_no_release_error(
    close: ResponsesWebSocketClose, caplog: pytest.LogCaptureFixture
) -> None:
    handler, proxy_logging_obj = _responses_websocket_limiter(DualCache())
    _request_stash.set(None)

    with caplog.at_level(logging.ERROR, logger="LiteLLM Proxy"):
        await proxy_logging_obj.arelease_responses_websocket_slot(
            UserAPIKeyAuth(api_key=hash_token("sk-never-admitted")), close
        )

    assert [record.getMessage() for record in caplog.records] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("close", ["turns_finished", "refused_at_open"])
async def test_a_closed_responses_websocket_gives_back_its_team_ptu_estimate_whether_or_not_it_served_turns(
    close: ResponsesWebSocketClose,
) -> None:
    cache: Final = DualCache()
    resolve, _ = _ptu_ceiling_for("t", "test-model", tpm_limit=2000, ratio=4.0)
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache), ptu_team_ceiling_resolver=resolve
    )
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = handler
    api_key: Final = hash_token("sk-responses-websocket-ptu")
    auth: Final = UserAPIKeyAuth(api_key=api_key, team_id="t", tpm_limit=10_000)
    ptu_key: Final = _counter("model_per_team_ptu", "t:test-model")
    tokens_key: Final = _counter("api_key", api_key)
    _request_stash.set(None)
    await handler.async_pre_call_hook(
        user_api_key_dict=auth,
        cache=cache,
        data={**_ptu_request(), "litellm_call_id": "ptu-socket"},
        call_type=CallTypes.aresponses_websocket.value,
    )
    ptu_reserved: Final = int(_local(handler, ptu_key) or 0)
    key_reserved: Final = int(_local(handler, tokens_key) or 0)

    async with _background_work_awaited():
        await proxy_logging_obj.arelease_responses_websocket_slot(auth, close)

    assert ptu_reserved > 0 and key_reserved > 0
    assert int(_local(handler, ptu_key) or 0) == 0
    assert int(_local(handler, tokens_key) or 0) == 0


@pytest.mark.asyncio
async def test_a_responses_websocket_that_closes_in_a_later_minute_leaves_that_minutes_key_tpm_alone() -> None:
    cache: Final = DualCache()
    clock = [datetime(2026, 11, 9, 12, 0, 0)]
    handler: Final = _PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(cache), time_provider=lambda: clock[-1]
    )
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = handler
    api_key: Final = hash_token("sk-responses-websocket-late-close")
    auth: Final = UserAPIKeyAuth(api_key=api_key, tpm_limit=1_000, metadata={"default_estimated_output_tokens": 60})
    await _admit_responses_websocket(handler, cache, auth, "socket")
    clock.append(clock[-1] + timedelta(seconds=handler.window_size + 1))
    await atomic_check_and_increment_by_n(
        handler,
        descriptors=[
            {
                "key": "api_key",
                "value": api_key,
                "rate_limit": {"tokens_per_unit": 1_000, "window_size": handler.window_size},
            }
        ],
        increments=[{"tokens": 20}],
    )

    await proxy_logging_obj.arelease_responses_websocket_slot(auth, "turns_finished")

    assert int(_local(handler, _counter("api_key", api_key)) or 0) == 20


@asynccontextmanager
async def _background_work_awaited() -> AsyncIterator[None]:
    before: Final = asyncio.all_tasks()
    yield
    await asyncio.wait_for(asyncio.gather(*(asyncio.all_tasks() - before)), timeout=5)


@pytest.mark.asyncio
async def test_a_responses_websocket_close_frees_its_slot_at_once_and_refunds_its_tpm_once_its_turns_logged() -> None:
    cache: Final = DualCache()
    handler, proxy_logging_obj = _responses_websocket_limiter(cache)
    api_key: Final = hash_token("sk-responses-websocket-close-returns")
    auth: Final = UserAPIKeyAuth(
        api_key=api_key, tpm_limit=1_000, max_parallel_requests=1, metadata={"default_estimated_output_tokens": 60}
    )
    tokens_key: Final = _counter("api_key", api_key)
    parallel_key: Final = RateLimitScope("api_key", api_key).gauge
    await _admit_responses_websocket(handler, cache, auth, "socket")
    reserved: Final = int(_local(handler, tokens_key) or 0)
    logged: Final = asyncio.Event()

    async def turns_logged() -> bool:
        await logged.wait()
        return True

    async with _background_work_awaited():
        await asyncio.wait_for(
            proxy_logging_obj.arelease_responses_websocket_slot(auth, "turns_finished", turns_logged), timeout=1
        )
        when_the_close_returned: Final = (
            int(_local(handler, tokens_key) or 0),
            _gauge_in_flight(handler, _local(handler, parallel_key)),
        )
        logged.set()

    assert reserved > 0
    assert when_the_close_returned == (reserved, 0)
    assert int(_local(handler, tokens_key) or 0) == 0


@dataclass(frozen=True, slots=True)
class _AdmittedPtuResponsesWebSocket:
    handler: PROXY_MaxParallelRequestsHandler_v3
    proxy_logging_obj: ProxyLogging
    auth: UserAPIKeyAuth
    clock: list[datetime]

    @classmethod
    async def marked_at_admission(cls) -> "_AdmittedPtuResponsesWebSocket":
        cache: Final = DualCache()
        clock: Final = [datetime(2026, 11, 9, 12, 0, 0)]
        resolve, _ = _ptu_ceiling_for("t", "test-model", tpm_limit=2000, ratio=4.0)
        handler: Final = _PROXY_MaxParallelRequestsHandler(
            internal_usage_cache=InternalUsageCache(cache),
            time_provider=lambda: clock[-1],
            ptu_team_ceiling_resolver=resolve,
        )
        proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.proxy_hook_mapping["parallel_request_limiter"] = handler
        auth: Final = UserAPIKeyAuth(
            api_key=hash_token("sk-responses-websocket-failure-row"), team_id="t", tpm_limit=10_000
        )
        _request_stash.set(None)
        await handler.async_pre_call_hook(
            user_api_key_dict=auth,
            cache=cache,
            data={**_ptu_request(), "litellm_call_id": "ptu-socket"},
            call_type=CallTypes.aresponses_websocket.value,
        )
        handler.leave_reservation_to_socket_close()
        return cls(handler=handler, proxy_logging_obj=proxy_logging_obj, auth=auth, clock=clock)

    def key_and_ptu_tokens(self) -> tuple[int, int]:
        key_tokens, ptu_tokens = (
            int(_local(self.handler, entry) or 0)
            for entry in (_counter("api_key", self.auth.api_key or ""), _counter("model_per_team_ptu", "t:test-model"))
        )
        return key_tokens, ptu_tokens

    async def write_failure_row(self, failure_row: str) -> None:
        if failure_row == "failure_event":
            await self.handler.async_log_failure_event(
                kwargs={"model": "test-model", "litellm_call_id": "ptu-socket"},
                response_obj=None,
                start_time=self.clock[-1],
                end_time=self.clock[-1],
            )
            return
        await self.handler.async_post_call_failure_hook(
            request_data={"model": "test-model", "litellm_call_id": "ptu-socket"},
            original_exception=RuntimeError("upstream failed"),
            user_api_key_dict=self.auth,
        )

    async def roll_the_window_with_usage(self, tokens: int) -> None:
        self.clock.append(self.clock[-1] + timedelta(seconds=self.handler.window_size + 1))
        await atomic_check_and_increment_by_n(
            self.handler,
            descriptors=[
                {
                    "key": "api_key",
                    "value": self.auth.api_key or "",
                    "rate_limit": {"tokens_per_unit": 10_000, "window_size": self.handler.window_size},
                },
                {
                    "key": "model_per_team_ptu",
                    "value": "t:test-model",
                    "rate_limit": {"tokens_per_unit": 2000, "window_size": self.handler.window_size},
                },
            ],
            increments=[{"tokens": tokens}, {"tokens": tokens}],
        )

    async def close(self, close: ResponsesWebSocketClose) -> None:
        async with _background_work_awaited():
            await self.proxy_logging_obj.arelease_responses_websocket_slot(self.auth, close)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_row", ["post_call_failure_hook", "failure_event"])
async def test_a_responses_websocket_failure_row_leaves_its_reservation_to_a_close_after_its_turns_finished(
    failure_row: str,
) -> None:
    socket: Final = await _AdmittedPtuResponsesWebSocket.marked_at_admission()
    reserved: Final = socket.key_and_ptu_tokens()

    await socket.write_failure_row(failure_row)
    after_the_failure_row: Final = socket.key_and_ptu_tokens()
    await socket.roll_the_window_with_usage(20)
    await socket.close("turns_finished")

    assert min(reserved) > 0
    assert after_the_failure_row == reserved
    assert socket.key_and_ptu_tokens() == (20, 20)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_row", ["post_call_failure_hook", "failure_event"])
@pytest.mark.parametrize(
    ("window_rolls", "key_and_ptu_tokens_after_close"),
    [(False, (0, 0)), (True, (20, 20))],
    ids=["same_minute", "later_minute"],
)
async def test_a_responses_websocket_whose_relay_crashed_refunds_its_whole_reservation_into_its_own_minute_only(
    failure_row: str, window_rolls: bool, key_and_ptu_tokens_after_close: tuple[int, int]
) -> None:
    socket: Final = await _AdmittedPtuResponsesWebSocket.marked_at_admission()
    if window_rolls:
        await socket.roll_the_window_with_usage(20)

    await socket.write_failure_row(failure_row)
    await socket.close("relay_failed")

    assert socket.key_and_ptu_tokens() == key_and_ptu_tokens_after_close


@pytest.mark.asyncio
async def test_deployment_ids_of_one_model_group_keep_separate_buckets_for_their_own_rpm_limits() -> None:
    cache: Final = DualCache()
    handler: Final = _deployment_id_handler(cache)
    auth: Final = UserAPIKeyAuth(
        api_key=hash_token("sk-deployment-id-separate"),
        metadata={"model_rpm_limit": {"deployment-id": 1, "other-deployment-id": 1}},
    )

    await _rpm_request(handler, cache, auth, "deployment-id")
    await _rpm_request(handler, cache, auth, "group")
    await _rpm_request(handler, cache, auth, "other-deployment-id")
    with pytest.raises(HTTPException) as exc:
        await _rpm_request(handler, cache, auth, "other-deployment-id")

    assert exc.value.status_code == 429
    assert ":other-deployment-id" in str(exc.value.detail)


@pytest.mark.parametrize("counters", [((3, 5), (0, 2)), ((0, 2), (3, 5))], ids=["tightest_last", "tightest_first"])
def test_ratelimit_headers_report_the_tightest_counter_sharing_a_descriptor_key(
    counters: tuple[tuple[int, int], ...],
) -> None:
    statuses: Final[list[RateLimitStatus]] = [
        {
            "code": "OK",
            "current_limit": limit,
            "limit_remaining": remaining,
            "rate_limit_type": "requests",
            "descriptor_key": "model_per_key",
        }
        for remaining, limit in counters
    ]

    headers: Final = _merge_ratelimit_statuses_into_additional_headers({}, statuses)

    assert headers == {
        "x-ratelimit-model_per_key-remaining-requests": 0,
        "x-ratelimit-model_per_key-limit-requests": 2,
    }
