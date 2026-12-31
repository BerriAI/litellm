import asyncio
import copy
import datetime
import importlib
import itertools
import json
import random
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from prometheus_client.samples import Sample

import litellm
from litellm import Router
from litellm.caching.caching import Cache
from litellm.caching.dual_cache import DualCache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.exceptions import MidStreamFallbackError, is_stream_ttft_expiry
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.prometheus import PrometheusLogger
from litellm.integrations.prometheus_helpers import deployment_state_series
from litellm.litellm_core_utils.litellm_logging import mask_api_base_credentials
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.route_llm_request import route_request
from litellm.redis.stores.connection import connect
from litellm.redis.stores.router_cooldowns import RouterCooldowns, RouterCooldownStore
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.router_api import RoutingContext
from litellm.router_utils import cooldown_callbacks
from litellm.router_utils.cooldown_cache import CooldownCache, CooldownCacheValue
from litellm.router_utils.cooldown_callbacks import router_cooldown_event_callback
from litellm.router_utils.cooldown_handlers import (
    _get_deployment_cooldown_policy,
    _has_explicit_allowed_fails_policy_for_exception,
    _has_fallback_group,
    _is_cooldown_required,
    _resolve_allowed_fails_from_policy,
    _should_cooldown_based_on_deployment_policy,
    _should_cooldown_deployment,
    _should_run_cooldown_logic,
    async_get_cooldown_deployments,
    cast_exception_status_to_int,
    get_cooldown_deployments,
    is_caller_credential_failure,
    is_deployment_stream_ttft_expiry,
    is_failure_outside_selected_deployment,
    is_response_lookup_not_found,
    is_stream_stall,
    mark_advisor_orchestration_failure,
    set_cooldown_deployments,
    should_cooldown_based_on_allowed_fails_policy,
)
from litellm.router_utils.router_callbacks.track_deployment_metrics import (
    get_deployment_failures_for_current_minute,
    increment_deployment_failures_for_current_minute,
    increment_deployment_successes_for_current_minute,
)
from litellm.types.router import (
    AllowedFailsPolicy,
    Deployment,
    DeploymentTypedDict,
    LiteLLMParamsTypedDict,
    RouterRateLimitError,
)
from litellm.types.utils import CooldownDeploymentInfo, CredentialItem
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

CHAT_COMPLETION: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-5.4-mini",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
}


@pytest.mark.parametrize("marker", (True, False, None, 1, "true"))
@pytest.mark.parametrize("wrapped", (False, True))
def test_stream_ttft_expiry_requires_the_exact_marker(marker: object, wrapped: bool) -> None:
    timeout: Final = litellm.Timeout(message="timeout", model="test-model", llm_provider="openai")
    setattr(timeout, "stream_ttft_expired", marker)
    exception: Final = (
        MidStreamFallbackError(
            message="stream failed", model="test-model", llm_provider="openai", original_exception=timeout
        )
        if wrapped
        else timeout
    )
    assert is_stream_ttft_expiry(exception) is (marker is True)


@pytest.mark.parametrize(
    "expired, client_side, expected",
    ((None, None, True), (True, None, False), (True, False, False), (True, True, True)),
    ids=("read-stall", "deployment-implicit", "deployment-explicit", "caller"),
)
def test_stream_stall_preserves_exemption_only_for_read_stalls_and_caller_ttft(
    expired: bool | None, client_side: bool | None, expected: bool
) -> None:
    timeout: Final = litellm.Timeout(message="timeout", model="test-model", llm_provider="openai")
    if expired is not None:
        setattr(timeout, "stream_ttft_expired", expired)
    if client_side is not None:
        setattr(timeout, "stream_ttft_client_side", client_side)
    cause: Final = MidStreamFallbackError(
        message="stream failed", model="test-model", llm_provider="openai", original_exception=timeout
    )
    with pytest.raises(litellm.Timeout) as caught:
        raise timeout from cause
    assert is_stream_stall(caught.value) is expected


@pytest.mark.parametrize(
    "expired, client_side, expected",
    ((None, None, False), (True, None, True), (True, False, True), (True, True, False)),
    ids=("provider-error", "deployment-implicit", "deployment-explicit", "caller"),
)
def test_deployment_stream_ttft_expiry_reads_markers_from_wrapped_error(
    expired: bool | None, client_side: bool | None, expected: bool
) -> None:
    timeout: Final = litellm.Timeout(message="timeout", model="test-model", llm_provider="openai")
    if expired is not None:
        setattr(timeout, "stream_ttft_expired", expired)
    if client_side is not None:
        setattr(timeout, "stream_ttft_client_side", client_side)
    wrapped: Final = MidStreamFallbackError(
        message="stream failed", model="test-model", llm_provider="openai", original_exception=timeout
    )
    assert is_deployment_stream_ttft_expiry(wrapped) is expected


@pytest.mark.parametrize("stream", (False, True), ids=("non-stream", "sync-stream"))
@pytest.mark.asyncio
async def test_provider_408_past_caller_ttft_deadline_counts_toward_cooldown(stream: bool) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "openai/test-model", "api_key": "fake"},
                "model_info": {"id": "test-deployment"},
            }
        ],
        allowed_fails_policy=AllowedFailsPolicy(TimeoutErrorAllowedFails=0),
    )
    started: Final = datetime.datetime(2024, 1, 1)
    ended: Final = started + datetime.timedelta(seconds=1)
    error: Final = litellm.Timeout(message="provider 408", model="test-model", llm_provider="openai")
    details: Final = {
        "stream": stream,
        "exception": error,
        "api_call_start_time": started,
        "end_time": ended,
        "litellm_params": {
            "model_info": {"id": "test-deployment"},
            "stream_ttft_timeout": 0.1,
            "client_side_stream_ttft_timeout": True,
        },
    }
    assert router.deployment_callback_on_failure(details, None, started, ended)
    assert router.health().failures_this_minute("test-deployment") == 1
    assert tuple(dep for dep, _ in router.health().cooldowns.get_active_cooldowns(("test-deployment",), None)) == (
        "test-deployment",
    )


def _ctx_double(
    *,
    deployment_dict: Mapping[str, object] | None = None,
    cooldown_time: float = 60.0,
    allowed_fails: int = 0,
    store: DualCache | MagicMock | None = None,
) -> MagicMock:
    """A RoutingContext double answering the registry, settings and health reads the cooldown helpers make."""
    ctx: Final = MagicMock()
    ctx.registry.return_value.deployment.return_value = None
    ctx.registry.return_value.deployment_dict.return_value = deployment_dict
    ctx.settings.return_value.cooldown_time = cooldown_time
    ctx.settings.return_value.allowed_fails = allowed_fails
    ctx.settings.return_value.allowed_fails_policy = None
    ctx.settings.return_value.allowed_fails_for.return_value = None
    ctx.health.return_value.store = store if store is not None else DualCache(in_memory_cache=InMemoryCache())
    ctx.health.return_value.cooldowns = CooldownCache(RouterCooldownStore(connect(None).router_cooldowns()), cooldown_time)
    return ctx


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exception_type", "expected_cooldown"),
    (
        (litellm.APIConnectionError, False),
        (litellm.UnsupportedEndpointError, False),
        (litellm.DocumentFetchError, False),
        (litellm.BadRequestError, True),
    ),
)
async def test_unsupported_endpoint_preserves_cooldown_exclusion_with_bad_request_policy(
    exception_type: type[litellm.APIConnectionError | litellm.BadRequestError], expected_cooldown: bool
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {"model": "anthropic/claude-sonnet-5-5", "api_key": "not-needed"},
                "model_info": {"id": "deployment", "allowed_fails_policy": {"BadRequestErrorAllowedFails": 0}},
            }
        ],
    )
    exception: Final = exception_type(message="Request failed", model="claude-sonnet-5-5", llm_provider="anthropic")
    set_cooldown_deployments(
        ctx=RoutingContext(router),
        original_exception=exception,
        exception_status=exception.status_code,
        deployment="deployment",
        time_to_cooldown=60,
    )
    assert await async_get_cooldown_deployments(RoutingContext(router), parent_otel_span=None) == (
        ["deployment"] if expected_cooldown else []
    )


class TestGetDeploymentCooldownPolicy:
    def _make_router(self, deployment_id: str, model_info: dict | None = None) -> MagicMock:
        return _ctx_double(deployment_dict=None if model_info is None else {"model_info": model_info})

    def test_deployment_not_found_returns_none_none(self):
        router = self._make_router("dep-1")
        policy, allowed = _get_deployment_cooldown_policy(router, "dep-1")
        assert policy is None
        assert allowed is None

    def test_no_model_info_returns_none_none(self):
        router = _ctx_double(deployment_dict={"model_info": {}})
        policy, allowed = _get_deployment_cooldown_policy(router, "dep-1")
        assert policy is None
        assert allowed is None

    def test_returns_policy_dict_and_allowed_fails(self):
        router = self._make_router(
            "dep-1",
            {"allowed_fails_policy": {"RateLimitErrorAllowedFails": 2}, "allowed_fails": 3},
        )
        policy, allowed = _get_deployment_cooldown_policy(router, "dep-1")
        assert policy == {"RateLimitErrorAllowedFails": 2}
        assert allowed == 3

    def test_non_dict_policy_treated_as_none(self):
        router = self._make_router("dep-1", {"allowed_fails_policy": "invalid", "allowed_fails": 5})
        policy, allowed = _get_deployment_cooldown_policy(router, "dep-1")
        assert policy is None
        assert allowed == 5

    def test_allowed_fails_only(self):
        router = self._make_router("dep-1", {"allowed_fails": 1})
        policy, allowed = _get_deployment_cooldown_policy(router, "dep-1")
        assert policy is None
        assert allowed == 1


class TestResolveAllowedFailsFromPolicy:
    def test_none_policy_returns_none(self):
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(None, exc) is None

    def test_matching_rate_limit_error(self):
        policy = {"RateLimitErrorAllowedFails": 3}
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 3

    def test_matching_internal_server_error(self):
        policy = {"InternalServerErrorAllowedFails": 5}
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 5

    def test_matching_service_unavailable_error(self):
        policy = {"ServiceUnavailableErrorAllowedFails": 4}
        exc = litellm.ServiceUnavailableError("503", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 4

    def test_matching_bad_gateway_error(self):
        policy = {"BadGatewayErrorAllowedFails": 2}
        exc = litellm.BadGatewayError("502", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 2

    def test_matching_not_found_error(self):
        policy = {"NotFoundErrorAllowedFails": 1}
        exc = litellm.NotFoundError("404", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 1

    def test_unmatched_exception_returns_none(self):
        policy = {"RateLimitErrorAllowedFails": 3}
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) is None

    def test_field_absent_from_policy_returns_none(self):
        policy: dict[str, int] = {}
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) is None

    def test_content_policy_violation_not_shadowed_by_bad_request_error(self):
        """ContentPolicyViolationError subclasses BadRequestError, so if
        BadRequestError were checked first, this would incorrectly resolve to
        BadRequestErrorAllowedFails (10) instead of
        ContentPolicyViolationErrorAllowedFails (2)."""
        policy = {"BadRequestErrorAllowedFails": 10, "ContentPolicyViolationErrorAllowedFails": 2}
        exc = litellm.ContentPolicyViolationError("flagged content", "openai", "gpt-4")
        assert _resolve_allowed_fails_from_policy(policy, exc) == 2


class TestShouldCooldownBasedOnDeploymentPolicy:
    def _make_router(self, model_info: dict | None = None) -> MagicMock:
        return _ctx_double(deployment_dict=model_info)

    def test_policy_match_uses_exception_type_as_cache_key_suffix(self):
        policy = {"RateLimitErrorAllowedFails": 0}
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            result = _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, policy, None, is_single_deployment_model_group=False
            )

        assert result is True
        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["allowed_fails_override"] == 0
        assert call_kwargs["cache_key_suffix"] == "RateLimitError"

    def test_no_policy_match_uses_dep_allowed_fails_and_generic_suffix(self):
        policy: dict[str, int] = {}
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = False
            result = _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, policy, dep_allowed_fails=3, is_single_deployment_model_group=False
            )

        assert result is False
        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["allowed_fails_override"] == 3
        assert call_kwargs["cache_key_suffix"] == "generic"

    def test_dep_allowed_fails_on_single_deployment_group_does_not_cooldown(self):
        """A generic, deployment-wide allowed_fails predates the per-exception-type
        policy and is a less deliberate opt-in, so on a single-deployment model group
        it must not silently disable the "avoid cooldowns on single deployment model
        groups" safety net."""
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            result = _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, dep_allowed_fails=3, is_single_deployment_model_group=True
            )

        assert result is False
        mock_sc.assert_not_called()

    def test_named_policy_on_single_deployment_group_still_cools_down(self):
        """Unlike a generic allowed_fails, an explicit per-exception-type policy entry
        is a deliberate opt-in and must still apply on a single-deployment group."""
        policy = {"RateLimitErrorAllowedFails": 0}
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            result = _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, policy, None, is_single_deployment_model_group=True
            )

        assert result is True
        mock_sc.assert_called_once()

    def test_no_policy_and_no_dep_allowed_fails_defers_to_router_level(self):
        """When neither a deployment policy nor a deployment-wide allowed_fails covers
        this exception, defer to router-level behavior instead of forcing an
        immediate cooldown (allowed_fails_override=0 would trip on the first failure
        of any exception type the deployment's config doesn't mention)."""
        exc = litellm.InternalServerError("500", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["allowed_fails_override"] is None
        assert call_kwargs["cache_key_suffix"] is None

    def test_partial_policy_without_dep_allowed_fails_defers_for_uncovered_exception(self):
        """A deployment that only sets RateLimitErrorAllowedFails must not force a
        zero-fail threshold on an unrelated TimeoutError; it should defer to
        router-level behavior for exception types its policy doesn't mention."""
        policy = {"RateLimitErrorAllowedFails": 0}
        exc = litellm.Timeout("timed out", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = False
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, policy, dep_allowed_fails=None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["allowed_fails_override"] is None
        assert call_kwargs["cache_key_suffix"] is None

    def test_cooldown_time_from_model_info_passed_through(self):
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {}, "model_info": {"cooldown_time": 120.0}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["cooldown_time_override"] == 120.0

    def test_cooldown_time_from_litellm_params_used_as_fallback(self):
        """cooldown_time has pre-existing litellm_params support on the primary
        failure path, so it must still be honored here when model_info doesn't
        set it."""
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {"cooldown_time": 120.0}, "model_info": {}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["cooldown_time_override"] == 120.0

    def test_cooldown_time_from_model_info_takes_priority_over_litellm_params(self):
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router({"litellm_params": {"cooldown_time": 120.0}, "model_info": {"cooldown_time": 15.0}})

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = True
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["cooldown_time_override"] == 15.0

    def test_model_info_none_passes_none_cooldown_time(self):
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        router = self._make_router(None)

        with patch("litellm.router_utils.cooldown_handlers.should_cooldown_based_on_allowed_fails_policy") as mock_sc:
            mock_sc.return_value = False
            _should_cooldown_based_on_deployment_policy(
                router, "dep-1", exc, None, None, is_single_deployment_model_group=False
            )

        call_kwargs = mock_sc.call_args[1]
        assert call_kwargs["cooldown_time_override"] is None


class TestShouldCooldownBasedOnAllowedFailsPolicy:
    def _make_router(self, cooldown_time: float = 60.0, store: RouterCooldowns | None = None) -> MagicMock:
        ctx: Final = _ctx_double(cooldown_time=cooldown_time, allowed_fails=0)
        ctx.health.return_value.cooldowns = CooldownCache(store or RouterCooldownStore(connect(None).router_cooldowns()), cooldown_time)
        return ctx

    def test_cooldown_time_override_zero_is_not_falsy(self):
        store: Final = MagicMock(spec=RouterCooldowns)
        store.increment_allowed_fails.return_value = 1
        ctx: Final = self._make_router(cooldown_time=60.0, store=store)
        exc: Final = litellm.RateLimitError("429", "openai", "gpt-4")
        assert not should_cooldown_based_on_allowed_fails_policy(
            ctx=ctx, deployment="dep-1", original_exception=exc, allowed_fails_override=5, cooldown_time_override=0.0
        )
        store.increment_allowed_fails.assert_called_once_with("dep-1", None, 0.0)

    def test_fail_counter_is_shared_across_router_instances(self):
        shared: Final = RouterCooldownStore(connect(None).router_cooldowns())
        workers: Final = tuple(self._make_router(store=shared) for _ in range(2))
        exc: Final = litellm.AuthenticationError("401", "openai", "gpt-4")
        results: Final = [
            should_cooldown_based_on_allowed_fails_policy(
                ctx=workers[i % 2], deployment="dep-1", original_exception=exc, allowed_fails_override=5
            )
            for i in range(6)
        ]
        assert results == [False, False, False, False, False, True]

    def test_fleet_wide_count_from_the_store_decides_cooldown(self):
        store: Final = MagicMock(spec=RouterCooldowns)
        store.increment_allowed_fails.return_value = 6
        ctx: Final = self._make_router(store=store)
        exc: Final = litellm.AuthenticationError("401", "openai", "gpt-4")
        assert should_cooldown_based_on_allowed_fails_policy(
            ctx=ctx, deployment="dep-1", original_exception=exc, allowed_fails_override=5
        )
        store.increment_allowed_fails.assert_called_once_with("dep-1", None, 60.0)


class TestRoutingGroupCooldownAlternatives:
    def _router(self, routing_groups=None):
        from litellm import Router

        return Router(
            model_list=[
                {
                    "model_name": "solo-member",
                    "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-test"},
                    "model_info": {"id": "cg-deploy-1"},
                },
                {
                    "model_name": "other-member",
                    "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test"},
                    "model_info": {"id": "cg-deploy-2"},
                },
            ],
            routing_groups=routing_groups,
        )

    def test_group_call_429_cools_down_member_with_alternatives(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(
            routing_groups=[
                {
                    "group_name": "grouped",
                    "models": ["solo-member", "other-member"],
                    "routing_strategy": "simple-shuffle",
                }
            ]
        )
        assert (
            _should_cooldown_deployment(
                ctx=RoutingContext(router),
                deployment="cg-deploy-1",
                exception_status=429,
                original_exception=Exception("rate limited"),
                requested_model_group="grouped",
            )
            is True
        )

    def test_direct_member_429_keeps_single_deployment_exemption(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(
            routing_groups=[
                {
                    "group_name": "grouped",
                    "models": ["solo-member", "other-member"],
                    "routing_strategy": "simple-shuffle",
                }
            ]
        )
        assert (
            _should_cooldown_deployment(
                ctx=RoutingContext(router),
                deployment="cg-deploy-1",
                exception_status=429,
                original_exception=Exception("rate limited"),
                requested_model_group="solo-member",
            )
            is False
        )

    def test_429_without_request_context_keeps_exemption(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(routing_groups=None)
        assert (
            _should_cooldown_deployment(
                ctx=RoutingContext(router),
                deployment="cg-deploy-1",
                exception_status=429,
                original_exception=Exception("rate limited"),
            )
            is False
        )


class TestTeamModelCooldownAlternatives:
    def _router(self, team_deployments: int, blocked_ids: frozenset[str] = frozenset()) -> litellm.Router:
        return litellm.Router(
            model_list=[
                {
                    "model_name": f"model_name_team-1_{i}",
                    "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test"},
                    "model_info": {
                        "id": f"team-deploy-{i}",
                        "team_id": "team-1",
                        "team_public_model_name": "team-gpt-4o-mini",
                        "blocked": f"team-deploy-{i}" in blocked_ids,
                    },
                }
                for i in range(team_deployments)
            ]
        )

    def test_429_on_team_deployment_with_sibling_cools_down(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(team_deployments=2)
        assert (
            _should_cooldown_deployment(
                ctx=RoutingContext(router),
                deployment="team-deploy-0",
                exception_status=429,
                original_exception=Exception("rate limited"),
                requested_model_group="team-gpt-4o-mini",
            )
            is True
        )

    def test_429_on_only_team_deployment_keeps_single_deployment_exemption(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(team_deployments=1)
        assert (
            _should_cooldown_deployment(
                ctx=RoutingContext(router),
                deployment="team-deploy-0",
                exception_status=429,
                original_exception=Exception("rate limited"),
                requested_model_group="team-gpt-4o-mini",
            )
            is False
        )

    def test_429_with_only_a_blocked_sibling_keeps_single_deployment_exemption(self):
        from litellm.router_utils.cooldown_handlers import _should_cooldown_deployment

        router = self._router(team_deployments=2, blocked_ids=frozenset({"team-deploy-1"}))
        assert (
            _should_cooldown_deployment(
                ctx=RoutingContext(router),
                deployment="team-deploy-0",
                exception_status=429,
                original_exception=Exception("rate limited"),
                requested_model_group="team-gpt-4o-mini",
            )
            is False
        )


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
def setup_and_teardown():
    """
    This fixture reloads litellm before every function. To speed up testing by removing callbacks being chained.
    """
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    loop = asyncio.get_event_loop_policy().new_event_loop()
    asyncio.set_event_loop(loop)
    yield
    loop.close()
    asyncio.set_event_loop(None)


def _make_router(model_list: list, **kwargs) -> Router:
    return Router(model_list=model_list, **kwargs)


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestDeploymentLevelAllowedFails:
    def test_deployment_level_allowed_fails_overrides_router_level(self):
        """
        A deployment with model_info.allowed_fails=0 must enter cooldown after 1
        failure even when the router-level allowed_fails=10.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {
                        "id": "primary",
                        "allowed_fails": 0,
                    },
                },
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {"id": "secondary"},
                },
            ],
            allowed_fails=10,
        )

        _exception = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        should_cooldown = _should_cooldown_deployment(
            ctx=RoutingContext(router),
            deployment="primary",
            exception_status=429,
            original_exception=_exception,
        )

        assert should_cooldown is True, "Deployment-level allowed_fails=0 should force cooldown after first failure"

    def test_deployment_level_allowed_fails_does_not_affect_other_deployments(self):
        """
        A deployment without model_info.allowed_fails must still use the router-level
        allowed_fails and not be pulled into cooldown prematurely.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {
                        "id": "primary",
                        "allowed_fails": 0,
                    },
                },
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {"id": "secondary"},
                },
            ],
            allowed_fails=10,
        )

        _exception = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        should_cooldown = _should_cooldown_deployment(
            ctx=RoutingContext(router),
            deployment="secondary",
            exception_status=429,
            original_exception=_exception,
        )

        assert should_cooldown is False, (
            "secondary has no deployment-level policy; with allowed_fails=10 it should not cool down on first failure"
        )


def _gpt_4_group_with_a_sibling() -> Sequence[Mapping[str, object]]:
    return (
        {"model_name": "gpt-4", "litellm_params": {"model": "openai/gpt-4"}, "model_info": {"id": "primary"}},
        {"model_name": "gpt-4", "litellm_params": {"model": "openai/gpt-4"}, "model_info": {"id": "secondary"}},
    )


def _primary_cooldown_decisions_on_repeated_503s(router: Router) -> tuple[bool, ...]:
    exception: Final = litellm.ServiceUnavailableError("down", "openai", "gpt-4")
    return tuple(
        _should_cooldown_deployment(
            ctx=RoutingContext(router),
            deployment="primary",
            exception_status=503,
            original_exception=exception,
        )
        for _ in range(litellm.allowed_fails + 1)
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestRouterLevelAllowedFailsEqualToDefault:
    def test_allowed_fails_equal_to_the_default_cools_down_after_that_many_fails(self):
        router: Final = _make_router(
            model_list=list(_gpt_4_group_with_a_sibling()), allowed_fails=litellm.allowed_fails
        )

        assert _primary_cooldown_decisions_on_repeated_503s(router) == (False,) * litellm.allowed_fails + (True,)

    def test_unset_allowed_fails_keeps_the_rate_based_default(self):
        router: Final = _make_router(model_list=list(_gpt_4_group_with_a_sibling()))

        assert _primary_cooldown_decisions_on_repeated_503s(router) == (False,) * (litellm.allowed_fails + 1)

    def test_default_allowed_fails_saved_through_update_settings_keeps_the_rate_based_default(self):
        router: Final = _make_router(model_list=list(_gpt_4_group_with_a_sibling()))
        router.update_settings(allowed_fails=litellm.allowed_fails)

        assert _primary_cooldown_decisions_on_repeated_503s(router) == (False,) * (litellm.allowed_fails + 1)


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestDeploymentLevelAllowedFailsPolicyByExceptionType:
    def test_rate_limit_error_triggers_cooldown_with_zero_threshold(self):
        """
        RateLimitErrorAllowedFails=0 must trigger cooldown after 1 RateLimitError
        even when allowed_fails=5 for other exception types.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {
                        "id": "primary",
                        "allowed_fails_policy": {
                            "RateLimitErrorAllowedFails": 0,
                            "InternalServerErrorAllowedFails": 5,
                        },
                    },
                },
            ],
            allowed_fails=10,
        )

        rate_limit_exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        should_cooldown = _should_cooldown_deployment(
            ctx=RoutingContext(router),
            deployment="primary",
            exception_status=429,
            original_exception=rate_limit_exc,
        )

        assert should_cooldown is True, "RateLimitErrorAllowedFails=0 must trigger cooldown on first rate limit error"

    def test_internal_server_error_respects_per_exception_threshold(self):
        """
        InternalServerErrorAllowedFails=5 must allow 5 InternalServerErrors before cooldown.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {
                        "id": "primary",
                        "allowed_fails_policy": {
                            "RateLimitErrorAllowedFails": 0,
                            "InternalServerErrorAllowedFails": 5,
                        },
                    },
                },
            ],
            allowed_fails=10,
        )

        ise = litellm.InternalServerError("Internal error", "openai", "gpt-4")

        for _ in range(5):
            should_cooldown = _should_cooldown_deployment(
                ctx=RoutingContext(router),
                deployment="primary",
                exception_status=500,
                original_exception=ise,
            )
            assert should_cooldown is False, "Should not cooldown within the allowed_fails threshold"

        should_cooldown = _should_cooldown_deployment(
            ctx=RoutingContext(router),
            deployment="primary",
            exception_status=500,
            original_exception=ise,
        )
        assert should_cooldown is True, "Should cooldown after exceeding InternalServerErrorAllowedFails=5"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestExceptionTypeCountersTrackedIndependently:
    def test_cache_key_suffix_separates_exception_type_counters(self):
        """
        When cache_key_suffix is provided, fail counters for different exception types
        must be independent; RateLimitError fails must not bleed into generic counters.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {"id": "primary"},
                },
            ],
            allowed_fails=10,
        )

        rate_limit_exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        ise = litellm.InternalServerError("Internal error", "openai", "gpt-4")

        assert [
            should_cooldown_based_on_allowed_fails_policy(
                ctx=RoutingContext(router),
                deployment="primary",
                original_exception=rate_limit_exc,
                allowed_fails_override=3,
                cache_key_suffix="RateLimitError",
            )
            for _ in range(3)
        ] == [False, False, False]
        assert not should_cooldown_based_on_allowed_fails_policy(
            ctx=RoutingContext(router),
            deployment="primary",
            original_exception=ise,
            allowed_fails_override=1,
            cache_key_suffix="generic",
        )
        assert not should_cooldown_based_on_allowed_fails_policy(
            ctx=RoutingContext(router),
            deployment="primary",
            original_exception=rate_limit_exc,
            allowed_fails_override=4,
            cache_key_suffix="RateLimitError",
        )
        assert should_cooldown_based_on_allowed_fails_policy(
            ctx=RoutingContext(router),
            deployment="primary",
            original_exception=ise,
            allowed_fails_override=1,
            cache_key_suffix="generic",
        )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestCooldownCacheTTLCorrection:
    @pytest.mark.parametrize(("age", "active"), ((120.0, False), (0.0, True)))
    @pytest.mark.parametrize("asynchronous", (False, True))
    @pytest.mark.asyncio
    async def test_only_unexpired_cooldowns_are_returned(self, age: float, active: bool, asynchronous: bool):
        store: Final = RouterCooldownStore(connect(None).router_cooldowns())
        cc: Final = CooldownCache(store, default_cooldown_time=60.0)
        value: Final = CooldownCacheValue(
            exception_received="Rate limit", status_code="429", timestamp=time.time() - age, cooldown_time=60.0
        )
        store.put("deployment", value, 600)
        result: Final = (
            await cc.async_get_active_cooldowns(("deployment",), None)
            if asynchronous
            else cc.get_active_cooldowns(("deployment",), None)
        )
        assert result == ([("deployment", value)] if active else [])




@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestSingleDeploymentModelGroupProtection:
    def test_generic_allowed_fails_does_not_bypass_single_deployment_protection(self):
        """
        Setting only a generic model_info.allowed_fails on a single-deployment model
        group must not disable the "avoid cooldowns on single deployment model groups"
        safety net; before this feature existed the field had no effect at all here,
        so a plain 500 error must behave the same as the no-policy control.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {"id": "solo", "allowed_fails": 1},
                },
            ],
        )

        exc = Exception("Internal error")
        for _ in range(2):
            should_cooldown = _should_cooldown_deployment(
                ctx=RoutingContext(router),
                deployment="solo",
                exception_status=500,
                original_exception=exc,
            )
            assert should_cooldown is False, (
                "single-deployment model group must stay protected from a generic allowed_fails override"
            )

    def test_named_exception_policy_still_overrides_single_deployment_protection(self):
        """
        Unlike a generic allowed_fails, an explicit per-exception-type allowed_fails_policy
        entry is a deliberate, unambiguous opt-in and must still apply even on a
        single-deployment model group.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {
                        "id": "solo",
                        "allowed_fails_policy": {"RateLimitErrorAllowedFails": 0},
                    },
                },
            ],
        )

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        should_cooldown = _should_cooldown_deployment(
            ctx=RoutingContext(router),
            deployment="solo",
            exception_status=429,
            original_exception=exc,
        )
        assert should_cooldown is True, "explicit per-exception-type policy must still cool down a solo deployment"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestShouldCooldownBasedOnAllowedFailsPolicyFalsyZero:
    def test_router_level_policy_of_zero_is_not_swallowed_by_allowed_fails(self):
        """
        Router.get_allowed_fails_from_policy returning 0 (a legitimate "cooldown after
        the very first failure" policy) must not be treated as falsy and replaced by
        router.allowed_fails.
        """
        router = _make_router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {"model": "openai/gpt-4"},
                    "model_info": {"id": "primary"},
                },
            ],
            allowed_fails=10,
            allowed_fails_policy=AllowedFailsPolicy(RateLimitErrorAllowedFails=0),
        )

        exc = litellm.RateLimitError("Rate limit", "openai", "gpt-4")
        should_cooldown = should_cooldown_based_on_allowed_fails_policy(
            ctx=RoutingContext(router),
            deployment="primary",
            original_exception=exc,
        )
        assert should_cooldown is True, "RateLimitErrorAllowedFails=0 must cool down after the first failure"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestResolveAllowedFailsFromPolicyFallsThrough:
    def test_none_value_on_first_match_falls_through_to_next_type(self):
        """
        ContentPolicyViolationError is also a BadRequestError; if the policy names
        ContentPolicyViolationError but leaves its value unset (None) while setting
        BadRequestErrorAllowedFails, resolution must fall through to the
        BadRequestError entry rather than stopping at the first isinstance match.
        """
        policy = {
            "ContentPolicyViolationErrorAllowedFails": None,
            "BadRequestErrorAllowedFails": 3,
        }
        exc = litellm.ContentPolicyViolationError("flagged", "openai", "gpt-4")
        result = _resolve_allowed_fails_from_policy(policy=policy, exception=exc)
        assert result == 3, "must fall through to BadRequestErrorAllowedFails when the more specific field is unset"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestCallerScopedOAuthAuthFailureCooldown:
    @staticmethod
    def _router(
        model_id: str,
        litellm_params: dict[str, object],
        allowed_fails_policy: dict[str, int] | None = None,
    ) -> Router:
        return _make_router(
            model_list=[
                {
                    "model_name": "copilot",
                    "litellm_params": {
                        "model": "microsoft_365_copilot/chat",
                        **litellm_params,
                    },
                    "model_info": {
                        "id": model_id,
                        **({"allowed_fails_policy": allowed_fails_policy} if allowed_fails_policy is not None else {}),
                    },
                }
            ]
        )

    @staticmethod
    def _auth_exception(status: int) -> Exception:
        if status == 401:
            return litellm.AuthenticationError("caller assertion rejected", "microsoft_365_copilot", "copilot")
        return litellm.PermissionDeniedError(
            "caller assertion rejected",
            "microsoft_365_copilot",
            "copilot",
            response=httpx.Response(
                status_code=403,
                request=httpx.Request("GET", "https://litellm.ai"),
            ),
        )

    @staticmethod
    def _callback(router: Router, model_id: str, exception: Exception) -> bool:
        return router.deployment_callback_on_failure(
            kwargs={
                "exception": exception,
                "litellm_params": {"model_info": {"id": model_id}},
            },
            completion_response=None,
            start_time=0,
            end_time=1,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", (401, 403))
    async def test_inline_oauth_caller_auth_failure_does_not_cooldown(self, status: int) -> None:
        model_id: Final = "inline-oauth"
        router: Final = self._router(
            model_id,
            {
                "token_exchange_endpoint": "https://identity.example.com/token",
                "client_id": "copilot-client",
                "client_secret": "copilot-secret",
            },
        )

        result: Final = self._callback(router, model_id, self._auth_exception(status))

        assert result is False
        assert get_deployment_failures_for_current_minute(RoutingContext(router), model_id) == 0
        assert get_cooldown_deployments(RoutingContext(router), parent_otel_span=None) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", (401, 403))
    async def test_named_oauth_credential_caller_auth_failure_does_not_cooldown(
        self,
        status: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        model_id: Final = "named-oauth"
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="copilot-oauth",
                    credential_values={
                        "token_exchange_endpoint": "https://identity.example.com/token",
                        "client_id": "copilot-client",
                        "client_secret": "copilot-secret",
                    },
                    credential_info={"custom_llm_provider": "microsoft_365_copilot"},
                )
            ],
        )
        router: Final = self._router(model_id, {"litellm_credential_name": "copilot-oauth"})

        result: Final = self._callback(router, model_id, self._auth_exception(status))

        assert result is False
        assert get_deployment_failures_for_current_minute(RoutingContext(router), model_id) == 0
        assert get_cooldown_deployments(RoutingContext(router), parent_otel_span=None) == []

    @pytest.mark.asyncio
    async def test_api_key_deployment_still_cools_down_on_401(self) -> None:
        model_id: Final = "api-key-only"
        router: Final = self._router(model_id, {"api_key": "sk-test"})

        self._callback(
            router,
            model_id,
            litellm.AuthenticationError("upstream rejected the API key", "openai", "gpt-4o-mini"),
        )

        assert get_deployment_failures_for_current_minute(RoutingContext(router), model_id) == 1
        assert get_cooldown_deployments(RoutingContext(router), parent_otel_span=None) == [model_id]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", (429, 500))
    async def test_oauth_deployment_still_cools_down_on_provider_failures(self, status: int) -> None:
        model_id: Final = f"oauth-provider-{status}"
        router: Final = self._router(
            model_id,
            {
                "token_exchange_endpoint": "https://identity.example.com/token",
                "client_id": "copilot-client",
                "client_secret": "copilot-secret",
            },
            allowed_fails_policy={
                "RateLimitErrorAllowedFails": 0,
                "InternalServerErrorAllowedFails": 0,
            },
        )
        exception: Final[Exception] = (
            litellm.RateLimitError("rate limited", "microsoft_365_copilot", "copilot")
            if status == 429
            else litellm.InternalServerError("provider failed", "microsoft_365_copilot", "copilot")
        )

        self._callback(router, model_id, exception)

        assert get_deployment_failures_for_current_minute(RoutingContext(router), model_id) == 1
        assert get_cooldown_deployments(RoutingContext(router), parent_otel_span=None) == [model_id]




@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestPerUserCopilotAuthFailureCooldown:
    @staticmethod
    def _router(
        model_id: str,
        litellm_params: Mapping[str, object],
        allowed_fails_policy: Mapping[str, int] | None = None,
    ) -> Router:
        return _make_router(
            model_list=[
                {
                    "model_name": "copilot",
                    "litellm_params": {
                        "model": "github_copilot/gpt-4o",
                        **litellm_params,
                    },
                    "model_info": {
                        "id": model_id,
                        "allowed_fails_policy": dict(allowed_fails_policy)
                        if allowed_fails_policy is not None
                        else None,
                    },
                }
            ]
        )

    @staticmethod
    def _callback(router: Router, model_id: str, exception: Exception) -> bool:
        return router.deployment_callback_on_failure(
            kwargs={
                "exception": exception,
                "litellm_params": {"model_info": {"id": model_id}},
            },
            completion_response=None,
            start_time=0,
            end_time=1,
        )

    @pytest.mark.asyncio
    async def test_per_user_oauth_caller_auth_failure_does_not_cooldown(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from litellm.constants import GITHUB_COPILOT_AUTH_TYPE_KEY, GITHUB_COPILOT_PER_USER_AUTH_TYPE

        model_id: Final = "per-user-oauth"
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="copilot-per-user",
                    credential_values={GITHUB_COPILOT_AUTH_TYPE_KEY: GITHUB_COPILOT_PER_USER_AUTH_TYPE},
                    credential_info={"custom_llm_provider": "github_copilot"},
                )
            ],
        )
        router: Final = self._router(model_id, {"litellm_credential_name": "copilot-per-user"})
        exception: Final = litellm.CallerCredentialAuthenticationError(
            message="reconnect", llm_provider="github_copilot", model=""
        )
        result: Final = self._callback(router, model_id, exception)
        assert result is False
        assert get_cooldown_deployments(RoutingContext(router), parent_otel_span=None) == []

    @pytest.mark.asyncio
    async def test_shared_mode_copilot_auth_failure_still_cools_down(self) -> None:
        from litellm.llms.github_copilot.authenticator import Authenticator

        model_id: Final = "shared-mode"
        with (
            patch.object(Authenticator, "get_api_key", return_value="shared-copilot-token"),
            patch.object(Authenticator, "get_api_base", return_value="https://api.githubcopilot.com"),
        ):
            router: Final = self._router(model_id, {"api_key": "sk-shared"})
            self._callback(
                router,
                model_id,
                litellm.AuthenticationError("upstream rejected the shared token", "github_copilot", "gpt-4o"),
            )
        assert get_deployment_failures_for_current_minute(RoutingContext(router), model_id) == 1
        assert get_cooldown_deployments(RoutingContext(router), parent_otel_span=None) == [model_id]






@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestNewAllowedFailsPolicyFields:
    def test_service_unavailable_error_matched_by_policy(self):
        """
        ServiceUnavailableError must be matched against ServiceUnavailableErrorAllowedFails.
        """
        policy = {"ServiceUnavailableErrorAllowedFails": 0}
        exc = litellm.ServiceUnavailableError("Service unavailable", "openai", "gpt-4")
        result = _resolve_allowed_fails_from_policy(policy=policy, exception=exc)
        assert result == 0

    def test_bad_gateway_error_matched_by_policy(self):
        """
        BadGatewayError must be matched against BadGatewayErrorAllowedFails.
        """
        policy = {"BadGatewayErrorAllowedFails": 2}
        exc = litellm.BadGatewayError("Bad gateway", "openai", "gpt-4")
        result = _resolve_allowed_fails_from_policy(policy=policy, exception=exc)
        assert result == 2

    def test_not_found_error_matched_by_policy(self):
        """
        NotFoundError must be matched against NotFoundErrorAllowedFails.
        """
        policy = {"NotFoundErrorAllowedFails": 1}
        exc = litellm.NotFoundError("Not found", "openai", "gpt-4")
        result = _resolve_allowed_fails_from_policy(policy=policy, exception=exc)
        assert result == 1

    def test_unknown_exception_type_returns_none(self):
        """
        An exception type not in the policy mapping must return None.
        """
        policy = {"RateLimitErrorAllowedFails": 0}
        exc = ValueError("unexpected error")
        result = _resolve_allowed_fails_from_policy(policy=policy, exception=exc)
        assert result is None

    def test_allowed_fails_policy_model_accepts_new_fields(self):
        """
        AllowedFailsPolicy Pydantic model must accept the three new fields.
        """
        policy = AllowedFailsPolicy(
            ServiceUnavailableErrorAllowedFails=3,
            BadGatewayErrorAllowedFails=2,
            NotFoundErrorAllowedFails=1,
        )
        assert policy.ServiceUnavailableErrorAllowedFails == 3
        assert policy.BadGatewayErrorAllowedFails == 2
        assert policy.NotFoundErrorAllowedFails == 1


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestRouterLevelGetAllowedFailsFromPolicy:
    """Router.get_allowed_fails_from_policy must handle all AllowedFailsPolicy fields."""

    def _make_router(self, **policy_kwargs):
        return Router(
            model_list=[{"model_name": "gpt-4", "litellm_params": {"model": "gpt-4", "api_key": "fake"}}],
            allowed_fails_policy=AllowedFailsPolicy(**policy_kwargs),
        )

    def test_internal_server_error_returned(self):
        router = self._make_router(InternalServerErrorAllowedFails=7)
        exc = litellm.InternalServerError("500 error", "openai", "gpt-4")
        assert router.get_allowed_fails_from_policy(exc) == 7

    def test_service_unavailable_error_returned(self):
        router = self._make_router(ServiceUnavailableErrorAllowedFails=4)
        exc = litellm.ServiceUnavailableError("503 error", "openai", "gpt-4")
        assert router.get_allowed_fails_from_policy(exc) == 4

    def test_bad_gateway_error_returned(self):
        router = self._make_router(BadGatewayErrorAllowedFails=2)
        exc = litellm.BadGatewayError("502 error", "openai", "gpt-4")
        assert router.get_allowed_fails_from_policy(exc) == 2

    def test_not_found_error_returned(self):
        router = self._make_router(NotFoundErrorAllowedFails=1)
        exc = litellm.NotFoundError("404 error", "openai", "gpt-4")
        assert router.get_allowed_fails_from_policy(exc) == 1

    def test_unmatched_exception_returns_none(self):
        router = self._make_router(InternalServerErrorAllowedFails=5)
        exc = litellm.RateLimitError("429", "openai", "gpt-4")
        assert router.get_allowed_fails_from_policy(exc) is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_router_cooldown_event_callback_no_deployment():
    """
    Test the router_cooldown_event_callback function

    Ensures that the router_cooldown_event_callback function does not raise an error when no deployment is found

    In this scenario it should do nothing
    """
    # Routing context whose registry has no such deployment
    ctx = _ctx_double()

    await router_cooldown_event_callback(
        ctx=ctx,
        deployment_id="test-deployment",
        exception_status="429",
        cooldown_time=60.0,
    )

    # Assert that the registry was asked for the deployment
    ctx.registry().deployment.assert_called_once_with("test-deployment")


async def fire_cooldown_event_with_the_router_cooldown_stored(
    router: Router,
    monkeypatch: pytest.MonkeyPatch,
    exception_status: int,
    cooldown_time: float | None,
    stored_length: float,
) -> None:
    """
    Fires dep-1's cooldown event as ``set_cooldown_deployments`` does, with a router cooldown of ``stored_length``
    stored for the event to read, then lifts that cooldown so requests still reach the group's only deployment.
    """
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started)
    store: Final = RoutingContext(router).health().cooldowns.cooldown_store
    stored: Final = CooldownCacheValue(
        exception_received=str(exception_status),
        status_code=str(exception_status),
        timestamp=started,
        cooldown_time=stored_length,
    )
    store.put("dep-1", stored, stored_length)
    await router_cooldown_event_callback(
        ctx=RoutingContext(router),
        deployment_id="dep-1",
        exception_status=exception_status,
        cooldown_time=cooldown_time,
    )
    store.evict_local("dep-1")


async def await_scheduled_success_logging() -> None:
    await asyncio.sleep(0)
    await GLOBAL_LOGGING_WORKER.flush()


class HeldRequest:
    def __init__(self, release: asyncio.Event, request: "asyncio.Task[object]") -> None:
        self.release: Final = release
        self.request: Final = request

    async def answered(self) -> object:
        self.release.set()
        return await self.request


async def send_held_at_the_upstream(
    router: Router,
    route: respx.Route,
    answer: Callable[[], httpx.Response],
    names: Sequence[str],
    request_params: Mapping[str, dict[str, str]],
) -> dict[str, HeldRequest]:
    """
    Sends one prod-chat request per name, with the name as its message, and returns once each reached the upstream,
    which holds it until its ``release`` is set and then answers ``answer()``
    """
    releases: Final = {name: asyncio.Event() for name in names}
    reached: Final = asyncio.Semaphore(0)

    async def hold(request: httpx.Request) -> httpx.Response:
        release: Final = releases[json.loads(request.content)["messages"][0]["content"]]
        reached.release()
        await release.wait()
        return answer()

    route.mock(side_effect=hold)
    requests: Final = {
        name: asyncio.create_task(
            router.acompletion(model="prod-chat", messages=[{"role": "user", "content": name}], **request_params)
        )
        for name in names
    }
    for _ in names:
        await asyncio.wait_for(reached.acquire(), timeout=10)
    return {name: HeldRequest(releases[name], requests[name]) for name in names}


@pytest.mark.parametrize(
    "endpoint_params",
    [
        pytest.param({}, id="provider_default_endpoint"),
        pytest.param({"api_base": "https://upstream.example/v1/"}, id="api_base_with_trailing_slash"),
    ],
)
@pytest.mark.parametrize(
    "request_params",
    [
        pytest.param({}, id="plain_request"),
        pytest.param(
            {"litellm_metadata": {"user_api_key_hash": "hashed-key"}},
            id="guardrail_planted_litellm_metadata_without_model_info",
        ),
    ],
)
@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_deployment_state_returns_to_healthy_after_cooldown_when_group_name_differs_from_model(
    endpoint_params: dict[str, str],
    request_params: dict[str, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_state_values: Callable[[str], list[float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake", **endpoint_params},
                "model_info": {"id": "dep-1"},
            }
        ]
    )

    route: Final = respx_mock.post(url__regex=r".*/chat/completions$").mock(
        return_value=httpx.Response(200, json=CHAT_COMPLETION)
    )

    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}], **request_params)
    await await_scheduled_success_logging()
    assert deployment_state_values("dep-1") == [0.0]
    in_flight: Final = await send_held_at_the_upstream(
        router, route, lambda: httpx.Response(200, json=CHAT_COMPLETION), ("inside", "after"), request_params
    )

    await fire_cooldown_event_with_the_router_cooldown_stored(
        router, monkeypatch, exception_status=404, cooldown_time=5.0, stored_length=5.0
    )
    assert deployment_state_values("dep-1") == [0.0, 2.0]

    clock.now = 4.9
    await in_flight["inside"].answered()
    await await_scheduled_success_logging()
    during_cooldown: Final = deployment_state_values("dep-1")
    clock.now = 5.0
    await in_flight["after"].answered()
    await await_scheduled_success_logging()
    after_the_request_sent_before_the_report: Final = deployment_state_values("dep-1")
    route.mock(return_value=httpx.Response(200, json=CHAT_COMPLETION))
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}], **request_params)
    await await_scheduled_success_logging()

    assert during_cooldown == [0.0, 2.0]
    assert after_the_request_sent_before_the_report == [0.0, 2.0]
    assert deployment_state_values("dep-1") == [0.0, 0.0]


@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_deployment_state_returns_to_healthy_on_a_success_inside_the_cooldown_under_health_check_routing(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_state_values: Callable[[str], list[float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ],
        enable_health_check_routing=True,
        allowed_fails_policy=AllowedFailsPolicy(InternalServerErrorAllowedFails=0),
    )
    respx_mock.post(url__regex=r".*/chat/completions$").mock(return_value=httpx.Response(200, json=CHAT_COMPLETION))
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started)
    RoutingContext(router).health().cooldowns.cooldown_store.put(
        "dep-1",
        CooldownCacheValue(exception_received="cooled down", status_code="500", timestamp=started, cooldown_time=60.0),
        60.0,
    )
    await router_cooldown_event_callback(
        ctx=RoutingContext(router), deployment_id="dep-1", exception_status=500, cooldown_time=60.0
    )
    cooled_down: Final = deployment_state_values("dep-1")
    clock.now = 1.0

    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()

    assert cooled_down == [0.0, 2.0]
    assert deployment_state_values("dep-1") == [0.0, 0.0]


@pytest.mark.parametrize(
    "model_params",
    [
        pytest.param({"model": "openai/gpt-5.4-mini"}, id="provider_prefix"),
        pytest.param({"model": "private-model", "custom_llm_provider": "openai"}, id="explicit_provider"),
    ],
)
@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry")
@pytest.mark.asyncio
async def test_cooldown_without_request_history_labels_the_state_with_the_model_group_and_provider(
    model_params: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    deployment_state_samples: Callable[[str], list[Sample]],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"api_key": "fake", "api_base": "https://upstream.example/v1", **model_params},
                "model_info": {"id": "dep-1"},
            }
        ]
    )

    await router_cooldown_event_callback(
        ctx=RoutingContext(router), deployment_id="dep-1", exception_status=404, cooldown_time=5.0
    )

    labelled: Final = {
        (sample.labels["litellm_model_name"], sample.labels["api_provider"])
        for sample in deployment_state_samples("dep-1")
    }
    assert labelled == {("prod-chat", "openai")}


def succeed_with_a_provider_call_sent_now(prometheus_logger: PrometheusLogger, **series: object) -> None:
    from litellm.integrations.prometheus import _logging_request

    with _logging_request(time.time()):
        prometheus_logger.set_deployment_healthy(**series)


class ManualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_provider_error_reads_one_on_its_request_line_and_leaves_the_group_line_at_two_after_the_cooldown(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_states_by_name: Callable[[str], dict[str, float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ],
        cooldown_time=5.0,
        num_retries=0,
    )
    bad_request: Final = {"error": {"message": "bad request", "type": "invalid_request_error"}}
    route: Final = respx_mock.post(url__regex=r".*/chat/completions$").mock(
        return_value=httpx.Response(200, json=CHAT_COMPLETION)
    )
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()
    in_flight: Final = await send_held_at_the_upstream(
        router, route, lambda: httpx.Response(400, json=bad_request), ("inside", "after"), {}
    )
    await fire_cooldown_event_with_the_router_cooldown_stored(
        router, monkeypatch, exception_status=401, cooldown_time=None, stored_length=5.0
    )

    clock.now = 4.9
    with pytest.raises(litellm.BadRequestError):
        await in_flight["inside"].answered()
    await await_scheduled_success_logging()
    during_cooldown: Final = deployment_states_by_name("dep-1")
    clock.now = 5.0
    with pytest.raises(litellm.BadRequestError):
        await in_flight["after"].answered()
    await await_scheduled_success_logging()

    assert during_cooldown == {"gpt-5.4-mini": 1.0, "prod-chat": 2.0}
    assert deployment_states_by_name("dep-1") == {"gpt-5.4-mini": 1.0, "prod-chat": 2.0}


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry")
@pytest.mark.asyncio
async def test_a_late_cooldown_event_ends_the_deployment_state_cooldown_when_the_router_cooldown_ends(
    monkeypatch: pytest.MonkeyPatch,
    deployment_state_samples: Callable[[str], list[Sample]],
    deployment_state_values: Callable[[str], list[float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + 2.0)
    prometheus_logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [prometheus_logger])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ]
    )
    started_two_seconds_ago: Final = CooldownCacheValue(
        exception_received="401", status_code="401", timestamp=started, cooldown_time=5.0
    )
    RoutingContext(router).health().cooldowns.cooldown_store.put("dep-1", started_two_seconds_ago, 5.0)
    await router_cooldown_event_callback(
        ctx=RoutingContext(router), deployment_id="dep-1", exception_status=401, cooldown_time=5.0
    )
    (marked,) = deployment_state_samples("dep-1")
    success: Final = {
        label: marked.labels[label] for label in ("litellm_model_name", "model_id", "api_base", "api_provider")
    }

    clock.now = 2.9
    succeed_with_a_provider_call_sent_now(prometheus_logger, **success)
    before_the_router_cooldown_ended: Final = deployment_state_values("dep-1")
    clock.now = 3.0
    succeed_with_a_provider_call_sent_now(prometheus_logger, **success)

    assert before_the_router_cooldown_ended == [2.0]
    assert deployment_state_values("dep-1") == [0.0]


ROUTER_COOLDOWN_REPORTS: Final = (
    pytest.param(((0.0, 5.0), (2.0, 5.0)), 7.0, id="written_again_while_it_runs"),
    pytest.param(((0.0, 5.0), (2.0, 10.0)), 12.0, id="written_again_with_a_later_end"),
    pytest.param(((0.0, 10.0), (4.0, 3.0)), 7.0, id="written_again_with_an_earlier_end"),
    pytest.param(((0.0, 10.0), (4.0, 3.0), (7.7, 10.0)), 17.7, id="shorter_then_longer_after_the_shorter_ended"),
)


async def report_router_cooldowns(
    router: Router,
    clock: "ManualClock",
    started: float,
    reports: Sequence[tuple[float, float]],
    deployment_id: str = "dep-1",
) -> None:
    """Stores the deployment's router cooldown and fires its event at each ``(written_at, cooldown_time)``"""
    for written_at, cooldown_time in reports:
        clock.now = written_at
        RoutingContext(router).health().cooldowns.cooldown_store.put(
            deployment_id,
            CooldownCacheValue(
                exception_received="429",
                status_code="429",
                timestamp=started + written_at,
                cooldown_time=cooldown_time,
            ),
            cooldown_time,
        )
        await router_cooldown_event_callback(
            ctx=RoutingContext(router), deployment_id=deployment_id, exception_status=429, cooldown_time=cooldown_time
        )


@pytest.mark.parametrize(("reports", "latest_end"), ROUTER_COOLDOWN_REPORTS)
@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry")
@pytest.mark.asyncio
async def test_a_cooldown_written_again_ends_the_deployment_state_cooldown_at_the_latest_end_the_router_keeps(
    reports: Sequence[tuple[float, float]],
    latest_end: float,
    monkeypatch: pytest.MonkeyPatch,
    deployment_state_samples: Callable[[str], list[Sample]],
    deployment_state_values: Callable[[str], list[float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    prometheus_logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [prometheus_logger])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ]
    )
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, reports)
    (marked,) = deployment_state_samples("dep-1")
    success: Final = {
        label: marked.labels[label] for label in ("litellm_model_name", "model_id", "api_base", "api_provider")
    }

    clock.now = latest_end - 0.1
    succeed_with_a_provider_call_sent_now(prometheus_logger, **success)
    before_the_latest_end: Final = deployment_state_values("dep-1")
    clock.now = latest_end
    succeed_with_a_provider_call_sent_now(prometheus_logger, **success)

    assert before_the_latest_end == [2.0]
    assert deployment_state_values("dep-1") == [0.0]


class FirstReadAnsweredLate:
    """Answers the first cooldown read with the store as it stood when asked, once ``answer`` is set."""

    def __init__(self, cooldowns: CooldownCache) -> None:
        self._read: Final = cooldowns.async_get_active_cooldowns
        self.answer: Final = asyncio.Event()
        self._answered_late = False

    async def __call__(
        self, model_ids: Sequence[str], parent_otel_span: object
    ) -> list[tuple[str, CooldownCacheValue]]:
        as_asked: Final = await self._read(model_ids, parent_otel_span)
        if not self._answered_late:
            self._answered_late = True
            await self.answer.wait()
        return as_asked


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry")
@pytest.mark.asyncio
async def test_a_cooldown_read_answered_after_a_later_cooldown_was_reported_keeps_the_later_end(
    monkeypatch: pytest.MonkeyPatch, deployment_state_values: Callable[[str], list[float]]
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    prometheus_logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [prometheus_logger])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ]
    )
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    cooldowns: Final = RoutingContext(router).health().cooldowns
    first_read: Final = FirstReadAnsweredLate(cooldowns)
    monkeypatch.setattr(cooldowns, "async_get_active_cooldowns", first_read)

    def write_router_cooldown(cooldown_time: float) -> None:
        cooldowns.cooldown_store.put(
            "dep-1",
            CooldownCacheValue(
                exception_received="429",
                status_code="429",
                timestamp=started + clock.now,
                cooldown_time=cooldown_time,
            ),
            cooldown_time,
        )

    write_router_cooldown(5.0)
    earlier: Final = asyncio.create_task(
        router_cooldown_event_callback(
            ctx=RoutingContext(router), deployment_id="dep-1", exception_status=429, cooldown_time=5.0
        )
    )
    await asyncio.sleep(0)
    clock.now = 2.0
    write_router_cooldown(60.0)
    await router_cooldown_event_callback(
        ctx=RoutingContext(router), deployment_id="dep-1", exception_status=429, cooldown_time=60.0
    )
    first_read.answer.set()
    await earlier
    group_line: Final = {
        "litellm_model_name": "prod-chat",
        "model_id": "dep-1",
        "api_base": "",
        "api_provider": "openai",
    }

    clock.now = 5.0
    succeed_with_a_provider_call_sent_now(prometheus_logger, **group_line)
    at_the_earlier_end: Final = deployment_state_values("dep-1")
    clock.now = 62.0
    succeed_with_a_provider_call_sent_now(prometheus_logger, **group_line)

    assert at_the_earlier_end == [2.0]
    assert deployment_state_values("dep-1") == [0.0]


@pytest.mark.parametrize(
    ("reports", "routed_at", "group_line"),
    [
        pytest.param(((0.0, 5.0),), 4.9, 2.0, id="before_the_known_end"),
        pytest.param(((0.0, 10.0), (4.0, 3.0), (7.7, 10.0)), 10.6, 2.0, id="after_an_earlier_end"),
        pytest.param(((0.0, 10.0), (4.0, 3.0), (7.7, 10.0)), 17.7, 0.0, id="after_the_latest_end"),
    ],
)
@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_success_the_router_sends_during_a_cooldown_reported_again_clears_the_group_line_only_after_its_end(
    reports: Sequence[tuple[float, float]],
    routed_at: float,
    group_line: float,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_state_values: Callable[[str], list[float]],
    deployment_states_by_name: Callable[[str], dict[str, float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ]
    )
    respx_mock.post(url__regex=r".*/chat/completions$").mock(return_value=httpx.Response(200, json=CHAT_COMPLETION))
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, reports)
    during_cooldown: Final = deployment_state_values("dep-1")

    clock.now = routed_at
    RoutingContext(router).health().cooldowns.cooldown_store.evict_local("dep-1")
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()

    assert during_cooldown == [0.0, 2.0]
    assert deployment_states_by_name("dep-1") == {"gpt-5.4-mini": 0.0, "prod-chat": group_line}


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry")
@pytest.mark.asyncio
async def test_a_cooldown_event_arriving_after_the_router_cooldown_ended_lets_the_next_success_clear_the_state(
    monkeypatch: pytest.MonkeyPatch,
    deployment_state_samples: Callable[[str], list[Sample]],
    deployment_state_values: Callable[[str], list[float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    prometheus_logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [prometheus_logger])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ]
    )
    await router_cooldown_event_callback(
        ctx=RoutingContext(router), deployment_id="dep-1", exception_status=401, cooldown_time=5.0
    )
    (marked,) = deployment_state_samples("dep-1")
    marked_state: Final = marked.value

    succeed_with_a_provider_call_sent_now(
        prometheus_logger,
        **{label: marked.labels[label] for label in ("litellm_model_name", "model_id", "api_base", "api_provider")},
    )

    assert marked_state == 2.0
    assert deployment_state_values("dep-1") == [0.0]


STORED_RESPONSE: Final = {
    "id": "resp_abc",
    "object": "response",
    "created_at": 1700000000,
    "status": "completed",
    "model": "gpt-5.4-mini",
    "output": [],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}


async def complete_naming_the_deployment_by_id(router: Router) -> object:
    return await router.acompletion(model="dep-1", messages=[{"role": "user", "content": "hi"}])


async def read_back_a_response_the_deployment_stored(router: Router) -> object:
    return await router.aget_responses(
        response_id=ResponsesAPIRequestUtils._build_responses_api_response_id("openai", "dep-1", "resp_abc")
    )


@pytest.mark.parametrize(
    ("request_naming_the_deployment", "upstream_status", "raised", "request_lines"),
    [
        pytest.param(
            complete_naming_the_deployment_by_id,
            200,
            None,
            {"gpt-5.4-mini": 0.0},
            id="chat_naming_the_deployment_id",
        ),
        pytest.param(
            complete_naming_the_deployment_by_id,
            400,
            litellm.BadRequestError,
            {"gpt-5.4-mini": 1.0},
            id="chat_naming_the_deployment_id_refused",
        ),
        pytest.param(
            read_back_a_response_the_deployment_stored,
            200,
            None,
            {"gpt-5.4-mini": 0.0, "openai/gpt-5.4-mini": 0.0},
            id="stored_response_read_back",
        ),
        pytest.param(
            read_back_a_response_the_deployment_stored,
            404,
            litellm.NotFoundError,
            {"gpt-5.4-mini": 0.0, "openai/gpt-5.4-mini": 1.0},
            id="deleted_response_read_back",
        ),
    ],
)
@pytest.mark.parametrize(
    "beside_a_catch_all_deployment",
    [pytest.param(False, id="named_groups_only"), pytest.param(True, id="beside_a_catch_all_deployment")],
)
@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_request_naming_the_deployment_by_id_during_its_cooldown_leaves_the_group_line_at_complete_outage(
    request_naming_the_deployment: Callable[[Router], Awaitable[object]],
    upstream_status: int,
    raised: type[Exception] | None,
    request_lines: Mapping[str, float],
    beside_a_catch_all_deployment: bool,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_states_by_name: Callable[[str], dict[str, float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    catch_all: Final = {
        "model_name": "*",
        "litellm_params": {"model": "openai/*", "api_key": "fake", "api_base": "https://catch-all.example/v1"},
        "model_info": {"id": "dep-catch-all"},
    }
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            },
            *((catch_all,) if beside_a_catch_all_deployment else ()),
        ],
        num_retries=0,
    )
    chat: Final = respx_mock.post(url__regex=r".*/chat/completions$").mock(
        return_value=httpx.Response(200, json=CHAT_COMPLETION)
    )
    stored: Final = respx_mock.get(url__regex=r".*/responses/resp_abc$")
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0),))
    error: Final = {"error": {"message": "refused", "type": "invalid_request_error"}}
    chat.mock(return_value=httpx.Response(upstream_status, json=CHAT_COMPLETION if raised is None else error))
    stored.mock(return_value=httpx.Response(upstream_status, json=STORED_RESPONSE if raised is None else error))

    clock.now = 2.0
    if raised is None:
        await request_naming_the_deployment(router)
    else:
        with pytest.raises(raised):
            await request_naming_the_deployment(router)
    await await_scheduled_success_logging()
    with pytest.raises(litellm.RouterRateLimitError):
        await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])

    assert respx_mock.calls.call_count == 2
    assert deployment_states_by_name("dep-1") == {"prod-chat": 2.0, **request_lines}


class DeploymentHookHoldingOneRequest(CustomLogger):
    """Holds the request whose message is ``held`` after the router picked its deployment, as a model-level guardrail
    awaiting its vendor does, until ``release`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.reached: Final = asyncio.Event()
        self.release: Final = asyncio.Event()

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: object) -> dict[str, object]:
        messages: Final = kwargs.get("messages")
        if isinstance(messages, list) and messages and messages[0] == {"role": "user", "content": "held"}:
            self.reached.set()
            await self.release.wait()
        return kwargs


@pytest.mark.parametrize(
    ("upstream_status", "raised", "request_line"),
    [
        pytest.param(200, None, 0.0, id="answered"),
        pytest.param(400, litellm.BadRequestError, 1.0, id="refused"),
    ],
)
@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_request_picked_before_the_cooldown_and_sent_after_the_report_leaves_the_group_line_at_two(
    upstream_status: int,
    raised: type[Exception] | None,
    request_line: float,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_states_by_name: Callable[[str], dict[str, float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    hook: Final = DeploymentHookHoldingOneRequest()
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger(), hook])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ],
        num_retries=0,
    )
    chat: Final = respx_mock.post(url__regex=r".*/chat/completions$").mock(
        return_value=httpx.Response(200, json=CHAT_COMPLETION)
    )
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()
    held: Final = asyncio.create_task(
        router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "held"}])
    )
    await asyncio.wait_for(hook.reached.wait(), 10)
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0),))
    error: Final = {"error": {"message": "refused", "type": "invalid_request_error"}}
    chat.mock(return_value=httpx.Response(upstream_status, json=CHAT_COMPLETION if raised is None else error))

    clock.now = 2.0
    hook.release.set()
    if raised is None:
        await held
    else:
        with pytest.raises(raised):
            await held
    await await_scheduled_success_logging()
    with pytest.raises(litellm.RouterRateLimitError):
        await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])

    assert chat.call_count == 2
    assert deployment_states_by_name("dep-1") == {"gpt-5.4-mini": request_line, "prod-chat": 2.0}


@pytest.mark.parametrize(
    ("upstream_status", "raised"),
    [pytest.param(200, None, id="answered"), pytest.param(400, litellm.BadRequestError, id="refused")],
)
@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_request_during_the_cooldown_on_the_line_a_label_filter_shares_with_the_group_line_leaves_it_at_two(
    upstream_status: int,
    raised: type[Exception] | None,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_state_samples: Callable[[str], list[Sample]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "prometheus_exclude_labels", ["litellm_model_name", "api_base"])
    hook: Final = DeploymentHookHoldingOneRequest()
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger(), hook])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ],
        num_retries=0,
    )
    chat: Final = respx_mock.post(url__regex=r".*/chat/completions$").mock(
        return_value=httpx.Response(200, json=CHAT_COMPLETION)
    )
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()
    held: Final = asyncio.create_task(
        router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "held"}])
    )
    await asyncio.wait_for(hook.reached.wait(), 10)
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0),))
    error: Final = {"error": {"message": "refused", "type": "invalid_request_error"}}
    chat.mock(return_value=httpx.Response(upstream_status, json=CHAT_COMPLETION if raised is None else error))

    clock.now = 2.0
    hook.release.set()
    if raised is None:
        await held
    else:
        with pytest.raises(raised):
            await held
    await await_scheduled_success_logging()
    with pytest.raises(litellm.RouterRateLimitError):
        await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])

    assert chat.call_count == 2
    assert [(sample.labels, sample.value) for sample in deployment_state_samples("dep-1")] == [
        ({"model_id": "dep-1", "api_provider": "openai"}, 2.0)
    ]


PROD_CHAT_BASE: Final = "https://prod.example/v1"


@pytest.mark.parametrize(
    ("failed_before_the_report", "failed_at", "failed_after_the_report", "group_line"),
    [
        pytest.param((PROD_CHAT_BASE,), 2.0, (), 2.0, id="before_the_report"),
        pytest.param((), 2.0, (PROD_CHAT_BASE, "https://pod-0.example/v1"), 2.0, id="before_the_known_end"),
        pytest.param((), 6.0, (PROD_CHAT_BASE, "https://pod-0.example/v1"), 1.0, id="after_the_known_end"),
    ],
)
@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry")
@pytest.mark.asyncio
async def test_failures_on_the_line_a_label_filter_shares_with_the_group_line_leave_it_at_two_until_the_known_end(
    failed_before_the_report: Sequence[str],
    failed_at: float,
    failed_after_the_report: Sequence[str],
    group_line: float,
    monkeypatch: pytest.MonkeyPatch,
    deployment_state_samples: Callable[[str], list[Sample]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "prometheus_exclude_labels", ["litellm_model_name"])
    prometheus_logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [prometheus_logger])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake", "api_base": PROD_CHAT_BASE},
                "model_info": {"id": "dep-1"},
            }
        ]
    )
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)

    for api_base in failed_before_the_report:
        prometheus_logger.set_deployment_partial_outage(
            litellm_model_name="gpt-5.4-mini", model_id="dep-1", api_base=api_base, api_provider="openai"
        )
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0),))
    clock.now = failed_at
    for api_base in failed_after_the_report:
        prometheus_logger.set_deployment_partial_outage(
            litellm_model_name="gpt-5.4-mini", model_id="dep-1", api_base=api_base, api_provider="openai"
        )

    assert {sample.labels["api_base"]: sample.value for sample in deployment_state_samples("dep-1")} == {
        PROD_CHAT_BASE: group_line,
        **dict.fromkeys(failed_after_the_report[1:], 1.0),
    }


SUSTAINED_OUTAGE_COOLDOWN_SECONDS: Final = 1.0


async def cooldown_event_written(read: Callable[[str], dict[str, float]]) -> None:
    """Returns once dep-1's prod-chat line exists, which the cooldown event the last failure scheduled writes."""
    for _ in range(100):
        if "prod-chat" in read("dep-1"):
            return
        await asyncio.sleep(0.01)


@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_deployment_failing_through_several_cooldowns_holds_its_group_line_at_two_until_a_success(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_states_by_name: Callable[[str], dict[str, float]],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ],
        num_retries=0,
        cooldown_time=SUSTAINED_OUTAGE_COOLDOWN_SECONDS,
        allowed_fails_policy=AllowedFailsPolicy(InternalServerErrorAllowedFails=1),
    )
    upstream_down: Final = {"error": {"message": "upstream down", "type": "server_error"}}
    chat: Final = respx_mock.post(url__regex=r".*/chat/completions$").mock(
        return_value=httpx.Response(500, json=upstream_down)
    )
    group_line_after_each_failure: Final[list[float | None]] = []  # mutable-ok: one reading per failure

    for _cooldown in range(3):
        for cools_down in (False, True):
            with pytest.raises(litellm.InternalServerError):
                await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
            await await_scheduled_success_logging()
            if cools_down:
                await cooldown_event_written(deployment_states_by_name)
            group_line_after_each_failure.append(deployment_states_by_name("dep-1").get("prod-chat"))
        await asyncio.sleep(SUSTAINED_OUTAGE_COOLDOWN_SECONDS + 0.3)
    chat.mock(return_value=httpx.Response(200, json=CHAT_COMPLETION))
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()

    assert chat.call_count == 7
    assert group_line_after_each_failure == [None, *[2.0] * 5]
    assert deployment_states_by_name("dep-1") == {"gpt-5.4-mini": 0.0, "prod-chat": 0.0}


@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_group_line_a_label_filter_shares_between_two_deployments_stays_at_two_until_the_longer_cooldown_ends(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "prometheus_exclude_labels", ["model_id"])
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake", "api_base": PROD_CHAT_BASE},
                "model_info": {"id": model_id},
            }
            for model_id in ("dep-a", "dep-b")
        ],
        num_retries=0,
    )
    respx_mock.post(f"{PROD_CHAT_BASE}/chat/completions").mock(return_value=httpx.Response(200, json=CHAT_COMPLETION))
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, ((0.0, 60.0),), deployment_id="dep-a")
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0),), deployment_id="dep-b")

    clock.now = 5.0
    await router.acompletion(model="dep-b", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()
    after_the_shorter_cooldown: Final = exported_deployment_states()
    clock.now = 60.0
    await router.acompletion(model="dep-a", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()

    assert after_the_shorter_cooldown == {"prod-chat": 2.0, "gpt-5.4-mini": 0.0}
    assert exported_deployment_states() == {"prod-chat": 0.0, "gpt-5.4-mini": 0.0}


@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_deployment_that_recovered_while_another_held_their_shared_line_clears_it_after_both_cooldowns_ended(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "prometheus_exclude_labels", ["model_id"])
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake", "api_base": PROD_CHAT_BASE},
                "model_info": {"id": model_id},
            }
            for model_id in ("dep-a", "dep-b")
        ],
        num_retries=0,
    )
    respx_mock.post(f"{PROD_CHAT_BASE}/chat/completions").mock(return_value=httpx.Response(200, json=CHAT_COMPLETION))
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0),), deployment_id="dep-a")
    await report_router_cooldowns(router, clock, started, ((0.0, 60.0),), deployment_id="dep-b")

    clock.now = 5.0
    await router.acompletion(model="dep-a", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()
    while_the_longer_cooldown_runs: Final = exported_deployment_states()
    clock.now = 60.0
    await router.acompletion(model="dep-a", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()

    assert while_the_longer_cooldown_runs == {"prod-chat": 2.0, "gpt-5.4-mini": 0.0}
    assert exported_deployment_states() == {"prod-chat": 0.0, "gpt-5.4-mini": 0.0}


@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_deployment_moved_to_another_group_and_cooled_down_again_clears_both_group_lines_on_recovery(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_states_by_name: Callable[[str], dict[str, float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])

    def deployment_in(model_name: str) -> DeploymentTypedDict:
        return {
            "model_name": model_name,
            "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
            "model_info": {"id": "dep-1"},
        }

    router: Final = Router(model_list=[deployment_in("prod-chat")], num_retries=0)
    respx_mock.post(url__regex=r".*/chat/completions$").mock(return_value=httpx.Response(200, json=CHAT_COMPLETION))
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0),))
    router.set_model_list([deployment_in("prod-chat-v2")])
    await report_router_cooldowns(router, clock, started, ((6.0, 5.0),))

    clock.now = 11.0
    await router.acompletion(model="dep-1", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()

    assert deployment_states_by_name("dep-1") == {"prod-chat": 0.0, "prod-chat-v2": 0.0, "gpt-5.4-mini": 0.0}


@pytest.mark.parametrize(
    ("failed_at", "group_line"),
    [pytest.param(2.0, 2.0, id="before_the_known_end"), pytest.param(6.0, 1.0, id="after_the_known_end")],
)
@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_provider_error_of_a_group_named_like_its_model_reads_one_once_the_known_end_passed(
    failed_at: float,
    group_line: float,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_state_values: Callable[[str], list[float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-5.4-mini",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake", "api_base": PROD_CHAT_BASE},
                "model_info": {"id": "dep-1"},
            }
        ],
        num_retries=0,
    )
    chat: Final = respx_mock.post(f"{PROD_CHAT_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=CHAT_COMPLETION)
    )
    await router.acompletion(model="gpt-5.4-mini", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0),))
    bad_request: Final = {"error": {"message": "bad request", "type": "invalid_request_error"}}
    chat.mock(return_value=httpx.Response(400, json=bad_request))

    clock.now = failed_at
    RoutingContext(router).health().cooldowns.cooldown_store.evict_local("dep-1")
    with pytest.raises(litellm.BadRequestError):
        await router.acompletion(model="gpt-5.4-mini", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()
    after_the_provider_error: Final = deployment_state_values("dep-1")
    chat.mock(return_value=httpx.Response(200, json=CHAT_COMPLETION))
    clock.now = 6.0
    RoutingContext(router).health().cooldowns.cooldown_store.evict_local("dep-1")
    await router.acompletion(model="gpt-5.4-mini", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()

    assert after_the_provider_error == [group_line]
    assert deployment_state_values("dep-1") == [0.0]


@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_only_a_success_the_provider_answered_to_a_request_sent_after_the_report_clears_the_group_line(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_states_by_name: Callable[[str], dict[str, float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    monkeypatch.setattr(litellm, "cache", Cache())
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ],
        num_retries=0,
    )
    route: Final = respx_mock.post(url__regex=r".*/chat/completions$").mock(
        return_value=httpx.Response(200, json=CHAT_COMPLETION)
    )
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "cached"}], caching=True)
    await await_scheduled_success_logging()
    in_flight: Final = await send_held_at_the_upstream(
        router, route, lambda: httpx.Response(200, json=CHAT_COMPLETION), ("sent_before_the_report",), {}
    )
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0),))

    clock.now = 6.0
    await in_flight["sent_before_the_report"].answered()
    await await_scheduled_success_logging()
    after_the_request_sent_before_the_report: Final = deployment_states_by_name("dep-1")["prod-chat"]
    RoutingContext(router).health().cooldowns.cooldown_store.evict_local("dep-1")
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "cached"}], caching=True)
    await await_scheduled_success_logging()
    after_a_cache_hit: Final = deployment_states_by_name("dep-1")["prod-chat"]
    route.mock(return_value=httpx.Response(200, json=CHAT_COMPLETION))
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "fresh"}])
    await await_scheduled_success_logging()

    assert route.call_count == 3
    assert after_the_request_sent_before_the_report == 2.0
    assert after_a_cache_hit == 2.0
    assert deployment_states_by_name("dep-1") == {"gpt-5.4-mini": 0.0, "prod-chat": 0.0}


@pytest.mark.parametrize("success_after_the_end", ["sent_before_the_report", "cache_hit"])
@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_success_after_the_known_end_on_a_group_named_like_its_model_reads_zero_whenever_it_was_sent(
    success_after_the_end: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_state_values: Callable[[str], list[float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    monkeypatch.setattr(litellm, "cache", Cache())
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-5.4-mini",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake", "api_base": PROD_CHAT_BASE},
                "model_info": {"id": "dep-1"},
            }
        ],
        num_retries=0,
    )
    chat: Final = respx_mock.post(f"{PROD_CHAT_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=CHAT_COMPLETION)
    )
    await router.acompletion(model="gpt-5.4-mini", messages=[{"role": "user", "content": "cached"}], caching=True)
    await await_scheduled_success_logging()
    reached: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def held_at_the_upstream(request: httpx.Request) -> httpx.Response:
        reached.set()
        await release.wait()
        return httpx.Response(200, json=CHAT_COMPLETION)

    chat.mock(side_effect=held_at_the_upstream)
    held: Final = asyncio.create_task(
        router.acompletion(model="gpt-5.4-mini", messages=[{"role": "user", "content": "held"}])
    )
    await asyncio.wait_for(reached.wait(), 10)
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0),))

    clock.now = 6.0
    held_by_the_cooldown: Final = deployment_state_values("dep-1")
    if success_after_the_end == "cache_hit":
        RoutingContext(router).health().cooldowns.cooldown_store.evict_local("dep-1")
        await router.acompletion(model="gpt-5.4-mini", messages=[{"role": "user", "content": "cached"}], caching=True)
    else:
        release.set()
        await held
    await await_scheduled_success_logging()
    after_the_success: Final = deployment_state_values("dep-1")
    release.set()
    await held

    assert chat.call_count == 2
    assert held_by_the_cooldown == [2.0]
    assert after_the_success == [0.0]


def deployment_limit_model_ids(name: str) -> set[str]:
    from prometheus_client import REGISTRY

    families: Final = (family for family in REGISTRY.collect() if family.name == name)
    return {
        sample.labels["model_id"] for sample in itertools.chain.from_iterable(family.samples for family in families)
    }


@pytest.mark.parametrize(
    ("request_params", "limit_model_id"),
    [
        pytest.param({}, "dep-1", id="plain_request"),
        pytest.param(
            {"litellm_metadata": {"user_api_key_hash": "hashed-key"}},
            "None",
            id="guardrail_planted_litellm_metadata_without_model_info",
        ),
    ],
)
@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_the_deployment_limit_metrics_keep_the_model_id_they_read_from_the_request_model_info(
    request_params: dict[str, dict[str, str]],
    limit_model_id: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_state_values: Callable[[str], list[float]],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake", "tpm": 1000, "rpm": 10},
                "model_info": {"id": "dep-1"},
            }
        ],
        num_retries=0,
    )
    respx_mock.post(url__regex=r".*/chat/completions$").mock(return_value=httpx.Response(200, json=CHAT_COMPLETION))

    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}], **request_params)
    await await_scheduled_success_logging()

    assert deployment_limit_model_ids("litellm_deployment_tpm_limit") == {limit_model_id}
    assert deployment_limit_model_ids("litellm_deployment_rpm_limit") == {limit_model_id}
    assert deployment_state_values("dep-1") == [0.0]


def exported_deployment_states() -> dict[str, float]:
    """Every ``litellm_deployment_state`` line by its model name, for a registry exporting no ``model_id``."""
    from prometheus_client import REGISTRY

    families: Final = (family for family in REGISTRY.collect() if family.name == "litellm_deployment_state")
    return {
        sample.labels["litellm_model_name"]: sample.value
        for sample in itertools.chain.from_iterable(family.samples for family in families)
    }


@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_cooldown_written_again_with_a_later_end_in_memory_holds_the_group_line_until_the_later_end(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_states_by_name: Callable[[str], dict[str, float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ],
        num_retries=0,
    )
    respx_mock.post(url__regex=r".*/chat/completions$").mock(return_value=httpx.Response(200, json=CHAT_COMPLETION))
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0), (2.0, 10.0)))

    clock.now = 6.0
    await complete_naming_the_deployment_by_id(router)
    await await_scheduled_success_logging()
    after_the_first_end: Final = deployment_states_by_name("dep-1")
    clock.now = 12.0
    RoutingContext(router).health().cooldowns.cooldown_store.evict_local("dep-1")
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()

    assert after_the_first_end == {"gpt-5.4-mini": 0.0, "prod-chat": 2.0}
    assert deployment_states_by_name("dep-1") == {"gpt-5.4-mini": 0.0, "prod-chat": 0.0}


TEAM_OPENAI_BASE: Final = "https://team-openai.example/v1"
NO_VECTOR_STORE_FILES: Final = {"object": "list", "data": [], "first_id": None, "last_id": None, "has_more": False}


@pytest.mark.parametrize(
    ("upstream_status", "raised", "request_lines"),
    [
        pytest.param(200, None, {"": 0.0}, id="listed"),
        pytest.param(404, litellm.NotFoundError, {"": 1.0}, id="store_not_found"),
    ],
)
@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_team_vector_store_file_list_during_the_team_deployments_cooldown_leaves_the_group_line_at_complete_outage(
    upstream_status: int,
    raised: type[Exception] | None,
    request_lines: Mapping[str, float],
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_states_by_name: Callable[[str], dict[str, float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "internal-team-a-openai",
                "litellm_params": {"model": "openai/*", "api_key": "fake", "api_base": TEAM_OPENAI_BASE},
                "model_info": {"id": "dep-1", "team_id": "team-a", "team_public_model_name": "openai/*"},
            }
        ]
    )
    started: Final = time.time()
    monkeypatch.setattr(cooldown_callbacks, "wall_seconds", lambda: started + clock.now)
    await report_router_cooldowns(router, clock, started, ((0.0, 5.0),))
    error: Final = {"error": {"message": "No vector store found", "type": "invalid_request_error"}}
    files: Final = respx_mock.get(f"{TEAM_OPENAI_BASE}/vector_stores/vs_team/files").mock(
        return_value=httpx.Response(upstream_status, json=NO_VECTOR_STORE_FILES if raised is None else error)
    )
    list_files: Final = {
        "model": None,
        "vector_store_id": "vs_team",
        "custom_llm_provider": "openai",
        "metadata": {"user_api_key_team_id": "team-a"},
    }
    team_member: Final = UserAPIKeyAuth(api_key="team-a-member-key", team_id="team-a")

    clock.now = 2.0
    if raised is None:
        await (await route_request(dict(list_files), router, None, "avector_store_file_list", team_member))
    else:
        with pytest.raises(raised):
            await (await route_request(dict(list_files), router, None, "avector_store_file_list", team_member))
    await await_scheduled_success_logging()

    assert files.call_count == 1
    assert deployment_states_by_name("dep-1") == {"internal-team-a-openai": 2.0, **request_lines}


class PrometheusLoggerOverridingTheStateSettersWithTheirFourLabels(PrometheusLogger):
    def __init__(self) -> None:
        super().__init__()
        self.states_set: list[tuple[str, object]] = []  # mutable-ok: records each override call

    def set_deployment_healthy(
        self, litellm_model_name: object, model_id: object, api_base: object, api_provider: object
    ) -> None:
        self.states_set.append(("healthy", model_id))
        super().set_deployment_healthy(litellm_model_name, model_id, api_base, api_provider)

    def set_deployment_partial_outage(
        self, litellm_model_name: object, model_id: object, api_base: object, api_provider: object
    ) -> None:
        self.states_set.append(("partial_outage", model_id))
        super().set_deployment_partial_outage(litellm_model_name, model_id, api_base, api_provider)


def deployment_counter_value(name: str, model_id: str) -> float:
    from prometheus_client import REGISTRY

    families: Final = (family for family in REGISTRY.collect() if family.name == name)
    samples: Final = itertools.chain.from_iterable(family.samples for family in families)
    return sum(
        sample.value for sample in samples if sample.name == f"{name}_total" and sample.labels["model_id"] == model_id
    )


@pytest.mark.usefixtures(
    "_vcr_outcome_gate", "setup_and_teardown", "isolated_prometheus_registry", "proxy_server_imported"
)
@pytest.mark.asyncio
async def test_a_logger_overriding_the_state_setters_with_their_four_labels_keeps_counting_and_holding_the_group_line(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    deployment_states_by_name: Callable[[str], dict[str, float]],
) -> None:
    clock: Final = ManualClock()
    monkeypatch.setattr(deployment_state_series, "monotonic_seconds", clock)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    prometheus_logger: Final = PrometheusLoggerOverridingTheStateSettersWithTheirFourLabels()
    monkeypatch.setattr(litellm, "callbacks", [prometheus_logger])
    router: Final = Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake"},
                "model_info": {"id": "dep-1"},
            }
        ],
        num_retries=0,
    )
    bad_request: Final = {"error": {"message": "bad request", "type": "invalid_request_error"}}
    respx_mock.post(url__regex=r".*/chat/completions$").mock(
        side_effect=[httpx.Response(400, json=bad_request), httpx.Response(200, json=CHAT_COMPLETION)]
    )
    await fire_cooldown_event_with_the_router_cooldown_stored(
        router, monkeypatch, exception_status=401, cooldown_time=5.0, stored_length=5.0
    )

    clock.now = 1.0
    with pytest.raises(litellm.BadRequestError):
        await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()
    after_the_routed_failure: Final = deployment_states_by_name("dep-1")
    await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await await_scheduled_success_logging()

    assert prometheus_logger.states_set == [("partial_outage", "dep-1"), ("healthy", "dep-1")]
    assert deployment_counter_value("litellm_deployment_failure_responses", "dep-1") == 1.0
    assert deployment_counter_value("litellm_deployment_success_responses", "dep-1") == 1.0
    assert deployment_counter_value("litellm_deployment_total_requests", "dep-1") == 2.0
    assert after_the_routed_failure == {"gpt-5.4-mini": 1.0, "prod-chat": 2.0}
    assert deployment_states_by_name("dep-1") == {"gpt-5.4-mini": 0.0, "prod-chat": 2.0}


@pytest.fixture
def testing_litellm_router():
    return Router(
        model_list=[
            {
                "model_name": "gpt-5-mini",
                "litellm_params": {"model": "gpt-5-mini"},
                "model_id": "test_deployment",
            },
            {
                "model_name": "test_deployment",
                "litellm_params": {"model": "openai/test_deployment"},
                "model_id": "test_deployment_2",
            },
            {
                "model_name": "test_deployment",
                "litellm_params": {"model": "openai/test_deployment-2"},
                "model_id": "test_deployment_3",
            },
        ]
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_run_cooldown_logic(testing_litellm_router):
    testing_litellm_router.disable_cooldowns = True
    # don't run cooldown logic if disable_cooldowns is True
    assert (
        _should_run_cooldown_logic(RoutingContext(testing_litellm_router), "test_deployment", 500, Exception("Test"))
        is False
    )

    # don't cooldown if deployment is None
    testing_litellm_router.disable_cooldowns = False
    assert _should_run_cooldown_logic(RoutingContext(testing_litellm_router), None, 500, Exception("Test")) is False

    # don't cooldown if it's a provider default deployment
    testing_litellm_router.provider_default_deployment_ids = ["test_deployment"]
    assert (
        _should_run_cooldown_logic(RoutingContext(testing_litellm_router), "test_deployment", 500, Exception("Test"))
        is False
    )


@pytest.fixture
def single_deployment_router():
    """A router with one deployment whose model_info.id is the lookup-able
    "dep-1" (unlike `testing_litellm_router`'s top-level "model_id" key, which
    is not absorbed into model_info.id and so never resolves via
    get_model_info/get_model_group)."""
    return Router(
        model_list=[
            {
                "model_name": "gpt-5-mini",
                "litellm_params": {"model": "gpt-5-mini"},
                "model_info": {"id": "dep-1"},
            },
        ]
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_run_cooldown_logic_generic_bad_request_excluded_by_default(
    single_deployment_router,
):
    """A generic BadRequestError/ContentPolicyViolationError (400) is excluded from
    cooldown evaluation by _is_cooldown_required when no allowed_fails_policy is
    configured for that exception type. This is the pre-existing, intentional
    default: a client error is usually not the deployment's fault."""
    exc = litellm.BadRequestError("bad request", "openai", "gpt-5-mini")
    assert _should_run_cooldown_logic(RoutingContext(single_deployment_router), "dep-1", 400, exc) is False


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_run_cooldown_logic_router_level_policy_does_not_override_bad_request_exclusion(
    single_deployment_router,
):
    """A router-level allowed_fails_policy is a pre-existing, router-wide setting that
    predates the per-deployment override feature, so it must keep its existing behavior
    and stay subject to the generic 4XX exclusion. Only an explicit deployment-level
    policy (an unambiguous per-exception opt-in for that one deployment) overrides it;
    see test_should_run_cooldown_logic_explicit_deployment_level_policy_overrides_content_policy_exclusion."""
    exc = litellm.BadRequestError("bad request", "openai", "gpt-5-mini")
    single_deployment_router.allowed_fails_policy = AllowedFailsPolicy(BadRequestErrorAllowedFails=5)
    assert _should_run_cooldown_logic(RoutingContext(single_deployment_router), "dep-1", 400, exc) is False


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_run_cooldown_logic_explicit_deployment_level_policy_overrides_content_policy_exclusion(
    single_deployment_router,
):
    """Same as the router-level case, but for a deployment-level allowed_fails_policy
    entry (this PR's per-deployment feature) targeting ContentPolicyViolationError."""
    exc = litellm.ContentPolicyViolationError("flagged content", "openai", "gpt-5-mini")
    deployment_dict = single_deployment_router.get_model_info(id="dep-1")
    deployment_dict["model_info"]["allowed_fails_policy"] = {"ContentPolicyViolationErrorAllowedFails": 0}
    assert _should_run_cooldown_logic(RoutingContext(single_deployment_router), "dep-1", 400, exc) is True


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestHasExplicitAllowedFailsPolicyForException:
    def test_no_policy_anywhere_returns_false(self, single_deployment_router):
        exc = litellm.BadRequestError("bad request", "openai", "gpt-5-mini")
        assert (
            _has_explicit_allowed_fails_policy_for_exception(RoutingContext(single_deployment_router), "dep-1", exc)
            is False
        )

    def test_router_level_policy_for_matching_exception_returns_false(self, single_deployment_router):
        """Deliberately scoped to deployment-level only: a router-level policy
        predates this feature and must not be treated as an explicit per-exception
        opt-in for cooldown-gate purposes."""
        exc = litellm.RateLimitError("rate limited", "openai", "gpt-5-mini")
        single_deployment_router.allowed_fails_policy = AllowedFailsPolicy(RateLimitErrorAllowedFails=3)
        assert (
            _has_explicit_allowed_fails_policy_for_exception(RoutingContext(single_deployment_router), "dep-1", exc)
            is False
        )

    def test_router_level_policy_for_different_exception_returns_false(self, single_deployment_router):
        exc = litellm.BadRequestError("bad request", "openai", "gpt-5-mini")
        single_deployment_router.allowed_fails_policy = AllowedFailsPolicy(RateLimitErrorAllowedFails=3)
        assert (
            _has_explicit_allowed_fails_policy_for_exception(RoutingContext(single_deployment_router), "dep-1", exc)
            is False
        )

    def test_deployment_level_policy_for_matching_exception_returns_true(self, single_deployment_router):
        exc = litellm.ContentPolicyViolationError("flagged", "openai", "gpt-5-mini")
        deployment_dict = single_deployment_router.get_model_info(id="dep-1")
        deployment_dict["model_info"]["allowed_fails_policy"] = {"ContentPolicyViolationErrorAllowedFails": 0}
        assert (
            _has_explicit_allowed_fails_policy_for_exception(RoutingContext(single_deployment_router), "dep-1", exc)
            is True
        )

    def test_none_deployment_returns_false(self, single_deployment_router):
        exc = litellm.RateLimitError("rate limited", "openai", "gpt-5-mini")
        single_deployment_router.allowed_fails_policy = AllowedFailsPolicy(RateLimitErrorAllowedFails=3)
        assert (
            _has_explicit_allowed_fails_policy_for_exception(RoutingContext(single_deployment_router), None, exc)
            is False
        )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_cooldown_deployment_rate_limit_error(testing_litellm_router):
    """
    Test the _should_cooldown_deployment function when a rate limit error occurs
    """
    # Test 429 error (rate limit) -> always cooldown a deployment returning 429s
    _exception = litellm.exceptions.RateLimitError("Rate limit", "openai", "gpt-5-mini")
    assert (
        _should_cooldown_deployment(RoutingContext(testing_litellm_router), "test_deployment", 429, _exception) is True
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_cooldown_deployment_auth_limit_error(testing_litellm_router):
    """
    Test the _should_cooldown_deployment function when an auth limit error occurs
    """
    # Test 401 error (auth limit) -> always cooldown a deployment returning 401s
    _exception = litellm.exceptions.AuthenticationError("Unauthorized", "openai", "gpt-5-mini")
    assert (
        _should_cooldown_deployment(RoutingContext(testing_litellm_router), "test_deployment", 401, _exception) is True
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize("exception_status", (401, 402))
def test_is_cooldown_required_for_account_errors(testing_litellm_router, exception_status):
    assert (
        _is_cooldown_required(
            ctx=RoutingContext(testing_litellm_router),
            model_id="test_deployment",
            exception_status=exception_status,
        )
        is True
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.parametrize("allowed_fails", (None, 0))
def test_single_deployment_402_does_not_cooldown(
    allowed_fails: int | None,
) -> None:
    assert (
        _should_cooldown_deployment(
            RoutingContext(
                Router(
                    model_list=[
                        {
                            "model_name": "gpt-5-mini",
                            "litellm_params": {"model": "gpt-5-mini"},
                            "model_info": {"id": "dep-1"},
                        },
                    ],
                    allowed_fails=allowed_fails,
                )
            ),
            "dep-1",
            402,
            litellm.PaymentRequiredError(
                message="Insufficient credits",
                model="gpt-5-mini",
                llm_provider="openai",
            ),
        )
        is False
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_single_deployment_402_respects_router_allowed_fails_policy() -> None:
    assert (
        _should_cooldown_deployment(
            RoutingContext(
                Router(
                    model_list=[
                        {
                            "model_name": "gpt-5-mini",
                            "litellm_params": {"model": "gpt-5-mini"},
                            "model_info": {"id": "dep-1"},
                        },
                    ],
                    allowed_fails_policy=AllowedFailsPolicy(BadRequestErrorAllowedFails=0),
                )
            ),
            "dep-1",
            402,
            litellm.PaymentRequiredError(
                message="Insufficient credits",
                model="gpt-5-mini",
                llm_provider="openai",
            ),
        )
        is True
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_single_deployment_402_respects_deployment_allowed_fails_policy() -> None:
    assert (
        _should_cooldown_deployment(
            RoutingContext(
                Router(
                    model_list=[
                        {
                            "model_name": "gpt-5-mini",
                            "litellm_params": {"model": "gpt-5-mini"},
                            "model_info": {
                                "id": "dep-1",
                                "allowed_fails_policy": {"BadRequestErrorAllowedFails": 0},
                            },
                        },
                    ],
                )
            ),
            "dep-1",
            402,
            litellm.PaymentRequiredError(
                message="Insufficient credits",
                model="gpt-5-mini",
                llm_provider="openai",
            ),
        )
        is True
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_multi_deployment_402_cools_down(testing_litellm_router: Router) -> None:
    assert (
        _should_cooldown_deployment(
            RoutingContext(testing_litellm_router),
            "test_deployment",
            402,
            litellm.PaymentRequiredError(
                message="Insufficient credits",
                model="gpt-5-mini",
                llm_provider="openai",
            ),
        )
        is True
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_should_cooldown_deployment(testing_litellm_router):
    """
    Cooldown a deployment if it fails 60% of requests in 1 minute - DEFAULT threshold is 50%
    """
    import logging

    from litellm._logging import verbose_router_logger

    verbose_router_logger.setLevel(logging.DEBUG)

    # Test 429 error (rate limit) -> always cooldown a deployment returning 429s
    _exception = litellm.exceptions.RateLimitError("Rate limit", "openai", "gpt-5-mini")
    assert (
        _should_cooldown_deployment(RoutingContext(testing_litellm_router), "test_deployment", 429, _exception) is True
    )

    available_deployment = testing_litellm_router.get_available_deployment(model="test_deployment")
    print("available_deployment", available_deployment)
    assert available_deployment is not None

    deployment_id = available_deployment["model_info"]["id"]
    print("deployment_id", deployment_id)

    # set current success for deployment to 40
    for _ in range(40):
        increment_deployment_successes_for_current_minute(
            ctx=RoutingContext(testing_litellm_router), deployment_id=deployment_id
        )

    # now we fail 40 requests in a row
    tasks = []
    for _ in range(41):
        tasks.append(
            testing_litellm_router.acompletion(
                model=deployment_id,
                messages=[{"role": "user", "content": "Hello, world!"}],
                max_tokens=100,
                mock_response="litellm.InternalServerError",
            )
        )
    try:
        await asyncio.gather(*tasks)
    except Exception:
        pass

    await asyncio.sleep(1)

    # expect this to fail since it's now 51% of requests are failing
    assert (
        _should_cooldown_deployment(RoutingContext(testing_litellm_router), deployment_id, 500, Exception("Test"))
        is True
    )


async def _send_chat_completion(router: Router, messages: list[object]) -> object:
    return await router.acompletion(model="d1", messages=messages)


async def _send_anthropic_messages(router: Router, messages: list[object]) -> object:
    return await router.aanthropic_messages(model="d1", max_tokens=8, messages=messages)


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "send", [_send_chat_completion, _send_anthropic_messages], ids=["chat_completions", "bridged_anthropic_messages"]
)
async def test_role_less_requests_do_not_count_toward_the_deployments_failure_rate(
    send: Callable[[Router, list[object]], Awaitable[object]],
):
    """A caller's role-less message is not the deployment failing, so it must not push a healthy one into cooldown."""
    litellm_params: Final = {
        "model": "house-model",
        "custom_llm_provider": "openai",
        "api_key": "sk-unused",
        "api_base": "http://127.0.0.1:9",
    }
    router: Final = Router(
        model_list=[
            {"model_name": "house", "litellm_params": litellm_params, "model_info": {"id": "d1"}},
            {"model_name": "house", "litellm_params": litellm_params, "model_info": {"id": "d2"}},
        ]
    )
    for _ in range(6):
        with pytest.raises(litellm.MalformedRequestFieldError):
            await send(router, json.loads('[{"content": "hi"}]'))

    assert _should_cooldown_deployment(router, "d1", 500, Exception("Test")) is False


@pytest.mark.parametrize(
    ("exception", "outside_deployment"),
    [
        (
            litellm.MissingMessageRoleError(
                message="Missing required parameter: 'messages[0].role'.", model="m", llm_provider="openai"
            ),
            True,
        ),
        (
            litellm.MalformedRequestFieldError(
                message="tools: Input should be a valid list", model="m", llm_provider="openai"
            ),
            False,
        ),
    ],
)
def test_only_a_role_less_request_is_a_failure_outside_the_deployment(
    exception: Exception, outside_deployment: bool
) -> None:
    assert is_failure_outside_selected_deployment(exception) is outside_deployment


_IMAGE_USAGE: Final = {"promptTokenCount": 9, "candidatesTokenCount": 7, "totalTokenCount": 16}


@pytest.mark.usefixtures("setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}, id="refusal"),
        pytest.param({"finishReason": "STOP", "content": {"parts": [{"text": "a red dot"}]}}, id="no_image"),
    ],
)
@pytest.mark.parametrize("shares_a_logging_object", [False, True], ids=["sdk", "proxy"])
async def test_image_answers_without_an_image_do_not_count_toward_the_deployments_failure_rate(
    answer: Mapping[str, object], shares_a_logging_object: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {
                    "model": "gemini/gemini-3.1-flash-image",
                    "api_key": "test-key",
                    "api_base": f"https://{group}.invalid/v1",
                },
                "model_info": {"id": group},
            }
            for group in ("primary", "backup")
        ],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=0,
    )

    def request(call_id: str) -> Mapping[str, object]:
        if not shares_a_logging_object:
            return {"model": "primary", "prompt": "a single small red dot"}
        logging_obj, setup = litellm.utils.function_setup(
            original_function="aimage_generation",
            rules_obj=litellm.utils.Rules(),
            start_time=datetime.datetime.now(),
            model="primary",
            prompt="a single small red dot",
            litellm_call_id=call_id,
        )
        return {**setup, "litellm_logging_obj": logging_obj}

    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__startswith="https://").mock(
            return_value=httpx.Response(200, json={"candidates": [answer], "usageMetadata": _IMAGE_USAGE})
        )
        for attempt in range(3):
            with pytest.raises((litellm.ContentPolicyViolationError, litellm.UnprocessableEntityError)):
                await router.aimage_generation(**request(f"answer-without-an-image-{attempt}"))
    await asyncio.sleep(1)

    assert [
        get_deployment_failures_for_current_minute(RoutingContext(router), group) for group in ("primary", "backup")
    ] == [0, 0]


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@pytest.mark.asyncio
async def test_should_cooldown_deployment_allowed_fails_set_on_router():
    """
    Test the _should_cooldown_deployment function when Router.allowed_fails is set
    """
    # Create a Router instance with a test deployment
    router = Router(
        model_list=[
            {
                "model_name": "gpt-5-mini",
                "litellm_params": {"model": "gpt-5-mini"},
                "model_id": "test_deployment",
            },
        ]
    )

    # Set up allowed_fails for the test deployment
    router.allowed_fails = 100

    # should not cooldown when fails are below the allowed limit
    for _ in range(100):
        assert _should_cooldown_deployment(RoutingContext(router), "test_deployment", 500, Exception("Test")) is False

    assert _should_cooldown_deployment(RoutingContext(router), "test_deployment", 500, Exception("Test")) is True


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_increment_deployment_successes_for_current_minute_does_not_write_to_redis(
    testing_litellm_router,
):
    """
    Ensure tracking deployment metrics does not write to redis

    Important - If it writes to redis on every request it will seriously impact performance / latency
    """
    from litellm.caching.dual_cache import DualCache
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.router_utils.router_callbacks.track_deployment_metrics import (
        increment_deployment_successes_for_current_minute,
    )

    # Mock RedisCache
    mock_redis_cache = MagicMock(spec=RedisCache)

    testing_litellm_router.cache = DualCache(redis_cache=mock_redis_cache, in_memory_cache=InMemoryCache())

    # Call the function we're testing
    increment_deployment_successes_for_current_minute(
        ctx=RoutingContext(testing_litellm_router), deployment_id="test_deployment"
    )

    increment_deployment_failures_for_current_minute(
        ctx=RoutingContext(testing_litellm_router), deployment_id="test_deployment"
    )

    time.sleep(1)

    # Assert that no methods were called on the mock_redis_cache
    assert not mock_redis_cache.method_calls, "RedisCache methods should not be called"

    print(
        "in memory cache values=",
        testing_litellm_router.cache.in_memory_cache.cache_dict,
    )
    assert testing_litellm_router.cache.in_memory_cache.get_cache("test_deployment:successes") is not None


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_cast_exception_status_to_int():
    assert cast_exception_status_to_int(200) == 200
    assert cast_exception_status_to_int("404") == 404
    assert cast_exception_status_to_int("invalid") == 500


@pytest.fixture
def router():
    return Router(
        model_list=[
            {
                "model_name": "gpt-5.5",
                "litellm_params": {"model": "gpt-5.5"},
                "model_info": {
                    "id": "gpt-4--0",
                },
            }
        ]
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_successes_for_current_minute")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_failures_for_current_minute")
def test_should_cooldown_high_traffic_all_fails(mock_failures, mock_successes, router):
    # Simulate 10 failures, 0 successes
    from litellm.constants import SINGLE_DEPLOYMENT_TRAFFIC_FAILURE_THRESHOLD

    mock_failures.return_value = SINGLE_DEPLOYMENT_TRAFFIC_FAILURE_THRESHOLD + 1
    mock_successes.return_value = 0

    should_cooldown = _should_cooldown_deployment(
        ctx=RoutingContext(router),
        deployment="gpt-4--0",
        exception_status=500,
        original_exception=Exception("Test error"),
    )

    assert should_cooldown is True, "Should cooldown when all requests fail with sufficient traffic"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_successes_for_current_minute")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_failures_for_current_minute")
def test_no_cooldown_low_traffic(mock_failures, mock_successes, router):
    # Simulate 3 failures (below MIN_TRAFFIC_THRESHOLD)
    mock_failures.return_value = 3
    mock_successes.return_value = 0

    should_cooldown = _should_cooldown_deployment(
        ctx=RoutingContext(router),
        deployment="gpt-4--0",
        exception_status=500,
        original_exception=Exception("Test error"),
    )

    assert should_cooldown is False, "Should not cooldown when traffic is below threshold"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_successes_for_current_minute")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_failures_for_current_minute")
def test_cooldown_rate_limit(mock_failures, mock_successes, router):
    """
    Don't cooldown single deployment models, for anything besides traffic
    """
    mock_failures.return_value = 1
    mock_successes.return_value = 0

    should_cooldown = _should_cooldown_deployment(
        ctx=RoutingContext(router),
        deployment="gpt-4--0",
        exception_status=429,  # Rate limit error
        original_exception=Exception("Rate limit exceeded"),
    )

    assert should_cooldown is False, "Should not cooldown on rate limit error for single deployment models"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_successes_for_current_minute")
@patch("litellm.router_utils.cooldown_handlers.get_deployment_failures_for_current_minute")
def test_mixed_success_failure(mock_failures, mock_successes, router):
    # Simulate 3 failures, 7 successes
    mock_failures.return_value = 3
    mock_successes.return_value = 7

    should_cooldown = _should_cooldown_deployment(
        ctx=RoutingContext(router),
        deployment="gpt-4--0",
        exception_status=500,
        original_exception=Exception("Test error"),
    )

    assert should_cooldown is False, "Should not cooldown when failure rate is below threshold"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_is_cooldown_required_empty_string_exception_status(testing_litellm_router):
    """
    Test that _is_cooldown_required returns False when exception_status is an empty string
    """
    result = _is_cooldown_required(
        ctx=RoutingContext(testing_litellm_router),
        model_id="test_deployment",
        exception_status="",
    )

    assert result is False, "Should not require cooldown when exception_status is empty string"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
def test_should_cooldown_deployment_minimum_request_threshold(testing_litellm_router):
    """
    Test that error rate cooldown does NOT trigger on first failure.

    Fixes GitHub issue #17418: Error Rate Cooldown Triggers on First Failed Request

    The problem: With DEFAULT_FAILURE_THRESHOLD_PERCENT=0.5 (50%), a deployment
    gets cooled down after just 1 failed request because 1/1 = 100% > 50%.

    The fix: Add a minimum request threshold (DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS)
    before applying error rate cooldown.
    """
    from litellm.constants import DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS

    # Get a deployment that's not a single-deployment model group
    # (test_deployment_2 and test_deployment_3 are both for "test_deployment" model)
    available_deployment = testing_litellm_router.get_available_deployment(model="test_deployment")
    assert available_deployment is not None
    deployment_id = available_deployment["model_info"]["id"]

    # Simulate only 1 failure (below minimum threshold)
    # This should NOT trigger cooldown even though 100% > 50%
    increment_deployment_failures_for_current_minute(
        ctx=RoutingContext(testing_litellm_router), deployment_id=deployment_id
    )

    _exception = litellm.exceptions.InternalServerError("Internal error", "openai", "gpt-5-mini")

    # With only 1 request, should NOT cooldown (below minimum threshold)
    should_cooldown = _should_cooldown_deployment(
        RoutingContext(testing_litellm_router), deployment_id, 500, _exception
    )
    assert should_cooldown is False, (
        f"Should NOT cooldown with only 1 failed request (below minimum threshold of {DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS})"
    )

    # Now add more failures to reach the minimum threshold
    for _ in range(DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS - 1):
        increment_deployment_failures_for_current_minute(
            ctx=RoutingContext(testing_litellm_router), deployment_id=deployment_id
        )

    # Now with enough requests (all failures), it SHOULD trigger cooldown
    should_cooldown = _should_cooldown_deployment(
        RoutingContext(testing_litellm_router), deployment_id, 500, _exception
    )
    assert should_cooldown is True, (
        f"Should cooldown when we have {DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS} failed requests (100% failure rate)"
    )


@pytest.mark.asyncio
async def test_dynamic_cooldowns():
    """
    Assert kwargs for completion/embedding have 'cooldown_time' as a litellm_param
    """
    # litellm.set_verbose = True
    tmp_mock = MagicMock()

    litellm.failure_callback = [tmp_mock]

    router = Router(
        model_list=[
            {
                "model_name": "my-fake-model",
                "litellm_params": {
                    "model": "openai/gpt-1",
                    "api_key": "my-key",
                    "mock_response": Exception("this is an error"),
                },
            }
        ],
        cooldown_time=60,
    )

    try:
        _ = router.completion(
            model="my-fake-model",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            cooldown_time=0,
            num_retries=0,
        )
    except Exception:
        pass

    tmp_mock.assert_called_once()

    print(tmp_mock.call_count)

    assert "cooldown_time" in tmp_mock.call_args[0][0]["litellm_params"]
    assert tmp_mock.call_args[0][0]["litellm_params"]["cooldown_time"] == 0


@pytest.mark.asyncio
async def test_cooldown_time_zero_uses_zero_not_default():
    """
    Test that when cooldown_time=0 is passed, it uses 0 instead of the default cooldown time
    AND that the early exit logic prevents cooldown entirely
    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "cooldown_time": 0,
                },
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4",
                },
            },
        ],
        cooldown_time=300,
        num_retries=0,
    )

    try:
        await router.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            mock_response="litellm.RateLimitError",
        )
    except litellm.RateLimitError:
        pass

    cooldown_list = await async_get_cooldown_deployments(ctx=RoutingContext(router), parent_otel_span=None)
    assert len(cooldown_list) == 0

    healthy_deployments = await router.select("gpt-3.5-turbo", {}, kind="healthy")
    assert len(healthy_deployments) == 1


def test_should_run_cooldown_logic_early_exit_on_zero_cooldown():
    """
    Unit test for _should_run_cooldown_logic to verify early exit when time_to_cooldown is 0
    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                },
                "model_info": {
                    "id": "test-deployment-id",
                },
            }
        ],
        cooldown_time=300,
    )

    result = _should_run_cooldown_logic(
        ctx=RoutingContext(router),
        deployment="test-deployment-id",
        exception_status=429,
        original_exception=litellm.RateLimitError("test error", "openai", "gpt-3.5-turbo"),
        time_to_cooldown=0.0,
    )
    assert result is False, "Should not run cooldown logic when time_to_cooldown is 0"

    result = _should_run_cooldown_logic(
        ctx=RoutingContext(router),
        deployment="test-deployment-id",
        exception_status=429,
        original_exception=litellm.RateLimitError("test error", "openai", "gpt-3.5-turbo"),
        time_to_cooldown=1e-10,
    )
    assert result is False, "Should not run cooldown logic when time_to_cooldown is effectively 0"

    result = _should_run_cooldown_logic(
        ctx=RoutingContext(router),
        deployment="test-deployment-id",
        exception_status=429,
        original_exception=litellm.RateLimitError("test error", "openai", "gpt-3.5-turbo"),
        time_to_cooldown=None,
    )
    assert result is True, "Should run cooldown logic when time_to_cooldown is None"

    result = _should_run_cooldown_logic(
        ctx=RoutingContext(router),
        deployment="test-deployment-id",
        exception_status=429,
        original_exception=litellm.RateLimitError("test error", "openai", "gpt-3.5-turbo"),
        time_to_cooldown=60.0,
    )
    assert result is True, "Should run cooldown logic when time_to_cooldown is positive"


@pytest.mark.parametrize("num_deployments", [1, 2])
def test_single_deployment_no_cooldowns(num_deployments: int):
    """
    Do not cooldown on single deployment.

    Cooldown on multiple deployments.
    """
    model_list = []
    for i in range(num_deployments):
        model = DeploymentTypedDict(
            model_name="gpt-3.5-turbo",
            litellm_params=LiteLLMParamsTypedDict(
                model="gpt-3.5-turbo",
            ),
        )
        model_list.append(model)

    router = Router(model_list=model_list, num_retries=0)

    try:
        router.completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            mock_response="litellm.RateLimitError",
        )
    except litellm.RateLimitError:
        pass

    cooled = get_cooldown_deployments(RoutingContext(router), parent_otel_span=None)
    assert len(cooled) == (0 if num_deployments == 1 else 1)


@pytest.mark.asyncio
async def test_single_deployment_no_cooldowns_test_prod():
    """
    Do not cooldown on single deployment.

    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                },
            },
            {
                "model_name": "gpt-5",
                "litellm_params": {
                    "model": "openai/gpt-5",
                },
            },
            {
                "model_name": "gpt-12",
                "litellm_params": {
                    "model": "openai/gpt-12",
                },
            },
        ],
        num_retries=0,
    )

    with patch.object(router.cooldown_cache, "add_deployment_to_cooldown", new=MagicMock()) as mock_client:
        try:
            await router.acompletion(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                mock_response="litellm.RateLimitError",
            )
        except litellm.RateLimitError:
            pass

        await asyncio.sleep(2)

        mock_client.assert_not_called()


@pytest.mark.asyncio()
async def test_high_traffic_cooldowns_all_healthy_deployments():
    """
    PROD TEST - 3 deployments, each deployment fails 25% requests. Assert that no deployments get put into cooldown
    """

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-2",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-3",
                },
            },
        ],
        set_verbose=True,
        debug_level="DEBUG",
    )

    all_deployment_ids = router.get_model_ids()

    from collections import defaultdict

    # Create a defaultdict to track successes and failures for each model ID
    model_stats = defaultdict(lambda: {"successes": 0, "failures": 0})

    litellm.set_verbose = True
    for _ in range(100):
        try:
            model_id = random.choice(all_deployment_ids)

            num_successes = model_stats[model_id]["successes"]
            num_failures = model_stats[model_id]["failures"]
            total_requests = num_failures + num_successes
            if total_requests > 0:
                print(
                    "num failures= ",
                    num_failures,
                    "num successes= ",
                    num_successes,
                    "num_failures/total = ",
                    num_failures / total_requests,
                )

            if total_requests == 0:
                mock_response = "hi"
            elif num_failures / total_requests <= 0.25:
                # Randomly decide between fail and succeed
                if random.random() < 0.5:
                    mock_response = "hi"
                else:
                    mock_response = "litellm.InternalServerError"
            else:
                mock_response = "hi"

            await router.acompletion(
                model=model_id,
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                mock_response=mock_response,
            )
            model_stats[model_id]["successes"] += 1

            await asyncio.sleep(0.0001)
        except litellm.InternalServerError:
            model_stats[model_id]["failures"] += 1
        except Exception as e:
            print("Failed test model stats=", model_stats)
            raise e
    print("model_stats: ", model_stats)

    cooldown_list = await async_get_cooldown_deployments(ctx=RoutingContext(router), parent_otel_span=None)
    assert len(cooldown_list) == 0


@pytest.mark.asyncio()
async def test_high_traffic_cooldowns_one_bad_deployment():
    """
    PROD TEST - 3 deployments, 1- deployment fails 6/10 requests, assert that bad deployment gets put into cooldown
    """

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-2",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-3",
                },
            },
        ],
        set_verbose=True,
        debug_level="DEBUG",
    )

    all_deployment_ids = router.get_model_ids()

    from collections import defaultdict

    # Create a defaultdict to track successes and failures for each model ID
    model_stats = defaultdict(lambda: {"successes": 0, "failures": 0})
    bad_deployment_id = random.choice(all_deployment_ids)
    litellm.set_verbose = True
    for _ in range(100):
        try:
            model_id = random.choice(all_deployment_ids)

            num_successes = model_stats[model_id]["successes"]
            num_failures = model_stats[model_id]["failures"]
            total_requests = num_failures + num_successes
            if total_requests > 0:
                print(
                    "num failures= ",
                    num_failures,
                    "num successes= ",
                    num_successes,
                    "num_failures/total = ",
                    num_failures / total_requests,
                )

            if total_requests == 0:
                mock_response = "hi"
            elif bad_deployment_id == model_id:
                if num_failures / total_requests <= 0.6:
                    mock_response = "litellm.InternalServerError"

            elif num_failures / total_requests <= 0.25:
                # Randomly decide between fail and succeed
                if random.random() < 0.5:
                    mock_response = "hi"
                else:
                    mock_response = "litellm.InternalServerError"
            else:
                mock_response = "hi"

            await router.acompletion(
                model=model_id,
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                mock_response=mock_response,
            )
            model_stats[model_id]["successes"] += 1

            await asyncio.sleep(0.0001)
        except litellm.InternalServerError:
            model_stats[model_id]["failures"] += 1
        except Exception as e:
            print("Failed test model stats=", model_stats)
            raise e
    print("model_stats: ", model_stats)

    cooldown_list = await async_get_cooldown_deployments(ctx=RoutingContext(router), parent_otel_span=None)
    assert len(cooldown_list) == 1


@pytest.mark.asyncio()
async def test_high_traffic_cooldowns_one_rate_limited_deployment():
    """
    PROD TEST - 3 deployments, 1- deployment fails 6/10 requests, assert that bad deployment gets put into cooldown
    """

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-2",
                },
            },
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_base": "https://api.openai.com-3",
                },
            },
        ],
        set_verbose=True,
        debug_level="DEBUG",
    )

    all_deployment_ids = router.get_model_ids()

    from collections import defaultdict

    # Create a defaultdict to track successes and failures for each model ID
    model_stats = defaultdict(lambda: {"successes": 0, "failures": 0})
    bad_deployment_id = random.choice(all_deployment_ids)
    litellm.set_verbose = True
    for _ in range(100):
        try:
            model_id = random.choice(all_deployment_ids)

            num_successes = model_stats[model_id]["successes"]
            num_failures = model_stats[model_id]["failures"]
            total_requests = num_failures + num_successes
            if total_requests > 0:
                print(
                    "num failures= ",
                    num_failures,
                    "num successes= ",
                    num_successes,
                    "num_failures/total = ",
                    num_failures / total_requests,
                )

            if total_requests == 0:
                mock_response = "hi"
            elif bad_deployment_id == model_id:
                if num_failures / total_requests <= 0.6:
                    mock_response = "litellm.RateLimitError"

            elif num_failures / total_requests <= 0.25:
                # Randomly decide between fail and succeed
                if random.random() < 0.5:
                    mock_response = "hi"
                else:
                    mock_response = "litellm.InternalServerError"
            else:
                mock_response = "hi"

            await router.acompletion(
                model=model_id,
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                mock_response=mock_response,
            )
            model_stats[model_id]["successes"] += 1

            await asyncio.sleep(0.0001)
        except litellm.InternalServerError:
            model_stats[model_id]["failures"] += 1
        except litellm.RateLimitError:
            model_stats[bad_deployment_id]["failures"] += 1
        except Exception as e:
            print("Failed test model stats=", model_stats)
            raise e
    print("model_stats: ", model_stats)

    cooldown_list = await async_get_cooldown_deployments(ctx=RoutingContext(router), parent_otel_span=None)
    assert len(cooldown_list) == 1


def test_router_fallbacks_with_cooldowns_and_model_id():
    """
    Test that after a RateLimitError, the router can still route subsequent
    requests to the same deployment (i.e., mock errors don't permanently
    cool down the deployment).
    """
    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "gpt-3.5-turbo"},
                "model_info": {
                    "id": "123",
                },
            }
        ],
        routing_strategy="usage-based-routing-v2",
    )

    try:
        router.completion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="litellm.RateLimitError",
        )
    except litellm.RateLimitError:
        pass

    response = router.completion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="hello",
    )
    assert response is not None


@pytest.mark.asyncio()
async def test_router_fallbacks_with_cooldowns_and_dynamic_credentials():
    """
    A 429 answered to a caller-supplied credential cools down none of the shared deployments,
    so the next credential still reaches them, while a 429 owned by a shared deployment does
    """
    from litellm.router_utils.cooldown_handlers import async_get_cooldown_deployments

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "gpt-3.5-turbo"},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in ("123", "456")
        ],
        num_retries=0,
    )
    messages = [{"role": "user", "content": "hi"}]

    with pytest.raises(litellm.RateLimitError):
        await router.acompletion(
            model="gpt-3.5-turbo", messages=messages, api_key="my-bad-key-1", mock_response="litellm.RateLimitError"
        )
    await asyncio.sleep(1)
    assert await async_get_cooldown_deployments(ctx=RoutingContext(router), parent_otel_span=None) == []

    response = await router.acompletion(
        model="gpt-3.5-turbo", messages=messages, api_key="my-good-key-2", mock_response="served with credential 2"
    )
    assert response.choices[0].message.content == "served with credential 2"

    with pytest.raises(litellm.RateLimitError):
        await router.acompletion(model="gpt-3.5-turbo", messages=messages, mock_response="litellm.RateLimitError")
    await asyncio.sleep(1)
    cooled_down = await async_get_cooldown_deployments(ctx=RoutingContext(router), parent_otel_span=None)
    assert len(cooled_down) == 1 and cooled_down[0] in {"123", "456"}


@pytest.mark.parametrize(
    "exception,status",
    [
        (
            litellm.CallerCredentialAuthenticationError(message="reconnect", llm_provider="github_copilot", model=""),
            401,
        ),
        (litellm.CallerCredentialRateLimitError(message="slow down", llm_provider="github_copilot", model=""), 429),
    ],
)
def test_caller_credential_errors_never_cool_down_the_shared_deployment(single_deployment_router, exception, status):
    """A per-user credential failure is scoped to one caller's stored token; cooling down the
    shared deployment would punish every other user on the group."""
    assert _should_run_cooldown_logic(RoutingContext(single_deployment_router), "dep-1", status, exception) is False


@pytest.mark.asyncio
async def test_bad_request_error_does_not_cool_down_a_deployment(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            400,
            json={
                "error": {
                    "message": "invalid request",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "invalid_request",
                }
            },
        )
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {"model": "openai/test-model", "api_key": "test-key"},
                "model_info": {"id": "test-deployment"},
            }
        ],
        allowed_fails=0,
        num_retries=0,
    )

    with pytest.raises(litellm.BadRequestError):
        await router.acompletion(
            model="test-model",
            messages=[{"role": "user", "content": "invalid request"}],
        )

    cooldown_deployments: Final = await async_get_cooldown_deployments(
        ctx=RoutingContext(router),
        parent_otel_span=None,
    )

    assert len(route.calls) == 1
    assert tuple(cooldown_deployments) == ()


async def _status_of_a_failed_messages_call(router: Router) -> int:
    with pytest.raises((litellm.NotFoundError, RouterRateLimitError)) as raised:
        await router.acompletion(model="claude-opus-5-5", messages=[{"role": "user", "content": "hi"}], max_tokens=8)
    return raised.value.status_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "statuses"),
    (
        ({"type": "not_found_error", "message": "denied", "litellm_error_type": "team_model_access_denied"}, [404, 404]),
        ({"type": "not_found_error", "message": "model: claude-opus-5-5"}, [404, 429]),
    ),
    ids=("upstream-litellm-proxy-denied-the-model", "provider-does-not-serve-the-model"),
)
async def test_only_a_litellm_proxy_model_denial_keeps_a_404_deployment_out_of_cooldown(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    error: Mapping[str, str],
    statuses: list[int],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://upstream-proxy.test/v1/messages").mock(
        return_value=httpx.Response(404, json={"type": "error", "error": error})
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "claude-opus-5-5",
                "litellm_params": {
                    "model": "anthropic/claude-opus-5-5",
                    "api_key": "<API_KEY>",
                    "api_base": "https://upstream-proxy.test",
                },
            }
        ],
        num_retries=0,
    )

    assert [await _status_of_a_failed_messages_call(router) for _ in range(2)] == statuses


_ANTHROPIC_ROUTE_DENIAL: Final = json.dumps(
    {
        "type": "error",
        "error": {"type": "not_found_error", "message": "denied", "litellm_error_type": "key_model_access_denied"},
    }
)
_DENIAL_RELAYED_BY_A_PROXY: Final = (
    f"litellm.NotFoundError: AnthropicException - {_ANTHROPIC_ROUTE_DENIAL}\n\n"
    "LiteLLM: model group 'mid' failed with the error above. No fallback was attempted."
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "statuses"),
    ((_DENIAL_RELAYED_BY_A_PROXY, [404, 404]), ("The model `mid` does not exist", [404, 429])),
    ids=("relays-another-proxys-model-denial", "does-not-serve-the-model"),
)
@pytest.mark.parametrize(
    ("model", "api_base"),
    (
        ("litellm_proxy/mid", "https://upstream-proxy.test"),
        ("openai/mid", "https://upstream-proxy.test"),
        ("azure_ai/mid", "https://upstream-proxy.test"),
    ),
    ids=("litellm_proxy", "openai", "azure_ai"),
)
async def test_a_model_denial_relayed_on_the_chat_route_keeps_a_404_deployment_out_of_cooldown(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    api_base: str,
    message: str,
    statuses: list[int],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__startswith=api_base).mock(
        return_value=httpx.Response(
            404, json={"error": {"message": message, "type": "invalid_request_error", "param": None, "code": "404"}}
        )
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "claude-opus-5-5",
                "litellm_params": {"model": model, "api_key": "<API_KEY>", "api_base": api_base},
            }
        ],
        num_retries=0,
    )

    assert [await _status_of_a_failed_messages_call(router) for _ in range(2)] == statuses


async def _complete_like_the_proxy(router: Router, model: str) -> str:
    logging_obj, request = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.datetime(2026, 1, 1),
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        litellm_call_id=str(uuid.uuid4()),
    )
    response: Final = await router.acompletion(**request, litellm_logging_obj=logging_obj)
    model_id: Final = response._hidden_params["model_id"]
    assert isinstance(model_id, str)
    return model_id


_CHAT_COMPLETION_OK: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4o",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _openai_deployment(model_name: str, host: str, deployment_id: str) -> Mapping[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {"model": "openai/gpt-4o", "api_key": "k", "api_base": f"https://{host}/v1"},
        "model_info": {"id": deployment_id},
    }


@pytest.mark.asyncio
async def test_fallback_deployment_stays_up_while_the_primary_is_in_cooldown(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://primary.test/v1/chat/completions").mock(
        return_value=httpx.Response(503, json={"error": {"message": "down", "type": "server_error"}})
    )
    backup_route: Final = respx_mock.post("https://backup.test/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_OK)
    )
    router: Final = litellm.Router(
        model_list=[
            _openai_deployment("primary", "primary.test", "primary-dep"),
            _openai_deployment("backup", "backup.test", "backup-dep"),
        ],
        fallbacks=[{"primary": ["backup"]}],
        allowed_fails=litellm.allowed_fails,
        num_retries=0,
    )

    served_by: Final = [await _complete_like_the_proxy(router, "primary") for _ in range(20)]
    cooldown_deployments: Final = await async_get_cooldown_deployments(
        ctx=RoutingContext(router),
        parent_otel_span=None,
    )

    assert served_by == ["backup-dep"] * 20
    assert len(backup_route.calls) == 20
    assert tuple(cooldown_deployments) == ("primary-dep",)


@pytest.mark.asyncio
async def test_fallback_group_stays_up_after_a_bad_key_cools_the_primary_under_the_rate_based_default(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://primary.test/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "bad key", "type": "invalid_request_error"}})
    )
    respx_mock.post("https://backup.test/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=_CHAT_COMPLETION_OK)
    )
    router: Final = litellm.Router(
        model_list=[
            _openai_deployment("primary", "primary.test", "primary-dep"),
            _openai_deployment("backup", "backup.test", "backup-1"),
            _openai_deployment("backup", "backup.test", "backup-2"),
        ],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=0,
    )

    served_by: Final = [await _complete_like_the_proxy(router, "primary") for _ in range(12)]
    cooldown_deployments: Final = await async_get_cooldown_deployments(
        ctx=RoutingContext(router),
        parent_otel_span=None,
    )

    assert set(served_by) <= {"backup-1", "backup-2"}
    assert tuple(cooldown_deployments) == ("primary-dep",)


TIMED_OUT_DEPLOYMENT: Final = {
    "model_name": "test-model",
    "litellm_params": {"model": "openai/test-model", "api_key": "test-key"},
    "model_info": {"id": "test-deployment"},
}
BACKUP_DEPLOYMENT: Final = {
    "model_name": "backup-model",
    "litellm_params": {"model": "openai/backup-model", "api_key": "test-key", "api_base": "https://backup.test/v1"},
    "model_info": {"id": "backup-deployment"},
}
BACKUP_REPLY: Final = {
    "id": "chatcmpl-backup",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "backup-model",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


async def _lone_call_outcome(router: Router) -> type[Exception]:
    try:
        await router.acompletion(model="test-model", messages=[{"role": "user", "content": "timeout test"}])
    except (litellm.Timeout, RouterRateLimitError) as error:
        return type(error)
    pytest.fail("the timed-out deployment answered")


BENCHED: Final = (litellm.Timeout, litellm.Timeout, RouterRateLimitError, RouterRateLimitError, RouterRateLimitError)


@pytest.mark.parametrize(
    ("router_kwargs", "model_info", "outcomes"),
    [
        ({"allowed_fails": 1}, {}, (litellm.Timeout,) * 5),
        ({"allowed_fails": 1}, {"allowed_fails_policy": {}}, (litellm.Timeout,) * 5),
        ({"allowed_fails_policy": AllowedFailsPolicy(RateLimitErrorAllowedFails=1)}, {}, (litellm.Timeout,) * 5),
        ({"allowed_fails_policy": AllowedFailsPolicy(TimeoutErrorAllowedFails=1)}, {}, BENCHED),
        ({"allowed_fails": 1, "fallbacks": [{"test-model": ["backup-model"]}]}, {}, BENCHED),
        (
            {"allowed_fails": 1, "fallbacks": [{"test-model": [{"model": "backup-model", "temperature": 0}]}]},
            {},
            BENCHED,
        ),
    ],
    ids=[
        "allowed_fails",
        "allowed_fails_with_an_empty_deployment_policy",
        "policy_names_another_exception",
        "policy_names_timeout",
        "allowed_fails_with_a_fallback_group",
        "allowed_fails_with_a_dict_fallback_target",
    ],
)
@pytest.mark.asyncio
async def test_router_allowed_fails_benches_a_lone_deployment_only_when_the_policy_names_the_exception(
    router_kwargs: Mapping[str, object],
    model_info: Mapping[str, object],
    outcomes: tuple[type[Exception], ...],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=httpx.ReadTimeout("upstream timeout")
    )
    deployment: Final = {**TIMED_OUT_DEPLOYMENT, "model_info": {**TIMED_OUT_DEPLOYMENT["model_info"], **model_info}}
    router: Final = Router(model_list=[deployment], cooldown_time=300, num_retries=0, **router_kwargs)

    seen: Final = tuple([await _lone_call_outcome(router) for _ in range(5)])

    assert seen == outcomes
    assert len(route.calls) == outcomes.count(litellm.Timeout)


@pytest.mark.parametrize(
    ("fallbacks", "expected"),
    [
        ([{"test-model": "backup-model"}], True),
        ([{"*": "backup-model"}], True),
        ([{"test-model": ["backup-model"]}], True),
        ([{"test-model": 5}, {"*": "backup-model"}], True),
        ([{"test-model": 5}], False),
        ([{"other-model": ["backup-model"]}], False),
    ],
    ids=[
        "string_target",
        "string_catch_all_from_default_fallbacks",
        "list_target",
        "unparseable_entry_does_not_hide_the_catch_all",
        "unparseable_entry_alone",
        "another_groups_chain",
    ],
)
def test_has_fallback_group_reads_string_targets_and_skips_unparseable_entries(
    fallbacks: Sequence[Mapping[str, object]], expected: bool
) -> None:
    router: Final = Router(model_list=[TIMED_OUT_DEPLOYMENT])
    router.fallbacks = list(fallbacks)

    assert _has_fallback_group(RoutingContext(router), "test-model") is expected


async def _group_call_outcome(router: Router) -> str:
    try:
        response: Final = await router.acompletion(
            model="test-model", messages=[{"role": "user", "content": "timeout test"}]
        )
    except litellm.Timeout:
        return "timeout"
    return response.id


@pytest.mark.asyncio
async def test_router_allowed_fails_still_benches_a_deployment_that_has_a_sibling_in_its_group(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    timed_out: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=httpx.ReadTimeout("upstream timeout")
    )
    respx_mock.post("https://backup.test/v1/chat/completions").mock(return_value=httpx.Response(200, json=BACKUP_REPLY))
    router: Final = Router(
        model_list=[TIMED_OUT_DEPLOYMENT, {**BACKUP_DEPLOYMENT, "model_name": "test-model"}],
        cooldown_time=300,
        num_retries=0,
        allowed_fails=1,
    )

    while len(timed_out.calls) < 2:
        await _group_call_outcome(router)
    cooldown_deployments: Final = await async_get_cooldown_deployments(
        ctx=RoutingContext(router), parent_otel_span=None
    )
    served: Final = tuple([await _group_call_outcome(router) for _ in range(5)])

    assert tuple(cooldown_deployments) == ("test-deployment",)
    assert served == ("chatcmpl-backup",) * 5
    assert len(timed_out.calls) == 2


def test_per_user_session_upstream_errors_never_cool_down_the_shared_deployment(single_deployment_router):
    """A 429/401 from the caller's own Copilot seat is scoped to that user; it must
    not cool down the shared deployment for every other caller."""
    from litellm.llms.github_copilot.per_user_auth import GithubCopilotUserSession

    session_kwargs = {
        "github_copilot_user_session": GithubCopilotUserSession(
            token="copilot-token", api_base="https://api.githubcopilot.com"
        )
    }
    for exc, status in (
        (litellm.RateLimitError("copilot 429", "github_copilot", "gpt-4o"), 429),
        (litellm.AuthenticationError("copilot 401", "github_copilot", "gpt-4o"), 401),
        (litellm.InternalServerError("copilot 500", "github_copilot", "gpt-4o"), 500),
    ):
        assert (
            _should_run_cooldown_logic(
                RoutingContext(single_deployment_router), "dep-1", status, exc, request_kwargs=session_kwargs
            )
            is False
        )


def test_shared_mode_upstream_429_still_cools_down_the_deployment(single_deployment_router):
    """Regression: without the session marker the same 429 is a deployment-health
    signal and cools down exactly as before."""
    exc = litellm.RateLimitError("copilot 429", "github_copilot", "gpt-4o")
    assert (
        _should_run_cooldown_logic(
            RoutingContext(single_deployment_router),
            "dep-1",
            429,
            exc,
            request_kwargs={"model": "github_copilot/gpt-4o"},
        )
        is True
    )
    assert _should_run_cooldown_logic(RoutingContext(single_deployment_router), "dep-1", 429, exc) is True


REFUSAL_MESSAGES: Final = [{"role": "user", "content": "cooldown"}]
SECRET_API_BASE: Final = "https://first.example/v1?key=sk-scripted-secret"
FIRST_REFUSED: Final = CooldownDeploymentInfo(model_id="refused-1", api_base=mask_api_base_credentials(SECRET_API_BASE))
SECOND_REFUSED: Final = CooldownDeploymentInfo(model_id="refused-2", api_base=None)
THIRD_REFUSED: Final = CooldownDeploymentInfo(model_id="refused-3", api_base=None)
OTHER_TEAMS_REFUSED: Final = CooldownDeploymentInfo(model_id="refused-team-b", api_base=None)
FIRST_WILDCARD: Final = CooldownDeploymentInfo(model_id="wildcard-1", api_base="https://wildcard.example/v1")
SECOND_WILDCARD: Final = CooldownDeploymentInfo(model_id="wildcard-2", api_base=None)
ALIAS_TARGET: Final = CooldownDeploymentInfo(model_id="tier-1", api_base="https://tier.example/v1")
PROVIDER_MODEL: Final = CooldownDeploymentInfo(model_id="friendly-1", api_base=None)
EVERY_DEPLOYMENT: Final = (
    "refused-1",
    "refused-2",
    "refused-3",
    "refused-team-b",
    "neighbour-1",
    "wildcard-1",
    "wildcard-2",
    "tier-1",
    "friendly-1",
)


def _cooled_router(routing_strategy: str, cooled: tuple[str, ...]) -> Router:
    router: Final = Router(
        routing_strategy=routing_strategy,
        model_group_alias={"entry": "tier", "tier": "refused"},
        model_list=[
            {
                "model_name": "refused",
                "litellm_params": {"model": "openai/gpt-5.4", "api_base": SECRET_API_BASE, "use_in_pass_through": True},
                "model_info": {"id": "refused-1"},
            },
            {
                "model_name": "refused",
                "litellm_params": {"model": "openai/gpt-5.4", "use_in_pass_through": True, "tpm": 1},
                "model_info": {"id": "refused-2"},
            },
            {
                "model_name": "refused",
                "litellm_params": {"model": "openai/gpt-5.4", "tpm": 1},
                "model_info": {"id": "refused-3"},
            },
            {
                "model_name": "refused",
                "litellm_params": {"model": "openai/gpt-5.4", "use_in_pass_through": True},
                "model_info": {"id": "refused-team-b", "team_id": "team-b"},
            },
            {
                "model_name": "neighbour",
                "litellm_params": {"model": "openai/gpt-5.4", "api_base": "https://neighbour.example/v1"},
                "model_info": {"id": "neighbour-1"},
            },
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_base": "https://wildcard.example/v1"},
                "model_info": {"id": "wildcard-1"},
            },
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*"},
                "model_info": {"id": "wildcard-2"},
            },
            {
                "model_name": "tier",
                "litellm_params": {"model": "openai/gpt-5.4", "api_base": "https://tier.example/v1"},
                "model_info": {"id": "tier-1"},
            },
            {
                "model_name": "friendly",
                "litellm_params": {"model": "anthropic/claude-friendly"},
                "model_info": {"id": "friendly-1"},
            },
        ],
    )
    for model_id in cooled:
        router.cooldown_cache.add_deployment_to_cooldown(
            model_id=model_id,
            original_exception=litellm.RateLimitError("scripted 429", "openai", "gpt-5.4"),
            exception_status=429,
            cooldown_time=60,
        )
    return router


def _team_request(team_id: str | None) -> dict[str, object]:
    return {"metadata": {"user_api_key_team_id": team_id} if team_id else {}}


def _select(router: Router, entrypoint: str, model: str, request_kwargs: dict[str, object]) -> object:
    match entrypoint:
        case "async":
            return asyncio.run(
                router.async_get_available_deployment(
                    model=model, messages=REFUSAL_MESSAGES, request_kwargs=request_kwargs
                )
            )
        case "async-pass-through":
            return asyncio.run(
                router.async_get_available_deployment_for_pass_through(model=model, request_kwargs=request_kwargs)
            )
        case "pass-through":
            return router.get_available_deployment_for_pass_through(model=model, request_kwargs=request_kwargs)
        case "pass-through-chat":
            return router.get_available_deployment_for_pass_through(
                model=model, messages=REFUSAL_MESSAGES, request_kwargs=request_kwargs
            )
        case _:
            return router.get_available_deployment(
                model=model, messages=REFUSAL_MESSAGES, request_kwargs=request_kwargs
            )


ALL_COOLED: Final = (FIRST_REFUSED, SECOND_REFUSED, THIRD_REFUSED)
STRATEGY_COOLED: Final = ("refused-1", "refused-team-b", "neighbour-1")
WILDCARD_COOLED: Final = (FIRST_WILDCARD, SECOND_WILDCARD)


@pytest.mark.parametrize(
    ("routing_strategy", "cooled", "entrypoint", "model", "team_id", "expected"),
    (
        ("simple-shuffle", EVERY_DEPLOYMENT, "sync", "refused", "team-a", ALL_COOLED),
        ("simple-shuffle", EVERY_DEPLOYMENT, "async", "refused", "team-a", ALL_COOLED),
        ("simple-shuffle", EVERY_DEPLOYMENT, "pass-through", "refused", "team-a", (FIRST_REFUSED, SECOND_REFUSED)),
        ("simple-shuffle", EVERY_DEPLOYMENT, "async-pass-through", "refused", "team-a", ALL_COOLED),
        ("simple-shuffle", EVERY_DEPLOYMENT, "sync", "refused", "team-b", (*ALL_COOLED, OTHER_TEAMS_REFUSED)),
        ("simple-shuffle", EVERY_DEPLOYMENT, "async", "refused", None, ALL_COOLED),
        ("cost-based-routing", STRATEGY_COOLED, "sync", "refused", "team-a", None),
        ("cost-based-routing", STRATEGY_COOLED, "async", "refused", "team-a", None),
        ("cost-based-routing", STRATEGY_COOLED, "pass-through", "refused", "team-a", None),
        ("simple-shuffle", EVERY_DEPLOYMENT, "sync", "openai/gpt-5.4-mini", "team-a", WILDCARD_COOLED),
        ("simple-shuffle", EVERY_DEPLOYMENT, "async", "openai/gpt-5.4-mini", "team-a", WILDCARD_COOLED),
        ("simple-shuffle", EVERY_DEPLOYMENT, "sync", "entry", "team-a", (ALIAS_TARGET,)),
        ("simple-shuffle", EVERY_DEPLOYMENT, "async", "entry", "team-a", (ALIAS_TARGET,)),
        ("simple-shuffle", EVERY_DEPLOYMENT, "sync", "anthropic/claude-friendly", "team-a", (PROVIDER_MODEL,)),
        ("simple-shuffle", EVERY_DEPLOYMENT, "async", "anthropic/claude-friendly", "team-a", (PROVIDER_MODEL,)),
    ),
    ids=(
        "all-cooled-sync",
        "all-cooled-async",
        "all-cooled-pass-through",
        "all-cooled-async-pass-through",
        "all-cooled-owning-team",
        "all-cooled-async-no-team",
        "strategy-refused-sync",
        "strategy-refused-async",
        "strategy-refused-pass-through",
        "wildcard-sync",
        "wildcard-async",
        "alias-chain-sync",
        "alias-chain-async",
        "provider-model-sync",
        "provider-model-async",
    ),
)
def test_no_deployment_error_names_the_cooled_deployments_the_request_could_route_to(
    routing_strategy: str,
    cooled: tuple[str, ...],
    entrypoint: str,
    model: str,
    team_id: str | None,
    expected: tuple[CooldownDeploymentInfo, ...] | None,
) -> None:
    router: Final = _cooled_router(routing_strategy, cooled)
    with pytest.raises(RouterRateLimitError) as refusal:
        _select(router, entrypoint, model, _team_request(team_id))
    assert refusal.value.cooldown_deployments == expected, refusal.value.cooldown_list


@pytest.mark.parametrize("entrypoint", ("sync", "async"))
def test_no_deployment_error_names_only_the_cooled_part_of_a_route_emptied_by_other_filters(entrypoint: str) -> None:
    router: Final = _cooled_router("simple-shuffle", STRATEGY_COOLED)
    request_kwargs: Final = {**_team_request("team-a"), "_excluded_deployment_ids": ["refused-2", "refused-3"]}
    with pytest.raises(RouterRateLimitError) as refusal:
        _select(router, entrypoint, "refused", request_kwargs)
    assert refusal.value.cooldown_deployments == (FIRST_REFUSED,), refusal.value.cooldown_list
    assert "sk-scripted-secret" not in repr(refusal.value.cooldown_deployments)


TENANT_A: Final = CooldownDeploymentInfo(model_id="tenant-a-1", api_base="https://tenant-a.example/v1")
TENANT_B: Final = CooldownDeploymentInfo(model_id="tenant-b-1", api_base="https://tenant-b.example/v1")
SHARED: Final = CooldownDeploymentInfo(model_id="shared-1", api_base="https://shared.example/v1")
EVERY_TENANT: Final = (TENANT_A, TENANT_B, SHARED)
TENANT_ROUTES: Final = ((TENANT_A, "tenant-a", "eu"), (TENANT_B, "tenant-b", "us"), (SHARED, "default", "eu"))


def _tenant_router(cooled: tuple[CooldownDeploymentInfo, ...], **router_settings: bool) -> Router:
    router: Final = Router(
        model_list=[
            {
                "model_name": "tenants",
                "litellm_params": {
                    "model": "openai/gpt-5.4",
                    "api_base": deployment["api_base"],
                    "tags": [tag],
                    "region_name": region,
                    "use_in_pass_through": True,
                },
                "model_info": {"id": deployment["model_id"]},
            }
            for deployment, tag, region in TENANT_ROUTES
        ],
        **router_settings,
    )
    for deployment in cooled:
        router.cooldown_cache.add_deployment_to_cooldown(
            model_id=deployment["model_id"],
            original_exception=litellm.RateLimitError("scripted 429", "openai", "gpt-5.4"),
            exception_status=429,
            cooldown_time=60,
        )
    return router


TAGS_ON: Final = {"enable_tag_filtering": True}
REGION_CHECKS_ON: Final = {"enable_pre_call_checks": True}
BOTH_ON: Final = {**TAGS_ON, **REGION_CHECKS_ON}


@pytest.mark.parametrize(
    ("router_settings", "entrypoint", "request_kwargs", "expected"),
    (
        (TAGS_ON, "async", {"metadata": {"tags": ["tenant-a"]}}, (TENANT_A,)),
        (TAGS_ON, "async", {"metadata": {"tags": ["tenant-b"]}}, (TENANT_B,)),
        (TAGS_ON, "async", {"metadata": {}}, EVERY_TENANT),
        (TAGS_ON, "async", {}, EVERY_TENANT),
        (TAGS_ON, "async", {"metadata": "unparsed"}, ()),
        (TAGS_ON, "async", {"litellm_metadata": {"tags": ["tenant-a"]}}, (TENANT_A,)),
        (TAGS_ON, "async", {"metadata": {"tags": ["!tenant-a", "&tenant-b"]}}, (TENANT_B,)),
        (TAGS_ON, "async", {"metadata": {"tags": ["!tenant-a"]}}, (TENANT_B, SHARED)),
        (TAGS_ON, "async", {"metadata": {"tags": ["tenant-z"]}}, (SHARED,)),
        (TAGS_ON, "async-pass-through", {"metadata": {"tags": ["tenant-a"]}}, (TENANT_A,)),
        ({}, "async", {"metadata": {"tags": ["tenant-a"]}, "enable_tag_filtering": True}, (TENANT_A,)),
        ({}, "async", {"metadata": {"tags": ["tenant-a"]}}, EVERY_TENANT),
        (REGION_CHECKS_ON, "async", {"metadata": {}, "allowed_model_region": "eu"}, (TENANT_A, SHARED)),
        (REGION_CHECKS_ON, "sync", {"metadata": {}, "allowed_model_region": "eu"}, (TENANT_A, SHARED)),
        (REGION_CHECKS_ON, "pass-through-chat", {"metadata": {}, "allowed_model_region": "eu"}, (TENANT_A, SHARED)),
        (REGION_CHECKS_ON, "pass-through", {"metadata": {}, "allowed_model_region": "eu"}, EVERY_TENANT),
        ({}, "sync", {"metadata": {}, "allowed_model_region": "eu"}, EVERY_TENANT),
        (REGION_CHECKS_ON, "sync", {"metadata": {}, "allowed_model_region": 1}, ()),
        (
            {**TAGS_ON, **REGION_CHECKS_ON},
            "async",
            {"metadata": {"tags": ["tenant-a"]}, "allowed_model_region": "us"},
            (),
        ),
    ),
    ids=(
        "tag-a",
        "tag-b",
        "untagged-falls-back-past-the-default",
        "no-metadata",
        "metadata-not-a-mapping",
        "tag-litellm-metadata",
        "tag-constraints",
        "tag-exclusion-falls-back-in-tiers",
        "unknown-tag-gets-default",
        "tag-async-pass-through",
        "tag-request-level-switch",
        "tags-off",
        "region-async",
        "region-sync",
        "region-pass-through",
        "region-pass-through-without-input",
        "region-without-pre-call-checks",
        "region-not-a-string",
        "region-and-tag-allow-none",
    ),
)
def test_no_deployment_error_names_only_the_cooled_deployments_tag_and_region_routing_allow(
    router_settings: dict[str, bool],
    entrypoint: str,
    request_kwargs: dict[str, object],
    expected: tuple[CooldownDeploymentInfo, ...],
) -> None:
    router: Final = _tenant_router(EVERY_TENANT, **router_settings)
    with pytest.raises(RouterRateLimitError) as refusal:
        _select(router, entrypoint, "tenants", request_kwargs)
    assert refusal.value.cooldown_deployments == expected, refusal.value.cooldown_list


def test_naming_tag_routed_deployments_leaves_the_request_metadata_untouched() -> None:
    metadata: Final[dict[str, object]] = {"tags": ["tenant-a"]}
    with pytest.raises(RouterRateLimitError) as refusal:
        _select(_tenant_router(EVERY_TENANT, **TAGS_ON), "async", "tenants", {"metadata": metadata})
    assert refusal.value.cooldown_deployments == (TENANT_A,)
    assert metadata == {"tags": ["tenant-a"]}


REACHABILITY_REQUESTS: Final = (
    {"metadata": {"tags": ["tenant-a"]}},
    {"metadata": {}},
    {"metadata": {"tags": ["!tenant-a"]}},
    {"metadata": {"tags": ["tenant-z"]}},
    {"metadata": {"tags": ["!tenant-a", "&tenant-b"]}},
    {"metadata": {}, "allowed_model_region": "eu"},
    {"metadata": {"tags": ["tenant-a"]}, "allowed_model_region": "us"},
)
HEALTH_STATES: Final = tuple(
    itertools.chain.from_iterable(
        itertools.combinations(EVERY_TENANT, size) for size in range(1, len(EVERY_TENANT) + 1)
    )
)


def _routable_while_up(up: tuple[CooldownDeploymentInfo, ...], request_kwargs: dict[str, object]) -> set[str]:
    router: Final = _tenant_router(tuple(deployment for deployment in EVERY_TENANT if deployment not in up), **BOTH_ON)
    try:
        pool: Final = asyncio.run(
            router.async_get_healthy_deployments(
                model="tenants", request_kwargs=copy.deepcopy(request_kwargs), messages=REFUSAL_MESSAGES
            )
        )
    except ValueError:
        return set()
    return {str(deployment["model_info"]["id"]) for deployment in pool}


@pytest.mark.parametrize("request_kwargs", REACHABILITY_REQUESTS)
def test_the_refusal_names_each_cooled_deployment_some_cooldown_state_routes_the_request_to(
    request_kwargs: dict[str, object],
) -> None:
    reachable: Final = set().union(*(_routable_while_up(up, request_kwargs) for up in HEALTH_STATES))
    with pytest.raises(RouterRateLimitError) as refusal:
        _select(_tenant_router(EVERY_TENANT, **BOTH_ON), "async", "tenants", copy.deepcopy(request_kwargs))
    assert {deployment["model_id"] for deployment in refusal.value.cooldown_deployments or ()} == reachable


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestMessageThreadNotFoundCooldown:
    THREAD_NOT_FOUND_BODY: Final = (
        '{"type":"error","error":{"type":"not_found_error","message":"No thread state was found for the '
        'requested `previous_message_id`.","details":{"error_code":"thread_not_found"}}}'
    )

    @staticmethod
    def _not_found(message: str) -> Exception:
        return litellm.NotFoundError(
            message=f"AnthropicException - {message}",
            model="claude-opus-4-8",
            llm_provider="anthropic",
        )

    @pytest.mark.asyncio
    async def test_a_stale_thread_404_leaves_the_deployment_out_of_cooldown(self) -> None:
        model_id: Final = "anthropic-threads"
        router: Final = _make_router(
            model_list=[
                {
                    "model_name": "claude",
                    "litellm_params": {"model": "anthropic/claude-opus-4-8", "api_key": "synthetic-key"},
                    "model_info": {"id": model_id},
                }
            ],
        )

        result: Final = router.deployment_callback_on_failure(
            kwargs={
                "exception": self._not_found(self.THREAD_NOT_FOUND_BODY),
                "litellm_params": {"model_info": {"id": model_id}},
            },
            completion_response=None,
            start_time=0,
            end_time=1,
        )

        assert result is False
        assert get_cooldown_deployments(RoutingContext(router), parent_otel_span=None) == []

    @pytest.mark.asyncio
    async def test_a_404_without_the_thread_code_still_cools_the_deployment_down(self) -> None:
        model_id: Final = "anthropic-missing-model"
        router: Final = _make_router(
            model_list=[
                {
                    "model_name": "claude",
                    "litellm_params": {"model": "anthropic/claude-opus-4-8", "api_key": "synthetic-key"},
                    "model_info": {"id": model_id},
                }
            ],
        )

        router.deployment_callback_on_failure(
            kwargs={
                "exception": self._not_found(
                    '{"type":"error","error":{"type":"not_found_error","message":"model: x"}}'
                ),
                "litellm_params": {"model_info": {"id": model_id}},
            },
            completion_response=None,
            start_time=0,
            end_time=1,
        )

        assert get_cooldown_deployments(RoutingContext(router), parent_otel_span=None) == [model_id]


@pytest.mark.parametrize(
    ("status_code", "call_type", "expected"),
    [
        (404, "aget_responses", True),
        (404, "adelete_responses", True),
        (404, "acancel_responses", True),
        (404, "alist_input_items", True),
        (404, "get_responses", True),
        (404, "aresponses", False),
        (404, "acompact_responses", False),
        (404, "acompletion", False),
        (500, "aget_responses", False),
        (429, "alist_input_items", False),
    ],
)
def test_is_response_lookup_not_found(status_code: int, call_type: str, expected: bool) -> None:
    error: Final = litellm.NotFoundError(message="gone", llm_provider="openai", model="gpt-4o-mini")
    error.status_code = status_code

    assert is_response_lookup_not_found(error, {"call_type": call_type}) is expected



_ORGANIZATION_REJECTED: Final = litellm.AuthenticationError(
    message="OpenAI-Organization header should match organization for API key",
    llm_provider="openai",
    model="gpt-6.2-sol",
    body={"code": "mismatched_organization"},
)

@pytest.mark.parametrize(
    ("sent", "caller_failure"),
    [
        pytest.param({"headers": "OpenAI-Organization: org-caller"}, False, id="headers_as_text"),
        pytest.param(
            {"extra_headers": {1: "org-caller", "OpenAI-Organization": 1}}, False, id="name_or_value_not_text"
        ),
        pytest.param({"provider_specific_header": "openai"}, False, id="provider_specific_header_as_text"),
        pytest.param(
            {
                "provider_specific_header": (
                    "openai",
                    {"custom_llm_provider": 1, "extra_headers": {"OpenAI-Organization": "org-caller"}},
                    {"custom_llm_provider": "openai", "extra_headers": "OpenAI-Organization: org-caller"},
                )
            },
            False,
            id="malformed_provider_specific_header_entries",
        ),
        pytest.param(
            {
                "provider_specific_header": [
                    "openai",
                    {"custom_llm_provider": "openai", "extra_headers": {"OpenAI-Organization": "org-caller"}},
                ]
            },
            True,
            id="well_formed_entry_beside_a_malformed_one",
        ),
    ],
)
def test_caller_credential_headers_of_any_shape_are_read_without_raising(
    sent: Mapping[str, object], caller_failure: bool
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol", "api_key": "configured-key"}
    )

    details: Final = {"litellm_params": sent, "call_type": "acompletion"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _ORGANIZATION_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("call_type", "caller_failure"),
    [
        pytest.param("acompletion", True, id="chat_sends_the_entry"),
        pytest.param("aresponses", True, id="responses_sends_the_entry"),
        pytest.param("aembedding", False, id="embeddings_never_send_the_entry"),
        pytest.param("aimage_generation", False, id="images_never_send_the_entry"),
        pytest.param(None, False, id="unknown_route"),
    ],
)
def test_a_provider_specific_header_counts_only_on_routes_that_send_it(
    call_type: str | None, caller_failure: bool
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol", "api_key": "configured-key"}
    )
    sent: Final = {
        "provider_specific_header": {
            "custom_llm_provider": "openai",
            "extra_headers": {"OpenAI-Organization": "org-caller"},
        }
    }

    details: Final = {"litellm_params": sent, "call_type": call_type}

    assert is_caller_credential_failure(deployment, {}, details, 401, _ORGANIZATION_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("model", "entry_providers", "caller_failure"),
    [
        pytest.param(None, "openai", True, id="openai_chat_model_runs_under_openai"),
        pytest.param("openai/self-hosted-completion-model", "openai", False, id="openai_completion_model_skips_it"),
        pytest.param(
            "openai/self-hosted-completion-model",
            "text-completion-openai",
            True,
            id="openai_completion_model_runs_under_text_completion_openai",
        ),
        pytest.param(
            "text-completion-openai/self-hosted-completion-model",
            "text-completion-openai",
            True,
            id="text_completion_openai_deployment",
        ),
    ],
)
def test_a_provider_specific_header_counts_on_text_completions_for_the_provider_the_call_runs_under(
    model: str | None, entry_providers: str, caller_failure: bool
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model",
        litellm_params={
            "model": model or f"openai/{min(litellm.open_ai_chat_completion_models)}",
            "api_key": "configured-key",
        },
    )
    sent: Final = {
        "provider_specific_header": {
            "custom_llm_provider": entry_providers,
            "extra_headers": {"Authorization": "Bearer caller-value"},
        }
    }

    details: Final = {"litellm_params": sent, "call_type": "atext_completion"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("extra_headers", "entry_headers", "caller_failure"),
    [
        pytest.param(
            {"Authorization": "Bearer caller-value"},
            {"Authorization": "Bearer configured-key"},
            False,
            id="entry_puts_the_deployment_key_back_over_the_caller_value",
        ),
        pytest.param(
            {"Authorization": "Bearer configured-key"},
            {"Authorization": "Bearer caller-value"},
            True,
            id="entry_replaces_the_deployment_key_with_the_caller_value",
        ),
        pytest.param(
            {"Authorization": "Bearer caller-value"},
            {"authorization": "Bearer configured-key"},
            True,
            id="another_spelling_sends_both_values",
        ),
    ],
)
def test_a_provider_specific_header_replaces_the_same_spelled_extra_header_it_is_sent_over(
    extra_headers: Mapping[str, str], entry_headers: Mapping[str, str], caller_failure: bool
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol", "api_key": "configured-key"}
    )
    sent: Final = {
        "extra_headers": extra_headers,
        "provider_specific_header": {"custom_llm_provider": "openai", "extra_headers": entry_headers},
    }

    details: Final = {"litellm_params": sent, "call_type": "acompletion"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is caller_failure


_CONFIGURED_ENTRY: Final = {"custom_llm_provider": "openai", "extra_headers": {"Authorization": "Bearer configured-entry"}}


@pytest.mark.parametrize(
    ("router_defaults", "deployment_entry", "sent_entry", "caller_failure"),
    [
        pytest.param({"provider_specific_header": _CONFIGURED_ENTRY}, None, _CONFIGURED_ENTRY, False, id="router_default"),
        pytest.param({}, _CONFIGURED_ENTRY, _CONFIGURED_ENTRY, False, id="deployment_param"),
        pytest.param(
            {"provider_specific_header": _CONFIGURED_ENTRY},
            None,
            {"custom_llm_provider": "openai", "extra_headers": {"Authorization": "Bearer caller-value"}},
            True,
            id="caller_entry_over_a_router_default",
        ),
    ],
)
def test_a_configured_provider_specific_header_is_the_deployment_own_credential(
    router_defaults: Mapping[str, object],
    deployment_entry: Mapping[str, object] | None,
    sent_entry: Mapping[str, object],
    caller_failure: bool,
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model",
        litellm_params={
            "model": "openai/gpt-6.2-sol",
            "api_key": "configured-key",
            **({"provider_specific_header": deployment_entry} if deployment_entry is not None else {}),
        },
    )
    details: Final = {"litellm_params": {"provider_specific_header": sent_entry}, "call_type": "acompletion"}

    assert is_caller_credential_failure(deployment, router_defaults, details, 401, _KEY_REJECTED) is caller_failure


_CALLER_EXTRA_HEADER: Final = {"extra_headers": {"Authorization": "Bearer caller-value"}}


@pytest.mark.parametrize(
    ("model", "call_type", "router_defaults", "deployment_entry", "sent", "caller_failure"),
    [
        pytest.param(
            "openai/gpt-6.2-sol",
            "acompletion",
            {},
            _CONFIGURED_ENTRY,
            _CALLER_EXTRA_HEADER,
            False,
            id="deployment_entry_on_chat",
        ),
        pytest.param(
            "openai/gpt-6.2-sol",
            "acompletion",
            {"provider_specific_header": _CONFIGURED_ENTRY},
            None,
            _CALLER_EXTRA_HEADER,
            False,
            id="router_default_entry_on_chat",
        ),
        pytest.param(
            "openai/self-hosted-completion-model",
            "atext_completion",
            {},
            {"custom_llm_provider": "text-completion-openai", "extra_headers": {"Authorization": "Bearer configured"}},
            _CALLER_EXTRA_HEADER,
            False,
            id="deployment_entry_on_native_text_completions",
        ),
        pytest.param(
            "openai/gpt-6.2-sol",
            "acompletion",
            {},
            _CONFIGURED_ENTRY,
            {
                **_CALLER_EXTRA_HEADER,
                "provider_specific_header": {
                    "custom_llm_provider": "openai",
                    "extra_headers": {"Authorization": "Bearer caller-entry"},
                },
            },
            True,
            id="caller_entry_replaces_the_deployment_entry",
        ),
    ],
)
def test_a_configured_provider_specific_header_the_request_leaves_in_place_goes_out_over_a_caller_extra_header(
    model: str,
    call_type: str,
    router_defaults: Mapping[str, object],
    deployment_entry: Mapping[str, object] | None,
    sent: Mapping[str, object],
    caller_failure: bool,
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model",
        litellm_params={
            "model": model,
            "api_key": "configured-key",
            **({"provider_specific_header": deployment_entry} if deployment_entry is not None else {}),
        },
    )
    details: Final = {"litellm_params": sent, "call_type": call_type}

    assert is_caller_credential_failure(deployment, router_defaults, details, 401, _KEY_REJECTED) is caller_failure


_CONFIGURED_ORG_ENTRY: Final = {
    "custom_llm_provider": "openai",
    "extra_headers": {"OpenAI-Organization": "org-configured"},
}


@pytest.mark.parametrize(
    ("credential_values", "deployment_entry", "sent", "caller_failure"),
    [
        pytest.param(
            {"provider_specific_header": _CONFIGURED_ORG_ENTRY},
            None,
            {"extra_headers": {"OpenAI-Organization": "org-caller"}},
            False,
            id="credential_entry_goes_out_over_the_caller_extra_header",
        ),
        pytest.param(
            {"extra_headers": {"OpenAI-Organization": "org-configured"}},
            None,
            {"headers": {"OpenAI-Organization": "org-caller"}},
            False,
            id="credential_extra_header_goes_out_over_the_caller_header",
        ),
        pytest.param(
            {},
            _CONFIGURED_ORG_ENTRY,
            {"extra_headers": {"OpenAI-Organization": "org-caller"}, "provider_specific_header": None},
            True,
            id="explicit_null_entry_keeps_the_deployment_entry_off_the_wire",
        ),
    ],
)
def test_a_header_the_named_credential_fills_or_a_null_request_field_keeps_off_is_judged_as_sent(
    credential_values: Mapping[str, object],
    deployment_entry: Mapping[str, object] | None,
    sent: Mapping[str, object],
    caller_failure: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="org-credential", credential_info={}, credential_values=credential_values)],
    )
    deployment: Final = Deployment(
        model_name="shared-model",
        litellm_params={
            "model": "openai/gpt-6.2-sol",
            "api_key": "configured-key",
            "litellm_credential_name": "org-credential",
            **({"provider_specific_header": deployment_entry} if deployment_entry is not None else {}),
        },
    )
    details: Final = {"litellm_params": sent, "call_type": "acompletion"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _ORGANIZATION_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("caller_header", "call_type", "request_fields", "caller_failure"),
    [
        pytest.param("openai-organization", "acompletion", {}, True, id="other_spelling_goes_out_beside_it_on_chat"),
        pytest.param("OpenAI-Organization", "acompletion", {}, False, id="same_spelling_is_replaced_on_chat"),
        pytest.param("openai-organization", "aresponses", {}, False, id="any_spelling_is_replaced_on_responses"),
        pytest.param(
            "openai-organization", "aanthropic_messages", {}, False, id="any_spelling_is_replaced_on_messages_via_responses"
        ),
        pytest.param(
            "openai-organization",
            "aanthropic_messages",
            {"stop_sequences": ["END"]},
            True,
            id="other_spelling_goes_out_beside_it_on_messages_via_chat",
        ),
    ],
)
def test_a_caller_header_the_deployment_extra_headers_set_is_judged_by_how_the_route_merges_them(
    caller_header: str, call_type: str, request_fields: Mapping[str, object], caller_failure: bool
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model",
        litellm_params={
            "model": "openai/gpt-6.2-sol",
            "api_key": "configured-key",
            "extra_headers": {"OpenAI-Organization": "org-configured"},
        },
    )
    details: Final = {
        "litellm_params": {"headers": {caller_header: "org-caller"}, **request_fields},
        "call_type": call_type,
    }

    assert is_caller_credential_failure(deployment, {}, details, 401, _ORGANIZATION_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("model", "route_all_chat_to_responses", "caller_failure"),
    [
        pytest.param("openai/responses/gpt-6.2-sol", False, False, id="responses_prefix_model"),
        pytest.param("openai/gpt-6.2-sol", True, False, id="all_openai_chat_routed_to_responses"),
        pytest.param("openai/gpt-6.2-sol", False, True, id="chat_completions"),
    ],
)
def test_a_chat_call_litellm_runs_on_responses_replaces_a_caller_header_in_any_letter_case(
    model: str, route_all_chat_to_responses: bool, caller_failure: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "route_all_chat_openai_to_responses", route_all_chat_to_responses)
    deployment: Final = Deployment(
        model_name="shared-model",
        litellm_params={
            "model": model,
            "api_key": "configured-key",
            "extra_headers": {"OpenAI-Organization": "org-configured"},
        },
    )
    details: Final = {
        "litellm_params": {"headers": {"openai-organization": "org-caller"}},
        "call_type": "acompletion",
    }

    assert is_caller_credential_failure(deployment, {}, details, 401, _ORGANIZATION_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("caller_org", "call_type", "caller_failure"),
    [
        pytest.param("org-process", "acompletion", False, id="chat_sends_the_process_org"),
        pytest.param("org-caller", "acompletion", True, id="chat_caller_sends_its_own_org"),
        pytest.param("org-process", "aresponses", True, id="responses_sends_no_process_org"),
        pytest.param("org-process", "aembedding", True, id="embeddings_send_no_process_org"),
        pytest.param("org-process", "aimage_generation", True, id="images_send_no_process_org"),
    ],
)
@pytest.mark.parametrize("source", ["litellm.organization", "OPENAI_ORGANIZATION"])
def test_a_caller_org_header_equal_to_the_process_org_counts_as_the_deployment_own_only_where_it_is_sent(
    caller_org: str, call_type: str, caller_failure: bool, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "organization", "org-process" if source == "litellm.organization" else None)
    if source == "OPENAI_ORGANIZATION":
        monkeypatch.setenv("OPENAI_ORGANIZATION", "org-process")
    else:
        monkeypatch.delenv("OPENAI_ORGANIZATION", raising=False)
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol", "api_key": "configured-key"}
    )
    details: Final = {
        "litellm_params": {"extra_headers": {"OpenAI-Organization": caller_org}},
        "call_type": call_type,
    }

    assert is_caller_credential_failure(deployment, {}, details, 401, _ORGANIZATION_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("reasoning_summary", "caller_failure"),
    [
        pytest.param(None, False, id="chat_completions_send_the_process_org"),
        pytest.param("auto", True, id="summary_sends_the_chat_call_to_responses_which_sends_none"),
    ],
)
def test_a_reasoning_summary_that_sends_a_chat_call_to_responses_keeps_the_process_org_off_the_wire(
    reasoning_summary: str | None, caller_failure: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "organization", "org-process")
    monkeypatch.setattr(litellm, "route_all_chat_openai_to_responses", False)
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol", "api_key": "configured-key"}
    )
    details: Final = {
        "litellm_params": {
            "extra_headers": {"OpenAI-Organization": "org-process"},
            "reasoning_effort": "high",
            **({"reasoning_summary": reasoning_summary} if reasoning_summary is not None else {}),
        },
        "call_type": "acompletion",
    }

    assert is_caller_credential_failure(deployment, {}, details, 401, _ORGANIZATION_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("call_type", "caller_failure"),
    [
        pytest.param("acompletion", False, id="chat_sends_the_deployment_org"),
        pytest.param("aimage_generation", False, id="images_send_the_deployment_org"),
        pytest.param("aresponses", True, id="responses_sends_no_deployment_org"),
        pytest.param("aembedding", True, id="embeddings_send_no_deployment_org"),
    ],
)
def test_a_caller_org_header_equal_to_the_deployment_org_counts_as_the_deployment_own_only_where_it_is_sent(
    call_type: str, caller_failure: bool
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model",
        litellm_params={"model": "openai/gpt-6.2-sol", "api_key": "configured-key", "organization": "org-configured"},
    )
    details: Final = {
        "litellm_params": {"extra_headers": {"OpenAI-Organization": "org-configured"}},
        "call_type": call_type,
    }

    assert is_caller_credential_failure(deployment, {}, details, 401, _ORGANIZATION_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("caller_key", "caller_failure"),
    [
        pytest.param("process-revoked-key", False, id="caller_sends_the_process_key"),
        pytest.param("caller-key", True, id="caller_sends_its_own_key"),
    ],
)
def test_a_caller_key_header_equal_to_the_process_key_a_keyless_deployment_uses_is_the_deployment_own(
    caller_key: str, caller_failure: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setenv("OPENAI_API_KEY", "process-revoked-key")
    deployment: Final = Deployment(model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol"})
    details: Final = {
        "litellm_params": {"extra_headers": {"Authorization": f"Bearer {caller_key}"}},
        "call_type": "acompletion",
    }

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is caller_failure


@pytest.mark.parametrize(
    "api_key",
    [
        pytest.param("os.environ/QA_DEPLOYMENT_KEY", id="env_reference"),
        pytest.param("oidc/env/QA_DEPLOYMENT_KEY", id="oidc_env_reference"),
    ],
)
def test_a_caller_forwarding_the_key_a_deployment_reference_resolves_to_is_not_blamed(
    api_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_DEPLOYMENT_KEY", "deployment-revoked-key")
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol", "api_key": api_key}
    )
    details: Final = {
        "litellm_params": {"extra_headers": {"Authorization": "Bearer deployment-revoked-key"}},
        "call_type": "acompletion",
    }

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is False


@pytest.mark.parametrize(
    ("model", "header", "call_type", "caller_failure"),
    [
        pytest.param("openai/gpt-6.2-sol", "OpenAI-Organization", "acompletion", True, id="openai_chat"),
        pytest.param("openai/gpt-6.2-sol", "OpenAI-Organization", "aembedding", True, id="openai_embeddings"),
        pytest.param("openai/gpt-6.2-sol", "OpenAI-Organization", "aanthropic_messages", True, id="openai_messages"),
        pytest.param("openai/gpt-6.2-sol", "OpenAI-Organization", "amoderation", False, id="openai_moderation"),
        pytest.param("openai/gpt-6.2-sol", "OpenAI-Organization", "aspeech", False, id="openai_speech"),
        pytest.param("openai/gpt-6.2-sol", "OpenAI-Organization", "aimage_generation", True, id="openai_images"),
        pytest.param("gemini/gemini-4-neon", "x-goog-api-key", "acompletion", True, id="gemini_chat"),
        pytest.param("gemini/gemini-4-neon", "x-goog-api-key", "aembedding", True, id="gemini_embeddings"),
        pytest.param("gemini/gemini-4-neon", "x-goog-api-key", "aimage_generation", False, id="gemini_images"),
        pytest.param("gemini/gemini-4-neon", "x-goog-api-key", "agenerate_content", False, id="gemini_native"),
        pytest.param("anthropic/claude-opus-5-5", "x-api-key", "aanthropic_messages", True, id="anthropic_messages"),
        pytest.param("anthropic/claude-opus-5-5", "x-api-key", "acompletion", False, id="anthropic_chat"),
        pytest.param(
            "anthropic/claude-opus-5-5", "Authorization", "aanthropic_messages", True, id="anthropic_messages_bearer"
        ),
    ],
)
def test_a_caller_credential_header_counts_only_on_routes_that_send_it(
    model: str, header: str, call_type: str, caller_failure: bool
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": model, "api_key": "configured-key"}
    )
    details: Final = {"litellm_params": {"extra_headers": {header: "caller-value"}}, "call_type": call_type}

    assert is_caller_credential_failure(deployment, {}, details, 401, _ORGANIZATION_REJECTED) is caller_failure


_KEY_REJECTED: Final = litellm.AuthenticationError(
    message="Incorrect API key provided", llm_provider="openai", model="m"
)


@pytest.mark.parametrize(
    ("model", "header", "call_type", "rejection"),
    [
        pytest.param("openai/gpt-6.2-sol", "authorization", "acompletion", _KEY_REJECTED, id="openai_chat_key"),
        pytest.param(
            "openai/gpt-6.2-sol", "openai-organization", "acompletion", _ORGANIZATION_REJECTED, id="openai_chat_org"
        ),
        pytest.param("openai/gpt-6.2-sol", "AUTHORIZATION", "aembedding", _KEY_REJECTED, id="openai_embeddings"),
        pytest.param("openai/gpt-6.2-sol", "authorization", "aanthropic_messages", _KEY_REJECTED, id="openai_messages"),
        pytest.param("openai/gpt-6.2-sol", "authorization", "aresponses", _KEY_REJECTED, id="openai_responses"),
        pytest.param("gemini/gemini-4-neon", "X-Goog-Api-Key", "acompletion", _KEY_REJECTED, id="gemini_chat"),
        pytest.param("anthropic/claude-opus-5-5", "X-Api-Key", "aanthropic_messages", _KEY_REJECTED, id="anthropic"),
    ],
)
def test_a_caller_header_counts_in_any_spelling_because_a_second_spelling_still_reaches_the_provider(
    model: str, header: str, call_type: str, rejection: object
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": model, "api_key": "configured-key"}
    )
    details: Final = {"litellm_params": {"extra_headers": {header: "caller-value"}}, "call_type": call_type}

    assert is_caller_credential_failure(deployment, {}, details, 401, rejection) is True


@pytest.mark.parametrize(
    ("model", "header", "call_type", "field"),
    [
        pytest.param("openai/gpt-6.2-sol", "Authorization", "acompletion", "extra_headers", id="openai_chat"),
        pytest.param("openai/gpt-6.2-sol", "Authorization", "aembedding", "headers", id="openai_embeddings"),
        pytest.param("anthropic/claude-opus-5-5", "x-api-key", "aanthropic_messages", "extra_headers", id="anthropic"),
    ],
)
@pytest.mark.parametrize("blank", ["", "   "], ids=["empty", "whitespace"])
def test_a_blank_caller_key_header_counts_because_it_replaces_the_deployment_key(
    model: str, header: str, call_type: str, field: str, blank: str
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": model, "api_key": "configured-key"}
    )
    details: Final = {"litellm_params": {field: {header: blank}}, "call_type": call_type}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is True


def test_a_blank_deployment_header_still_overrides_a_caller_headers_entry() -> None:
    deployment: Final = Deployment(
        model_name="shared-model",
        litellm_params={"model": "openai/gpt-6.2-sol", "api_key": "configured-key", "extra_headers": {"Authorization": ""}},
    )
    details: Final = {"litellm_params": {"headers": {"Authorization": ""}}, "call_type": "acompletion"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is False


@pytest.mark.parametrize("field", ["extra_headers", "headers"])
def test_a_blank_router_default_header_is_the_deployment_own_credential(field: str) -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "anthropic/claude-opus-5-5", "api_key": "configured-key"}
    )
    router_defaults: Final = {field: {"x-api-key": ""}}
    details: Final = {"litellm_params": {field: {"x-api-key": ""}}, "call_type": "aanthropic_messages"}

    assert is_caller_credential_failure(deployment, router_defaults, details, 401, _KEY_REJECTED) is False


def test_a_caller_headers_entry_under_a_router_default_extra_header_does_not_count() -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "anthropic/claude-opus-5-5", "api_key": "configured-key"}
    )
    router_defaults: Final = {"extra_headers": {"x-api-key": "default-key"}}
    sent: Final = {"extra_headers": {"x-api-key": "default-key"}, "headers": {"x-api-key": "caller-key"}}
    details: Final = {"litellm_params": sent, "call_type": "aanthropic_messages"}

    assert is_caller_credential_failure(deployment, router_defaults, details, 401, _KEY_REJECTED) is False


def test_a_whitespace_caller_value_matches_the_blank_one_the_deployment_sends() -> None:
    deployment: Final = Deployment(
        model_name="shared-model",
        litellm_params={"model": "anthropic/claude-opus-5-5", "api_key": "configured-key", "headers": {"x-api-key": ""}},
    )
    details: Final = {"litellm_params": {"extra_headers": {"x-api-key": "   "}}, "call_type": "aanthropic_messages"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is False


@pytest.mark.parametrize(
    ("model", "call_type"),
    [
        pytest.param("anthropic/claude-opus-5-5", "acompletion", id="anthropic_chat"),
        pytest.param("gemini/gemini-4-neon", "acompletion", id="gemini_chat"),
        pytest.param("gemini/gemini-4-neon", "aembedding", id="gemini_embeddings"),
        pytest.param("gemini/gemini-4-neon", "aresponses", id="gemini_responses"),
    ],
)
@pytest.mark.parametrize("bearer", ["Bearer caller-token", ""], ids=["bearer", "blank"])
def test_a_caller_authorization_sent_beside_the_deployment_key_header_leaves_the_deployment_blamed(
    model: str, call_type: str, bearer: str
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": model, "api_key": "revoked-key"}
    )
    details: Final = {"litellm_params": {"extra_headers": {"Authorization": bearer}}, "call_type": call_type}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is False


@pytest.mark.parametrize("bearer", ["Bearer caller-token", "", "   "], ids=["bearer", "blank", "whitespace"])
def test_a_caller_authorization_on_native_messages_replaces_the_deployment_key(bearer: str) -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "anthropic/claude-opus-5-5", "api_key": "configured-key"}
    )
    details: Final = {"litellm_params": {"headers": {"Authorization": bearer}}, "call_type": "aanthropic_messages"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is True


@pytest.mark.parametrize(
    ("model", "own_credential", "header", "call_type"),
    [
        pytest.param(
            "openai/gpt-6.2-sol",
            {"oauth_client_credentials": True},
            "Authorization",
            "acompletion",
            id="openai_oauth_client_credentials",
        ),
        pytest.param(
            "anthropic/claude-opus-5-5",
            {"api_key": "-".join(("sk", "ant", "oat01", "configured"))},
            "x-api-key",
            "aanthropic_messages",
            id="anthropic_claude_oauth_token",
        ),
    ],
)
@pytest.mark.parametrize("source", ["router_defaults", "named_credential", "router_default_credential_name"])
def test_a_deployment_own_credential_set_outside_its_params_still_drops_the_caller_key_header(
    model: str,
    own_credential: Mapping[str, object],
    header: str,
    call_type: str,
    source: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="shared-credential", credential_info={}, credential_values={**own_credential})],
    )
    deployment: Final = Deployment(
        model_name="shared-model",
        litellm_params={
            "model": model,
            **({"litellm_credential_name": "shared-credential"} if source == "named_credential" else {}),
        },
    )
    router_defaults: Final = {
        "router_defaults": {**own_credential},
        "router_default_credential_name": {"litellm_credential_name": "shared-credential"},
    }.get(source, {})
    details: Final = {"litellm_params": {"extra_headers": {header: "caller-key"}}, "call_type": call_type}

    assert is_caller_credential_failure(deployment, router_defaults, details, 401, _KEY_REJECTED) is False


@pytest.mark.parametrize(
    ("openai_api_key", "caller_failure"),
    [pytest.param(None, False, id="identity_token_replaces_the_caller_key"), pytest.param("env-key", True, id="env_key")],
)
def test_a_caller_authorization_does_not_count_when_env_workload_identity_sends_its_own_token(
    openai_api_key: str | None, caller_failure: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_IDENTITY_PROVIDER_ID", "provider")
    monkeypatch.setenv("OPENAI_SERVICE_ACCOUNT_ID", "service-account")
    monkeypatch.setenv("OPENAI_IDENTITY_TOKEN_FILE", "/var/run/token")
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    if openai_api_key is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", openai_api_key)
    deployment: Final = Deployment(model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol"})
    details: Final = {"litellm_params": {"extra_headers": {"Authorization": "caller-token"}}, "call_type": "acompletion"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is caller_failure


@pytest.mark.parametrize(
    "api_key",
    [
        pytest.param("oidc/env/QA_CLAUDE_OAUTH_TOKEN", id="oidc_reference_to_a_claude_token"),
        pytest.param("os.environ/oidc/env/QA_UNSET_REFERENCE", id="unreadable_reference"),
    ],
)
def test_a_caller_x_api_key_does_not_count_when_the_deployment_key_reference_is_a_claude_token_or_unreadable(
    api_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_CLAUDE_OAUTH_TOKEN", _CLAUDE_OAUTH_TOKEN)
    monkeypatch.delenv("QA_UNSET_REFERENCE", raising=False)
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "anthropic/claude-opus-5-5", "api_key": api_key}
    )
    details: Final = {"litellm_params": {"extra_headers": {"x-api-key": "caller-key"}}, "call_type": "aanthropic_messages"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is False


def test_a_caller_x_api_key_counts_when_the_deployment_own_key_beats_a_router_default_claude_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="claude-oauth", credential_info={}, credential_values={"api_key": _CLAUDE_OAUTH_TOKEN}
            )
        ],
    )
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "anthropic/claude-opus-5-5", "api_key": "configured-key"}
    )
    router_defaults: Final = {"litellm_credential_name": "claude-oauth"}
    details: Final = {"litellm_params": {"extra_headers": {"x-api-key": "caller-key"}}, "call_type": "aanthropic_messages"}

    assert is_caller_credential_failure(deployment, router_defaults, details, 401, _KEY_REJECTED) is True


def test_a_router_default_identity_credential_replacing_the_deployment_one_drops_the_caller_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_IDENTITY_TOKEN_FILE", "/var/run/token")
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_IDENTITY_PROVIDER_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("OPENAI_SERVICE_ACCOUNT_ID", raising=False)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="identity",
                credential_info={},
                credential_values={"openai_identity_provider_id": "provider", "openai_service_account_id": "sa"},
            ),
            CredentialItem(credential_name="static", credential_info={}, credential_values={"api_key": "static-key"}),
        ],
    )
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol", "litellm_credential_name": "static"}
    )
    router_defaults: Final = {"litellm_credential_name": "identity"}
    details: Final = {"litellm_params": {"extra_headers": {"Authorization": "caller-token"}}, "call_type": "acompletion"}

    assert is_caller_credential_failure(deployment, router_defaults, details, 401, _KEY_REJECTED) is False


@pytest.mark.parametrize(
    ("cached_token", "caller_failure"),
    [
        pytest.param(None, False, id="uncached_keeps_the_old_cooldown"),
        pytest.param("plain-provider-key", True, id="cached_plain_key"),
    ],
)
def test_a_remote_oidc_key_reference_is_read_only_from_the_token_cache(
    cached_token: str | None, caller_failure: bool
) -> None:
    from litellm.secret_managers.main import oidc_cache

    reference: Final = "oidc/azure/api://claude-gateway"
    if cached_token is not None:
        oidc_cache.set_cache(key=reference, value=cached_token)
    try:
        deployment: Final = Deployment(
            model_name="shared-model", litellm_params={"model": "anthropic/claude-opus-5-5", "api_key": reference}
        )
        details: Final = {
            "litellm_params": {"extra_headers": {"x-api-key": "caller-key"}},
            "call_type": "aanthropic_messages",
        }

        assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is caller_failure
    finally:
        oidc_cache.delete_cache(key=reference)


@pytest.mark.parametrize(
    ("model", "header", "call_type"),
    [
        pytest.param("openai/gpt-6.2-sol", "Authorization", "acompletion", id="openai_chat"),
        pytest.param("openai/gpt-6.2-sol", "Authorization", "aembedding", id="openai_embeddings"),
        pytest.param("gemini/gemini-4-neon", "x-goog-api-key", "acompletion", id="gemini_chat"),
    ],
)
@pytest.mark.parametrize("api_key", ["oidc/env/QA_UNSET_DEPLOYMENT_KEY", "os.environ/QA_UNSET_DEPLOYMENT_KEY"])
def test_a_deployment_key_reference_that_cannot_be_read_keeps_the_deployment_blamed(
    model: str, header: str, call_type: str, api_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("QA_UNSET_DEPLOYMENT_KEY", raising=False)
    deployment: Final = Deployment(model_name="shared-model", litellm_params={"model": model, "api_key": api_key})
    details: Final = {"litellm_params": {"extra_headers": {header: "caller-key"}}, "call_type": call_type}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is False


_PROJECT_REJECTED_IN_MESSAGE: Final = litellm.AuthenticationError(
    message="Error code: 401 - {'error': {'code': 'invalid_project'}}", llm_provider="openai", model="m"
)
_UNNAMED_REJECTION: Final = litellm.AuthenticationError(message="401 unauthorized", llm_provider="openai", model="m")
_PROJECT_MISMATCHED: Final = litellm.AuthenticationError(
    message="OpenAI-Project header should match project for API key",
    llm_provider="openai",
    model="gpt-6.2-sol",
    body={"code": "mismatched_project"},
)


@pytest.mark.parametrize(
    ("sent", "rejection", "caller_failure"),
    [
        pytest.param({"organization": "org-caller"}, _ORGANIZATION_REJECTED, True, id="body_org_account_code"),
        pytest.param({"organization": "org-caller"}, _UNNAMED_REJECTION, True, id="body_org_unnamed_rejection"),
        pytest.param({"organization": "org-caller"}, _KEY_REJECTED, False, id="body_org_key_rejection"),
        pytest.param(
            {"extra_headers": {"OpenAI-Organization": "org-caller"}},
            _ORGANIZATION_REJECTED,
            True,
            id="org_header_account_code",
        ),
        pytest.param(
            {"extra_headers": {"OpenAI-Project": "proj-caller"}},
            _PROJECT_REJECTED_IN_MESSAGE,
            True,
            id="project_header_code_kept_only_in_the_message",
        ),
        pytest.param(
            {"extra_headers": {"OpenAI-Project": "proj-caller"}},
            _PROJECT_MISMATCHED,
            True,
            id="project_header_naming_a_project_the_key_is_not_in",
        ),
        pytest.param(
            {"organization": "org-caller", "extra_headers": {"authorization": "caller-token"}},
            _KEY_REJECTED,
            True,
            id="body_org_beside_a_caller_key_header_in_another_spelling",
        ),
        pytest.param(
            {"extra_headers": {"OpenAI-Organization": "org-caller"}},
            _UNNAMED_REJECTION,
            False,
            id="org_header_unnamed_rejection",
        ),
        pytest.param(
            {"extra_headers": {"OpenAI-Organization": "org-caller"}}, _KEY_REJECTED, False, id="org_header_key_rejection"
        ),
        pytest.param({"extra_headers": {"OpenAI-Organization": "org-caller"}}, None, False, id="org_header_no_exception"),
        pytest.param(
            {"extra_headers": {"OpenAI-Project": "proj-caller"}},
            _ORGANIZATION_REJECTED,
            False,
            id="project_header_when_the_organization_was_rejected",
        ),
        pytest.param(
            {"extra_headers": {"OpenAI-Organization": "org-caller"}},
            _PROJECT_REJECTED_IN_MESSAGE,
            False,
            id="org_header_when_the_project_was_rejected",
        ),
    ],
)
def test_a_caller_organization_is_blamed_by_what_the_provider_rejected(
    sent: Mapping[str, object], rejection: object, caller_failure: bool
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol", "api_key": "configured-key"}
    )
    details: Final = {"litellm_params": sent, "call_type": "acompletion"}

    assert is_caller_credential_failure(deployment, {}, details, 401, rejection) is caller_failure


def test_a_native_messages_entry_does_not_count_on_the_openai_messages_bridge() -> None:
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol", "api_key": "configured-key"}
    )
    sent: Final = {
        "provider_specific_header": {
            "custom_llm_provider": "openai",
            "native_anthropic_messages_only": True,
            "extra_headers": {"Authorization": "caller-token"},
        }
    }
    details: Final = {"litellm_params": sent, "call_type": "aanthropic_messages"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _ORGANIZATION_REJECTED) is False


@pytest.mark.parametrize(
    ("litellm_params", "handler_flag", "caller_failure"),
    [
        pytest.param({"model": "openai/gpt-6.2-sol", "api_key": "configured-key"}, None, True, id="caller_key_sent"),
        pytest.param(
            {"model": "openai/gpt-6.2-sol", "api_key": "configured-key", "oauth_client_credentials": True},
            None,
            False,
            id="oauth_client_credentials_deployment",
        ),
        pytest.param(
            {"model": "openai/gpt-6.2-sol", "api_key": "configured-key"}, "true", False, id="experimental_http_handler"
        ),
        pytest.param(
            {"model": "openai/gpt-6.2-sol", "openai_identity_token_file": "/var/run/token"},
            None,
            False,
            id="openai_workload_identity_deployment",
        ),
    ],
)
def test_a_caller_authorization_counts_only_when_the_deployment_does_not_send_its_own(
    litellm_params: Mapping[str, object],
    handler_flag: str | None,
    caller_failure: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if handler_flag is not None:
        monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", handler_flag)
    deployment: Final = Deployment(model_name="shared-model", litellm_params={**litellm_params})
    sent: Final = {"extra_headers": {"Authorization": "caller-token"}}
    details: Final = {"litellm_params": sent, "call_type": "acompletion"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("call_type", "caller_failure"),
    [
        pytest.param("acompletion", False, id="chat_runs_on_the_handler"),
        pytest.param("atext_completion", False, id="text_completions_of_a_chat_model_run_on_the_handler"),
        pytest.param("aresponses", False, id="responses_can_bridge_to_chat"),
        pytest.param("aanthropic_messages", False, id="messages_can_bridge_to_chat"),
        pytest.param("aembedding", True, id="embeddings_keep_the_caller_key"),
    ],
)
def test_the_experimental_openai_handler_drops_a_caller_authorization_on_every_route_that_can_reach_it(
    call_type: str, caller_failure: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", "true")
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol", "api_key": "configured-key"}
    )
    details: Final = {"litellm_params": {"extra_headers": {"Authorization": "caller-token"}}, "call_type": call_type}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("call_type", "caller_failure"),
    [
        pytest.param("acompletion", False, id="chat_sends_the_proxy_auth_token"),
        pytest.param("aembedding", False, id="embeddings_send_the_proxy_auth_token"),
        pytest.param("aresponses", False, id="responses_can_bridge_to_chat"),
        pytest.param("aimage_generation", True, id="images_send_the_caller_key"),
    ],
)
def test_the_sdk_proxy_auth_token_replaces_a_caller_authorization_on_the_routes_that_send_it(
    call_type: str, caller_failure: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "proxy_auth", object())
    deployment: Final = Deployment(
        model_name="shared-model", litellm_params={"model": "openai/gpt-6.2-sol", "api_key": "configured-key"}
    )
    details: Final = {"litellm_params": {"extra_headers": {"Authorization": "caller-token"}}, "call_type": call_type}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("litellm_params", "caller_failure"),
    [
        pytest.param({"model": "anthropic/claude-opus-5-5", "api_key": "configured-key"}, True, id="static_key"),
        pytest.param(
            {"model": "anthropic/claude-opus-5-5", "anthropic_identity_token_file": "/var/run/token"},
            False,
            id="workload_identity_deployment",
        ),
    ],
)
def test_a_caller_x_api_key_on_messages_counts_only_when_the_deployment_does_not_mint_its_own(
    litellm_params: Mapping[str, object], caller_failure: bool
) -> None:
    deployment: Final = Deployment(model_name="shared-model", litellm_params={**litellm_params})
    sent: Final = {"extra_headers": {"x-api-key": "caller-key"}}
    details: Final = {"litellm_params": sent, "call_type": "aanthropic_messages"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is caller_failure


_CLAUDE_OAUTH_TOKEN: Final = "-".join(("sk", "ant", "oat01", "configured"))


@pytest.mark.parametrize(
    ("litellm_params", "caller_failure"),
    [
        pytest.param(
            {"model": "anthropic/claude-opus-5-5", "api_key": _CLAUDE_OAUTH_TOKEN}, False, id="claude_oauth_token_key"
        ),
        pytest.param(
            {"model": "anthropic/claude-opus-5-5", "api_key": "os.environ/QA_CLAUDE_OAUTH_TOKEN"},
            False,
            id="claude_oauth_token_from_the_environment",
        ),
        pytest.param(
            {"model": "anthropic/claude-opus-5-5", "anthropic_auth_type": "claude_subscription"},
            False,
            id="claude_subscription_deployment",
        ),
    ],
)
def test_a_caller_x_api_key_does_not_count_when_the_deployment_sends_its_claude_token(
    litellm_params: Mapping[str, object], caller_failure: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_CLAUDE_OAUTH_TOKEN", _CLAUDE_OAUTH_TOKEN)
    deployment: Final = Deployment(model_name="shared-model", litellm_params={**litellm_params})
    sent: Final = {"extra_headers": {"x-api-key": "caller-key"}}
    details: Final = {"litellm_params": sent, "call_type": "aanthropic_messages"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is caller_failure


@pytest.mark.parametrize(
    ("sent", "caller_failure"),
    [
        pytest.param({"headers": {"Authorization": "caller-token"}}, False, id="headers_field_under_deployment_header"),
        pytest.param({"extra_headers": {"Authorization": "caller-token"}}, True, id="extra_headers_replace_deployment"),
        pytest.param(
            {"extra_headers": {"X-Trace": "trace"}, "headers": {"Authorization": "caller-token"}},
            True,
            id="caller_extra_headers_replace_the_deployment_ones_so_headers_reach",
        ),
    ],
)
def test_a_caller_header_the_deployment_extra_headers_override_does_not_count(
    sent: Mapping[str, object], caller_failure: bool
) -> None:
    deployment: Final = Deployment(
        model_name="shared-model",
        litellm_params={"model": "openai/gpt-6.2-sol", "extra_headers": {"Authorization": "deployment-token"}},
    )
    details: Final = {"litellm_params": sent, "call_type": "acompletion"}

    assert is_caller_credential_failure(deployment, {}, details, 401, _KEY_REJECTED) is caller_failure

