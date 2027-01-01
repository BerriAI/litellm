import asyncio
import itertools
import json
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Final, TypeAlias
from unittest.mock import AsyncMock, patch

import pytest

import litellm
from litellm.constants import SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.router_api import ChangeSet
from litellm.router_utils.pre_call_checks.deployment_affinity_check import (
    DeploymentAffinityCheck,
)
from tests.unit.redis.stores.router_session_pins_memory import memory_pins


@pytest.fixture(autouse=True)
def isolate_litellm_router_state():
    saved = {
        name: getattr(litellm, name).copy()
        if isinstance(getattr(litellm, name, None), list)
        else getattr(litellm, name, None)
        for name in (
            "callbacks",
            "input_callback",
            "success_callback",
            "failure_callback",
            "_async_input_callback",
            "_async_success_callback",
            "_async_failure_callback",
            "model_fallbacks",
            "cache",
        )
        if hasattr(litellm, name)
    }
    yield
    for name, value in saved.items():
        setattr(litellm, name, value)


class MockResponse:
    def __init__(self, json_data, status_code):
        self._json_data = json_data
        self.status_code = status_code
        self.text = json.dumps(json_data)
        self.headers = {}

    def json(self):
        return self._json_data


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["session_affinity", "encrypted_content_affinity"])
async def test_runtime_model_group_affinity_replaces_overrides(flag: str) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat",
                "litellm_params": {"model": "openai/gpt-4.1-mini", "api_key": "fake-api-key", "weight": weight},
                "model_info": {"id": deployment_id},
            }
            for deployment_id, weight in (("pinned", 0), ("default", 1))
        ],
    )
    try:
        pins: Final = router.health().session_pins
        key: Final = DeploymentAffinityCheck.get_session_affinity_cache_key("chat", "session", None)
        await pins.set(key, {"model_id": "pinned"}, 3600)
        wrapped: Final = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("opaque-content", "pinned")
        reasoning: Final[list[object]] = [{"type": "reasoning", "encrypted_content": wrapped}]

        async def pick() -> str:
            deployment: Final = await router.select(
                "chat",
                {"metadata": {"session_id": "session"}} if flag == "session_affinity" else {"input": reasoning},
                input=reasoning if flag == "encrypted_content_affinity" else None,
            )
            assert isinstance(deployment, Mapping)
            return str(deployment["model_info"]["id"])

        assert await pick() == "default"
        config: Final = {"chat": [flag]}
        router.apply(ChangeSet(settings={"model_group_affinity_config": config}))
        assert await pick() == "pinned"
        assert router.settings().as_dict()["model_group_affinity_config"] == config

        router.apply(ChangeSet(settings={"model_group_affinity_config": {}}))
        assert await pick() == "default"
        router.apply(ChangeSet(settings={"model_group_affinity_config": config}))
        assert await pick() == "pinned"
        router.apply(ChangeSet(settings={"optional_pre_call_checks": [flag], "model_group_affinity_config": {"chat": []}}))
        assert await pick() == ("default" if flag == "session_affinity" else "pinned")
        router.apply(ChangeSet(settings={"model_group_affinity_config": {}}))
        assert await pick() == "pinned"
    finally:
        router.retire()


@pytest.mark.asyncio
async def test_async_user_key_affinity_routes_to_same_deployment():
    """
    When deployment_affinity is enabled, subsequent requests from the same user key
    should route to the same deployment (even if the routing strategy would pick another).
    """
    mock_response_data = {
        "id": "resp_mock-resp-123",
        "object": "response",
        "created_at": 1741476542,
        "status": "completed",
        "model": "azure/computer-use-preview",
        "output": [
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello there!", "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {
            "input_tokens": 5,
            "output_tokens": 10,
            "total_tokens": 15,
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "text": {"format": {"type": "text"}},
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "max_output_tokens": None,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "truncation": "disabled",
        "user": None,
    }

    router = litellm.Router(
        model_list=[
            {
                "model_name": "azure-computer-use-preview",
                "litellm_params": {
                    "model": "azure/computer-use-preview-1",
                    "api_key": "mock-api-key-1",
                    "api_version": "mock-api-version",
                    "api_base": "https://mock-endpoint-1.openai.azure.com",
                },
                # Required for stable affinity scoping across multiple Azure deployments
                "model_info": {"base_model": "computer-use-preview"},
            },
            {
                "model_name": "azure-computer-use-preview",
                "litellm_params": {
                    "model": "azure/computer-use-preview-2",
                    "api_key": "mock-api-key-2",
                    "api_version": "mock-api-version-2",
                    "api_base": "https://mock-endpoint-2.openai.azure.com",
                },
                "model_info": {"base_model": "computer-use-preview"},
            },
        ],
        optional_pre_call_checks=["deployment_affinity"],
    )

    model_group = "azure-computer-use-preview"
    user_api_key_hash = "test-user-key-1"

    # Deterministic routing: first selection uses seq[0], second selection attempts seq[1]
    # unless the list has been filtered to length=1 by deployment affinity.
    choice_calls: Final = itertools.count(1)

    def deterministic_choice(seq: Sequence[dict[str, object]]) -> dict[str, object]:
        if next(choice_calls) == 1:
            return seq[0]
        return seq[1] if len(seq) > 1 else seq[0]

    with (
        patch(
            "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
            new_callable=AsyncMock,
        ) as mock_post,
        patch(
            "litellm.router_strategy.simple_shuffle.random.choice",
            side_effect=deterministic_choice,
        ),
    ):
        mock_post.return_value = MockResponse(mock_response_data, 200)

        first_response = await router.aresponses(
            model=model_group,
            input="Hello, how are you?",
            truncation="auto",
            litellm_metadata={"user_api_key_hash": user_api_key_hash},
        )
        first_model_id = first_response._hidden_params["model_id"]

        # If affinity works, second request should be pinned to the same deployment
        # even though deterministic_choice would pick the other deployment when len(seq)>1.
        second_response = await router.aresponses(
            model=model_group,
            input="Follow-up question",
            truncation="auto",
            litellm_metadata={"user_api_key_hash": user_api_key_hash},
        )
        assert second_response._hidden_params["model_id"] == first_model_id


@pytest.mark.asyncio
async def test_async_user_key_affinity_routes_with_model_group_alias():
    """
    When Router model_group_alias is used, the requested model group (alias) can differ
    from the internally-routed model group. Deployment affinity should still stick.
    """
    mock_response_data = {
        "id": "resp_mock-resp-alias",
        "object": "response",
        "created_at": 1741476542,
        "status": "completed",
        "model": "azure/computer-use-preview",
        "output": [
            {
                "type": "message",
                "id": "msg_alias",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Alias Response"}],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
        "text": {"format": {"type": "text"}},
        "error": None,
        "previous_response_id": None,
    }

    canonical_model_group = "azure-computer-use-preview"
    alias_model_group = "azure-computer-use-preview-alias"
    user_api_key_hash = "test-user-key-alias"

    router = litellm.Router(
        model_list=[
            {
                "model_name": canonical_model_group,
                "litellm_params": {
                    "model": "azure/computer-use-preview-1",
                    "api_key": "mock-api-key-1",
                    "api_version": "mock-api-version",
                    "api_base": "https://mock-endpoint-1.openai.azure.com",
                },
                "model_info": {"base_model": "computer-use-preview"},
            },
            {
                "model_name": canonical_model_group,
                "litellm_params": {
                    "model": "azure/computer-use-preview-2",
                    "api_key": "mock-api-key-2",
                    "api_version": "mock-api-version-2",
                    "api_base": "https://mock-endpoint-2.openai.azure.com",
                },
                "model_info": {"base_model": "computer-use-preview"},
            },
        ],
        model_group_alias={alias_model_group: canonical_model_group},
        optional_pre_call_checks=["deployment_affinity"],
    )

    choice_calls = {"count": 0}

    def deterministic_choice(seq):
        choice_calls["count"] += 1
        if choice_calls["count"] == 1:
            return seq[0]
        return seq[1] if len(seq) > 1 else seq[0]

    with (
        patch(
            "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
            new_callable=AsyncMock,
        ) as mock_post,
        patch(
            "litellm.router_strategy.simple_shuffle.random.choice",
            side_effect=deterministic_choice,
        ),
    ):
        mock_post.return_value = MockResponse(mock_response_data, 200)

        first_response = await router.aresponses(
            model=alias_model_group,
            input="Hello",
            truncation="auto",
            litellm_metadata={"user_api_key_hash": user_api_key_hash},
        )
        first_model_id = first_response._hidden_params["model_id"]

        second_response = await router.aresponses(
            model=alias_model_group,
            input="Follow-up",
            truncation="auto",
            litellm_metadata={"user_api_key_hash": user_api_key_hash},
        )
        assert second_response._hidden_params["model_id"] == first_model_id


@pytest.mark.asyncio
async def test_async_previous_response_id_priority_over_user_key_affinity():
    """
    If both deployment_affinity and responses_api_deployment_check are enabled,
    `previous_response_id` routing should take priority over user-key affinity.
    """
    mock_response_data = {
        "id": "resp_mock-resp-456",
        "object": "response",
        "created_at": 1741476542,
        "status": "completed",
        "model": "azure/computer-use-preview",
        "output": [
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I'm doing well, thank you for asking!",
                        "annotations": [],
                    }
                ],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30,
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "text": {"format": {"type": "text"}},
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "max_output_tokens": None,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "truncation": "disabled",
        "user": None,
    }

    router = litellm.Router(
        model_list=[
            {
                "model_name": "azure-computer-use-preview",
                "litellm_params": {
                    "model": "azure/computer-use-preview-1",
                    "api_key": "mock-api-key-1",
                    "api_version": "mock-api-version",
                    "api_base": "https://mock-endpoint-1.openai.azure.com",
                },
                "model_info": {"base_model": "computer-use-preview"},
            },
            {
                "model_name": "azure-computer-use-preview",
                "litellm_params": {
                    "model": "azure/computer-use-preview-2",
                    "api_key": "mock-api-key-2",
                    "api_version": "mock-api-version-2",
                    "api_base": "https://mock-endpoint-2.openai.azure.com",
                },
                "model_info": {"base_model": "computer-use-preview"},
            },
        ],
        optional_pre_call_checks=[
            "deployment_affinity",
            "responses_api_deployment_check",
        ],
    )

    model_group = "azure-computer-use-preview"
    user_api_key_hash = "test-user-key-1"

    with (
        patch(
            "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
            new_callable=AsyncMock,
        ) as mock_post,
        patch(
            "litellm.router_strategy.simple_shuffle.random.choice",
            side_effect=lambda seq: seq[0],
        ),
    ):
        mock_post.return_value = MockResponse(mock_response_data, 200)

        first_response = await router.aresponses(
            model=model_group,
            input="Hello, how are you?",
            truncation="auto",
            litellm_metadata={"user_api_key_hash": user_api_key_hash},
        )
        first_model_id = first_response._hidden_params["model_id"]
        first_response_id = first_response.id

        all_model_ids = router.get_model_ids(model_name=model_group)
        other_model_id = next(mid for mid in all_model_ids if mid != first_model_id)

        # Force user-key affinity to point to the OTHER deployment
        affinity_cache_key = DeploymentAffinityCheck.get_affinity_cache_key(
            model_group=model_group,
            user_key=user_api_key_hash,
        )
        await router.health().session_pins.set(affinity_cache_key, {"model_id": other_model_id}, 3600)

        # Even though user-key affinity points elsewhere, previous_response_id should pin
        # to the deployment that created the original response.
        follow_up = await router.aresponses(
            model=model_group,
            input="Follow-up question",
            truncation="auto",
            previous_response_id=first_response_id,
            litellm_metadata={"user_api_key_hash": user_api_key_hash},
        )
        assert follow_up._hidden_params["model_id"] == first_model_id


@pytest.mark.asyncio
async def test_async_user_parameter_does_not_trigger_deployment_affinity():
    """
    The OpenAI `user` parameter identifies the *end-user* (not the API key), and should
    not be used as an affinity key.
    """
    mock_response_data = {
        "id": "resp_mock-resp-sdk",
        "object": "response",
        "created_at": 1741476542,
        "status": "completed",
        "model": "azure/computer-use-preview",
        "output": [
            {
                "type": "message",
                "id": "msg_sdk",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "SDK Response"}],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
        "text": {"format": {"type": "text"}},
        "error": None,
        "previous_response_id": None,
    }

    router = litellm.Router(
        model_list=[
            {
                "model_name": "azure-sdk-test",
                "litellm_params": {
                    "model": "azure/sdk-1",
                    "api_key": "mock",
                    "api_base": "https://mock1.openai.azure.com",
                },
                "model_info": {"base_model": "sdk-test"},
            },
            {
                "model_name": "azure-sdk-test",
                "litellm_params": {
                    "model": "azure/sdk-2",
                    "api_key": "mock",
                    "api_base": "https://mock2.openai.azure.com",
                },
                "model_info": {"base_model": "sdk-test"},
            },
        ],
        optional_pre_call_checks=["deployment_affinity"],
    )

    model_group = "azure-sdk-test"
    user_id = "sdk-user-123"

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(mock_response_data, 200)

        # Repeated calls with the same 'user' parameter must keep spreading across the group
        model_ids = set()
        for _ in range(20):
            response = await router.aresponses(model=model_group, input="Hi", user=user_id)
            model_ids.add(response._hidden_params["model_id"])
        assert len(model_ids) == 2


@pytest.mark.asyncio
async def test_async_pre_call_hook_uses_model_map_key_scope():
    """
    Deployment affinity caching uses (user_api_key_hash, model_map_key) -> model_id.
    """

    pins = memory_pins()

    callback = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=123,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
    )

    kwargs = {
        "model_info": {"id": "model-id-123"},
        "litellm_metadata": {
            "user_api_key_hash": "user-key-abc",
            "deployment_model_name": "claude-sonnet-4-5@20250929",
        },
    }

    await callback.async_pre_call_deployment_hook(kwargs=kwargs, call_type=None)

    expected_cache_key = DeploymentAffinityCheck.get_affinity_cache_key(
        model_group="claude-sonnet-4-5@20250929",
        user_key="user-key-abc",
    )
    assert await pins.get(expected_cache_key) == {"model_id": "model-id-123"}


@pytest.mark.asyncio
async def test_async_filter_deployments_uses_stable_model_map_key_for_affinity_scope():
    """
    When a stable model-map key can be derived from the deployment set, affinity should
    be scoped to that key (this helps stickiness across aliases).

    This is intentionally tested at the callback level (not via Router), to validate the
    cache key selection logic deterministically.
    """

    user_key = "user-key-abc"
    stable_model_map_key = "claude-sonnet-4-5@20250929"

    expected_cache_key = DeploymentAffinityCheck.get_affinity_cache_key(
        model_group=stable_model_map_key,
        user_key=user_key,
    )
    pins = memory_pins()
    await pins.set(expected_cache_key, {"model_id": "deployment-2"}, 60)

    callback = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=123,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
    )

    healthy_deployments = [
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": f"vertex_ai/{stable_model_map_key}"},
            "model_info": {"id": "deployment-1"},
        },
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": f"bedrock/global.anthropic.{stable_model_map_key}-v1:0"},
            "model_info": {"id": "deployment-2"},
        },
    ]

    filtered = await callback.async_filter_deployments(
        model="some-router-model-group",
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs={"metadata": {"user_api_key_hash": user_key, "model_group": "alias-group"}},
        parent_otel_span=None,
    )

    assert len(filtered) == 1
    assert filtered[0]["model_info"]["id"] == "deployment-2"


@pytest.mark.asyncio
async def test_async_filter_deployments_falls_back_when_cached_deployment_is_unhealthy():
    """
    If affinity cache points to a deployment that's no longer healthy, callback should
    return all healthy deployments so router can pick an available one.
    """

    user_key = "user-key-unhealthy"
    stable_model_map_key = "claude-sonnet-4-5@20250929"

    pins = memory_pins()
    await pins.set(
        DeploymentAffinityCheck.get_affinity_cache_key(model_group=stable_model_map_key, user_key=user_key),
        {"model_id": "stale-deployment"},
        60,
    )

    callback = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=123,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
    )

    healthy_deployments = [
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": f"vertex_ai/{stable_model_map_key}"},
            "model_info": {"id": "deployment-1"},
        },
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": f"bedrock/global.anthropic.{stable_model_map_key}-v1:0"},
            "model_info": {"id": "deployment-2"},
        },
    ]

    filtered = await callback.async_filter_deployments(
        model="some-router-model-group",
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs={"metadata": {"user_api_key_hash": user_key}},
        parent_otel_span=None,
    )

    assert filtered == healthy_deployments


@pytest.mark.asyncio
async def test_async_filter_deployments_does_not_pin_when_target_order_is_set():
    user_key = "user-key-order-fallback"
    stable_model_map_key = "claude-sonnet-4-5@20250929"
    pins = memory_pins()
    await pins.set(
        DeploymentAffinityCheck.get_affinity_cache_key(model_group=stable_model_map_key, user_key=user_key),
        {"model_id": "deployment-1"},
        60,
    )
    callback = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=123,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
    )
    healthy_deployments = [
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": f"vertex_ai/{stable_model_map_key}"},
            "model_info": {"id": "deployment-1"},
        },
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": f"bedrock/global.anthropic.{stable_model_map_key}-v1:0"},
            "model_info": {"id": "deployment-2"},
        },
    ]

    filtered = await callback.async_filter_deployments(
        model="some-router-model-group",
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs={"_target_order": 2, "metadata": {"user_api_key_hash": user_key}},
        parent_otel_span=None,
    )

    assert filtered == healthy_deployments


@pytest.mark.asyncio
async def test_async_user_key_affinity_ttl_expiry_allows_reroute():
    """
    After affinity TTL expires, cached pinning should no longer filter deployments.
    """

    callback = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=1,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
    )

    user_key = "ttl-user-key"
    stable_model_map_key = "claude-sonnet-4-5@20250929"
    healthy_deployments = [
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": f"vertex_ai/{stable_model_map_key}"},
            "model_info": {"id": "deployment-1"},
        },
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": f"bedrock/global.anthropic.{stable_model_map_key}-v1:0"},
            "model_info": {"id": "deployment-2"},
        },
    ]

    await callback.async_pre_call_deployment_hook(
        kwargs={
            "model_info": {"id": "deployment-1"},
            "metadata": {
                "user_api_key_hash": user_key,
                "deployment_model_name": stable_model_map_key,
            },
        },
        call_type=None,
    )

    pinned = await callback.async_filter_deployments(
        model="some-router-model-group",
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs={"metadata": {"user_api_key_hash": user_key}},
        parent_otel_span=None,
    )
    assert len(pinned) == 1
    assert pinned[0]["model_info"]["id"] == "deployment-1"

    await asyncio.sleep(1.2)

    after_ttl_expiry = await callback.async_filter_deployments(
        model="some-router-model-group",
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs={"metadata": {"user_api_key_hash": user_key}},
        parent_otel_span=None,
    )
    assert after_ttl_expiry == healthy_deployments


def test_get_effective_flags_returns_per_group_config():
    """
    _get_effective_flags should return per-group flags when the model group has an entry
    in model_group_affinity_config, and global flags otherwise.
    """
    callback = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=60,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=True,
        enable_session_id_affinity=False,
        model_group_affinity_config={
            "gpt-4": ["deployment_affinity"],
            "claude-3": ["session_affinity", "responses_api_deployment_check"],
        },
    )

    # gpt-4: only deployment_affinity
    user_key, responses_api, session_id = callback._get_effective_flags("gpt-4")
    assert user_key is True
    assert responses_api is False
    assert session_id is False

    # claude-3: session_affinity + responses_api_deployment_check
    user_key, responses_api, session_id = callback._get_effective_flags("claude-3")
    assert user_key is False
    assert responses_api is True
    assert session_id is True

    # unconfigured-model: falls back to global flags
    user_key, responses_api, session_id = callback._get_effective_flags("unconfigured-model")
    assert user_key is True
    assert responses_api is True
    assert session_id is False


@pytest.mark.asyncio
async def test_model_group_affinity_config_only_applies_to_configured_group():
    """
    When model_group_affinity_config is set without global optional_pre_call_checks,
    only configured model groups should get affinity behavior.
    """
    mock_response_data = {
        "id": "resp_mock-resp-per-group",
        "object": "response",
        "created_at": 1741476542,
        "status": "completed",
        "model": "openai/gpt-4",
        "output": [
            {
                "type": "message",
                "id": "msg_pg",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Per-group response"}],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
        "text": {"format": {"type": "text"}},
        "error": None,
        "previous_response_id": None,
    }

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "azure/gpt-4-deploy-1",
                    "api_key": "mock-key-1",
                    "api_base": "https://mock-gpt4-1.openai.azure.com",
                    "api_version": "2024-02-01",
                },
                "model_info": {"base_model": "gpt-4"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "azure/gpt-4-deploy-2",
                    "api_key": "mock-key-2",
                    "api_base": "https://mock-gpt4-2.openai.azure.com",
                    "api_version": "2024-02-01",
                },
                "model_info": {"base_model": "gpt-4"},
            },
            {
                "model_name": "claude-3",
                "litellm_params": {
                    "model": "azure/claude-3-deploy-1",
                    "api_key": "mock-key-3",
                    "api_base": "https://mock-claude-1.openai.azure.com",
                    "api_version": "2024-02-01",
                },
                "model_info": {"base_model": "claude-3"},
            },
            {
                "model_name": "claude-3",
                "litellm_params": {
                    "model": "azure/claude-3-deploy-2",
                    "api_key": "mock-key-4",
                    "api_base": "https://mock-claude-2.openai.azure.com",
                    "api_version": "2024-02-01",
                },
                "model_info": {"base_model": "claude-3"},
            },
        ],
        # No global optional_pre_call_checks — only per-group
        model_group_affinity_config={
            "gpt-4": ["deployment_affinity"],
        },
    )

    user_api_key_hash = "test-per-group-key"

    async def served_model_ids(model: str) -> set[str]:
        model_ids = set()
        for _ in range(20):
            response = await router.aresponses(
                model=model,
                input="Hello",
                truncation="auto",
                litellm_metadata={"user_api_key_hash": user_api_key_hash},
            )
            model_ids.add(response._hidden_params["model_id"])
        return model_ids

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(mock_response_data, 200)

        # gpt-4: affinity pins every request from the key to one deployment
        assert len(await served_model_ids("gpt-4")) == 1
        # claude-3: no affinity configured, so requests keep spreading across the group
        assert len(await served_model_ids("claude-3")) == 2


@pytest.mark.asyncio
async def test_model_group_affinity_config_falls_back_to_global():
    """
    When both global optional_pre_call_checks and model_group_affinity_config are set,
    unconfigured model groups should use the global settings.
    """
    callback = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=60,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
        enable_session_id_affinity=False,
        model_group_affinity_config={
            "claude-3": ["session_affinity"],
        },
    )

    stable_model_map_key = "gpt-4"
    user_key = "test-fallback-key"

    healthy_deployments = [
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": "openai/gpt-4"},
            "model_info": {"id": "deployment-1"},
        },
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": "openai/gpt-4"},
            "model_info": {"id": "deployment-2"},
        },
    ]

    # Set up affinity cache for gpt-4 (should work since global has deployment_affinity)
    await callback.async_pre_call_deployment_hook(
        kwargs={
            "model_info": {"id": "deployment-1"},
            "metadata": {
                "user_api_key_hash": user_key,
                "deployment_model_name": stable_model_map_key,
            },
        },
        call_type=None,
    )

    # gpt-4 not in model_group_affinity_config, so global flags apply (user_key affinity ON)
    filtered = await callback.async_filter_deployments(
        model="gpt-4",
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs={"metadata": {"user_api_key_hash": user_key}},
        parent_otel_span=None,
    )
    assert len(filtered) == 1
    assert filtered[0]["model_info"]["id"] == "deployment-1"


@pytest.mark.asyncio
async def test_model_group_affinity_config_overrides_global():
    """
    When model_group_affinity_config specifies session_affinity for a model group,
    user-key affinity (from global config) should NOT apply to that group.
    """
    callback = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=60,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
        enable_session_id_affinity=False,
        model_group_affinity_config={
            "claude-3": ["session_affinity"],
        },
    )

    stable_model_map_key = "claude-3"
    user_key = "test-override-key"

    healthy_deployments = [
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": "anthropic/claude-3-opus"},
            "model_info": {"id": "deployment-1"},
        },
        {
            "model_name": stable_model_map_key,
            "litellm_params": {"model": "anthropic/claude-3-opus"},
            "model_info": {"id": "deployment-2"},
        },
    ]

    # Set up user-key affinity cache for claude-3
    cache_key = DeploymentAffinityCheck.get_affinity_cache_key(model_group=stable_model_map_key, user_key=user_key)
    await callback.pins.set(cache_key, {"model_id": "deployment-1"}, 60)

    # claude-3 has per-group config (session_affinity only), so user-key affinity
    # should NOT apply even though it's globally enabled
    filtered = await callback.async_filter_deployments(
        model="claude-3",
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs={"metadata": {"user_api_key_hash": user_key}},
        parent_otel_span=None,
    )
    # All deployments returned (user-key affinity disabled for this group)
    assert len(filtered) == 2


def _jwt_metadata(user_id: str) -> dict[str, str | None]:
    return {"user_api_key_hash": None, "user_api_key_user_id": user_id}


def _two_deployments(model_group: str) -> list[dict]:
    return [
        {
            "model_name": model_group,
            "litellm_params": {"model": "openai/gpt-5.4-mini"},
            "model_info": {"id": "openai-deployment-a"},
        },
        {
            "model_name": model_group,
            "litellm_params": {"model": "openai/gpt-5.4-mini"},
            "model_info": {"id": "openai-deployment-b"},
        },
    ]


@pytest.mark.asyncio
async def test_async_jwt_user_affinity_routes_to_same_deployment():
    """
    JWT-authenticated proxy requests carry no `user_api_key_hash`, only `user_api_key_user_id`.
    They must still pin to one deployment per user.
    """
    model_group = "gpt-5.4-mini"
    router = litellm.Router(
        model_list=[
            {
                "model_name": model_group,
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "mock-api-key-a"},
                "model_info": {"id": "openai-deployment-a"},
            },
            {
                "model_name": model_group,
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "mock-api-key-b"},
                "model_info": {"id": "openai-deployment-b"},
            },
        ],
        optional_pre_call_checks=["deployment_affinity"],
    )

    choice_calls = {"count": 0}

    def deterministic_choice(seq):
        choice_calls["count"] += 1
        if choice_calls["count"] == 1:
            return seq[0]
        return seq[1] if len(seq) > 1 else seq[0]

    with patch(
        "litellm.router_strategy.simple_shuffle.random.choice",
        side_effect=deterministic_choice,
    ):
        first_response = await router.acompletion(
            model=model_group,
            messages=[{"role": "user", "content": "Reply with the single word ok"}],
            mock_response="ok",
            metadata=_jwt_metadata("jwt-user-alice"),
        )
        second_response = await router.acompletion(
            model=model_group,
            messages=[{"role": "user", "content": "Reply with the single word ok"}],
            mock_response="ok",
            metadata=_jwt_metadata("jwt-user-alice"),
        )

    first_model_id = first_response._hidden_params["model_id"]
    assert first_model_id in ("openai-deployment-a", "openai-deployment-b")
    assert second_response._hidden_params["model_id"] == first_model_id


@pytest.mark.asyncio
async def test_proxy_jwt_auth_metadata_pins_per_user():
    """
    The metadata the proxy stamps for a JWT caller (`UserAPIKeyAuth(api_key=None, user_id=<sub>)`)
    must claim a pin and be read back by the filter, and another JWT user must not inherit it.
    """
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    model_group = "gpt-5.4-mini"
    healthy_deployments = _two_deployments(model_group)
    callback = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=60,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
    )

    def proxy_request(user_id: str) -> dict[str, object]:
        return LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
            data={"model": model_group, "messages": [{"role": "user", "content": "hi"}], "metadata": {}},
            user_api_key_dict=UserAPIKeyAuth(api_key=None, user_id=user_id),
            _metadata_variable_name="metadata",
        )

    alice_request = proxy_request("jwt-user-alice")
    alice_metadata = alice_request["metadata"]
    assert isinstance(alice_metadata, dict)
    assert alice_metadata["user_api_key_hash"] is None

    await callback.async_pre_call_deployment_hook(
        kwargs={
            **alice_request,
            "metadata": {**alice_metadata, "deployment_model_name": model_group},
            "model_info": {"id": "openai-deployment-b"},
        },
        call_type=None,
    )

    alice_pinned = await callback.async_filter_deployments(
        model=model_group,
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs=alice_request,
        parent_otel_span=None,
    )
    assert [deployment["model_info"]["id"] for deployment in alice_pinned] == ["openai-deployment-b"]

    bob_filtered = await callback.async_filter_deployments(
        model=model_group,
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs=proxy_request("jwt-user-bob"),
        parent_otel_span=None,
    )
    assert bob_filtered == healthy_deployments


@pytest.mark.asyncio
async def test_jwt_user_id_never_reads_a_virtual_key_pin():
    """
    A JWT user id that happens to equal a virtual key's 64-hex hash must not read that key's pin.
    """
    model_group = "gpt-5.4-mini"
    healthy_deployments = _two_deployments(model_group)
    callback = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=60,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
    )
    key_hash = "a" * 64

    await callback.async_pre_call_deployment_hook(
        kwargs={
            "metadata": {"user_api_key_hash": key_hash, "deployment_model_name": model_group},
            "model_info": {"id": "openai-deployment-b"},
        },
        call_type=None,
    )

    key_pinned = await callback.async_filter_deployments(
        model=model_group,
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs={"metadata": {"user_api_key_hash": key_hash}},
        parent_otel_span=None,
    )
    assert [deployment["model_info"]["id"] for deployment in key_pinned] == ["openai-deployment-b"]

    lookalike_jwt_user = await callback.async_filter_deployments(
        model=model_group,
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs={"metadata": _jwt_metadata(key_hash)},
        parent_otel_span=None,
    )
    assert lookalike_jwt_user == healthy_deployments


@pytest.mark.asyncio
async def test_virtual_key_hash_wins_over_user_id_for_affinity():
    """
    A virtual-key caller with a user id pins on the key hash, so two keys owned by one user
    keep independent pins.
    """
    model_group = "gpt-5.4-mini"
    healthy_deployments = _two_deployments(model_group)
    callback = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=60,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
    )

    await callback.async_pre_call_deployment_hook(
        kwargs={
            "metadata": {
                "user_api_key_hash": "key-one",
                "user_api_key_user_id": "shared-user",
                "deployment_model_name": model_group,
            },
            "model_info": {"id": "openai-deployment-b"},
        },
        call_type=None,
    )

    other_key_same_user = await callback.async_filter_deployments(
        model=model_group,
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs={"metadata": {"user_api_key_hash": "key-two", "user_api_key_user_id": "shared-user"}},
        parent_otel_span=None,
    )
    assert other_key_same_user == healthy_deployments


class _ForbiddenError(Exception):
    status_code: Final = 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pre_call_check", "metadata"),
    [
        ("session_affinity", {"session_id": "sess-retry"}),
        ("deployment_affinity", {"user_api_key_hash": "hashed-key-retry"}),
    ],
)
async def test_retry_reaches_healthy_sibling_when_affinity_pins_deployment_that_refused(
    pre_call_check: str, metadata: dict[str, str]
):
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "bad",
                    "mock_response": _ForbiddenError("A refuses"),
                    "weight": 1,
                },
                "model_info": {"id": "A"},
            },
            {
                "model_name": "test-model",
                "litellm_params": {
                    "model": "gpt-4o",
                    "api_key": "good",
                    "mock_response": "ok from B",
                    "weight": 0,
                },
                "model_info": {"id": "B"},
            },
        ],
        routing_strategy="simple-shuffle",
        num_retries=1,
        retry_after=0,
        disable_cooldowns=True,
        optional_pre_call_checks=[pre_call_check],
    )

    responses: Final = [
        await router.acompletion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            metadata=dict(metadata),
        )
        for _ in range(2)
    ]

    assert [response._hidden_params["model_id"] for response in responses] == ["B", "B"]
    assert [response._hidden_params["additional_headers"]["x-litellm-attempted-retries"] for response in responses] == [
        1,
        1,
    ]


@pytest.mark.asyncio
async def test_previous_response_id_pin_holds_even_after_its_deployment_failed():
    callback: Final = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=60,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=True,
    )
    healthy_deployments: Final = [
        {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o"}, "model_info": {"id": "A"}},
        {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o"}, "model_info": {"id": "B"}},
    ]

    assert await callback.async_filter_deployments(
        model="gpt-4o",
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs={
            "previous_response_id": ResponsesAPIRequestUtils._build_responses_api_response_id(
                custom_llm_provider="openai", model_id="A", response_id="resp_upstream"
            ),
            "_excluded_deployment_ids": ["A"],
            "metadata": {"user_api_key_hash": "hashed-key"},
        },
        parent_otel_span=None,
    ) == [healthy_deployments[0]]


SESSION_GROUP: Final = "session-group"
SESSION_DEPLOYMENTS: Final = (
    {"model_name": SESSION_GROUP, "litellm_params": {"model": "gpt-4o"}, "model_info": {"id": "A"}},
    {"model_name": SESSION_GROUP, "litellm_params": {"model": "gpt-4o"}, "model_info": {"id": "B"}},
)


_PinCheck: TypeAlias = Callable[[str, Mapping[str, object], object, Mapping[str, object]], Awaitable[bool]]


def _admitting(admits: bool) -> _PinCheck:
    async def session_pin_admits(
        model_group: str,
        deployment: Mapping[str, object],
        messages: object,
        request_kwargs: Mapping[str, object],
    ) -> bool:
        return admits

    return session_pin_admits


async def _session_affinity_check(
    admits: bool,
    *,
    user_key_pin: str | None = None,
    responses_api: bool = False,
    session_pin: str = "A",
    pin_check: _PinCheck | None = None,
) -> DeploymentAffinityCheck:
    pins: Final = memory_pins()
    await pins.set(
        DeploymentAffinityCheck.get_session_affinity_cache_key(SESSION_GROUP, "session-1", user_key="caller"),
        {"model_id": session_pin},
        60,
    )
    if user_key_pin is not None:
        await pins.set(
            DeploymentAffinityCheck.get_affinity_cache_key(SESSION_GROUP, "caller"), {"model_id": user_key_pin}, 60
        )
    return DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=60,
        enable_user_key_affinity=user_key_pin is not None,
        enable_responses_api_affinity=responses_api,
        enable_session_id_affinity=True,
        session_pin_admits=pin_check or _admitting(admits),
    )


async def _filtered_ids(check: DeploymentAffinityCheck, request_kwargs: Mapping[str, object]) -> tuple[str, ...]:
    filtered: Final = await check.async_filter_deployments(
        model=SESSION_GROUP,
        healthy_deployments=[dict(deployment) for deployment in SESSION_DEPLOYMENTS],
        messages=None,
        request_kwargs=dict(request_kwargs),
    )
    return tuple(deployment["model_info"]["id"] for deployment in filtered)


SESSION_REQUEST: Final = {"metadata": {"session_id": "session-1", "user_api_key_hash": "caller"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(("admits", "expected"), [(True, ("A",)), (False, ("A", "B"))])
async def test_a_declined_session_pin_falls_through_to_every_healthy_deployment(
    admits: bool, expected: tuple[str, ...]
):
    check: Final = await _session_affinity_check(admits)
    assert await _filtered_ids(check, SESSION_REQUEST) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("user_key_pin", "expected"), [("A", ("A", "B")), ("B", ("B",))])
async def test_a_declined_session_pin_also_skips_a_caller_pin_to_the_same_deployment(
    user_key_pin: str, expected: tuple[str, ...]
):
    check: Final = await _session_affinity_check(False, user_key_pin=user_key_pin)
    assert await _filtered_ids(check, SESSION_REQUEST) == expected


@pytest.mark.asyncio
async def test_a_session_pin_to_a_deployment_outside_the_healthy_list_keeps_the_healthy_deployments():
    check: Final = await _session_affinity_check(True, session_pin="C")
    assert await _filtered_ids(check, SESSION_REQUEST) == ("A", "B")


async def _undecidable(
    model_group: str,
    deployment: Mapping[str, object],
    messages: object,
    request_kwargs: Mapping[str, object],
) -> bool:
    raise ConnectionError("limit store unreachable")


@pytest.mark.asyncio
async def test_a_session_pin_check_that_fails_keeps_the_pin():
    check: Final = await _session_affinity_check(False, pin_check=_undecidable)
    assert await _filtered_ids(check, SESSION_REQUEST) == ("A",)


@pytest.mark.asyncio
async def test_a_previous_response_id_pin_holds_even_when_the_session_pin_is_declined():
    check: Final = await _session_affinity_check(False, responses_api=True)
    request: Final = {
        **SESSION_REQUEST,
        "previous_response_id": ResponsesAPIRequestUtils._build_responses_api_response_id(
            custom_llm_provider="openai", model_id="A", response_id="resp_upstream"
        ),
    }
    assert await _filtered_ids(check, request) == ("A",)


class _SuccessSeen(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: asyncio.Queue[None] = asyncio.Queue()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.logged.put_nowait(None)


@pytest.fixture
def router_successes() -> Iterator[_SuccessSeen]:
    seen: Final = _SuccessSeen()
    litellm.callbacks.append(seen)
    try:
        yield seen
    finally:
        if seen in litellm.callbacks:
            litellm.callbacks.remove(seen)


FROZEN_LATENCY_NOW: Final = datetime(2026, 3, 2, 9, 15, 30)


class _LatencyClock:
    def __init__(self, at: datetime) -> None:
        self.at = at

    def now(self) -> datetime:
        return self.at

    def advance(self, by: timedelta) -> None:
        self.at = self.at + by


@pytest.fixture
def latency_clock(monkeypatch: pytest.MonkeyPatch) -> _LatencyClock:
    clock: Final = _LatencyClock(FROZEN_LATENCY_NOW)
    monkeypatch.setattr("litellm.router_strategy.lowest_latency.datetime", clock)
    return clock


def _capped_session_router(
    router_settings: Mapping[str, object], extra_models: Sequence[Mapping[str, object]] = ()
) -> litellm.Router:
    return litellm.Router(
        model_list=[
            *(
                {
                    "model_name": SESSION_GROUP,
                    "litellm_params": {"model": "gpt-4o", "api_key": "fake-api-key", "mock_response": "ok", "rpm": 1},
                    "model_info": {"id": deployment_id},
                }
                for deployment_id in ("A", "B")
            ),
            *extra_models,
        ],
        model_group_alias={SESSION_ALIAS: SESSION_GROUP},
        **router_settings,
    )


async def _session_turn(
    router: litellm.Router, successes: _SuccessSeen, model: str, request_settings: Mapping[str, object]
) -> str:
    try:
        request: Final = {"metadata": {"session_id": "capped-session"}, **request_settings}
        response: Final = await router.acompletion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            **request,
        )
        await asyncio.wait_for(successes.logged.get(), timeout=10)
        return response._hidden_params["model_id"]
    finally:
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)


SESSION_ALIAS: Final = "session-alias"
LATENCY_SESSION: Final = {
    "routing_strategy": "latency-based-routing",
    "optional_pre_call_checks": ["session_affinity"],
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("latency_clock")
@pytest.mark.parametrize(
    ("router_settings", "models", "second_turn_settings", "moves"),
    [
        (LATENCY_SESSION, (SESSION_GROUP, SESSION_GROUP), {}, True),
        (
            {**LATENCY_SESSION, "optional_pre_call_checks": ["session_affinity", "enforce_model_rate_limits"]},
            (SESSION_GROUP, SESSION_GROUP),
            {},
            True,
        ),
        (LATENCY_SESSION, (SESSION_ALIAS, SESSION_ALIAS), {}, True),
        (LATENCY_SESSION, (SESSION_GROUP, SESSION_ALIAS), {}, False),
        (
            {
                **LATENCY_SESSION,
                "routing_strategy": "simple-shuffle",
                "routing_groups": [
                    {"group_name": "latency", "models": [SESSION_GROUP], "routing_strategy": "latency-based-routing"}
                ],
            },
            (SESSION_GROUP, SESSION_GROUP),
            {},
            True,
        ),
        ({**LATENCY_SESSION, "routing_strategy": "simple-shuffle"}, (SESSION_GROUP, SESSION_GROUP), {}, False),
        (LATENCY_SESSION, (SESSION_GROUP, SESSION_GROUP), {"routing_strategy": "simple-shuffle"}, False),
        (
            {
                **LATENCY_SESSION,
                "routing_groups": [
                    {"group_name": "shuffled", "models": [SESSION_GROUP], "routing_strategy": "simple-shuffle"}
                ],
            },
            (SESSION_GROUP, SESSION_GROUP),
            {},
            False,
        ),
    ],
    ids=[
        "latency",
        "latency-with-model-rate-limits",
        "alias",
        "alias-after-group-traffic",
        "latency-routing-group",
        "simple-shuffle",
        "request-override",
        "simple-shuffle-routing-group",
    ],
)
async def test_a_session_moves_off_its_pin_only_when_latency_routing_finds_the_pin_exhausted(
    router_successes: _SuccessSeen,
    router_settings: Mapping[str, object],
    models: tuple[str, str],
    second_turn_settings: Mapping[str, object],
    moves: bool,
):
    router: Final = _capped_session_router(router_settings)
    first: Final = await _session_turn(router, router_successes, models[0], {})
    second: Final = await _session_turn(router, router_successes, models[1], second_turn_settings)
    assert {first, second} <= {"A", "B"}
    assert (second != first) is moves


@pytest.mark.asyncio
@pytest.mark.parametrize("repin", [True, False], ids=["repin-on-failover", "default"])
async def test_a_capacity_failover_moves_the_session_pin_only_with_repinning_enabled(
    router_successes: _SuccessSeen, latency_clock: _LatencyClock, repin: bool
) -> None:
    router: Final = _capped_session_router({**LATENCY_SESSION, "session_affinity_repin_on_failover": repin})
    first: Final = await _session_turn(router, router_successes, SESSION_GROUP, {})
    second: Final = await _session_turn(router, router_successes, SESSION_GROUP, {})
    assert {first, second} == {"A", "B"}

    latency_clock.advance(timedelta(minutes=1))

    assert await _session_turn(router, router_successes, SESSION_GROUP, {}) == (second if repin else first)


COMPLEXITY_ROUTER_WITH_AFFINITY: Final = {
    "model_name": "smart",
    "litellm_params": {
        "model": "auto_router/complexity_router",
        "complexity_router_config": {
            "tiers": {tier: SESSION_GROUP for tier in ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")},
            "deployment_affinity": True,
        },
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("repin", [True, False], ids=["repin-on-failover", "default"])
async def test_a_group_session_pin_beside_a_complexity_router_with_affinity_leaves_an_exhausted_deployment(
    router_successes: _SuccessSeen, latency_clock: _LatencyClock, repin: bool
) -> None:
    router: Final = _capped_session_router(
        {
            "routing_strategy": "latency-based-routing",
            "model_group_affinity_config": {SESSION_GROUP: ["session_affinity"]},
            "session_affinity_repin_on_failover": repin,
        },
        [COMPLEXITY_ROUTER_WITH_AFFINITY],
    )
    first: Final = await _session_turn(router, router_successes, SESSION_GROUP, {})
    second: Final = await _session_turn(router, router_successes, SESSION_GROUP, {})
    assert {first, second} == {"A", "B"}

    latency_clock.advance(timedelta(minutes=1))

    assert await _session_turn(router, router_successes, SESSION_GROUP, {}) == (second if repin else first)


@pytest.mark.asyncio
@pytest.mark.usefixtures("latency_clock")
@pytest.mark.parametrize(
    "session_in_provider_metadata", [True, False], ids=["session-in-provider-metadata", "session-in-internal-metadata"]
)
async def test_capacity_failover_keeps_declined_pin_out_of_provider_metadata(
    router_successes: _SuccessSeen, session_in_provider_metadata: bool
) -> None:
    router: Final = _capped_session_router({**LATENCY_SESSION, "session_affinity_repin_on_failover": True})
    session: Final = {"session_id": "capped-session"}
    provider_metadata: Final = {"customer_id": "customer-123", **(session if session_in_provider_metadata else {})}
    internal_metadata: Final = {} if session_in_provider_metadata else dict(session)
    request: Final = {"metadata": provider_metadata, "litellm_metadata": internal_metadata}

    first: Final = await _session_turn(router, router_successes, SESSION_GROUP, request)
    second: Final = await _session_turn(router, router_successes, SESSION_GROUP, request)

    assert {first, second} == {"A", "B"}
    assert provider_metadata["customer_id"] == "customer-123"
    assert SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY not in provider_metadata
    assert internal_metadata[SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY] == first


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pick_input", "expected"),
    [(None, "A"), ("tokens past the budget", "B"), (["tokens past the budget"], "B")],
    ids=["no-input", "text", "text-list"],
)
async def test_input_passed_beside_the_request_counts_against_the_pinned_deployment_budget(
    latency_clock: _LatencyClock, pick_input: object, expected: str
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": SESSION_GROUP,
                "litellm_params": {"model": "gpt-4o", "api_key": "fake-api-key", "tpm": 1000},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in ("A", "B")
        ],
        routing_strategy="latency-based-routing",
        optional_pre_call_checks=["session_affinity"],
    )
    try:
        minute: Final = latency_clock.now().strftime("%Y-%m-%d-%H-%M")
        router.lowestlatency_logger.router_cache.set_cache(
            key=f"{SESSION_GROUP}_map", value={"A": {minute: {"tpm": 1000, "rpm": 0}}}
        )
        await router.health().session_pins.set(
            DeploymentAffinityCheck.get_session_affinity_cache_key(SESSION_GROUP, "budget-session", None),
            {"model_id": "A"},
            60,
        )

        picked: Final = await router.async_get_available_deployment(
            model=SESSION_GROUP, request_kwargs={"metadata": {"session_id": "budget-session"}}, input=pick_input
        )

        assert picked["model_info"]["id"] == expected
    finally:
        router.discard()


def _mock_deployment(deployment_id: str) -> dict[str, object]:
    return {
        "model_name": "g",
        "litellm_params": {"model": "openai/gpt-4o", "api_key": "<API_KEY>", "mock_response": "ok"},
        "model_info": {"id": deployment_id},
    }


async def _served_by(router: litellm.Router, team_id: str | None = None) -> list[str]:
    responses: Final = [
        await router.acompletion(
            model="g",
            messages=[{"role": "user", "content": "hi"}],
            metadata={"user_api_key_hash": "caller-1", "user_api_key_team_id": team_id},
        )
        for _ in range(20)
    ]
    return [response._hidden_params["model_id"] for response in responses]


COMPLEXITY_ROUTER_OVER_MOCKS: Final = {
    "model_name": "smart",
    "litellm_params": {
        "model": "auto_router/complexity_router",
        "complexity_router_config": {
            "tiers": {tier: "g" for tier in ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")},
            "deployment_affinity": True,
        },
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("other_models", [[], [COMPLEXITY_ROUTER_OVER_MOCKS]], ids=["alone", "complexity-router"])
async def test_caller_affinity_holds_again_after_the_pinned_deployment_is_recreated(
    other_models: list[dict[str, object]],
):
    router: Final = litellm.Router(
        model_list=[_mock_deployment("a"), _mock_deployment("b"), *other_models],
        optional_pre_call_checks=["deployment_affinity"],
    )
    (pinned,) = set(await _served_by(router))

    router.delete_deployment(id=pinned)
    router.add_deployment(litellm.types.router.Deployment(**_mock_deployment(f"{pinned}-recreated")))

    served: Final = await _served_by(router)
    assert set(served) == {served[0]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("registered", "pinned", "served", "kept"),
    [
        (("a", "b"), {"model_id": "a"}, "b", {"model_id": "a"}),
        (("a", "b"), "a", "b", "a"),
        (("b", "c"), {"model_id": "a"}, "b", {"model_id": "b"}),
        (("b", "c"), "a", "b", {"model_id": "b"}),
        (("c",), {"model_id": "a"}, "b", {"model_id": "a"}),
        ((), {"model_id": "a"}, "b", {"model_id": "a"}),
    ],
    ids=[
        "registered-pin-stays",
        "registered-legacy-pin-stays",
        "deleted-pin-is-replaced",
        "deleted-legacy-pin-is-replaced",
        "unregistered-deployment-takes-no-pin",
        "empty-registry-keeps-the-pin",
    ],
)
async def test_a_caller_pin_moves_only_from_a_deleted_deployment_to_a_registered_one(
    registered: tuple[str, ...], pinned: object, served: str, kept: object
):
    pins: Final = memory_pins()
    callback: Final = DeploymentAffinityCheck(
        pins=pins,
        ttl_seconds=60,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
        registered_deployment_ids=lambda model_group, team_id: registered if model_group == "g" else (),
    )
    cache_key: Final = DeploymentAffinityCheck.get_affinity_cache_key(model_group="g", user_key="caller-1")
    await pins.set(cache_key, pinned, 60)

    await callback.async_pre_call_deployment_hook(
        kwargs={
            "metadata": {"user_api_key_hash": "caller-1", "deployment_model_name": "g"},
            "model_info": {"id": served},
        },
        call_type=None,
    )

    assert await pins.get(cache_key) == kept


def _team_deployment(deployment_id: str, team_id: str = "team-1") -> dict[str, object]:
    return {
        **_mock_deployment(deployment_id),
        "model_name": f"model_name_{team_id}_{deployment_id}",
        "model_info": {"id": deployment_id, "team_id": team_id, "team_public_model_name": "g"},
    }


@pytest.mark.asyncio
async def test_caller_affinity_holds_for_team_models_sharing_a_public_name():
    router: Final = litellm.Router(
        model_list=[_team_deployment("a"), _team_deployment("b")],
        optional_pre_call_checks=["deployment_affinity"],
    )
    (pinned,) = set(await _served_by(router, team_id="team-1"))

    router.delete_deployment(id=pinned)
    router.add_deployment(litellm.types.router.Deployment(**_team_deployment(f"{pinned}-recreated")))

    served: Final = await _served_by(router, team_id="team-1")
    assert set(served) == {served[0]}


@pytest.mark.asyncio
async def test_one_caller_keeps_a_separate_pin_per_team_for_the_same_public_name():
    router: Final = litellm.Router(
        model_list=[_team_deployment(f"{team}-{name}", team) for team in ("team-1", "team-2") for name in "ab"],
        optional_pre_call_checks=["deployment_affinity"],
    )
    (first,) = set(await _served_by(router, team_id="team-1"))
    (second,) = set(await _served_by(router, team_id="team-2"))

    assert (first.split("-")[1], second.split("-")[1]) == ("1", "2")
    assert set(await _served_by(router, team_id="team-1")) == {first}


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", ["shared", "team"])
async def test_caller_affinity_holds_when_shared_and_team_deployments_serve_one_model_group(pinned: str):
    deployments: Final = {
        "shared": _mock_deployment("shared"),
        "team": {
            **_mock_deployment("team"),
            "model_info": {"id": "team", "team_id": "team-1", "team_public_model_name": "public-g"},
        },
    }
    other: Final = "team" if pinned == "shared" else "shared"
    router: Final = litellm.Router(
        model_list=[deployments[pinned]],
        optional_pre_call_checks=["deployment_affinity"],
    )
    assert set(await _served_by(router, team_id="team-1")) == {pinned}

    router.add_deployment(litellm.types.router.Deployment(**deployments[other]))

    assert set(await _served_by(router, team_id="team-1")) == {pinned}


MIXED_TEAM_DEPLOYMENT: Final = {
    **_mock_deployment("team"),
    "model_info": {"id": "team", "team_id": "team-1", "team_public_model_name": "public-g"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(("pinned", "failover"), [("team", "shared"), ("shared", "team")])
@pytest.mark.parametrize("requested", ["g", "an-alias-of-g", "an-auto-router"])
async def test_a_caller_returns_to_its_pin_in_a_mixed_group_after_one_failover(
    pinned: str, failover: str, requested: str
):
    deployments: Final = {"shared": _mock_deployment("shared"), "team": MIXED_TEAM_DEPLOYMENT}
    callback: Final = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=60,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
        registered_deployment_ids=lambda model_group, team_id: (
            ("auto-router-marker",) if model_group == "an-auto-router" else ("shared", "team")
        ),
        deployments_named=lambda model_name: tuple(deployments.values()) if model_name == "g" else (),
    )
    metadata: Final = {
        "user_api_key_hash": "caller-1",
        "user_api_key_team_id": "team-1",
        "deployment_model_name": "g",
        "model_group": requested,
    }
    for served in (pinned, failover):
        await callback.async_pre_call_deployment_hook(
            kwargs={"metadata": metadata, "model_info": deployments[served]["model_info"]}, call_type=None
        )

    kept: Final = await callback.async_filter_deployments(
        model="g", healthy_deployments=list(deployments.values()), messages=None, request_kwargs={"metadata": metadata}
    )

    assert kept == [deployments[pinned]]


@pytest.mark.asyncio
async def test_a_group_only_affinity_setting_pins_callers_served_by_the_team_deployment():
    router: Final = litellm.Router(
        model_list=[_mock_deployment("shared"), MIXED_TEAM_DEPLOYMENT],
        model_group_affinity_config={"g": ["deployment_affinity"]},
    )
    served: Final = {
        caller: {
            (
                await router.acompletion(
                    model="g",
                    messages=[{"role": "user", "content": "hi"}],
                    metadata={"user_api_key_hash": caller, "user_api_key_team_id": "team-1"},
                )
            )._hidden_params["model_id"]
            for _ in range(8)
        }
        for caller in (f"caller-{index}" for index in range(40))
    }

    assert all(len(ids) == 1 for ids in served.values()), served
    assert {next(iter(ids)) for ids in served.values()} == {"shared", "team"}


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["public-g", "an-alias-of-public-g"])
async def test_a_caller_pinned_to_shared_still_gets_a_pin_through_its_teams_public_name(requested: str):
    router: Final = litellm.Router(
        model_group_alias={"an-alias-of-public-g": "public-g"},
        model_list=[
            _mock_deployment("shared"),
            *({**MIXED_TEAM_DEPLOYMENT, "model_info": {**MIXED_TEAM_DEPLOYMENT["model_info"], "id": name}} for name in "ab"),
        ],
        optional_pre_call_checks=["deployment_affinity"],
    )
    callback: Final = next(cb for cb in router.optional_callbacks or () if isinstance(cb, DeploymentAffinityCheck))
    await callback.pins.set(
        DeploymentAffinityCheck.get_affinity_cache_key(model_group="g", user_key="caller-1"), {"model_id": "shared"}, 60
    )

    served: Final = [
        (
            await router.acompletion(
                model=requested,
                messages=[{"role": "user", "content": "hi"}],
                metadata={"user_api_key_hash": "caller-1", "user_api_key_team_id": "team-1"},
            )
        )._hidden_params["model_id"]
        for _ in range(20)
    ]

    assert served == [served[0]] * 20 and served[0] in ("a", "b")


@pytest.mark.asyncio
async def test_a_caller_pinned_to_shared_still_gets_a_team_pin_when_an_auto_router_picks_the_public_name():
    deployments: Final = {"shared": _mock_deployment("shared"), "team": MIXED_TEAM_DEPLOYMENT}
    callback: Final = DeploymentAffinityCheck(
        pins=memory_pins(),
        ttl_seconds=60,
        enable_user_key_affinity=True,
        enable_responses_api_affinity=False,
        registered_deployment_ids=lambda model_group, team_id: ("team",) if model_group == "public-g" else (),
        deployments_named=lambda model_name: tuple(deployments.values()) if model_name == "g" else (),
    )
    await callback.pins.set(
        DeploymentAffinityCheck.get_affinity_cache_key(model_group="g", user_key="caller-1"), {"model_id": "shared"}, 60
    )

    await callback.async_pre_call_deployment_hook(
        kwargs={
            "metadata": {
                "user_api_key_hash": "caller-1",
                "user_api_key_team_id": "team-1",
                "deployment_model_name": "g",
                "model_group": "an-auto-router",
                "pre_routing_selected_model": "public-g",
            },
            "model_info": MIXED_TEAM_DEPLOYMENT["model_info"],
        },
        call_type=None,
    )

    kept: Final = await callback.async_filter_deployments(
        model="public-g",
        healthy_deployments=[MIXED_TEAM_DEPLOYMENT],
        messages=None,
        request_kwargs={"metadata": {"user_api_key_hash": "caller-1", "user_api_key_team_id": "team-1"}},
    )
    team_pin: Final = await callback.pins.get(
        DeploymentAffinityCheck.get_affinity_cache_key(model_group="team:6:team-1:public-g", user_key="caller-1")
    )

    assert kept == [MIXED_TEAM_DEPLOYMENT]
    assert team_pin is not None
