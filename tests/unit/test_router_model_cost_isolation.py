"""
Test that per-deployment custom pricing does not pollute the shared backend
model key in litellm.model_cost.

When two deployments share the same backend model (e.g. vertex_ai/gemini-2.5-flash)
and one has explicit zero-cost pricing in model_info, the other deployment
should still use the built-in pricing.
"""

import asyncio
import contextlib
import copy
import itertools
import json
import logging
import os
import pathlib
import queue
import re
import sys
import threading
from collections.abc import Awaitable, Callable, Iterator, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final, cast
from unittest.mock import Mock, patch

import httpx
import pytest
import respx
import time_machine

import litellm
from litellm import Router
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap, model_cost_inputs
from litellm.litellm_core_utils.model_cost_table import changed_in_place, publish
from litellm.litellm_core_utils.ptu_pricing import ptu_config_error
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.openai_like.model_info import MODEL_INFO_REFRESH_SECONDS
from litellm.proxy.utils import _estimated_input_cost, create_model_info_response
from litellm.router_api import ChangeSet
from litellm.router_utils.pre_call_checks.prompt_caching_deployment_check import _honors_one_hour_cache_ttl
from litellm.types.router import (
    Deployment,
    DeploymentModelListingInfo,
    DeploymentTypedDict,
    LiteLLM_Params,
    LiteLLMParamsTypedDict,
    ModelInfo,
)
from litellm.utils import (
    get_model_cost_key,
    reapply_runtime_model_cost_registrations,
)
from tests.unit.conftest import BEDROCK_TTL_PROBE, ONE_HOUR_CACHE_WRITE_PRICE

_COPILOT_TOKEN_EXPIRES_AT: Final = 4_102_444_800


def _simulate_price_data_reload(fetched_catalog):
    """Drive what a price data reload does to this process's litellm state.

    Mirrors `litellm.litellm_core_utils.get_model_cost_map._install`, which is the
    one place both reload paths adopt a freshly fetched catalog; that wiring is
    covered in the proxy's own tests, so these exercise the replay itself
    without dragging the proxy in. The provider model sets that helper also
    repopulates are left alone, since nothing here reads them and rebuilding
    them from a two-entry catalog would outlive the test.
    """
    publish(fetched_catalog)
    reapply_runtime_model_cost_registrations()


def _nested_container_ids(value: object) -> frozenset[int]:
    """Identities of every dict/list reachable from `value`, so two structures can be
    checked for shared mutable state without writing into either one."""
    if isinstance(value, dict):
        return frozenset({id(value)} | {i for v in value.values() for i in _nested_container_ids(v)})
    if isinstance(value, list):
        return frozenset({id(value)} | {i for v in value for i in _nested_container_ids(v)})
    return frozenset()


def _restore_model_cost_entries(original_entries):
    for key, value in original_entries.items():
        if value is None:
            litellm.model_cost.pop(key, None)
        else:
            litellm.model_cost[key] = value
    publish(litellm.model_cost)


@pytest.mark.parametrize("initial_count", (1, DEFAULT_MAX_LRU_CACHE_SIZE + 1))
async def test_discovered_limits_survive_deployment_growth_and_removal(
    initial_count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    deployments: Final = tuple(
        Deployment(
            model_name=f"local-{index}",
            litellm_params=LiteLLM_Params(
                model="hosted_vllm/local-model", api_base="https://capacity.test/v1", api_key="local-key"
            ),
            model_info=ModelInfo(id=f"capacity-{index}"),
        )
        for index in range(DEFAULT_MAX_LRU_CACHE_SIZE + 2)
    )
    router: Final = Router(model_list=[deployment.to_json() for deployment in deployments[:initial_count]])
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": [{"id": "local-model", "max_model_len": 4096}]})
        )
    ) as client:
        handler.client = client
        await router.arefresh_model_info(client=handler)
        assert all(
            router.get_configured_token_limits(deployment.model_name) == (4096, 4096)
            for deployment in deployments[:initial_count]
        )
        for deployment in deployments[initial_count:]:
            router.add_deployment(deployment)
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        assert all(
            router.get_configured_token_limits(deployment.model_name) == (4096, 4096) for deployment in deployments
        )
        for deployment in deployments[-2:]:
            router.delete_deployment(deployment.model_info.id or "")
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        assert all(
            router.get_configured_token_limits(deployment.model_name) == (4096, 4096) for deployment in deployments[:-2]
        )
    publish(litellm.model_cost)


async def test_discovery_discards_metadata_for_a_replaced_deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    router: Final = Router(
        model_list=[
            {
                "model_name": "local",
                "litellm_params": {
                    "model": "hosted_vllm/local-model",
                    "api_base": "https://original.test/v1",
                    "api_key": "local-key",
                },
                "model_info": {"id": "replaced-deployment"},
            }
        ]
    )

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "original.test":
            router.upsert_deployment(
                Deployment(
                    model_name="local",
                    litellm_params=LiteLLM_Params(
                        model="hosted_vllm/local-model",
                        api_base="https://replacement.test/v1",
                        api_key="local-key",
                    ),
                    model_info=ModelInfo(id="replaced-deployment"),
                )
            )
            return httpx.Response(200, json={"data": [{"id": "local-model", "max_model_len": 8192}]})
        assert request.url.host == "replacement.test"
        return httpx.Response(200, json={"data": [{"id": "local-model", "max_model_len": 2048}]})

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        handler.client = client
        await router.arefresh_model_info(client=handler)
        assert router.get_configured_token_limits("local") == (None, None)
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        assert router.get_configured_token_limits("local") == (2048, 2048)
    publish(litellm.model_cost)


async def test_discovery_sends_the_secret_behind_an_oidc_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    token: Final = tmp_path / "token"
    token.write_text("local-secret")
    router: Final = Router(
        model_list=[
            {
                "model_name": "local",
                "litellm_params": {
                    "model": "hosted_vllm/local-model",
                    "api_base": "https://discovery.test/v1",
                    "api_key": f"oidc/file/{token}",
                },
                "model_info": {"id": "oidc-deployment"},
            }
        ]
    )
    authorizations: Final[list[str | None]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        authorizations.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={"data": [{"id": "local-model", "max_model_len": 4096}]})

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        handler.client = client
        await router.arefresh_model_info(client=handler)
    assert authorizations == ["Bearer local-secret"]
    publish(litellm.model_cost)


async def test_discovery_is_isolated_across_routers_and_reused_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    first, second = tuple(
        Router(
            model_list=[
                {
                    "model_name": "local",
                    "litellm_params": {
                        "model": "hosted_vllm/local-model",
                        "api_base": f"https://{host}.test/v1",
                        "api_key": "local-key",
                    },
                    "model_info": {"id": "shared-discovery-id"},
                }
            ]
        )
        for host in ("first", "second")
    )

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "unavailable.test":
            return httpx.Response(503)
        limit: Final = 8192 if request.url.host == "first.test" else 2048
        return httpx.Response(200, json={"data": [{"id": "local-model", "max_model_len": limit}]})

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        handler.client = client
        await first.arefresh_model_info(client=handler)
        assert second.get_configured_token_limits("local") == (None, None)
        await second.arefresh_model_info(client=handler)
        assert first.get_discovered_model_info("shared-discovery-id")["max_input_tokens"] == 8192
        assert first.get_configured_token_limits("local") == (8192, 8192)
        assert second.get_configured_token_limits("local") == (2048, 2048)
        assert litellm.model_cost["shared-discovery-id"].get("max_input_tokens") is None
        first.upsert_deployment(
            Deployment(
                model_name="local",
                litellm_params=LiteLLM_Params(
                    model="hosted_vllm/local-model",
                    api_base="https://unavailable.test/v1",
                    api_key="local-key",
                ),
                model_info=ModelInfo(id="shared-discovery-id"),
            )
        )
        assert first.get_configured_token_limits("local") == (None, None)
        await first.arefresh_model_info(client=handler)
        assert first.get_configured_token_limits("local") == (None, None)
        assert second.get_configured_token_limits("local") == (2048, 2048)
    publish(litellm.model_cost)


async def test_discovery_refreshes_other_endpoints_while_one_is_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    second_started: Final = asyncio.Event()
    router: Final = Router(
        model_list=[
            {
                "model_name": host,
                "litellm_params": {
                    "model": "hosted_vllm/local-model",
                    "api_base": f"https://{host}.test/v1",
                    "api_key": "local-key",
                },
            }
            for host in ("first", "second", "third")
        ]
    )

    async def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "first.test":
            await second_started.wait()
        if request.url.host == "second.test":
            second_started.set()
            return httpx.Response(503)
        return httpx.Response(200, json={"data": [{"id": "local-model", "max_model_len": 2048}]})

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        handler.client = client
        await asyncio.wait_for(router.arefresh_model_info(client=handler), timeout=2)
        assert router.get_configured_token_limits("first") == (2048, 2048)
        assert router.get_configured_token_limits("second") == (None, None)
        assert router.get_configured_token_limits("third") == (2048, 2048)
    publish(litellm.model_cost)


def _upstream_models_response(provider: str, context: int) -> httpx.Response:
    return httpx.Response(
        200,
        json=(
            {
                "models": [
                    {
                        "key": "local-model",
                        "loaded_instances": [{"id": "local-model", "config": {"context_length": context}}],
                    }
                ]
            }
            if provider == "lm_studio"
            else {"data": [{"id": "local-model", "max_model_len": context}]}
        ),
    )


@pytest.mark.parametrize(("provider", "discovered_output"), (("hosted_vllm", 8192), ("lm_studio", None)))
async def test_discovered_limits_outlast_their_cache_ttl_while_refreshes_fail(
    provider: str, discovered_output: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    clock: Final = Mock(return_value=0.0)
    router: Final = Router(
        model_list=[
            {
                "model_name": "local",
                "litellm_params": {
                    "model": f"{provider}/local-model",
                    "api_base": "https://outage.test/v1",
                    "api_key": "local-key",
                },
                "model_info": {"id": "outlasting-discovery"},
            }
        ]
    )
    router._core._hosted._discovered_model_info_cache = InMemoryCache(
        clock=clock, default_ttl=2 * MODEL_INFO_REFRESH_SECONDS
    )
    responses: Final = iter((_upstream_models_response(provider, 4096), _upstream_models_response(provider, 8192)))
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: next(responses, httpx.Response(503)))
    ) as client:
        handler.client = client
        await router.arefresh_model_info(client=handler)
        clock.return_value = MODEL_INFO_REFRESH_SECONDS
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        clock.return_value = 2 * MODEL_INFO_REFRESH_SECONDS + 1
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        assert router.get_configured_token_limits("local") == (8192, discovered_output)
        clock.return_value = 3 * MODEL_INFO_REFRESH_SECONDS + 1
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        assert router.get_configured_token_limits("local") == (8192, discovered_output)
        group: Final = router.get_model_group_info("local")
        assert group is not None
        assert group.max_input_tokens == 8192
    publish(litellm.model_cost)


@pytest.mark.parametrize("provider", ("hosted_vllm", "openai", "openai_like", "text-completion-openai"))
async def test_discovered_limits_are_isolated_overridable_and_refreshable(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    upstream_limit: Final = iter((8192, 4096, 16384, 2048))

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        assert request.headers["authorization"] == "Bearer local-key"
        return httpx.Response(200, json={"data": [{"id": "org/local-model", "max_model_len": next(upstream_limit)}]})

    router: Final = Router(
        model_list=[
            {
                "model_name": "local",
                "litellm_params": {
                    "model": f"{provider}/org/local-model",
                    "api_base": f"https://{host}.test/v1",
                    "api_key": "local-key",
                },
                "model_info": {"id": host, **overrides},
            }
            for host, overrides in (("one", {}), ("two", {"max_output_tokens": 512}))
        ],
        enable_pre_call_checks=True,
    )
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        handler.client = client
        await router.arefresh_model_info(client=handler)
        first: Final = router.get_router_model_info(id="one", deployment=None, received_model_name="local")
        second: Final = router.get_router_model_info(id="two", deployment=None, received_model_name="local")
        assert (first["max_input_tokens"], first["max_output_tokens"]) == (8192, 8192)
        assert (second["max_input_tokens"], second["max_output_tokens"]) == (4096, 512)
        group: Final = router.get_model_group_info("local")
        assert group is not None
        assert group.max_input_tokens == 8192
        listing: Final = router.get_model_listing_info("local")
        assert listing is not None
        assert listing.max_input_tokens == 8192
        assert router.get_configured_token_limits("local") == (8192, 8192)
        assert router.model_list[0]["model_info"].get("max_input_tokens") is None
        assert litellm.model_cost[f"{provider}/org/local-model"].get("max_input_tokens") is None
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        refreshed: Final = router.get_model_group_info("local")
        assert refreshed is not None
        assert refreshed.max_input_tokens == 16384
        assert (
            router.get_router_model_info(id="two", deployment=None, received_model_name="local")["max_output_tokens"]
            == 512
        )
    publish(litellm.model_cost)


async def test_discovery_preserves_input_overrides_and_survives_outages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    responses: Final = iter(
        (
            httpx.Response(200, json={"data": [{"id": "local-model", "max_model_len": 4096}]}),
            httpx.Response(503),
        )
    )

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "backend.test"
        assert request.headers["authorization"] == "Bearer local-key"
        assert request.headers["x-tenant"] == "tenant"
        return next(responses)

    router: Final = Router(
        model_list=[
            {
                "model_name": "configured",
                "litellm_params": {
                    "model": "hosted_vllm/local-model",
                    "api_base": "https://backend.test/v1",
                    "api_key": "unused-key",
                    "extra_headers": {"authorization": "Bearer local-key", "X-Tenant": "tenant"},
                },
                "model_info": {"id": "configured", "max_input_tokens": 1024},
            },
            {
                "model_name": "byok",
                "litellm_params": {
                    "model": "openai/local-model",
                    "api_base": "https://caller.test/v1",
                    "use_clientside_credentials": True,
                },
            },
            {"model_name": "default-openai", "litellm_params": {"model": "openai/local-model", "api_key": "unused"}},
        ]
    )
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    responder: Final = Mock(side_effect=respond)
    async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as client:
        handler.client = client
        await router.arefresh_model_info(client=handler)
        assert router.get_configured_token_limits("configured") == (1024, 4096)
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        assert router.get_configured_token_limits("configured") == (1024, 4096)
        assert router.get_configured_token_limits("byok") == (None, None)
        assert next(responses, None) is None
        assert responder.call_count == 2
    publish(litellm.model_cost)


@pytest.fixture
def openrouter_settings_cleared(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for env_var in ("OPENROUTER_API_BASE", "OPENROUTER_API_KEY", "OR_API_KEY"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setattr(litellm, "openrouter_key", None)
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    yield
    changed_in_place()


def _openrouter_catalog_response(request: httpx.Request) -> httpx.Response:
    assert request.url.path.endswith("/models/user")
    return httpx.Response(
        200,
        json={
            "data": [
                {"id": "vendor/capped", "context_length": 4096, "top_provider": {"max_completion_tokens": 1024}},
                {"id": "vendor/uncapped", "context_length": 8192, "top_provider": {"max_completion_tokens": None}},
            ]
        },
    )


def _openrouter_deployment(
    model_name: str, model: str, deployment_id: str, **model_info: int | None
) -> DeploymentTypedDict:
    return {
        "model_name": model_name,
        "litellm_params": {"model": model, "api_key": "openrouter-key"},
        "model_info": {"id": deployment_id, **model_info},
    }


async def _refresh_against(
    router: Router, respond: Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]
) -> None:
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        handler.client = client
        await router.arefresh_model_info(client=handler)


def _group_limits(router: Router, model_group: str) -> tuple[int | None, int | None]:
    group: Final = router.get_model_group_info(model_group)
    assert group is not None
    return group.max_input_tokens, group.max_output_tokens


PUBLISHED_OPENROUTER_LIMITS: Final = (
    ("vendor/capped", (4096, 1024)),
    ("vendor/capped:nitro", (4096, 1024)),
    ("vendor/uncapped", (8192, None)),
    ("vendor/unlisted", (None, None)),
)


@pytest.mark.parametrize(("catalog_id", "expected"), PUBLISHED_OPENROUTER_LIMITS)
async def test_openrouter_named_deployment_shows_the_limits_the_catalog_publishes(
    catalog_id: str, expected: tuple[int | None, int | None], openrouter_settings_cleared: None
) -> None:
    router: Final = Router(model_list=[_openrouter_deployment("named", f"openrouter/{catalog_id}", "named-id")])

    await _refresh_against(router, _openrouter_catalog_response)

    assert _group_limits(router, "named") == expected


@pytest.mark.parametrize(("catalog_id", "expected"), PUBLISHED_OPENROUTER_LIMITS)
async def test_openrouter_wildcard_deployment_shows_the_limits_of_each_concrete_model(
    catalog_id: str, expected: tuple[int | None, int | None], openrouter_settings_cleared: None
) -> None:
    router: Final = Router(model_list=[_openrouter_deployment("openrouter/*", "openrouter/*", "wild-id")])

    await _refresh_against(router, _openrouter_catalog_response)

    assert _group_limits(router, f"openrouter/{catalog_id}") == expected


async def test_discovered_model_info_without_a_model_keeps_answering_for_the_deployment_itself(
    openrouter_settings_cleared: None,
) -> None:
    router: Final = Router(
        model_list=[
            _openrouter_deployment("named", "openrouter/vendor/capped", "named-id"),
            _openrouter_deployment("openrouter/*", "openrouter/*", "wild-id"),
        ]
    )

    await _refresh_against(router, _openrouter_catalog_response)

    own_limits: Final = {"max_tokens": 1024, "max_input_tokens": 4096, "max_output_tokens": 1024}
    registry: Final = router.registry()
    assert registry.discovered_model_info("named-id") == own_limits
    assert registry.discovered_model_info("named-id", "openrouter/vendor/uncapped") == own_limits
    assert registry.discovered_model_info("wild-id") == {}
    assert registry.discovered_model_info("wild-id", "openrouter/vendor/capped") == own_limits


async def test_operator_model_info_beats_the_openrouter_catalog(openrouter_settings_cleared: None) -> None:
    router: Final = Router(
        model_list=[
            _openrouter_deployment("named", "openrouter/vendor/capped", "named-id", max_input_tokens=100),
            _openrouter_deployment("openrouter/*", "openrouter/*", "wild-id", max_output_tokens=50),
        ]
    )

    await _refresh_against(router, _openrouter_catalog_response)

    assert _group_limits(router, "named") == (100, 1024)
    assert _group_limits(router, "openrouter/vendor/capped") == (4096, 50)


@pytest.mark.parametrize(
    ("deployment", "model_group"),
    (
        (("named", "openrouter/vendor/capped", "named-id"), "named"),
        (("openrouter/*", "openrouter/*", "wild-id"), "openrouter/vendor/capped"),
    ),
)
async def test_openrouter_catalog_beats_a_cost_map_row_for_a_listed_model(
    deployment: tuple[str, str, str], model_group: str, openrouter_settings_cleared: None
) -> None:
    litellm.model_cost["openrouter/vendor/capped"] = {
        "litellm_provider": "openrouter",
        "mode": "chat",
        "max_input_tokens": 1,
        "max_output_tokens": 2,
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.002,
    }
    changed_in_place()
    router: Final = Router(model_list=[_openrouter_deployment(*deployment)])

    await _refresh_against(router, _openrouter_catalog_response)

    assert _group_limits(router, model_group) == (4096, 1024)


async def test_a_wildcard_models_request_time_info_reads_its_catalog_row_over_the_cost_map(
    openrouter_settings_cleared: None,
) -> None:
    litellm.model_cost["openrouter/vendor/capped"] = {
        "litellm_provider": "openrouter",
        "mode": "chat",
        "max_input_tokens": 1,
        "max_output_tokens": 2,
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.002,
    }
    changed_in_place()
    router: Final = Router(model_list=[_openrouter_deployment("openrouter/*", "openrouter/*", "wild-id")])

    await _refresh_against(router, _openrouter_catalog_response)

    registry: Final = router.registry()
    routed_copies: Final = registry.deployments("openrouter/vendor/capped", source="wildcard")
    request_time_infos: Final = (
        *(
            registry.router_model_info(deployment=dict(routed), received_model_name="openrouter/vendor/capped")
            for routed in routed_copies
        ),
        registry.router_model_info(deployment=None, received_model_name="openrouter/vendor/capped", id="wild-id"),
    )
    assert [(info["max_input_tokens"], info["max_output_tokens"]) for info in request_time_infos] == [
        (4096, 1024),
        (4096, 1024),
    ]


@pytest.mark.parametrize(
    ("deployment", "model_group"),
    (
        (("named", "openrouter/vendor/unlisted", "named-id"), "named"),
        (("openrouter/*", "openrouter/*", "wild-id"), "openrouter/vendor/unlisted"),
    ),
)
async def test_openrouter_cost_map_row_stays_for_a_model_the_catalog_does_not_list(
    deployment: tuple[str, str, str], model_group: str, openrouter_settings_cleared: None
) -> None:
    litellm.model_cost["openrouter/vendor/unlisted"] = {
        "litellm_provider": "openrouter",
        "mode": "chat",
        "max_input_tokens": 1,
        "max_output_tokens": 2,
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.002,
    }
    changed_in_place()
    router: Final = Router(model_list=[_openrouter_deployment(*deployment)])

    await _refresh_against(router, _openrouter_catalog_response)

    assert _group_limits(router, model_group) == (1, 2)


async def test_openrouter_group_takes_the_widest_published_limit_with_no_cost_data(
    openrouter_settings_cleared: None,
) -> None:
    router: Final = Router(
        model_list=[
            _openrouter_deployment("group", "openrouter/vendor/capped", "capped-id"),
            _openrouter_deployment("group", "openrouter/vendor/uncapped", "uncapped-id"),
        ]
    )

    await _refresh_against(router, _openrouter_catalog_response)

    assert _group_limits(router, "group") == (8192, 1024)


async def test_openrouter_deployments_on_one_key_share_one_catalog_fetch(openrouter_settings_cleared: None) -> None:
    router: Final = Router(
        model_list=[
            _openrouter_deployment("first", "openrouter/vendor/capped", "first-id"),
            _openrouter_deployment("second", "openrouter/vendor/uncapped", "second-id"),
            _openrouter_deployment("openrouter/*", "openrouter/*", "wild-id"),
        ]
    )
    requests: Final[list[httpx.Request]] = []

    async def respond_slowly(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        await asyncio.sleep(0.05)
        return _openrouter_catalog_response(request)

    await _refresh_against(router, respond_slowly)

    assert len(requests) == 1
    assert _group_limits(router, "first") == (4096, 1024)
    assert _group_limits(router, "second") == (8192, None)
    assert _group_limits(router, "openrouter/vendor/capped") == (4096, 1024)


@pytest.mark.parametrize(
    ("deployment", "model_group"),
    (
        (("named", "openrouter/vendor/capped", "named-id"), "named"),
        (("openrouter/*", "openrouter/*", "wild-id"), "openrouter/vendor/capped"),
    ),
)
async def test_an_openrouter_catalog_outage_keeps_the_last_published_limits(
    deployment: tuple[str, str, str], model_group: str, openrouter_settings_cleared: None
) -> None:
    router: Final = Router(model_list=[_openrouter_deployment(*deployment)])

    with time_machine.travel("2026-07-15T10:17:00Z", tick=False) as traveller:
        await _refresh_against(router, _openrouter_catalog_response)
        traveller.shift(MODEL_INFO_REFRESH_SECONDS + 1)
        await _refresh_against(router, lambda request: httpx.Response(503))
        traveller.shift(MODEL_INFO_REFRESH_SECONDS + 1)
        await _refresh_against(router, lambda request: httpx.Response(503))

        assert _group_limits(router, model_group) == (4096, 1024)


@pytest.mark.parametrize(
    ("deployment", "model_group"),
    (
        (("named", "openrouter/vendor/capped", "named-id"), "named"),
        (("openrouter/*", "openrouter/*", "wild-id"), "openrouter/vendor/capped"),
    ),
)
async def test_a_model_dropped_from_the_openrouter_catalog_loses_its_limits(
    deployment: tuple[str, str, str], model_group: str, openrouter_settings_cleared: None
) -> None:
    router: Final = Router(model_list=[_openrouter_deployment(*deployment)])

    await _refresh_against(router, _openrouter_catalog_response)
    router.cache.in_memory_cache.flush_cache()
    await _refresh_against(router, lambda request: httpx.Response(200, json={"data": []}))

    assert _group_limits(router, model_group) == (None, None)


@pytest.mark.parametrize(
    ("edited_params", "edited_model_info", "expected"),
    (
        ({"tpm": 5000}, {}, (4096, 1024)),
        ({}, {"max_output_tokens": 512}, (4096, 512)),
        ({"api_base": "https://relay.test/api/v1"}, {}, (None, None)),
    ),
)
async def test_editing_an_openrouter_deployment_keeps_its_limits_while_it_reaches_the_same_backend(
    edited_params: Mapping[str, object],
    edited_model_info: Mapping[str, object],
    expected: tuple[int | None, int | None],
    openrouter_settings_cleared: None,
) -> None:
    router: Final = Router(model_list=[_openrouter_deployment("named", "openrouter/vendor/capped", "named-id")])
    await _refresh_against(router, _openrouter_catalog_response)

    _ = router.upsert_deployment(
        Deployment.model_validate(
            {
                "model_name": "named",
                "litellm_params": {"model": "openrouter/vendor/capped", "api_key": "openrouter-key", **edited_params},
                "model_info": {"id": "named-id", **edited_model_info},
            }
        )
    )

    assert _group_limits(router, "named") == expected


@pytest.mark.parametrize("edited_id", ("capped-id", "uncapped-id"))
async def test_editing_one_openrouter_deployment_keeps_the_other_deployments_limits(
    edited_id: str, openrouter_settings_cleared: None
) -> None:
    deployments: Final = (
        _openrouter_deployment("capped", "openrouter/vendor/capped", "capped-id"),
        _openrouter_deployment("uncapped", "openrouter/vendor/uncapped", "uncapped-id"),
    )
    router: Final = Router(model_list=list(deployments))
    await _refresh_against(router, _openrouter_catalog_response)
    edited: Final = next(deployment for deployment in deployments if deployment["model_info"]["id"] == edited_id)

    _ = router.upsert_deployment(
        Deployment.model_validate({**edited, "litellm_params": {**edited["litellm_params"], "tpm": 5000}})
    )

    assert (_group_limits(router, "capped"), _group_limits(router, "uncapped")) == ((4096, 1024), (8192, None))


async def test_openrouter_discovery_without_a_key_makes_no_call(openrouter_settings_cleared: None) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "named", "litellm_params": {"model": "openrouter/vendor/capped"}},
            {"model_name": "openrouter/*", "litellm_params": {"model": "openrouter/*"}},
        ]
    )
    responder: Final = Mock(side_effect=_openrouter_catalog_response)

    await _refresh_against(router, responder)

    assert responder.call_count == 0
    assert _group_limits(router, "named") == (None, None)


async def test_openrouter_discovery_skips_a_caller_credentials_deployment(
    openrouter_settings_cleared: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "environment-key")
    router: Final = Router(
        model_list=[
            {
                "model_name": "byok",
                "litellm_params": {"model": "openrouter/vendor/capped", "use_clientside_credentials": True},
            }
        ]
    )
    responder: Final = Mock(side_effect=_openrouter_catalog_response)

    await _refresh_against(router, responder)

    assert responder.call_count == 0
    assert _group_limits(router, "byok") == (None, None)


async def test_openrouter_discovery_sends_the_secret_behind_an_oidc_key_to_the_configured_base(
    openrouter_settings_cleared: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    token: Final = tmp_path / "token"
    token.write_text("openrouter-secret")
    router: Final = Router(
        model_list=[
            {
                "model_name": "named",
                "litellm_params": {
                    "model": "openrouter/vendor/capped",
                    "api_base": "https://openrouter.test/tenant/v1",
                    "api_key": f"oidc/file/{token}",
                },
            }
        ]
    )
    requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _openrouter_catalog_response(request)

    await _refresh_against(router, respond)

    assert [str(request.url) for request in requests] == ["https://openrouter.test/tenant/v1/models/user"]
    assert requests[0].headers["authorization"] == "Bearer openrouter-secret"
    assert _group_limits(router, "named") == (4096, 1024)


async def test_openrouter_discovery_uses_the_key_from_the_environment(
    openrouter_settings_cleared: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "environment-key")
    router: Final = Router(
        model_list=[{"model_name": "named", "litellm_params": {"model": "openrouter/vendor/capped"}}]
    )
    authorizations: Final[list[str | None]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        authorizations.append(request.headers.get("Authorization"))
        return _openrouter_catalog_response(request)

    await _refresh_against(router, respond)

    assert authorizations == ["Bearer environment-key"]


def _deployment_reaching_openrouter_through(
    base_source: str, api_base: str, monkeypatch: pytest.MonkeyPatch
) -> DeploymentTypedDict:
    if base_source == "litellm.api_base":
        monkeypatch.setattr(litellm, "api_base", api_base)
    if base_source == "OPENROUTER_API_BASE":
        monkeypatch.setenv("OPENROUTER_API_BASE", api_base)
    deployment_base: Final = {"api_base": api_base} if base_source == "deployment" else {}
    return {"model_name": "named", "litellm_params": {"model": "openrouter/vendor/capped", **deployment_base}}


@pytest.mark.parametrize("base_source", ("deployment", "litellm.api_base", "OPENROUTER_API_BASE"))
@pytest.mark.parametrize(
    ("api_base", "expected_authorizations"),
    (
        ("https://openrouter.ai/api/v1", ("Bearer environment-key",)),
        ("https://elsewhere.test/api/v1", ()),
    ),
)
async def test_openrouter_discovery_sends_the_environment_key_only_to_openrouter(
    base_source: str,
    api_base: str,
    expected_authorizations: tuple[str, ...],
    openrouter_settings_cleared: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "environment-key")
    router: Final = Router(model_list=[_deployment_reaching_openrouter_through(base_source, api_base, monkeypatch)])
    authorizations: Final[list[str | None]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        authorizations.append(request.headers.get("Authorization"))
        return _openrouter_catalog_response(request)

    await _refresh_against(router, respond)

    assert tuple(authorizations) == expected_authorizations


async def test_a_wildcard_on_another_provider_is_still_not_discovered(openrouter_settings_cleared: None) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "hosted/*",
                "litellm_params": {
                    "model": "hosted_vllm/*",
                    "api_base": "https://backend.test/v1",
                    "api_key": "local-key",
                },
            }
        ]
    )
    responder: Final = Mock(return_value=httpx.Response(200, json={"data": []}))

    await _refresh_against(router, responder)

    assert responder.call_count == 0
    assert router.registry().group("hosted/model", field="listing_info") is None


async def test_openrouter_wildcard_listing_info_shows_each_concrete_models_limits(
    openrouter_settings_cleared: None,
) -> None:
    router: Final = Router(model_list=[_openrouter_deployment("openrouter/*", "openrouter/*", "wild-id")])

    await _refresh_against(router, _openrouter_catalog_response)

    listing_info: Final = router.registry().group("openrouter/vendor/capped", field="listing_info")
    assert listing_info == DeploymentModelListingInfo(cost_map_keys=(), max_input_tokens=4096, max_output_tokens=1024)
    assert router.registry().group("openrouter/vendor/unlisted", field="listing_info") is None


async def test_openrouter_wildcard_listing_info_skips_a_name_its_requests_do_not_route_to_it(
    openrouter_settings_cleared: None,
) -> None:
    router: Final = Router(model_list=[_openrouter_deployment("openrouter/*", "openrouter/*", "wild-id")])

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "openai/gpt-4o", "context_length": 4096}]})

    await _refresh_against(router, respond)

    assert router.registry().group("openrouter/openai/gpt-4o", field="listing_info") is not None
    assert router.registry().group("openai/gpt-4o", field="listing_info") is None


async def test_a_team_openrouter_wildcard_listing_info_shows_each_concrete_models_limits(
    openrouter_settings_cleared: None,
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "team-wild-name",
                "litellm_params": {"model": "openrouter/*", "api_key": "openrouter-key"},
                "model_info": {"id": "team-wild-id", "team_id": "team-1", "team_public_model_name": "openrouter/*"},
            }
        ]
    )

    await _refresh_against(router, _openrouter_catalog_response)

    listing_info: Final = router.registry().group("openrouter/vendor/capped", field="listing_info", team_id="team-1")
    assert listing_info == DeploymentModelListingInfo(cost_map_keys=(), max_input_tokens=4096, max_output_tokens=1024)


def _team_openrouter_wildcard(team_id: str, api_key: str) -> DeploymentTypedDict:
    return {
        "model_name": f"{team_id}-wild-name",
        "litellm_params": {"model": "openrouter/*", "api_key": api_key},
        "model_info": {"id": f"{team_id}-wild-id", "team_id": team_id, "team_public_model_name": "openrouter/*"},
    }


def _catalog_per_key(request: httpx.Request) -> httpx.Response:
    context_length, max_completion_tokens = {
        "Bearer key-one": (4096, 1024),
        "Bearer key-two": (2048, 512),
        "Bearer key-global": (1024, 256),
    }[request.headers["authorization"]]
    return httpx.Response(
        200,
        json={
            "data": [
                {
                    "id": "vendor/capped",
                    "context_length": context_length,
                    "top_provider": {"max_completion_tokens": max_completion_tokens},
                }
            ]
        },
    )


async def test_each_team_lists_the_limits_of_its_own_openrouter_wildcard(openrouter_settings_cleared: None) -> None:
    router: Final = Router(
        model_list=[
            _team_openrouter_wildcard("team-1", "key-one"),
            _team_openrouter_wildcard("team-2", "key-two"),
            {
                "model_name": "openrouter/*",
                "litellm_params": {"model": "openrouter/*", "api_key": "key-global"},
                "model_info": {"id": "global-wild-id"},
            },
        ]
    )

    await _refresh_against(router, _catalog_per_key)

    listed: Final = {
        team_id: router.registry().group("openrouter/vendor/capped", field="listing_info", team_id=team_id)
        for team_id in ("team-1", "team-2", "team-without-a-wildcard", None)
    }
    assert listed == {
        "team-1": DeploymentModelListingInfo(cost_map_keys=(), max_input_tokens=4096, max_output_tokens=1024),
        "team-2": DeploymentModelListingInfo(cost_map_keys=(), max_input_tokens=2048, max_output_tokens=512),
        "team-without-a-wildcard": DeploymentModelListingInfo(
            cost_map_keys=(), max_input_tokens=1024, max_output_tokens=256
        ),
        None: DeploymentModelListingInfo(cost_map_keys=(), max_input_tokens=1024, max_output_tokens=256),
    }


async def test_a_team_wildcard_under_the_public_wildcard_name_lists_its_limits_only_to_its_team(
    openrouter_settings_cleared: None,
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "openrouter/*",
                "litellm_params": {"model": "openrouter/*", "api_key": "key-global"},
                "model_info": {"id": "global-wild-id"},
            },
            {**_team_openrouter_wildcard("team-1", "key-one"), "model_name": "openrouter/*"},
        ]
    )

    await _refresh_against(router, _catalog_per_key)

    listed: Final = {
        team_id: router.registry().group("openrouter/vendor/capped", field="listing_info", team_id=team_id)
        for team_id in ("team-1", "team-2", None)
    }
    global_limits: Final = DeploymentModelListingInfo(cost_map_keys=(), max_input_tokens=1024, max_output_tokens=256)
    assert listed == {
        "team-1": DeploymentModelListingInfo(cost_map_keys=(), max_input_tokens=4096, max_output_tokens=1024),
        "team-2": global_limits,
        None: global_limits,
    }


async def test_openrouter_wildcard_listing_info_keeps_the_operator_limit(openrouter_settings_cleared: None) -> None:
    router: Final = Router(
        model_list=[_openrouter_deployment("openrouter/*", "openrouter/*", "wild-id", max_output_tokens=50)]
    )

    await _refresh_against(router, _openrouter_catalog_response)

    listing_info: Final = router.registry().group("openrouter/vendor/capped", field="listing_info")
    assert listing_info == DeploymentModelListingInfo(cost_map_keys=(), max_input_tokens=4096, max_output_tokens=50)


def _priced_deployment(model_id: str, provider: str | None) -> dict[str, object]:
    return {
        "model_name": "lit-priced-group",
        "litellm_params": {"model": "openai/lit-priced-backend", "api_key": "fake-key"},
        "model_info": {"id": model_id, "input_cost_per_token": 1e-6}
        | ({} if provider is None else {"litellm_provider": provider}),
    }


def test_a_model_list_build_keeps_the_name_index_through_its_deployments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    removed, *_ = litellm.model_cost
    register_model: Final = litellm.register_model
    found_after_a_deployment_registers: Final[dict[str, str | None]] = {}

    def swap_a_key_in_by_hand_after_the_first_deployment_registers(
        model_cost: Mapping[str, object], **kwargs: object
    ) -> object:
        if "lit-build-first" in litellm.model_cost and removed in litellm.model_cost:
            assert get_model_cost_key(removed.upper()) == removed
            del litellm.model_cost[removed]
            *_, last = litellm.model_cost
            last_row: Final = litellm.model_cost.pop(last)
            litellm.model_cost["Lit-Swapped-During-The-Build"] = {"litellm_provider": "openai", "mode": "chat"}
            litellm.model_cost[last] = last_row
        registered: Final = register_model(model_cost=model_cost, **kwargs)
        found: Final = get_model_cost_key("lit-swapped-during-the-build")
        found_after_a_deployment_registers.update({key: found for key in model_cost if key.startswith("lit-build-")})
        return registered

    monkeypatch.setattr(litellm, "register_model", swap_a_key_in_by_hand_after_the_first_deployment_registers)

    Router(model_list=[_priced_deployment("lit-build-first", None), _priced_deployment("lit-build-second", None)])

    assert get_model_cost_key("LIT-BUILD-SECOND") == "lit-build-second"
    assert found_after_a_deployment_registers == {"lit-build-first": None, "lit-build-second": None}
    register_model({"lit-registered-after-the-build": {"litellm_provider": "openai", "mode": "chat"}})
    assert get_model_cost_key("lit-swapped-during-the-build") == "Lit-Swapped-During-The-Build"


def test_a_deployment_that_drops_its_provider_on_a_model_list_replace_leaves_that_providers_keys() -> None:
    registered_first: Final = _priced_deployment("lit-provider-kept", "azure")
    router: Final = Router(model_list=[registered_first, _priced_deployment("lit-provider-dropped", "azure")])
    assert "lit-provider-dropped" in model_cost_inputs.keys_in(litellm.model_cost, "azure")

    router.set_model_list([registered_first, _priced_deployment("lit-provider-dropped", None)])

    assert "lit-provider-dropped" not in model_cost_inputs.keys_in(litellm.model_cost, "azure")


def test_should_not_pollute_shared_key_with_zero_cost_pricing():
    """
    When deployment A has input_cost_per_token=0 and deployment B has no
    custom pricing, deployment B should still report the built-in pricing
    (not zero).
    """
    backend_model = "vertex_ai/gemini-2.5-flash"

    # Grab built-in pricing before creating any router
    builtin_info = litellm.get_model_info(model=backend_model)
    builtin_input_cost = builtin_info["input_cost_per_token"]
    builtin_output_cost = builtin_info["output_cost_per_token"]

    # Sanity: built-in pricing should be non-zero for this model
    assert builtin_input_cost > 0, "Test requires a model with non-zero built-in pricing"
    assert builtin_output_cost > 0, "Test requires a model with non-zero built-in pricing"

    router = Router(
        model_list=[
            # Deployment A: explicit zero-cost pricing
            {
                "model_name": "custom-zero-cost-model",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "fake-key-1",
                },
                "model_info": {
                    "id": "deployment-a-zero-cost",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
            # Deployment B: no custom pricing, relies on built-in
            {
                "model_name": "standard-cost-model",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "fake-key-2",
                },
                "model_info": {
                    "id": "deployment-b-builtin-cost",
                },
            },
        ],
    )

    # Deployment A: should report zero pricing via its unique model_id
    info_a = router.get_deployment_model_info(
        model_id="deployment-a-zero-cost",
        model_name=backend_model,
    )
    assert info_a is not None
    assert info_a["input_cost_per_token"] == 0.0
    assert info_a["output_cost_per_token"] == 0.0

    # Deployment B: should report built-in pricing, NOT zero
    info_b = router.get_deployment_model_info(
        model_id="deployment-b-builtin-cost",
        model_name=backend_model,
    )
    assert info_b is not None
    assert info_b["input_cost_per_token"] == builtin_input_cost, (
        f"Deployment B should use built-in input cost {builtin_input_cost}, got {info_b['input_cost_per_token']}"
    )
    assert info_b["output_cost_per_token"] == builtin_output_cost, (
        f"Deployment B should use built-in output cost {builtin_output_cost}, got {info_b['output_cost_per_token']}"
    )


def test_should_not_pollute_shared_key_with_custom_nonzero_pricing():
    """
    A deployment with custom (non-zero) pricing should not overwrite
    the shared backend key's built-in pricing.
    """
    backend_model = "vertex_ai/gemini-2.5-flash"

    builtin_info = litellm.get_model_info(model=backend_model)
    builtin_input_cost = builtin_info["input_cost_per_token"]

    router = Router(
        model_list=[
            # Deployment with custom high pricing
            {
                "model_name": "expensive-model",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "fake-key-3",
                },
                "model_info": {
                    "id": "deployment-expensive",
                    "input_cost_per_token": 0.99,
                    "output_cost_per_token": 0.99,
                },
            },
            # Deployment relying on built-in pricing
            {
                "model_name": "standard-model",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "fake-key-4",
                },
                "model_info": {
                    "id": "deployment-standard",
                },
            },
        ],
    )

    # Custom pricing deployment should see its custom values
    info_expensive = router.get_deployment_model_info(
        model_id="deployment-expensive",
        model_name=backend_model,
    )
    assert info_expensive is not None
    assert info_expensive["input_cost_per_token"] == 0.99
    assert info_expensive["output_cost_per_token"] == 0.99

    # Standard deployment should still see built-in pricing
    info_standard = router.get_deployment_model_info(
        model_id="deployment-standard",
        model_name=backend_model,
    )
    assert info_standard is not None
    assert info_standard["input_cost_per_token"] == builtin_input_cost, (
        f"Standard deployment should use built-in pricing {builtin_input_cost}, "
        f"got {info_standard['input_cost_per_token']}"
    )


@pytest.mark.parametrize(
    ("flag", "reported_flag"),
    [
        ("supports_regex_lookaround", "supports_regex_lookaround"),
        ("supports_assistant_prefill", "supports_assistant_prefill"),
        ("supports_sampling_params", "supports_sampling_params"),
        ("supports_continuation", "supports_continuation"),
        (
            "supports_bedrock_native_structured_output_by_default",
            "supports_bedrock_native_structured_output_by_default",
        ),
        (
            "bedrock_supports_native_structured_output_by_default_v2",
            "supports_bedrock_native_structured_output_by_default",
        ),
    ],
)
def test_capability_flag_stays_on_the_deployment_that_set_it(flag: str, reported_flag: str) -> None:
    """A deployment's capability override must not land on the shared
    ``{provider}/{model}`` key, or every sibling deployment of that model would inherit it."""
    backend_model = "bedrock/us.xai.grok-4.6"
    deploy_id = "grok-deploy-keep-regex"

    builtin_flag = litellm.get_model_info(model=backend_model).get(reported_flag)
    model_keys = {
        deploy_id: litellm.model_cost.get(deploy_id),
        backend_model: copy.deepcopy(litellm.model_cost.get(backend_model)),
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "grok-keep-regex",
                    "litellm_params": {"model": backend_model},
                    "model_info": {"id": deploy_id, flag: not builtin_flag},
                }
            ],
        )

        assert litellm.model_cost[deploy_id][flag] is (not builtin_flag)
        assert litellm.get_model_info(model=backend_model).get(reported_flag) is builtin_flag
    finally:
        _restore_model_cost_entries(model_keys)


def test_pdf_opt_out_on_one_deployment_does_not_block_its_sibling(respx_mock: respx.MockRouter) -> None:
    api_base: Final = "http://localhost:12361/v1"
    backend_model: Final = "openai/qa-shared-pdf-backend"
    pdf_messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this."},
                {
                    "type": "file",
                    "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,JVBERi0xLjQK"},
                },
            ],
        }
    ]
    route: Final = respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-pdf",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "qa-shared-pdf-backend",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    model_keys: Final = {
        key: litellm.model_cost.get(key) for key in ("qa-pdf-marked", "qa-pdf-unmarked", backend_model)
    }
    try:
        router: Final = Router(
            model_list=[
                {
                    "model_name": "pdf-blocked",
                    "litellm_params": {"model": backend_model, "api_base": api_base, "api_key": "fake-key"},
                    "model_info": {"id": "qa-pdf-marked", "supports_pdf_input": False},
                },
                {
                    "model_name": "pdf-allowed",
                    "litellm_params": {"model": backend_model, "api_base": api_base, "api_key": "fake-key"},
                    "model_info": {"id": "qa-pdf-unmarked"},
                },
            ],
        )

        with pytest.raises(litellm.BadRequestError, match="does not accept PDF input"):
            router.completion(model="pdf-blocked", messages=pdf_messages)
        router.completion(model="pdf-allowed", messages=pdf_messages)

        assert route.call_count == 1
        assert json.loads(route.calls[0].request.content)["messages"] == pdf_messages
    finally:
        _restore_model_cost_entries(model_keys)


_TTL_FLAG: Final = "bedrock_supports_prompt_cache_ttl"
_FAKE_AWS: Final = MappingProxyType(
    {"aws_access_key_id": "AKIAEXAMPLE", "aws_secret_access_key": "fake-secret", "aws_region_name": "us-east-1"}
)
_BEDROCK_REPLIES: Final = MappingProxyType(
    {
        "converse": {
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            "metrics": {"latencyMs": 1},
        },
        "invoke": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": BEDROCK_TTL_PROBE,
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    }
)


class _SuccessEvents(CustomLogger):
    def __init__(self) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]  # CustomLogger's untyped init
        self.events: Final[list[Mapping[str, object]]] = []  # mutable-ok: success callbacks append each event

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):  # pyright: ignore[reportMissingParameterType]  # CustomLogger's untyped hook
        self.events.append(kwargs)


@pytest.mark.parametrize(
    ("sibling_flag", "base_row", "map_keeps_ttl"),
    [
        pytest.param(False, ONE_HOUR_CACHE_WRITE_PRICE, True, id="opt-out-beside-a-model-the-map-gives-a-ttl"),
        pytest.param(True, {}, False, id="opt-in-beside-a-model-the-map-gives-no-ttl"),
    ],
)
@pytest.mark.parametrize("flagged_first", [True, False], ids=["flagged-first", "flagged-last"])
@pytest.mark.asyncio
async def test_a_bedrock_prompt_cache_ttl_flag_stays_on_the_deployment_that_set_it(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    map_bedrock_rows: Callable[[Mapping[str, Mapping[str, object]]], None],
    sibling_flag: bool,
    base_row: Mapping[str, object],
    map_keeps_ttl: bool,
    flagged_first: bool,
) -> None:
    from litellm.proxy.proxy_server import _get_proxy_model_info

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    map_bedrock_rows(
        {
            BEDROCK_TTL_PROBE: {**base_row, "supports_prompt_caching": True},
            f"us.{BEDROCK_TTL_PROBE}": {"supports_prompt_caching": True},
        }
    )
    sent: Final[dict[str, Mapping[str, object]]] = {}  # mutable-ok: the mock transport records each route's body

    def reply(request: httpx.Request) -> httpx.Response:
        route: Final = request.url.path.rsplit("/", 1)[-1]
        sent[route] = json.loads(request.content)
        return httpx.Response(200, json=_BEDROCK_REPLIES[route])

    respx_mock.post(url__regex=r"https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/.*").mock(side_effect=reply)
    events: Final = _SuccessEvents()
    monkeypatch.setattr(litellm, "callbacks", [events])
    unflagged: Final = {
        "model_name": "converse-unflagged",
        "litellm_params": {"model": f"bedrock/converse/us.{BEDROCK_TTL_PROBE}", **_FAKE_AWS},
        "model_info": {"id": "converse-unflagged"},
    }
    flagged: Final = {
        "model_name": "invoke-flagged",
        "litellm_params": {"model": f"bedrock/invoke/us.{BEDROCK_TTL_PROBE}", **_FAKE_AWS},
        "model_info": {"id": "invoke-flagged", _TTL_FLAG: sibling_flag},
    }
    saved_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (
            "converse-unflagged",
            "invoke-flagged",
            f"bedrock/converse/us.{BEDROCK_TTL_PROBE}",
            f"bedrock/invoke/us.{BEDROCK_TTL_PROBE}",
        )
    }
    try:
        router: Final = Router(model_list=[flagged, unflagged] if flagged_first else [unflagged, flagged])
        for name in ("converse-unflagged", "invoke-flagged"):
            await router.acompletion(
                model=name,
                messages=[
                    {
                        "role": "system",
                        "content": [
                            {"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
                        ],
                    },
                    {"role": "user", "content": "hi"},
                ],
                max_tokens=8,
            )
        for _ in range(200):
            if len(events.events) == 2:
                break
            await asyncio.sleep(0.05)
        pin_verdicts: Final = {
            event["standard_logging_object"]["model_id"]: _honors_one_hour_cache_ttl(
                event["standard_logging_object"], event["litellm_params"]
            )
            for event in events.events
        }
        listed_flags: Final = {
            deployment["model_name"]: _get_proxy_model_info(model=copy.deepcopy(deployment))["model_info"].get(_TTL_FLAG)
            for deployment in router.get_model_list() or []
        }
    finally:
        _restore_model_cost_entries(saved_entries)

    assert sent["converse"]["system"][-1]["cachePoint"] == (
        {"type": "default", "ttl": "1h"} if map_keeps_ttl else {"type": "default"}
    )
    assert sent["invoke"]["system"][0]["cache_control"] == (
        {"type": "ephemeral", "ttl": "1h"} if sibling_flag else {"type": "ephemeral"}
    )
    assert pin_verdicts == {"converse-unflagged": map_keeps_ttl, "invoke-flagged": sibling_flag}
    assert listed_flags == {"converse-unflagged": None, "invoke-flagged": sibling_flag}


@pytest.mark.parametrize(
    ("backend_model", "sibling_model_info", "detail", "expected_part_levels", "expected_request_level"),
    (
        ("gemini/gemini-3.1-flash-image-preview", {"gemini_supports_media_resolution": True}, "original", (), None),
        (
            "gemini/gemini-4-neon",
            {"gemini_supports_media_resolution": False},
            "original",
            ("MEDIA_RESOLUTION_ULTRA_HIGH",),
            None,
        ),
        ("gemini/gemini-2.5-flash", {"gemini_supports_global_media_resolution": False}, "high", (), "MEDIA_RESOLUTION_HIGH"),
    ),
    ids=("true-sibling-keeps-the-default", "false-sibling-keeps-ultra-high", "global-false-sibling-keeps-request-wide"),
)
def test_a_media_resolution_flag_on_one_gemini_deployment_leaves_its_sibling_on_the_price_map(
    respx_mock: respx.MockRouter,
    backend_model: str,
    sibling_model_info: Mapping[str, bool],
    detail: str,
    expected_part_levels: tuple[str, ...],
    expected_request_level: str | None,
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://generativelanguage\.googleapis\.com/.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
            },
        )
    )
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in ("qa-flagged", "qa-plain", backend_model)
    }
    try:
        router: Final = Router(
            model_list=[
                {
                    "model_name": "flagged",
                    "litellm_params": {"model": backend_model, "api_key": "fake-key"},
                    "model_info": {"id": "qa-flagged", **sibling_model_info},
                },
                {
                    "model_name": "plain",
                    "litellm_params": {"model": backend_model, "api_key": "fake-key"},
                    "model_info": {"id": "qa-plain"},
                },
            ],
        )

        router.completion(
            model="plain",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this image?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,iVBORw0KGgo=", "detail": detail},
                        },
                    ],
                }
            ],
        )

        sent: Final = json.loads(route.calls.last.request.read())
        part_levels: Final = tuple(
            part["media_resolution"]["level"] for part in sent["contents"][0]["parts"] if "media_resolution" in part
        )
        assert part_levels == expected_part_levels
        assert sent.get("generationConfig", {}).get("mediaResolution") == expected_request_level
    finally:
        _restore_model_cost_entries(model_keys)


@pytest.mark.parametrize(
    ("catalog_flag", "sibling_flag", "shared_flag"),
    ((True, False, True), (True, "true", True), (None, True, True)),
    ids=("false-keeps-catalog-true", "string-keeps-catalog-true", "true-reaches-shared"),
)
def test_a_sibling_box_questions_flag_reaches_the_shared_key_only_as_true(
    catalog_flag: bool | None, sibling_flag: bool | str, shared_flag: bool
) -> None:
    backend_model: Final = "perplexity/box-isolation-check"
    catalog_row: Final = {
        "litellm_provider": "perplexity",
        "mode": "decisions",
        **({} if catalog_flag is None else {"supports_box_questions": catalog_flag}),
    }
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in ("unflagged-id", "sibling-id", backend_model)
    }
    litellm.model_cost[backend_model] = catalog_row
    publish(litellm.model_cost)
    try:
        Router(
            model_list=[
                {
                    "model_name": "box-isolation",
                    "litellm_params": {"model": backend_model},
                    "model_info": {"id": "unflagged-id"},
                },
                {
                    "model_name": "box-isolation",
                    "litellm_params": {"model": backend_model},
                    "model_info": {"id": "sibling-id", "supports_box_questions": sibling_flag},
                },
            ],
        )

        assert litellm.supports_box_questions(model=backend_model) is shared_flag
        assert litellm.model_cost["sibling-id"]["supports_box_questions"] == sibling_flag
    finally:
        _restore_model_cost_entries(model_keys)


@pytest.mark.parametrize(
    ("catalog_flag", "sibling_flag", "shared_flag"),
    ((True, False, True), (None, True, True)),
    ids=("false-keeps-catalog-true", "true-reaches-shared"),
)
def test_a_sibling_thinking_binding_flag_reaches_the_shared_key_only_as_true(
    catalog_flag: bool | None, sibling_flag: bool, shared_flag: bool
) -> None:
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    backend_model: Final = "anthropic/binding-isolation-check"
    catalog_row: Final = {
        "litellm_provider": "anthropic",
        "mode": "chat",
        **({} if catalog_flag is None else {"supports_thinking_block_binding": catalog_flag}),
    }
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in ("unflagged-id", "sibling-id", backend_model)
    }
    litellm.model_cost[backend_model] = catalog_row
    publish(litellm.model_cost)
    try:
        Router(
            model_list=[
                {
                    "model_name": "binding-isolation",
                    "litellm_params": {"model": backend_model},
                    "model_info": {"id": "unflagged-id"},
                },
                {
                    "model_name": "binding-isolation",
                    "litellm_params": {"model": backend_model},
                    "model_info": {"id": "sibling-id", "supports_thinking_block_binding": sibling_flag},
                },
            ],
        )

        assert (
            AnthropicModelInfo.supports_model_capability(backend_model, "supports_thinking_block_binding", "anthropic")
            is shared_flag
        )
        assert litellm.model_cost["sibling-id"]["supports_thinking_block_binding"] is sibling_flag
    finally:
        _restore_model_cost_entries(model_keys)


def _box_flag_deployment(
    backend_model: str, model_id: str, flag: bool | None, custom_llm_provider: str | None = None
) -> DeploymentTypedDict:
    return {
        "model_name": "box-withdraw",
        "litellm_params": {
            "model": backend_model,
            **({} if custom_llm_provider is None else {"custom_llm_provider": custom_llm_provider}),
        },
        "model_info": {"id": model_id, **({} if flag is None else {"supports_box_questions": flag})},
    }


@contextlib.contextmanager
def _live_box_router(backend_model: str, deployments: tuple[tuple[str, bool | None], ...]) -> Iterator[Router]:
    router: Final = Router(
        model_list=[_box_flag_deployment(backend_model, model_id, flag) for model_id, flag in deployments]
    )
    try:
        yield router
    finally:
        router.retire()


@pytest.mark.parametrize("opted_out_prefix", ["bedrock/", ""], ids=["prefixed", "unprefixed-model-name"])
def test_a_bedrock_native_output_opt_out_leaves_its_sibling_on_native_output(opted_out_prefix: str) -> None:
    from litellm.llms.bedrock.common_utils import bedrock_chat_uses_native_structured_output

    bare_model: Final = "anthropic.claude-sonnet-4-5-20250929-v1:0"
    backend_model: Final = f"bedrock/{bare_model}"
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in ("opted-out-id", "sibling-id", bare_model, backend_model)
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "native-opt-out",
                    "litellm_params": {"model": f"{opted_out_prefix}{bare_model}", "aws_region_name": "us-east-1"},
                    "model_info": {"id": "opted-out-id", "supports_native_structured_output": False},
                },
                {
                    "model_name": "native-default",
                    "litellm_params": {"model": backend_model, "aws_region_name": "us-east-1"},
                    "model_info": {"id": "sibling-id"},
                },
            ],
        )

        assert bedrock_chat_uses_native_structured_output(bare_model, "bedrock", {"id": "sibling-id"}) is True
    finally:
        _restore_model_cost_entries(model_keys)


@pytest.mark.parametrize(
    ("model", "opted_in_prefix"),
    [
        ("arn:aws:bedrock:us-east-1:111122223333:application-inference-profile/sibling-opt-in", "bedrock/"),
        ("us.amazon.nova-lite-v1:0", "bedrock/"),
        ("us.amazon.nova-lite-v1:0", ""),
    ],
    ids=["profile-arn-without-base-model", "named-model", "unprefixed-model-name"],
)
def test_a_bedrock_native_output_opt_in_stays_on_its_own_deployment(model: str, opted_in_prefix: str) -> None:
    from litellm.llms.bedrock.common_utils import bedrock_chat_uses_native_structured_output

    backend_model: Final = f"bedrock/{model}"
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in ("opted-in-id", "plain-id", model, backend_model)
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "native-opt-in",
                    "litellm_params": {"model": f"{opted_in_prefix}{model}", "aws_region_name": "us-east-1"},
                    "model_info": {"id": "opted-in-id", "supports_native_structured_output": True},
                },
                {
                    "model_name": "plain",
                    "litellm_params": {"model": backend_model, "aws_region_name": "us-east-1"},
                    "model_info": {"id": "plain-id"},
                },
            ],
        )

        assert bedrock_chat_uses_native_structured_output(model, "bedrock", {"id": "plain-id"}) is False
        assert (
            bedrock_chat_uses_native_structured_output(
                model, "bedrock", {"id": "opted-in-id", "supports_native_structured_output": True}
            )
            is True
        )
    finally:
        _restore_model_cost_entries(model_keys)


def test_a_bedrock_deployment_leaves_the_batch_native_output_choice_of_its_model_as_the_map_set_it() -> None:
    from litellm.llms.bedrock.common_utils import bedrock_batch_record_takes_native_output

    profile: Final = "us.anthropic.claude-batch-isolation-check"
    backend_model: Final = f"bedrock/{profile}"
    response_format: Final = {"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object"}}}
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in ("batch-isolation-id", profile, backend_model)
    }
    litellm.model_cost[profile] = {
        "litellm_provider": "bedrock",
        "mode": "chat",
        "supports_native_structured_output": False,
        "bedrock_supports_native_structured_output_by_default_v2": True,
    }
    publish(litellm.model_cost)
    try:
        before_router: Final = bedrock_batch_record_takes_native_output(f"invoke/{profile}", response_format)
        Router(
            model_list=[
                {
                    "model_name": "batch-isolation",
                    "litellm_params": {"model": backend_model, "aws_region_name": "us-east-1"},
                    "model_info": {"id": "batch-isolation-id"},
                },
            ],
        )

        assert bedrock_batch_record_takes_native_output(f"invoke/{profile}", response_format) is before_router
    finally:
        _restore_model_cost_entries(model_keys)


def test_an_anthropic_native_output_opt_out_still_reaches_its_own_calls() -> None:
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    bare_model: Final = "claude-sonnet-4-5-20250929"
    backend_model: Final = f"anthropic/{bare_model}"
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in ("anthropic-opted-out-id", bare_model, backend_model)
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "anthropic-opt-out",
                    "litellm_params": {"model": backend_model, "api_key": "fake-key"},
                    "model_info": {"id": "anthropic-opted-out-id", "supports_native_structured_output": False},
                },
            ],
        )

        assert AnthropicConfig().uses_native_structured_output(bare_model) is False
    finally:
        _restore_model_cost_entries(model_keys)


@pytest.mark.parametrize(
    ("catalog_box", "true_sibling_stays", "change", "shared_flag"),
    (
        (False, False, "update", False),
        (False, False, "delete", False),
        (False, False, "replace", False),
        (False, True, "update", True),
        (True, False, "update", True),
    ),
    ids=(
        "update-to-false-clears",
        "delete-clears",
        "replace-clears",
        "another-true-sibling-keeps",
        "catalog-true-keeps",
    ),
)
def test_a_withdrawn_box_questions_true_leaves_the_shared_key_once_no_sibling_sets_it(
    catalog_box: bool, true_sibling_stays: bool, change: str, shared_flag: bool
) -> None:
    backend_model: Final = (
        next(
            key
            for key, entry in GetModelCostMap.loaded_model_cost_map().items()
            if entry.get("supports_box_questions") is True
        )
        if catalog_box
        else "perplexity/box-withdraw-check"
    )
    deployments: Final = (
        ("unflagged-id", None),
        ("sibling-id", True),
        *((("other-true-id", True),) if true_sibling_stays else ()),
    )
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (*(model_id for model_id, _ in deployments), backend_model)
    }
    try:
        with _live_box_router(backend_model, deployments) as router:
            assert litellm.supports_box_questions(model=backend_model) is True
            if change == "replace":
                router.set_model_list(
                    [
                        _box_flag_deployment(backend_model, model_id, flag)
                        for model_id, flag in deployments
                        if model_id != "sibling-id"
                    ]
                )
            else:
                _ = router.apply(
                    ChangeSet(upsert=[Deployment(**_box_flag_deployment(backend_model, "sibling-id", False))])
                    if change == "update"
                    else ChangeSet(delete=["sibling-id"])
                )

            assert litellm.supports_box_questions(model=backend_model) is shared_flag
    finally:
        _restore_model_cost_entries(model_keys)


def test_a_failed_set_model_list_takes_back_the_box_questions_true_its_aborted_build_registered() -> None:
    backend_model: Final = "perplexity/box-withdraw-on-rollback"
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in ("unflagged-id", "false-id", "aborted-true-id", "unservable-id", backend_model)
    }
    unservable: Final = {
        "model_name": "box-withdraw",
        "litellm_params": {"model": backend_model, "input_cost_per_token": float("inf")},
        "model_info": {"id": "unservable-id"},
    }
    try:
        with _live_box_router(backend_model, (("unflagged-id", None), ("false-id", False))) as router:
            with pytest.raises(ValueError, match="cannot be served"):
                router.set_model_list(
                    [
                        _box_flag_deployment(backend_model, "unflagged-id", None),
                        _box_flag_deployment(backend_model, "aborted-true-id", True),
                        unservable,
                    ]
                )

            assert sorted(
                deployment["model_info"]["id"] for deployment in router.registry().deployments("box-withdraw")
            ) == ["false-id", "unflagged-id"]
            assert litellm.supports_box_questions(model=backend_model) is False
    finally:
        _restore_model_cost_entries(model_keys)


def test_a_failed_set_model_list_writes_no_row_for_a_box_questions_true_it_never_built() -> None:
    backend_model: Final = "perplexity/box-withdraw-on-rollback-served"
    never_built_model: Final = "perplexity/box-withdraw-never-built"
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in ("unflagged-id", "unservable-id", "never-built-id", backend_model, never_built_model)
    }
    unservable: Final = {
        "model_name": "box-withdraw",
        "litellm_params": {"model": backend_model, "input_cost_per_token": float("inf")},
        "model_info": {"id": "unservable-id"},
    }
    try:
        with _live_box_router(backend_model, (("unflagged-id", None),)) as router:
            with pytest.raises(ValueError, match="cannot be served"):
                router.set_model_list([unservable, _box_flag_deployment(never_built_model, "never-built-id", True)])

            assert never_built_model not in litellm.model_cost
    finally:
        _restore_model_cost_entries(model_keys)


def test_a_failed_set_model_list_takes_back_a_box_questions_true_whose_model_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend_model: Final = "perplexity/box-withdraw-on-rollback-env"
    monkeypatch.setenv("BOX_WITHDRAW_ROLLBACK_MODEL", backend_model)
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in ("unflagged-id", "env-true-id", "unservable-id", backend_model)
    }
    unservable: Final = {
        "model_name": "box-withdraw",
        "litellm_params": {"model": backend_model, "input_cost_per_token": float("inf")},
        "model_info": {"id": "unservable-id"},
    }
    try:
        with _live_box_router(backend_model, (("unflagged-id", None),)) as router:
            with pytest.raises(ValueError, match="cannot be served"):
                router.set_model_list(
                    [
                        _box_flag_deployment(backend_model, "unflagged-id", None),
                        _box_flag_deployment("os.environ/BOX_WITHDRAW_ROLLBACK_MODEL", "env-true-id", True),
                        unservable,
                    ]
                )

            assert litellm.supports_box_questions(model=backend_model) is False
    finally:
        _restore_model_cost_entries(model_keys)


def test_a_box_questions_true_another_live_router_serves_stays_on_the_shared_key() -> None:
    backend_model: Final = "perplexity/box-withdraw-across-routers"
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in ("unflagged-id", "sibling-id", "other-router-id", backend_model)
    }
    try:
        with (
            _live_box_router(backend_model, (("unflagged-id", None), ("sibling-id", True))) as router,
            _live_box_router(backend_model, (("other-router-id", True),)) as other_router,
        ):
            _ = router.apply(ChangeSet(delete=["sibling-id"]))
            assert litellm.supports_box_questions(model=backend_model) is True

            _ = other_router.apply(ChangeSet(delete=["other-router-id"]))
            assert litellm.supports_box_questions(model=backend_model) is False
    finally:
        _restore_model_cost_entries(model_keys)


@pytest.mark.parametrize("deleted_first", ("ui-true-id", "config-true-id"))
def test_a_box_questions_true_stays_while_a_sibling_spelled_with_its_provider_still_sets_it(deleted_first: str) -> None:
    backend_model: Final = next(
        key
        for key, entry in GetModelCostMap.loaded_model_cost_map().items()
        if entry.get("litellm_provider") == "typesafe" and entry.get("supports_box_questions") is not True
    )
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in ("unflagged-id", "config-true-id", "ui-true-id", backend_model)
    }
    try:
        with _live_box_router(backend_model, (("unflagged-id", None), ("config-true-id", True))) as router:
            _ = router.apply(
                ChangeSet(
                    upsert=[
                        Deployment(
                            **_box_flag_deployment(backend_model, "ui-true-id", True, custom_llm_provider="typesafe")
                        )
                    ]
                )
            )

            _ = router.apply(ChangeSet(delete=[deleted_first]))
            assert litellm.supports_box_questions(model=backend_model) is True

            _ = router.apply(ChangeSet(delete=[({"ui-true-id", "config-true-id"} - {deleted_first}).pop()]))
            assert litellm.supports_box_questions(model=backend_model) is False
    finally:
        _restore_model_cost_entries(model_keys)


def test_a_retired_router_takes_back_a_box_questions_true_no_live_router_still_sets() -> None:
    backend_model: Final = "perplexity/box-withdraw-on-retire"
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in ("unflagged-id", "first-true-id", "second-true-id", backend_model)
    }
    try:
        with _live_box_router(backend_model, (("unflagged-id", None),)):
            first: Final = Router(model_list=[_box_flag_deployment(backend_model, "first-true-id", True)])
            second: Final = Router(model_list=[_box_flag_deployment(backend_model, "second-true-id", True)])

            first.retire()
            assert litellm.supports_box_questions(model=backend_model) is True

            second.retire()
            assert litellm.supports_box_questions(model=backend_model) is False
    finally:
        _restore_model_cost_entries(model_keys)


def test_token_count_settings_stay_on_the_deployment_that_set_them() -> None:
    """A deployment's ``token_count_model`` and framing settings must not land on
    the shared ``{provider}/{model}`` key, or a sibling deployment of that model would count with them."""
    from litellm.proxy.common_utils.token_count_settings import cost_map_entry

    backend_model: Final = "bedrock/us.anthropic.claude-sonnet-5-5"
    deploy_id: Final = "sonnet-deploy-keep-token-count"
    configured: Final = {
        "token_count_model": {"model": "anthropic.claude-opus-5-5", "region": "us-west-2"},
        "token_count_framing": 7,
        "token_count_tool_framing": 3,
        "token_count_responses_framing": 5,
        "token_count_responses_tool_framing": 2,
        "token_count_user_turn_framing": 4,
        "token_count_tool_call_framing": 6,
        "token_count_host_rendered_tool_framing": 4,
        "token_count_thinking_framing": 4,
        "token_count_non_thinking_framing": 6,
        "token_count_thinking_on_by_default": True,
        "token_count_thinking_switches": ["reasoning_effort"],
        "token_count_responses_thinking_switches": ["reasoning.enabled"],
    }
    builtin: Final = {field: cost_map_entry(backend_model).get(field) for field in configured}
    assert all(builtin[field] != value for field, value in configured.items()), builtin
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (deploy_id, backend_model, backend_model.removeprefix("bedrock/"))
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "sonnet-keep-token-count",
                    "litellm_params": {"model": backend_model},
                    "model_info": {"id": deploy_id, **configured},
                }
            ],
        )

        assert {field: litellm.model_cost[deploy_id][field] for field in configured} == configured
        assert {field: cost_map_entry(backend_model).get(field) for field in configured} == builtin
    finally:
        _restore_model_cost_entries(model_keys)


def test_should_store_full_pricing_under_deployment_model_id():
    """
    Per-deployment pricing (including zero) should be stored and
    retrievable via the unique model_id key in litellm.model_cost.
    """
    backend_model = "vertex_ai/gemini-2.5-flash"

    router = Router(
        model_list=[
            {
                "model_name": "zero-cost-model",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "fake-key-5",
                },
                "model_info": {
                    "id": "deployment-zero-check",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
        ],
    )

    # The model_id entry should exist and have the zero pricing
    entry = litellm.model_cost.get("deployment-zero-check")
    assert entry is not None, "Deployment should be registered by model_id"
    assert entry["input_cost_per_token"] == 0.0
    assert entry["output_cost_per_token"] == 0.0


def test_should_preserve_builtin_pricing_regardless_of_deployment_order():
    """
    The built-in pricing should be preserved no matter which deployment
    is processed first (zero-cost first, or standard first).
    """
    backend_model = "vertex_ai/gemini-2.5-flash"

    builtin_info = litellm.get_model_info(model=backend_model)
    builtin_input_cost = builtin_info["input_cost_per_token"]
    builtin_output_cost = builtin_info["output_cost_per_token"]

    # Order 1: standard first, then zero-cost
    router1 = Router(
        model_list=[
            {
                "model_name": "standard-first",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "fake-key-6",
                },
                "model_info": {"id": "order1-standard"},
            },
            {
                "model_name": "zero-cost-second",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "fake-key-7",
                },
                "model_info": {
                    "id": "order1-zero",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
        ],
    )

    info_std_1 = router1.get_deployment_model_info(model_id="order1-standard", model_name=backend_model)
    assert info_std_1["input_cost_per_token"] == builtin_input_cost
    assert info_std_1["output_cost_per_token"] == builtin_output_cost

    # Order 2: zero-cost first, then standard
    router2 = Router(
        model_list=[
            {
                "model_name": "zero-cost-first",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "fake-key-8",
                },
                "model_info": {
                    "id": "order2-zero",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                },
            },
            {
                "model_name": "standard-second",
                "litellm_params": {
                    "model": backend_model,
                    "api_key": "fake-key-9",
                },
                "model_info": {"id": "order2-standard"},
            },
        ],
    )

    info_std_2 = router2.get_deployment_model_info(model_id="order2-standard", model_name=backend_model)
    assert info_std_2["input_cost_per_token"] == builtin_input_cost, (
        f"Order should not matter. Expected {builtin_input_cost}, got {info_std_2['input_cost_per_token']}"
    )
    assert info_std_2["output_cost_per_token"] == builtin_output_cost, (
        f"Order should not matter. Expected {builtin_output_cost}, got {info_std_2['output_cost_per_token']}"
    )


def test_responses_prefix_stripped_alias_registered_for_model_list():
    """
    Register ``litellm.model_cost`` under the backend key with ``responses/`` and
    under the stripped key (``responses_api_bridge_check`` removes that segment).
    """
    uid = "responses-strip-alias-test-a1b2c3d4"
    Router(
        model_list=[
            {
                "model_name": "azure-responses-strip-test",
                "litellm_params": {
                    "model": "responses/gpt-strip-test-a1b2c3d4",
                    "custom_llm_provider": "azure",
                    "api_key": "fake-key-strip",
                },
                "model_info": {
                    "id": uid,
                    "supports_native_streaming": True,
                },
            }
        ],
    )
    assert "azure/responses/gpt-strip-test-a1b2c3d4" in litellm.model_cost
    assert "azure/gpt-strip-test-a1b2c3d4" in litellm.model_cost
    assert litellm.model_cost["azure/gpt-strip-test-a1b2c3d4"].get("supports_native_streaming") is True


def test_responses_prefix_stripped_alias_registered_for_add_deployment():
    """Dynamic ``add_deployment`` must mirror ``_create_deployment`` registration."""
    uid = "add-dep-responses-strip-e5f6a7b8"
    router = Router(model_list=[])
    deployment = Deployment(
        model_name="dyn-responses-strip",
        litellm_params=LiteLLM_Params(
            model="responses/gpt-add-strip-e5f6a7b8",
            custom_llm_provider="azure",
            api_key="fake-key-add",
        ),
        model_info=ModelInfo(id=uid, supports_native_streaming=True),
    )
    router.add_deployment(deployment=deployment)
    assert "azure/responses/gpt-add-strip-e5f6a7b8" in litellm.model_cost
    assert "azure/gpt-add-strip-e5f6a7b8" in litellm.model_cost
    assert litellm.model_cost["azure/gpt-add-strip-e5f6a7b8"].get("supports_native_streaming") is True


def test_should_not_downgrade_chatgpt_shared_key_mode_with_alias_override():
    """
    ChatGPT aliases that share the same backend model should not be able to
    downgrade the shared backend key from responses -> chat during router setup.
    """
    from litellm.main import responses_api_bridge_check

    backend_model = "chatgpt/gpt-5.4"
    model_keys = {
        backend_model: copy.deepcopy(litellm.model_cost.get(backend_model)),
        "chatgpt-shared-mode-base": copy.deepcopy(litellm.model_cost.get("chatgpt-shared-mode-base")),
        "chatgpt-shared-mode-alias": copy.deepcopy(litellm.model_cost.get("chatgpt-shared-mode-alias")),
    }

    try:
        backend_entry = copy.deepcopy(model_keys[backend_model]) or {}
        backend_entry["litellm_provider"] = "chatgpt"
        backend_entry["mode"] = "responses"
        litellm.model_cost[backend_model] = backend_entry
        publish(litellm.model_cost)

        Router(
            model_list=[
                {
                    "model_name": model_name,
                    "litellm_params": {"model": "gpt-5.4", "custom_llm_provider": "chatgpt"},
                    "model_info": {"id": model_id, "mode": mode},
                }
                for model_name, model_id, mode in (
                    ("chatgpt/gpt-5.4", "chatgpt-shared-mode-base", "responses"),
                    ("chatgpt/gpt-5.4-medium", "chatgpt-shared-mode-alias", "chat"),
                )
            ]
        )

        assert litellm.model_cost[backend_model]["mode"] == "responses"
        assert "mode" in litellm.model_cost[backend_model]

        bridge_model_info, bridge_model = responses_api_bridge_check(
            model="gpt-5.4",
            custom_llm_provider="chatgpt",
        )
        assert bridge_model == "gpt-5.4"
        assert bridge_model_info["mode"] == "responses"
    finally:
        _restore_model_cost_entries(model_keys)


@pytest.mark.parametrize("service_tier", ("default", "priority", "flex"))
@pytest.mark.parametrize(
    "field",
    ("input_cost_per_token", "output_cost_per_token", "cache_read_input_token_cost", "input_cost_per_token_priority"),
)
@pytest.mark.parametrize("rate", (0.0, 0.004))
@pytest.mark.parametrize("explicit_base", (False, True))
@pytest.mark.parametrize("provider", (None, "bedrock"))
@pytest.mark.parametrize("registration_path", ("startup", "reload"))
def test_bedrock_deployment_inherits_invoked_profile_around_custom_prices(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    rate: float,
    explicit_base: bool,
    provider: str | None,
    registration_path: str,
    service_tier: str,
) -> None:
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

    model: Final = "openai.gpt-5.6-sol"
    profile: Final = f"us.{model}"
    base_model: Final = f"global.{model}"
    profile_prices: Final = {
        "litellm_provider": "bedrock",
        "mode": "chat",
        "input_cost_per_token": 0.01,
        "output_cost_per_token": 0.02,
        "cache_read_input_token_cost": 0.001,
        "input_cost_per_token_priority": 0.05,
        "output_cost_per_token_priority": 0.06,
        "input_cost_per_token_flex": 0.007,
        "output_cost_per_token_flex": 0.008,
    }
    base_prices: Final = {**profile_prices, "input_cost_per_token": 0.03, "output_cost_per_token": 0.04}
    monkeypatch.setattr(
        litellm, "model_cost", {**litellm.model_cost, profile: dict(profile_prices), base_model: dict(base_prices)}
    )
    deployment: Final = Deployment(
        model_name="profile-priced",
        litellm_params=LiteLLM_Params(
            model=f"converse/{model}" if provider else f"bedrock/converse/{model}",
            model_id=profile,
            custom_llm_provider=provider,
        ),
        model_info=ModelInfo(
            **{
                "id": "profile-priced-deployment",
                field: rate,
                **({"base_model": f"bedrock/{base_model}"} if explicit_base else {}),
            }
        ),
    )
    router: Final = Router(model_list=[deployment.to_json(exclude_none=True)])
    if registration_path == "reload":
        router.replay_model_cost_registrations()
    response: Final = ModelResponse(
        model=model,
        usage=Usage(
            prompt_tokens=100,
            completion_tokens=3,
            total_tokens=103,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=5),
        ),
    )
    catalog: Final = base_prices if explicit_base else profile_prices
    input_field: Final = "input_cost_per_token" + (f"_{service_tier}" if service_tier != "default" else "")
    output_field: Final = "output_cost_per_token" + (f"_{service_tier}" if service_tier != "default" else "")
    input_rate: Final = rate if field == input_field else catalog[input_field]
    output_rate: Final = rate if field == output_field else catalog[output_field]
    cache_rate: Final = rate if field == "cache_read_input_token_cost" else 0.001
    assert completion_cost(
        model=model,
        completion_response=response,
        custom_llm_provider="bedrock",
        custom_pricing=True,
        router_model_id="profile-priced-deployment",
        service_tier=service_tier,
    ) == pytest.approx(95 * input_rate + 3 * output_rate + 5 * cache_rate)
    assert litellm.model_cost[profile] == profile_prices


@pytest.mark.parametrize("catalog_entry", (None, {"litellm_provider": 1, "mode": "chat"}))
@pytest.mark.parametrize("known_model", (False, True))
@pytest.mark.parametrize("explicit_base", (False, True))
@pytest.mark.parametrize("service_tier", ("default", "priority", "flex"))
@pytest.mark.parametrize("override", (None, "cache_read_input_token_cost", "input_cost_per_token_priority"))
@pytest.mark.parametrize("reload", (False, True))
def test_bedrock_deployment_keeps_custom_prices_when_profile_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
    catalog_entry: dict[str, object] | None,
    known_model: bool,
    explicit_base: bool,
    service_tier: str,
    override: str | None,
    reload: bool,
) -> None:
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

    model: Final = "anthropic.unmapped-profile-pricing-test"
    profile: Final = (
        "us.anthropic.invalid-profile-pricing-test"
        if catalog_entry is not None
        else "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/opaque-test"
    )
    configured_prices: Final = {
        "litellm_provider": "bedrock",
        "mode": "chat",
        "input_cost_per_token": 0.03,
        "output_cost_per_token": 0.04,
        "cache_read_input_token_cost": 0.001,
        "input_cost_per_token_priority": 0.05,
        "output_cost_per_token_priority": 0.06,
        "input_cost_per_token_flex": 0.007,
        "output_cost_per_token_flex": 0.008,
    }
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            **({model: dict(configured_prices)} if known_model else {}),
            **({profile: catalog_entry} if catalog_entry is not None else {}),
        },
    )
    deployment: Final = Deployment(
        model_name="custom-priced",
        litellm_params=LiteLLM_Params(model=f"bedrock/converse/{model}", model_id=profile),
        model_info=ModelInfo(
            id="unmapped-profile-deployment",
            input_cost_per_token=0.01,
            output_cost_per_token=0.02,
            **({override: 0.0} if override else {}),
            **({"base_model": f"bedrock/{profile}"} if explicit_base else {}),
        ),
    )
    router: Final = Router(model_list=[deployment.to_json(exclude_none=True)])
    if reload:
        router.replay_model_cost_registrations()
    inherit_configured: Final = known_model and (not explicit_base or catalog_entry is None)
    tier_rates: Final = inherit_configured and service_tier != "default"
    input_rate: Final = configured_prices[f"input_cost_per_token_{service_tier}"] if tier_rates else 0.01
    output_rate: Final = configured_prices[f"output_cost_per_token_{service_tier}"] if tier_rates else 0.02
    effective_input: Final = (
        0.0 if override == "input_cost_per_token_priority" and service_tier == "priority" else input_rate
    )
    cache_rate: Final = (
        0.0 if override == "cache_read_input_token_cost" else (0.001 if inherit_configured else effective_input)
    )
    assert completion_cost(
        model=model,
        completion_response=ModelResponse(
            model=model,
            usage=Usage(
                prompt_tokens=100,
                completion_tokens=3,
                total_tokens=103,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=80),
            ),
        ),
        custom_llm_provider="bedrock",
        custom_pricing=True,
        router_model_id="unmapped-profile-deployment",
        service_tier=service_tier,
    ) == pytest.approx(20 * effective_input + 80 * cache_rate + 3 * output_rate)
    if known_model:
        assert {
            key: value for key, value in litellm.model_cost[model].items() if key in configured_prices
        } == configured_prices


@pytest.mark.parametrize(
    ("loaded", "upserted", "arn_deployment_id"),
    (
        (("model_id", "arn"), (), "by-arn-deployment"),
        (("arn", "model_id"), (), "by-arn-deployment"),
        (("arn",), ("model_id",), "by-arn-deployment"),
        (("arn",), ("model_id",), "by-model-id-deployment"),
    ),
    ids=("model_id_first", "arn_first", "model_id_added_later", "arn_edited_into_model_id"),
)
def test_bedrock_model_id_deployment_prices_the_same_beside_an_arn_deployment_of_its_profile(
    monkeypatch: pytest.MonkeyPatch,
    loaded: tuple[str, ...],
    upserted: tuple[str, ...],
    arn_deployment_id: str,
) -> None:
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

    model: Final = "anthropic.arn-sibling-profile-pricing-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/arn-sibling-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "output_cost_per_token": 0.04,
                "cache_read_input_token_cost": 0.001,
            },
        },
    )
    deployments: Final = MappingProxyType(
        {
            "arn": Deployment(
                model_name="by-arn",
                litellm_params=LiteLLM_Params(model=f"bedrock/{profile}"),
                model_info=ModelInfo(id=arn_deployment_id),
            ),
            "model_id": Deployment(
                model_name="by-model-id",
                litellm_params=LiteLLM_Params(model=f"bedrock/converse/{model}", model_id=profile),
                model_info=ModelInfo(
                    id="by-model-id-deployment", input_cost_per_token=0.01, output_cost_per_token=0.02
                ),
            ),
        }
    )
    router: Final = Router(model_list=[deployments[name].to_json(exclude_none=True) for name in loaded])
    for name in upserted:
        router.upsert_deployment(deployments[name])
    assert router.registry().has_deployment("by-model-id-deployment")
    assert router.registry().has_deployment(arn_deployment_id)
    assert completion_cost(
        model=model,
        completion_response=ModelResponse(
            model=model,
            usage=Usage(
                prompt_tokens=100,
                completion_tokens=3,
                total_tokens=103,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=80),
            ),
        ),
        custom_llm_provider="bedrock",
        custom_pricing=True,
        router_model_id="by-model-id-deployment",
    ) == pytest.approx(20 * 0.01 + 80 * 0.001 + 3 * 0.02)


@pytest.mark.parametrize(
    ("profile_row", "field"),
    (
        ({"mode": "chat", "cache_read_input_token_cost": 0.005}, "cache_read_input_token_cost"),
        (
            {"input_cost_per_token": 0.05, "output_cost_per_token": 0.06, "cache_read_input_token_cost": 0.005},
            "cache_read_input_token_cost",
        ),
        ({"mode": "image_generation", "output_cost_per_image": 0.09}, "output_cost_per_image"),
    ),
    ids=("cache_price_only", "no_mode", "image_price_only"),
)
def test_bedrock_model_id_deployment_takes_the_price_its_profile_row_declares(
    monkeypatch: pytest.MonkeyPatch, profile_row: dict[str, object], field: str
) -> None:
    model: Final = "anthropic.priced-profile-row-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/priced-row-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "output_cost_per_token": 0.04,
                "cache_read_input_token_cost": 0.001,
                "output_cost_per_image": 0.06,
            },
            f"bedrock/{profile}": {"litellm_provider": "bedrock", **profile_row},
        },
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "by-model-id",
                "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
                "model_info": {
                    "id": "priced-profile-deployment",
                    "input_cost_per_token": 0.01,
                    "output_cost_per_token": 0.02,
                },
            }
        ]
    )
    assert router.registry().has_deployment("priced-profile-deployment")
    assert litellm.model_cost["priced-profile-deployment"][field] == profile_row[field]


def test_bedrock_model_id_deployment_bills_tokens_at_base_rates_its_profile_row_leaves_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import ModelResponse, Usage

    model: Final = "anthropic.cache-only-profile-row-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/cache-only-row-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "output_cost_per_token": 0.04,
            },
            f"bedrock/{profile}": {"litellm_provider": "bedrock", "mode": "chat", "cache_read_input_token_cost": 0.005},
        },
    )
    Router(
        model_list=[
            {
                "model_name": "by-model-id",
                "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
                "model_info": {"id": "cache-only-profile-deployment"},
            }
        ]
    )
    assert completion_cost(
        model=model,
        completion_response=ModelResponse(
            model=model, usage=Usage(prompt_tokens=100, completion_tokens=3, total_tokens=103)
        ),
        custom_llm_provider="bedrock",
        custom_pricing=True,
        router_model_id="cache-only-profile-deployment",
    ) == pytest.approx(100 * 0.03 + 3 * 0.04)


@pytest.mark.parametrize("custom_pricing", (False, True))
@pytest.mark.parametrize("profile_mode", (None, "chat"))
@pytest.mark.parametrize("route", ("", "converse/"))
def test_bedrock_model_id_deployment_bills_cached_tokens_at_the_served_model_cache_price_its_profile_row_leaves_out(
    monkeypatch: pytest.MonkeyPatch, profile_mode: str | None, route: str, custom_pricing: bool
) -> None:
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

    model: Final = "anthropic.priced-profile-cache-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/priced-profile-cache-test"
    profile_row: Final = {"litellm_provider": "bedrock", "input_cost_per_token": 0.01, "output_cost_per_token": 0.02}
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "output_cost_per_token": 0.04,
                "cache_read_input_token_cost": 0.001,
            },
            f"bedrock/{profile}": {**profile_row, "mode": profile_mode} if profile_mode else profile_row,
        },
    )
    Router(
        model_list=[
            {
                "model_name": "by-model-id",
                "litellm_params": {"model": f"bedrock/{route}{model}", "model_id": profile},
                "model_info": {"id": "priced-profile-cache-deployment"},
            }
        ]
    )
    assert completion_cost(
        model=model,
        completion_response=ModelResponse(
            model=model,
            usage=Usage(
                prompt_tokens=100,
                completion_tokens=3,
                total_tokens=103,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=80),
            ),
        ),
        custom_llm_provider="bedrock",
        custom_pricing=custom_pricing,
        router_model_id="priced-profile-cache-deployment",
        optional_params={"model_id": profile},
    ) == pytest.approx(20 * 0.01 + 80 * 0.001 + 3 * 0.02)


def test_bedrock_model_id_deployment_bills_cached_tokens_at_the_cache_price_its_profile_row_declares_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

    model: Final = "anthropic.cache-only-profile-price-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/cache-only-price-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "output_cost_per_token": 0.04,
                "cache_read_input_token_cost": 0.003,
            },
            f"bedrock/{profile}": {"litellm_provider": "bedrock", "cache_read_input_token_cost": 0.001},
        },
    )
    Router(
        model_list=[
            {
                "model_name": "by-model-id",
                "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
                "model_info": {"id": "cache-only-profile-price-deployment"},
            }
        ]
    )
    assert completion_cost(
        model=model,
        completion_response=ModelResponse(
            model=model,
            usage=Usage(
                prompt_tokens=100,
                completion_tokens=3,
                total_tokens=103,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=80),
            ),
        ),
        custom_llm_provider="bedrock",
        router_model_id="cache-only-profile-price-deployment",
        optional_params={"model_id": profile},
    ) == pytest.approx(20 * 0.03 + 80 * 0.001 + 3 * 0.04)


@pytest.mark.parametrize(
    ("profile_row", "registered_price", "flat_input_price"),
    (
        ({"input_cost_per_token": 0.01, "output_cost_per_token": 0.02}, None, 0.01),
        ({"output_cost_per_token": 0.02}, 0.05, 0.05),
    ),
    ids=("profile_row_flat_price", "registered_flat_price"),
)
def test_bedrock_model_id_deployment_bills_a_long_prompt_at_the_flat_input_price_over_the_served_model_threshold(
    monkeypatch: pytest.MonkeyPatch,
    profile_row: dict[str, float],
    registered_price: float | None,
    flat_input_price: float,
) -> None:
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import ModelResponse, Usage

    model: Final = "anthropic.flat-price-over-threshold-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/flat-over-threshold-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "input_cost_per_token_above_200k_tokens": 0.06,
                "output_cost_per_token": 0.04,
            },
            f"bedrock/{profile}": {"litellm_provider": "bedrock", **profile_row},
        },
    )
    if registered_price is not None:
        litellm.register_model(
            {model: {"litellm_provider": "bedrock", "input_cost_per_token": registered_price}},
            persist_across_reloads=False,
        )
    Router(
        model_list=[
            {
                "model_name": "by-model-id",
                "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
                "model_info": {"id": "flat-over-threshold-deployment"},
            }
        ]
    )
    assert completion_cost(
        model=model,
        completion_response=ModelResponse(
            model=model, usage=Usage(prompt_tokens=300_000, completion_tokens=3, total_tokens=300_003)
        ),
        custom_llm_provider="bedrock",
        router_model_id="flat-over-threshold-deployment",
        optional_params={"model_id": profile},
    ) == pytest.approx(300_000 * flat_input_price + 3 * 0.02)


@pytest.mark.parametrize("arn_deployment", ("listed first", "listed last", "absent"))
def test_bedrock_deployment_with_its_profile_as_base_model_bills_the_served_model_cache_price_beside_an_arn_deployment(
    monkeypatch: pytest.MonkeyPatch, arn_deployment: str
) -> None:
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

    model: Final = "anthropic.profile-base-model-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/base-model-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "output_cost_per_token": 0.04,
                "cache_read_input_token_cost": 0.001,
            },
        },
    )
    by_model_id: Final = {
        "model_name": "by-model-id",
        "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
        "model_info": {
            "id": "profile-base-model-deployment",
            "base_model": f"bedrock/{profile}",
            "input_cost_per_token": 0.01,
            "output_cost_per_token": 0.02,
        },
    }
    by_arn: Final = {
        "model_name": "by-arn",
        "litellm_params": {"model": f"bedrock/{profile}"},
        "model_info": {"id": "profile-arn-deployment"},
    }

    def cost() -> float:
        return completion_cost(
            model=model,
            completion_response=ModelResponse(
                model=model,
                usage=Usage(
                    prompt_tokens=100,
                    completion_tokens=3,
                    total_tokens=103,
                    prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=80),
                ),
            ),
            custom_llm_provider="bedrock",
            custom_pricing=True,
            router_model_id="profile-base-model-deployment",
        )

    model_list: Final = {
        "listed first": [by_arn, by_model_id],
        "listed last": [by_model_id, by_arn],
        "absent": [by_model_id],
    }[arn_deployment]
    router: Final = Router(model_list=model_list)
    assert router.registry().has_deployment("profile-base-model-deployment")
    assert cost() == pytest.approx(20 * 0.01 + 80 * 0.001 + 3 * 0.02)


@pytest.mark.parametrize(
    ("arn_route", "base_model_route"),
    (("", ""), ("converse/", "converse/"), ("invoke/", "invoke/"), ("", "converse/"), ("converse/", "")),
)
def test_bedrock_deployment_with_its_profile_as_unpriced_base_model_bills_served_model_rates_beside_an_arn_deployment(
    monkeypatch: pytest.MonkeyPatch, arn_route: str, base_model_route: str
) -> None:
    model: Final = "anthropic.profile-unpriced-base-model-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/unpriced-base-model-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "output_cost_per_token": 0.04,
            },
        },
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "by-arn",
                "litellm_params": {"model": f"bedrock/{arn_route}{profile}"},
                "model_info": {"id": "unpriced-profile-arn-deployment"},
            },
            {
                "model_name": "by-base-model",
                "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
                "model_info": {
                    "id": "unpriced-profile-base-model-deployment",
                    "base_model": f"bedrock/{base_model_route}{profile}",
                },
            },
        ]
    )

    response: Final = router.completion(
        model="by-base-model",
        messages=[{"role": "user", "content": "hi"}],
        mock_response=litellm.ModelResponse(
            model=model, usage=litellm.Usage(prompt_tokens=100, completion_tokens=3, total_tokens=103)
        ),
    )

    assert isinstance(response, litellm.ModelResponse)
    assert response._hidden_params["response_cost"] == pytest.approx(100 * 0.03 + 3 * 0.04)


@respx.mock
def test_a_custom_rate_at_a_threshold_no_pricing_field_declares_is_billed_and_stays_off_the_wire() -> None:
    rates: Final = {
        "input_cost_per_token": 0.01,
        "output_cost_per_token": 0.02,
        "input_cost_per_token_above_256k_tokens": 0.03,
        "output_cost_per_token_above_256k_tokens": 0.04,
    }
    upstream: Final = respx.post("https://tiered.example/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "tiered",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 300_000, "completion_tokens": 10, "total_tokens": 300_010},
            },
        )
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "tiered",
                "litellm_params": {
                    "model": "openai/tiered",
                    "api_key": "sk-test",
                    "api_base": "https://tiered.example/v1",
                    **rates,
                },
                "model_info": {"id": "undeclared-threshold-deployment"},
            }
        ]
    )

    response: Final = router.completion(model="tiered", messages=[{"role": "user", "content": "hi"}])

    assert isinstance(response, litellm.ModelResponse)
    assert response._hidden_params["response_cost"] == pytest.approx(300_000 * 0.03 + 10 * 0.04)
    assert json.loads(upstream.calls.last.request.content) == {
        "model": "tiered",
        "messages": [{"role": "user", "content": "hi"}],
    }


@pytest.mark.parametrize("arn_deployment", ("listed first", "listed last", "absent"))
def test_bedrock_profile_row_keyed_by_the_bare_arn_prices_model_id_and_base_model_deployments_in_any_load_order(
    monkeypatch: pytest.MonkeyPatch, arn_deployment: str
) -> None:
    model: Final = "anthropic.bare-arn-row-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/bare-arn-row-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "output_cost_per_token": 0.04,
            },
            profile: {"litellm_provider": "bedrock", "input_cost_per_token": 0.01, "output_cost_per_token": 0.02},
        },
    )
    by_arn: Final = {
        "model_name": "by-arn",
        "litellm_params": {"model": f"bedrock/{profile}"},
        "model_info": {"id": "bare-row-arn"},
    }
    profile_deployments: Final = [
        {
            "model_name": "by-model-id",
            "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
            "model_info": {"id": "bare-row-model-id"},
        },
        {
            "model_name": "by-base-model",
            "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
            "model_info": {"id": "bare-row-base-model", "base_model": f"bedrock/{profile}"},
        },
    ]
    router: Final = Router(
        model_list={
            "listed first": [by_arn, *profile_deployments],
            "listed last": [*profile_deployments, by_arn],
            "absent": profile_deployments,
        }[arn_deployment]
    )

    def bill(model_group: str) -> float:
        response: Final = router.completion(
            model=model_group,
            messages=[{"role": "user", "content": "hi"}],
            mock_response=litellm.ModelResponse(
                model=model, usage=litellm.Usage(prompt_tokens=100, completion_tokens=3, total_tokens=103)
            ),
        )
        assert isinstance(response, litellm.ModelResponse)
        return response._hidden_params["response_cost"]

    group: Final = router.get_model_group_info("by-model-id")
    assert group is not None
    assert (group.input_cost_per_token, group.output_cost_per_token) == pytest.approx((0.01, 0.02))
    assert bill("by-model-id") == pytest.approx(100 * 0.01 + 3 * 0.02)
    assert bill("by-base-model") == pytest.approx(100 * 0.01 + 3 * 0.02)


@pytest.mark.parametrize("arn_deployment", ("listed first", "listed last", "absent"))
@pytest.mark.parametrize("base_model_route", ("bedrock/", ""))
@pytest.mark.parametrize("route", ("bedrock/", "bedrock/converse/"))
def test_bedrock_base_model_naming_a_profile_arn_priced_by_its_bare_row_bills_and_estimates_at_the_profile_prices(
    monkeypatch: pytest.MonkeyPatch, route: str, base_model_route: str, arn_deployment: str
) -> None:
    model: Final = "anthropic.prefixed-arn-row-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/prefixed-arn-row-test"
    base_model: Final = f"{base_model_route}{profile}"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **_bedrock_served_model_cost(model),
            profile: {"litellm_provider": "bedrock", "input_cost_per_token": 0.01, "output_cost_per_token": 0.02},
        },
    )
    by_arn: Final = {
        "model_name": "by-arn",
        "litellm_params": {"model": f"bedrock/{profile}"},
        "model_info": {"id": "prefixed-arn-row-arn"},
    }
    by_base_model: Final = {
        "model_name": "by-base-model",
        "litellm_params": {"model": f"{route}{model}"},
        "model_info": {"id": "prefixed-arn-row-base-model", "base_model": base_model},
    }
    router: Final = Router(
        model_list={
            "listed first": [by_arn, by_base_model],
            "listed last": [by_base_model, by_arn],
            "absent": [by_base_model],
        }[arn_deployment]
    )

    assert _mock_completion(router, "by-base-model", model) == pytest.approx(100 * 0.01 + 3 * 0.02)
    assert _estimated_input_cost(
        {"model": f"{route}{model}", "custom_llm_provider": "bedrock", "call_type": "completion"},
        100,
        "prefixed-arn-row-base-model",
        base_model,
    ) == pytest.approx(100 * 0.01)


@pytest.mark.parametrize(
    "profile_prices",
    ({"input_cost_per_token": 0.01, "output_cost_per_token": 0.02}, {"cache_read_input_token_cost": 0.005}),
    ids=("input and output prices", "cache read price only"),
)
@pytest.mark.parametrize("base_model_route", ("bedrock/", ""))
@pytest.mark.parametrize("with_model_id", (True, False))
def test_bedrock_base_model_naming_a_partly_priced_profile_bills_like_any_other_base_model(
    monkeypatch: pytest.MonkeyPatch,
    profile_prices: dict[str, float],
    base_model_route: str,
    with_model_id: bool,
) -> None:
    model: Final = "anthropic.partial-profile-row-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/partial-row-test"
    plain_base_model: Final = "partial-profile-row-plain-name"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **_bedrock_served_model_cost(model),
            profile: {"litellm_provider": "bedrock", "mode": "chat", **profile_prices},
            plain_base_model: {"litellm_provider": "bedrock", "mode": "chat", **profile_prices},
        },
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "by-plain-base-model",
                "litellm_params": {"model": f"bedrock/converse/{model}"},
                "model_info": {"id": "partial-row-plain-base-model", "base_model": plain_base_model},
            },
            {
                "model_name": "by-base-model",
                "litellm_params": {
                    "model": f"bedrock/converse/{model}",
                    **({"model_id": profile} if with_model_id else {}),
                },
                "model_info": {"id": "partial-row-base-model", "base_model": f"{base_model_route}{profile}"},
            },
        ]
    )

    plain_bill: Final = _mock_completion(router, "by-plain-base-model", model, cached_tokens=50)
    assert plain_bill > 0
    assert _mock_completion(router, "by-base-model", model, cached_tokens=50) == pytest.approx(plain_bill)


@pytest.mark.parametrize("limited_first", (True, False))
def test_a_token_limit_on_a_bedrock_profile_arn_deployment_stays_off_its_converse_sibling(
    monkeypatch: pytest.MonkeyPatch, limited_first: bool
) -> None:
    model: Final = "anthropic.arn-limit-spread-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/limit-spread-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **_bedrock_served_model_cost(model),
            profile: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.01,
                "output_cost_per_token": 0.02,
            },
        },
    )
    limited: Final = {
        "model_name": "limited",
        "litellm_params": {"model": f"bedrock/{profile}"},
        "model_info": {"id": "limit-spread-limited", "max_input_tokens": 10},
    }
    siblings: Final = [
        {
            "model_name": "open",
            "litellm_params": {"model": f"bedrock/converse/{profile}"},
            "model_info": {"id": "limit-spread-open"},
        },
        {
            "model_name": "by-base-model",
            "litellm_params": {"model": f"bedrock/converse/{model}"},
            "model_info": {"id": "limit-spread-base-model", "base_model": f"bedrock/{profile}"},
        },
    ]
    router: Final = Router(
        model_list=[limited, *siblings] if limited_first else [*siblings, limited], enable_pre_call_checks=True
    )
    long_prompt: Final = [{"role": "user", "content": " ".join(["word"] * 200)}]

    with pytest.raises(litellm.ContextWindowExceededError):
        router.completion(model="limited", messages=long_prompt, mock_response="ok")
    assert isinstance(router.completion(model="open", messages=long_prompt, mock_response="ok"), litellm.ModelResponse)
    assert _mock_completion(router, "by-base-model", model) == pytest.approx(100 * 0.01 + 3 * 0.02)


def _bedrock_served_model_cost(model: str) -> dict[str, object]:
    return {
        **litellm.model_cost,
        model: {
            "litellm_provider": "bedrock",
            "mode": "chat",
            "input_cost_per_token": 0.03,
            "output_cost_per_token": 0.04,
            "cache_read_input_token_cost": 0.001,
        },
    }


def _mock_completion(router: Router, model_group: str, model: str, cached_tokens: int = 0) -> float:
    from litellm.types.utils import PromptTokensDetailsWrapper

    response: Final = router.completion(
        model=model_group,
        messages=[{"role": "user", "content": "hi"}],
        mock_response=litellm.ModelResponse(
            model=model,
            usage=litellm.Usage(
                prompt_tokens=100,
                completion_tokens=3,
                total_tokens=103,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=cached_tokens),
            ),
        ),
    )
    assert isinstance(response, litellm.ModelResponse)
    return response._hidden_params["response_cost"]


@pytest.mark.parametrize("base_model_field", ("model_info", "litellm_params"))
def test_bedrock_deployment_with_its_unpriced_profile_as_base_model_shows_served_prices_on_every_surface(
    monkeypatch: pytest.MonkeyPatch, base_model_field: str
) -> None:
    from litellm.proxy.proxy_server import get_litellm_model_info
    from litellm.proxy.spend_tracking.budget_reservation import estimate_request_max_cost
    from litellm.proxy.utils import _estimated_input_cost

    model: Final = "anthropic.unpriced-profile-surfaces-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/surfaces-test"
    base_model: Final = f"bedrock/{profile}"
    monkeypatch.setattr(litellm, "model_cost", _bedrock_served_model_cost(model))
    router: Final = Router(
        model_list=[
            {"model_name": "by-arn", "litellm_params": {"model": base_model}, "model_info": {"id": "surfaces-arn"}},
            {
                "model_name": "by-model-id",
                "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
                "model_info": {"id": "surfaces-model-id"},
            },
            {
                "model_name": "by-base-model",
                "litellm_params": {
                    "model": f"bedrock/converse/{model}",
                    "model_id": profile,
                    **({"base_model": base_model} if base_model_field == "litellm_params" else {}),
                },
                "model_info": {
                    "id": "surfaces-base-model",
                    **({"base_model": base_model} if base_model_field == "model_info" else {}),
                },
            },
        ]
    )

    def surfaces(model_group: str, deployment_id: str, deployment_base_model: str | None) -> tuple[float, ...]:
        group: Final = router.registry().group(model_group)
        deployment: Final = router.registry().deployment(deployment_id)
        assert group is not None and deployment is not None
        model_info: Final = get_litellm_model_info(deployment.to_json(exclude_none=True))
        max_cost: Final = estimate_request_max_cost(
            {"model": model_group, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            "/chat/completions",
            router,
        )
        assert max_cost is not None
        return (
            group.input_cost_per_token or 0.0,
            group.output_cost_per_token or 0.0,
            cast(float, model_info.get("input_cost_per_token")),
            cast(float, model_info.get("output_cost_per_token")),
            max_cost,
            _estimated_input_cost(
                {"model": f"bedrock/converse/{model}", "custom_llm_provider": "bedrock", "call_type": "completion"},
                100,
                deployment_id,
                deployment_base_model,
            ),
        )

    served: Final = surfaces("by-model-id", "surfaces-model-id", None)
    assert served[:4] == pytest.approx((0.03, 0.04, 0.03, 0.04))
    assert served[5] == pytest.approx(100 * 0.03)
    assert surfaces("by-base-model", "surfaces-base-model", base_model) == pytest.approx(served)


@pytest.mark.parametrize("base_model_route", ("bedrock/", ""))
def test_bedrock_deployment_with_a_priced_profile_as_base_model_shows_the_profile_prices_on_every_surface(
    monkeypatch: pytest.MonkeyPatch, base_model_route: str
) -> None:
    from litellm.proxy.proxy_server import get_litellm_model_info
    from litellm.proxy.spend_tracking.budget_reservation import estimate_request_max_cost

    model: Final = "anthropic.priced-profile-surfaces-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/priced-surfaces-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **_bedrock_served_model_cost(model),
            profile: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.01,
                "output_cost_per_token": 0.02,
            },
        },
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "by-base-model",
                "litellm_params": {"model": f"bedrock/converse/{model}"},
                "model_info": {"id": "priced-surfaces-base-model", "base_model": f"{base_model_route}{profile}"},
            },
            {
                "model_name": "by-custom-price",
                "litellm_params": {
                    "model": f"bedrock/converse/{model}",
                    "input_cost_per_token": 0.01,
                    "output_cost_per_token": 0.02,
                },
                "model_info": {"id": "priced-surfaces-custom-price"},
            },
        ]
    )

    def max_cost(model_group: str) -> float | None:
        return estimate_request_max_cost(
            {"model": model_group, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 100},
            "/chat/completions",
            router,
        )

    group: Final = router.registry().group("by-base-model")
    deployment: Final = router.registry().deployment("priced-surfaces-base-model")
    assert group is not None and deployment is not None
    model_info: Final = get_litellm_model_info(deployment.to_json(exclude_none=True))

    assert (group.input_cost_per_token, group.output_cost_per_token) == pytest.approx((0.01, 0.02))
    assert (model_info.get("input_cost_per_token"), model_info.get("output_cost_per_token")) == pytest.approx(
        (0.01, 0.02)
    )
    assert max_cost("by-base-model") == pytest.approx(max_cost("by-custom-price"))


@pytest.mark.parametrize("arn_deployment", (True, False))
def test_bedrock_unpriced_profile_as_base_model_keeps_the_served_region_price(
    monkeypatch: pytest.MonkeyPatch, arn_deployment: bool
) -> None:
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import ModelResponse, Usage

    model: Final = "anthropic.govcloud-profile-test"
    profile: Final = "arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:application-inference-profile/govcloud-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.01,
                "output_cost_per_token": 0.02,
            },
            f"bedrock/us-gov-west-1/{model}": {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "output_cost_per_token": 0.04,
            },
        },
    )
    if arn_deployment:
        Router(model_list=[{"model_name": "by-arn", "litellm_params": {"model": f"bedrock/{profile}"}}])

    def cost(base_model: str | None) -> float:
        response: Final = ModelResponse(
            model=model, usage=Usage(prompt_tokens=100, completion_tokens=3, total_tokens=103)
        )
        response._hidden_params = {"region_name": "us-gov-west-1"}
        return completion_cost(
            model=model, completion_response=response, custom_llm_provider="bedrock", base_model=base_model
        )

    assert cost(None) == pytest.approx(100 * 0.03 + 3 * 0.04)
    assert cost(f"bedrock/{profile}") == pytest.approx(cost(None))


@pytest.mark.parametrize(
    ("model", "base_model"),
    (
        ("openai/served-beside-unpriced-base-model-test", "openai/unpriced-base-model-test"),
        (
            "bedrock/converse/anthropic.served-beside-unpriced-base-model-test",
            "bedrock/anthropic.unpriced-base-model-test",
        ),
    ),
    ids=("openai", "bedrock_non_arn"),
)
def test_deployment_whose_base_model_is_an_unpriced_row_other_than_a_bedrock_arn_bills_that_row(
    monkeypatch: pytest.MonkeyPatch, model: str, base_model: str
) -> None:
    provider: Final = model.split("/", 1)[0]
    served: Final = model.rsplit("/", 1)[-1]
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            served: {
                "litellm_provider": provider,
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "output_cost_per_token": 0.04,
            },
            base_model: {"litellm_provider": provider, "mode": "chat"},
        },
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "by-base-model",
                "litellm_params": {"model": model, "api_key": "sk-test"},
                "model_info": {"id": "unpriced-row-base-model-deployment", "base_model": base_model},
            }
        ]
    )

    assert _mock_completion(router, "by-base-model", served) == 0.0


@pytest.mark.parametrize("profile_mode", ({}, {"mode": "image_edit"}), ids=("no_mode", "image_edit_mode"))
def test_bedrock_profile_row_outside_chat_mode_bills_its_declared_prices_with_registered_served_prices(
    monkeypatch: pytest.MonkeyPatch, profile_mode: dict[str, object]
) -> None:
    model: Final = "anthropic.non-chat-profile-request-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/non-chat-request-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            f"bedrock/{profile}": {
                "litellm_provider": "bedrock",
                **profile_mode,
                "input_cost_per_token": 0.05,
                "cache_read_input_token_cost": 0.005,
            },
        },
    )
    litellm.register_model(
        {
            model: {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0.03,
                "output_cost_per_token": 0.04,
            }
        },
        persist_across_reloads=False,
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "by-model-id",
                "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
                "model_info": {"id": "non-chat-profile-deployment"},
            }
        ]
    )

    assert _mock_completion(router, "by-model-id", model, cached_tokens=80) == pytest.approx(
        20 * 0.03 + 80 * 0.005 + 3 * 0.04
    )


def test_bedrock_model_id_deployment_bills_a_zero_price_its_profile_row_declares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import ModelResponse, PromptTokensDetailsWrapper, Usage

    model: Final = "anthropic.zero-price-profile-row-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/zero-price-row-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **_bedrock_served_model_cost(model),
            f"bedrock/{profile}": {"litellm_provider": "bedrock", "mode": "chat", "cache_read_input_token_cost": 0},
        },
    )
    Router(
        model_list=[
            {
                "model_name": "by-model-id",
                "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
                "model_info": {
                    "id": "zero-price-profile-deployment",
                    "input_cost_per_token": 0.01,
                    "output_cost_per_token": 0.02,
                },
            }
        ]
    )

    assert completion_cost(
        model=model,
        completion_response=ModelResponse(
            model=model,
            usage=Usage(
                prompt_tokens=100,
                completion_tokens=3,
                total_tokens=103,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=80),
            ),
        ),
        custom_llm_provider="bedrock",
        custom_pricing=True,
        router_model_id="zero-price-profile-deployment",
    ) == pytest.approx(20 * 0.01 + 3 * 0.02)


def test_bedrock_deployment_with_a_zero_priced_profile_as_base_model_bills_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model: Final = "anthropic.zero-priced-profile-base-model-test"
    profile: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/zero-priced-base-model-test"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **_bedrock_served_model_cost(model),
            f"bedrock/{profile}": {
                "litellm_provider": "bedrock",
                "mode": "chat",
                "input_cost_per_token": 0,
                "output_cost_per_token": 0,
            },
        },
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "by-base-model",
                "litellm_params": {"model": f"bedrock/converse/{model}", "model_id": profile},
                "model_info": {"id": "zero-priced-profile-base-model-deployment", "base_model": f"bedrock/{profile}"},
            }
        ]
    )

    assert _mock_completion(router, "by-base-model", model) == 0.0


def test_partial_custom_pricing_inherits_builtin_cache_pricing():
    """A deployment that overrides only input/output cost on a cache-supporting
    model must still bill cache_read and cache_creation tokens. Before the
    fix the deploy-id entry was registered with the user's two fields and
    nothing else, so the cost calculator silently billed cache tokens at 0.
    Regression for the prompt-caching cost dropout reported by the customer.
    """
    backend_model = "anthropic/claude-sonnet-4-5-20250929"
    deploy_id = "claude-deploy-partial-pricing"

    builtin_info = litellm.get_model_info(model=backend_model)
    builtin_cache_create = builtin_info["cache_creation_input_token_cost"]
    builtin_cache_read = builtin_info["cache_read_input_token_cost"]
    assert builtin_cache_create is not None and builtin_cache_create > 0
    assert builtin_cache_read is not None and builtin_cache_read > 0

    model_keys = {
        deploy_id: litellm.model_cost.get(deploy_id),
        backend_model: copy.deepcopy(litellm.model_cost.get(backend_model)),
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "claude-custom",
                    "litellm_params": {
                        "model": backend_model,
                        "api_key": "fake-key",
                    },
                    "model_info": {
                        "id": deploy_id,
                        "input_cost_per_token": 0.000003,
                        "output_cost_per_token": 0.000015,
                    },
                }
            ],
        )

        entry = litellm.model_cost[deploy_id]
        assert entry["input_cost_per_token"] == 0.000003
        assert entry["output_cost_per_token"] == 0.000015
        assert entry.get("cache_creation_input_token_cost") == builtin_cache_create
        assert entry.get("cache_read_input_token_cost") == builtin_cache_read
    finally:
        _restore_model_cost_entries(model_keys)


def test_partial_pricing_does_not_overwrite_explicit_cache_fields():
    """When the user explicitly sets cache_*_input_token_cost on a deployment,
    those values must not be replaced by the built-in fallback.
    """
    backend_model = "anthropic/claude-sonnet-4-5-20250929"
    deploy_id = "claude-deploy-explicit-cache"

    explicit_cache_create = 0.00001
    explicit_cache_read = 0.0000005
    builtin_info = litellm.get_model_info(model=backend_model)
    assert builtin_info["cache_creation_input_token_cost"] != explicit_cache_create
    assert builtin_info["cache_read_input_token_cost"] != explicit_cache_read

    model_keys = {
        deploy_id: litellm.model_cost.get(deploy_id),
        backend_model: copy.deepcopy(litellm.model_cost.get(backend_model)),
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "claude-custom-explicit",
                    "litellm_params": {
                        "model": backend_model,
                        "api_key": "fake-key",
                    },
                    "model_info": {
                        "id": deploy_id,
                        "input_cost_per_token": 0.000003,
                        "output_cost_per_token": 0.000015,
                        "cache_creation_input_token_cost": explicit_cache_create,
                        "cache_read_input_token_cost": explicit_cache_read,
                    },
                }
            ],
        )

        entry = litellm.model_cost[deploy_id]
        assert entry.get("cache_creation_input_token_cost") == explicit_cache_create
        assert entry.get("cache_read_input_token_cost") == explicit_cache_read
    finally:
        _restore_model_cost_entries(model_keys)


@pytest.mark.parametrize(
    ("deployment_cache_prices", "billed_cache_read_rate"),
    [({}, 2.5e-07), ({"cache_read_input_token_cost": 1e-07}, 1e-07)],
    ids=["inherits-builtin-explicit-rate", "own-cache-read-price-wins"],
)
def test_partial_custom_pricing_bills_explicit_cache_hits(
    deployment_cache_prices: dict[str, float], billed_cache_read_rate: float
):
    backend_model = "dashscope/qwen-explicit-cache-inherit-backend"
    deploy_id = "qwen-deploy-partial-pricing"
    model_keys = {
        deploy_id: litellm.model_cost.get(deploy_id),
        backend_model: litellm.model_cost.get(backend_model),
    }
    litellm.model_cost[backend_model] = {
        "litellm_provider": "dashscope",
        "mode": "chat",
        "input_cost_per_token": 2.5e-06,
        "output_cost_per_token": 7.5e-06,
        "cache_creation_input_token_cost": 3.125e-06,
        "cache_read_input_token_cost": 5e-07,
        "explicit_cache_read_input_token_cost": 2.5e-07,
    }
    publish(litellm.model_cost)
    try:
        Router(
            model_list=[
                {
                    "model_name": "qwen-custom",
                    "litellm_params": {
                        "model": backend_model,
                        "api_key": "fake-key",
                        "input_cost_per_token": 2e-06,
                        "output_cost_per_token": 6e-06,
                        **deployment_cache_prices,
                    },
                    "model_info": {"id": deploy_id},
                }
            ],
        )
        response = litellm.ModelResponse(
            model=backend_model,
            usage=litellm.Usage(
                prompt_tokens=1000,
                completion_tokens=0,
                prompt_tokens_details={"cached_tokens": 1000, "cache_type": "ephemeral"},
            ),
        )

        cost = litellm.completion_cost(
            completion_response=response,
            model=backend_model,
            custom_pricing=True,
            router_model_id=deploy_id,
        )

        assert cost == pytest.approx(1000 * billed_cache_read_rate)
    finally:
        _restore_model_cost_entries(model_keys)


_TIER_BACKEND_MODEL: Final = "tier-priced-backend"
_TIER_BACKEND_KEY: Final = f"openai/{_TIER_BACKEND_MODEL}"
_CUSTOM_STANDARD_INPUT_RATE: Final = 0.00011
_CUSTOM_STANDARD_OUTPUT_RATE: Final = 0.00022
_TIER_BACKEND_ENTRY: Final = {
    "key": _TIER_BACKEND_KEY,
    "litellm_provider": "openai",
    "mode": "chat",
    "max_tokens": 123456,
    "input_cost_per_token": 0.00021,
    "output_cost_per_token": 0.00032,
    "input_cost_per_token_ultrafast": 0.00031,
    "output_cost_per_token_ultrafast": 0.00042,
    "input_cost_per_token_priority": 0.00051,
    "output_cost_per_token_priority": 0.00062,
    "input_cost_per_token_flex": 0.00071,
    "output_cost_per_token_flex": 0.00082,
    "input_cost_per_token_balanced": 0.00091,
    "output_cost_per_token_balanced": 0.00102,
    "cache_read_input_token_cost_ultrafast": 0.00013,
    "input_cost_per_token_above_272k_tokens_ultrafast": 0.00014,
    "output_cost_per_token_above_272k_tokens_ultrafast": 0.00015,
    "input_cost_per_token_batches": 0.00016,
    "input_cost_per_token_above_272k_tokens": 0.00017,
}
_AZURE_TIER_BACKEND_KEY: Final = "azure/tier-priced-backend"
_AZURE_TIER_BACKEND_ENTRY: Final = {
    **_TIER_BACKEND_ENTRY,
    "key": _AZURE_TIER_BACKEND_KEY,
    "litellm_provider": "azure",
}


def _register_tier_backend() -> None:
    litellm.model_cost[_TIER_BACKEND_KEY] = copy.deepcopy(_TIER_BACKEND_ENTRY)
    litellm.get_model_info.cache_clear()
    publish(litellm.model_cost)


def _register_azure_tier_backend() -> None:
    litellm.model_cost[_AZURE_TIER_BACKEND_KEY] = copy.deepcopy(_AZURE_TIER_BACKEND_ENTRY)
    litellm.get_model_info.cache_clear()
    publish(litellm.model_cost)


def test_router_completion_uses_custom_standard_and_backend_ultrafast_pricing() -> None:
    model_id: Final = "tier-priced-deployment"
    model_cost_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (_TIER_BACKEND_KEY, _TIER_BACKEND_MODEL, model_id)
    }
    try:
        _register_tier_backend()
        router: Final = Router(
            model_list=[
                {
                    "model_name": "tier-priced-router",
                    "litellm_params": {
                        "model": _TIER_BACKEND_MODEL,
                        "custom_llm_provider": "openai",
                        "api_key": "sk-tier-pricing-not-used",
                        "input_cost_per_token": _CUSTOM_STANDARD_INPUT_RATE,
                        "output_cost_per_token": _CUSTOM_STANDARD_OUTPUT_RATE,
                    },
                    "model_info": {
                        "id": model_id,
                        "input_cost_per_token": _CUSTOM_STANDARD_INPUT_RATE,
                        "output_cost_per_token": _CUSTOM_STANDARD_OUTPUT_RATE,
                    },
                }
            ]
        )

        ultrafast_response: Final = router.completion(
            model="tier-priced-router",
            messages=[{"role": "user", "content": "tiered pricing"}],
            service_tier="ultrafast",
            mock_response=litellm.ModelResponse(
                model=_TIER_BACKEND_MODEL,
                service_tier="ultrafast",
                usage=litellm.Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
            ),
        )
        standard_response: Final = router.completion(
            model="tier-priced-router",
            messages=[{"role": "user", "content": "standard pricing"}],
            mock_response=litellm.ModelResponse(
                model=_TIER_BACKEND_MODEL,
                usage=litellm.Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
            ),
        )

        assert isinstance(ultrafast_response, litellm.ModelResponse)
        assert ultrafast_response._hidden_params["response_cost"] == pytest.approx(
            1000 * _TIER_BACKEND_ENTRY["input_cost_per_token_ultrafast"]
            + 100 * _TIER_BACKEND_ENTRY["output_cost_per_token_ultrafast"]
        )
        assert isinstance(standard_response, litellm.ModelResponse)
        assert standard_response._hidden_params["response_cost"] == pytest.approx(
            1000 * _CUSTOM_STANDARD_INPUT_RATE + 100 * _CUSTOM_STANDARD_OUTPUT_RATE
        )
    finally:
        _restore_model_cost_entries(model_cost_entries)
        litellm.get_model_info.cache_clear()


def test_router_completion_uses_backend_ultrafast_long_context_rates() -> None:
    model_id: Final = "tier-priced-long-context-deployment"
    model_cost_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (_TIER_BACKEND_KEY, _TIER_BACKEND_MODEL, model_id)
    }
    try:
        _register_tier_backend()
        router: Final = Router(
            model_list=[
                {
                    "model_name": "tier-priced-long-context-router",
                    "litellm_params": {
                        "model": _TIER_BACKEND_MODEL,
                        "custom_llm_provider": "openai",
                        "api_key": "sk-tier-pricing-not-used",
                        "input_cost_per_token": _CUSTOM_STANDARD_INPUT_RATE,
                        "output_cost_per_token": _CUSTOM_STANDARD_OUTPUT_RATE,
                    },
                    "model_info": {
                        "id": model_id,
                        "input_cost_per_token": _CUSTOM_STANDARD_INPUT_RATE,
                        "output_cost_per_token": _CUSTOM_STANDARD_OUTPUT_RATE,
                    },
                }
            ]
        )

        response: Final = router.completion(
            model="tier-priced-long-context-router",
            messages=[{"role": "user", "content": "long context tiered pricing"}],
            service_tier="ultrafast",
            mock_response=litellm.ModelResponse(
                model=_TIER_BACKEND_MODEL,
                service_tier="ultrafast",
                usage=litellm.Usage(prompt_tokens=300_000, completion_tokens=100, total_tokens=300_100),
            ),
        )

        assert isinstance(response, litellm.ModelResponse)
        assert response._hidden_params["response_cost"] == pytest.approx(
            300_000 * _TIER_BACKEND_ENTRY["input_cost_per_token_above_272k_tokens_ultrafast"]
            + 100 * _TIER_BACKEND_ENTRY["output_cost_per_token_above_272k_tokens_ultrafast"]
        )
    finally:
        _restore_model_cost_entries(model_cost_entries)
        litellm.get_model_info.cache_clear()


@pytest.mark.parametrize("ptu_enabled", (True, False))
def test_ptu_service_tier_traffic_is_billed_per_token_only_when_attribution_is_off(
    monkeypatch: pytest.MonkeyPatch, ptu_enabled: bool
) -> None:
    model_id: Final = f"ptu-tier-deployment-{ptu_enabled}"
    model_cost_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (_TIER_BACKEND_KEY, model_id)
    }
    try:
        _register_tier_backend()
        monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", "True" if ptu_enabled else "")
        router: Final = Router(
            model_list=[
                {
                    "model_name": f"ptu-tier-model-{ptu_enabled}",
                    "litellm_params": {
                        "model": _TIER_BACKEND_MODEL,
                        "custom_llm_provider": "openai",
                        "api_key": "sk-tier-pricing-not-used",
                        "input_cost_per_token": _CUSTOM_STANDARD_INPUT_RATE,
                        "output_cost_per_token": _CUSTOM_STANDARD_OUTPUT_RATE,
                    },
                    "model_info": {**_PTU_MODEL_INFO, "id": model_id},
                }
            ]
        )
        response: Final = router.completion(
            model=f"ptu-tier-model-{ptu_enabled}",
            messages=[{"role": "user", "content": "ptu service tier pricing"}],
            # The deployment belongs to team-alpha, and a sync call is team filtered like an async one.
            metadata={"user_api_key_team_id": "team-alpha"},
            service_tier="priority",
            mock_response=litellm.ModelResponse(
                model=_TIER_BACKEND_MODEL,
                service_tier="priority",
                usage=litellm.Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
            ),
        )

        assert isinstance(response, litellm.ModelResponse)
        expected_cost: Final = (
            0.0
            if ptu_enabled
            else 1000 * _TIER_BACKEND_ENTRY["input_cost_per_token_priority"]
            + 100 * _TIER_BACKEND_ENTRY["output_cost_per_token_priority"]
        )
        assert response._hidden_params["response_cost"] == pytest.approx(expected_cost)
    finally:
        _restore_model_cost_entries(model_cost_entries)
        litellm.get_model_info.cache_clear()


def test_azure_base_model_inherits_service_tier_pricing_for_registration_and_payload() -> None:
    model_id: Final = "azure-tier-priced-alias"
    payload_id: Final = "azure-tier-priced-payload"
    model_cost_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (_AZURE_TIER_BACKEND_KEY, model_id, payload_id)
    }
    try:
        _register_azure_tier_backend()
        router: Final = Router(
            model_list=[
                {
                    "model_name": "azure/tier-priced-alias",
                    "litellm_params": {
                        "model": "azure/tier-priced-alias",
                        "custom_llm_provider": "azure",
                        "api_key": "sk-tier-pricing-not-used",
                        "api_base": "https://tier-priced.azure.invalid",
                    },
                    "model_info": {
                        "id": model_id,
                        "base_model": _AZURE_TIER_BACKEND_KEY,
                        "input_cost_per_token": _CUSTOM_STANDARD_INPUT_RATE,
                        "output_cost_per_token": _CUSTOM_STANDARD_OUTPUT_RATE,
                    },
                }
            ]
        )

        response: Final = router.completion(
            model="azure/tier-priced-alias",
            messages=[{"role": "user", "content": "azure base model pricing"}],
            service_tier="priority",
            allowed_openai_params=["service_tier"],
            mock_response=litellm.ModelResponse(
                model=_AZURE_TIER_BACKEND_KEY,
                service_tier="priority",
                usage=litellm.Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
            ),
        )

        assert isinstance(response, litellm.ModelResponse)
        assert response._hidden_params["response_cost"] == pytest.approx(
            1000 * _AZURE_TIER_BACKEND_ENTRY["input_cost_per_token_priority"]
            + 100 * _AZURE_TIER_BACKEND_ENTRY["output_cost_per_token_priority"]
        )

        router.add_deployment(
            Deployment(
                model_name="azure/tier-priced-alias-from-params",
                litellm_params=LiteLLM_Params(
                    model="azure/tier-priced-alias",
                    custom_llm_provider="azure",
                    base_model=_AZURE_TIER_BACKEND_KEY,
                    input_cost_per_token=_CUSTOM_STANDARD_INPUT_RATE,
                    output_cost_per_token=_CUSTOM_STANDARD_OUTPUT_RATE,
                ),
                model_info=ModelInfo(id=payload_id),
            )
        )
        payload: Final = litellm.model_cost[payload_id]

        assert payload["input_cost_per_token_priority"] == _AZURE_TIER_BACKEND_ENTRY["input_cost_per_token_priority"]
        assert payload["output_cost_per_token_priority"] == _AZURE_TIER_BACKEND_ENTRY["output_cost_per_token_priority"]
    finally:
        _restore_model_cost_entries(model_cost_entries)
        litellm.get_model_info.cache_clear()


def test_custom_pricing_field_denylist_covers_all_builtin_pricing_fields():
    """The shared-backend-key stripping in Router relies on
    CustomPricingLiteLLMParams enumerating every per-deployment pricing field.
    If a new pricing field is added to ModelInfoBase but not mirrored here, a
    deployment override on that field leaks into the shared backend key and
    every sibling deployment reads the wrong rate (LIT-3897). This guard fails
    fast when the two drift apart.
    """
    import typing

    from litellm.types.utils import CustomPricingLiteLLMParams, ModelInfoBase

    pricing_markers = ("cost", "price", "uplift", "multiplier", "vector_size", "tiered_pricing")
    builtin_pricing_fields = {
        name for name in typing.get_type_hints(ModelInfoBase) if any(marker in name for marker in pricing_markers)
    }
    denylisted_fields = set(CustomPricingLiteLLMParams.model_fields.keys())

    uncovered = sorted(builtin_pricing_fields - denylisted_fields)
    assert not uncovered, (
        "ModelInfoBase pricing fields missing from CustomPricingLiteLLMParams; "
        f"these would leak into shared backend keys: {uncovered}"
    )


@pytest.mark.parametrize(
    "own_pricing",
    [
        pytest.param({}, id="discount-only"),
        pytest.param({"input_cost_per_token": 4e-6}, id="with-input-rate"),
        pytest.param({"input_cost_per_token_priority": 9e-6}, id="with-priority-rate"),
        pytest.param({"regional_processing_uplift_multiplier_eu": 1.1}, id="with-uplift"),
    ],
)
@pytest.mark.parametrize("window, discount", [("2h", 0.75), ("8h", 0.5)])
@pytest.mark.parametrize("discounted_first", [True, False], ids=["discounted-first", "discounted-last"])
@pytest.mark.asyncio
async def test_background_window_discount_stays_on_the_deployment_that_set_it(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    discounted_first: bool,
    window: str,
    discount: float,
    own_pricing: Mapping[str, float],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    backend_model: Final = "openai/window-discount-shared"
    deployments: Final = {
        "window-discounted": {f"background_completion_window_discount_multiplier_{window}": discount, **own_pricing},
        "window-plain": {},
    }
    saved_entries: Final = {key: copy.deepcopy(litellm.model_cost.get(key)) for key in (backend_model, *deployments)}
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "resp_window",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "window-discount-shared",
                "output": [],
                "usage": {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
            },
        )
    )
    try:
        litellm.model_cost[backend_model] = {
            "litellm_provider": "openai",
            "mode": "responses",
            "input_cost_per_token": 4e-6,
            "output_cost_per_token": 8e-6,
        }
        publish(litellm.model_cost)
        router: Final = Router(
            model_list=[
                {
                    "model_name": name,
                    "litellm_params": {"model": backend_model, "api_key": "<API_KEY>"},
                    "model_info": {"id": name, **deployments[name]},
                }
                for name in sorted(deployments, reverse=not discounted_first)
            ]
        )
        request: Final = {
            "input": "hi",
            "background": True,
            "background_options": {"completion_window": window},
        }

        plain: Final = await router.aresponses(model="window-plain", **request)
        sdk: Final = await litellm.aresponses(model=backend_model, api_key="<API_KEY>", **request)
        discounted: Final = await router.aresponses(model="window-discounted", **request)

        standard_cost: Final = 1000 * 4e-6 + 100 * 8e-6
        assert plain._hidden_params["response_cost"] == pytest.approx(standard_cost)
        assert sdk._hidden_params["response_cost"] == pytest.approx(standard_cost)
        assert discounted._hidden_params["response_cost"] == pytest.approx(standard_cost * discount)
    finally:
        _restore_model_cost_entries(saved_entries)


def test_tiered_pricing_override_isolated_from_sibling_via_model_info_lookup():
    """LIT-3897: a deployment that overrides a tiered pricing field
    (input_cost_per_token_above_272k_tokens) must not pollute the shared
    backend key, so a sibling sharing the same backend resolves its pricing
    via litellm.get_model_info (the path /model/info uses) without seeing the
    override.
    """
    backend_model = "gemini/gemini-2.5-flash"
    override = 0.000999

    builtin_info = litellm.get_model_info(model=backend_model)
    assert builtin_info.get("input_cost_per_token_above_272k_tokens") != override

    model_keys = {
        "lit3897-tiered-custom": litellm.model_cost.get("lit3897-tiered-custom"),
        "lit3897-tiered-sibling": litellm.model_cost.get("lit3897-tiered-sibling"),
        backend_model: copy.deepcopy(litellm.model_cost.get(backend_model)),
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "custom-priced-flash",
                    "litellm_params": {
                        "model": backend_model,
                        "api_key": "fake-key-tiered-1",
                    },
                    "model_info": {
                        "id": "lit3897-tiered-custom",
                        "input_cost_per_token_above_272k_tokens": override,
                        "cache_read_input_token_cost_above_272k_tokens": override,
                    },
                },
                {
                    "model_name": "gemini-2.5-flash",
                    "litellm_params": {
                        "model": backend_model,
                        "api_key": "fake-key-tiered-2",
                    },
                    "model_info": {"id": "lit3897-tiered-sibling"},
                },
            ],
        )

        shared = litellm.get_model_info(model=backend_model)
        assert shared.get("input_cost_per_token_above_272k_tokens") != override, (
            "Tiered override leaked into the shared backend key; siblings read the wrong rate via /model/info"
        )
        assert shared.get("cache_read_input_token_cost_above_272k_tokens") != override

        custom_entry = litellm.model_cost["lit3897-tiered-custom"]
        assert custom_entry["input_cost_per_token_above_272k_tokens"] == override
        assert custom_entry["cache_read_input_token_cost_above_272k_tokens"] == override
    finally:
        _restore_model_cost_entries(model_keys)


def test_custom_pricing_isolated_from_sibling_via_proxy_model_info_path():
    """LIT-3897 end to end through the proxy resolution helper: the override
    deployment reports its custom input rate while the sibling keeps the
    canonical gemini rate when /model/info resolves each deployment. Mirrors the
    ticket config where the override is set on litellm_params.
    """
    from litellm.proxy.proxy_server import _get_proxy_model_info

    backend_model = "gemini/gemini-2.5-flash"
    override_input = 5e-05
    override_output = 1e-04

    builtin_info = litellm.get_model_info(model=backend_model)
    builtin_input = builtin_info["input_cost_per_token"]
    assert builtin_input != override_input

    model_keys = {
        "lit3897-proxy-custom": litellm.model_cost.get("lit3897-proxy-custom"),
        "lit3897-proxy-sibling": litellm.model_cost.get("lit3897-proxy-sibling"),
        backend_model: copy.deepcopy(litellm.model_cost.get(backend_model)),
    }
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "custom-priced-flash",
                    "litellm_params": {
                        "model": backend_model,
                        "api_key": "fake-key-proxy-1",
                        "input_cost_per_token": override_input,
                        "output_cost_per_token": override_output,
                    },
                    "model_info": {"id": "lit3897-proxy-custom"},
                },
                {
                    "model_name": "gemini-2.5-flash",
                    "litellm_params": {
                        "model": backend_model,
                        "api_key": "fake-key-proxy-2",
                    },
                    "model_info": {"id": "lit3897-proxy-sibling"},
                },
            ],
        )

        resolved = {
            m["model_name"]: _get_proxy_model_info(model=copy.deepcopy(m))["model_info"]["input_cost_per_token"]
            for m in router.model_list
        }

        assert resolved["custom-priced-flash"] == override_input
        assert resolved["gemini-2.5-flash"] == builtin_input
        assert resolved["gemini-2.5-flash"] != resolved["custom-priced-flash"]
    finally:
        _restore_model_cost_entries(model_keys)


def test_custom_model_info_metadata_not_leaked_to_shared_backend_key():
    """LIT-4544: two deployments share the same backend model but carry
    different custom model_info (arbitrary keys, access_via_team_ids, ids).
    None of that per-deployment metadata may land on the shared backend key in
    litellm.model_cost (served raw by /public/litellm_model_cost_map);
    before the fix it was merged last-write-wins so values flipped randomly.
    """
    backend_model = "openai/gpt-4o-mini"
    shared_keys = ("gpt-4o-mini", backend_model)
    leak_fields = ("id", "additionalProp1", "access_via_team_ids", "db_model")

    model_keys = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (*shared_keys, "lit4544-deploy-a", "lit4544-deploy-b")
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "alias-unrestricted",
                    "litellm_params": {
                        "model": backend_model,
                        "api_key": "fake-key-a",
                    },
                    "model_info": {
                        "id": "lit4544-deploy-a",
                        "additionalProp1": {"restricted": False, "model_location": "EU"},
                    },
                },
                {
                    "model_name": "alias-restricted",
                    "litellm_params": {
                        "model": backend_model,
                        "api_key": "fake-key-b",
                    },
                    "model_info": {
                        "id": "lit4544-deploy-b",
                        "additionalProp1": {"restricted": True, "model_location": "US"},
                        "access_via_team_ids": ["team-b-only"],
                    },
                },
            ],
        )

        for shared_key in shared_keys:
            shared_entry = litellm.model_cost.get(shared_key) or {}
            leaked = [field for field in leak_fields if field in shared_entry]
            assert not leaked, f"per-deployment metadata {leaked} leaked onto shared key {shared_key}: {shared_entry}"

        entry_a = litellm.model_cost["lit4544-deploy-a"]
        assert entry_a["additionalProp1"] == {"restricted": False, "model_location": "EU"}
        entry_b = litellm.model_cost["lit4544-deploy-b"]
        assert entry_b["additionalProp1"] == {"restricted": True, "model_location": "US"}
        assert entry_b["access_via_team_ids"] == ["team-b-only"]
    finally:
        _restore_model_cost_entries(model_keys)


def test_add_deployment_does_not_leak_custom_metadata_to_shared_backend_key():
    """LIT-4544 dynamic path: deployments added at runtime (e.g. loaded from
    the DB every scheduler cycle) must not re-pollute the shared backend key
    with per-deployment metadata either.
    """
    backend_model = "openai/gpt-4o-mini"
    shared_keys = ("gpt-4o-mini", backend_model)
    deploy_id = "lit4544-add-deployment"

    model_keys = {key: copy.deepcopy(litellm.model_cost.get(key)) for key in (*shared_keys, deploy_id)}
    try:
        router = Router(model_list=[])
        router.add_deployment(
            deployment=Deployment(
                model_name="alias-dynamic",
                litellm_params=LiteLLM_Params(
                    model=backend_model,
                    api_key="fake-key-dynamic",
                ),
                model_info=ModelInfo(
                    id=deploy_id,
                    additionalProp1={"restricted": True},
                    access_via_team_ids=["team-dynamic"],
                ),
            )
        )

        for shared_key in shared_keys:
            shared_entry = litellm.model_cost.get(shared_key) or {}
            leaked = [
                field for field in ("id", "additionalProp1", "access_via_team_ids", "db_model") if field in shared_entry
            ]
            assert not leaked, f"per-deployment metadata {leaked} leaked onto shared key {shared_key}: {shared_entry}"

        assert litellm.model_cost[deploy_id]["access_via_team_ids"] == ["team-dynamic"]
    finally:
        _restore_model_cost_entries(model_keys)


def test_shared_backend_model_info_keeps_schema_fields_and_drops_the_rest():
    """Unit test of the whitelist helper: cost-map schema fields survive,
    custom pricing overrides, token and rate limits, and per-deployment metadata do not.
    """
    from litellm.types.utils import shared_backend_model_info

    filtered = shared_backend_model_info(
        {
            "mode": "chat",
            "litellm_provider": "openai",
            "max_tokens": 128000,
            "max_input_tokens": 64000,
            "max_output_tokens": 16000,
            "tpm": 1234,
            "rpm": 56,
            "supports_vision": True,
            "supported_endpoints": ["/v1/responses"],
            "use_openai_responses_path": True,
            "input_cost_per_token": 0.99,
            "output_cost_per_token": 0.99,
            "id": "deploy-a",
            "db_model": False,
            "access_via_team_ids": ["team-a"],
            "additionalProp1": {"restricted": True},
            "base_model": "gpt-4o-mini",
        }
    )

    assert filtered == {
        "mode": "chat",
        "litellm_provider": "openai",
        "supports_vision": True,
        "supported_endpoints": ["/v1/responses"],
        "use_openai_responses_path": True,
    }


def test_capability_flags_propagate_from_deployment_model_info_to_shared_key():
    """Backend-model capability facts (supported_endpoints,
    use_openai_responses_path) declared in a deployment's model_info must reach
    the shared backend key: the Bedrock Mantle routing gates read them raw off
    litellm.model_cost and document proxy model_info as an override path for
    models missing from the built-in cost map.
    """
    from litellm.llms.bedrock_mantle.common_utils import (
        mantle_base_segment,
        mantle_supports_responses,
    )

    bare_model = "somelab.lit4544-unmapped-model"
    backend_model = f"bedrock_mantle/{bare_model}"
    deploy_id = "lit4544-mantle-deploy"

    model_keys = {key: copy.deepcopy(litellm.model_cost.get(key)) for key in (bare_model, backend_model, deploy_id)}
    try:
        Router(
            model_list=[
                {
                    "model_name": "mantle-alias",
                    "litellm_params": {
                        "model": backend_model,
                        "api_key": "fake-key",
                    },
                    "model_info": {
                        "id": deploy_id,
                        "supported_endpoints": ["/v1/responses"],
                        "use_openai_responses_path": True,
                    },
                },
            ],
        )

        shared_entry = litellm.model_cost.get(backend_model) or {}
        assert shared_entry.get("supported_endpoints") == ["/v1/responses"]
        assert shared_entry.get("use_openai_responses_path") is True
        assert "id" not in shared_entry
        assert mantle_supports_responses(bare_model, litellm.model_cost) is True
        assert mantle_base_segment(bare_model, litellm.model_cost) == "openai/v1"
    finally:
        _restore_model_cost_entries(model_keys)


@pytest.mark.parametrize("override_first", [True, False], ids=["override-first", "override-last"])
def test_token_limits_stay_on_the_deployment_that_set_them(override_first: bool) -> None:
    backend_model: Final = "openai/gpt-4o-mini"
    shared_keys: Final = ("gpt-4o-mini", backend_model)
    token_fields: Final = ("max_input_tokens", "max_output_tokens", "max_tokens")
    catalog_limits: Final = {
        key: {field: litellm.get_model_info(model=key).get(field) for field in token_fields} for key in shared_keys
    }
    catalog_cost_map_limits: Final = {
        key: {field: (litellm.model_cost.get(key) or {}).get(field) for field in token_fields} for key in shared_keys
    }
    override_id: Final = "token-limit-override-deployment"
    plain_id: Final = "token-limit-plain-deployment"
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (*shared_keys, override_id, plain_id)
    }
    expected_cost_map_limits: Final = {
        key: {
            **catalog_cost_map_limits[key],
            "max_tokens": catalog_cost_map_limits[key]["max_tokens"]
            or catalog_cost_map_limits[key]["max_output_tokens"],
        }
        for key in shared_keys
    }
    plain_deployment: Final = {
        "model_name": "plain-gpt-4o-mini",
        "litellm_params": {"model": backend_model},
        "model_info": {"id": plain_id},
    }
    override_deployment: Final = {
        "model_name": "overridden-gpt-4o-mini",
        "litellm_params": {"model": backend_model},
        "model_info": {
            "id": override_id,
            "max_input_tokens": 4321,
            "max_output_tokens": 987,
            "max_tokens": 987,
        },
    }
    try:
        router: Final = Router(
            model_list=[override_deployment, plain_deployment]
            if override_first
            else [plain_deployment, override_deployment]
        )
        litellm.get_model_info.cache_clear()

        for key in shared_keys:
            assert {
                field: (litellm.model_cost.get(key) or {}).get(field) for field in token_fields
            } == expected_cost_map_limits[key]
            assert {field: litellm.get_model_info(model=key).get(field) for field in token_fields} == catalog_limits[
                key
            ]

        assert {field: litellm.get_model_info(model=override_id).get(field) for field in token_fields} == {
            "max_input_tokens": 4321,
            "max_output_tokens": 987,
            "max_tokens": 987,
        }

        plain_listing: Final = create_model_info_response(
            model_id="plain-gpt-4o-mini", provider="openai", llm_router=router
        )
        override_listing: Final = create_model_info_response(
            model_id="overridden-gpt-4o-mini", provider="openai", llm_router=router
        )
        assert (plain_listing["max_input_tokens"], plain_listing["max_output_tokens"]) == (
            catalog_limits[backend_model]["max_input_tokens"],
            catalog_limits[backend_model]["max_output_tokens"],
        )
        assert (override_listing["max_input_tokens"], override_listing["max_output_tokens"]) == (4321, 987)
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


_TOKEN_LIMIT_FIELDS: Final = ("max_input_tokens", "max_output_tokens", "max_tokens")
_NO_TOKEN_LIMITS: Final = MappingProxyType(dict.fromkeys(_TOKEN_LIMIT_FIELDS))
_UNMAPPED_BACKEND: Final = "hosted_vllm/somelab.lit4544-unmapped-token-limits"


def _token_limits(model_info: Mapping[str, object]) -> Mapping[str, object]:
    return {field: model_info.get(field) for field in _TOKEN_LIMIT_FIELDS}


def _unmapped_deployment(name: str, model_id: str, **model_info: object) -> DeploymentTypedDict:
    return {
        "model_name": name,
        "litellm_params": {"model": _UNMAPPED_BACKEND, "api_key": "fake-key"},
        "model_info": {"id": model_id, **model_info},
    }


@pytest.mark.parametrize("capped_first", [True, False], ids=["capped-first", "capped-last"])
def test_unmapped_backend_token_limits_stay_on_the_deployment_that_set_them(capped_first: bool) -> None:
    capped_limits: Final = {"max_input_tokens": 4321, "max_output_tokens": 987, "max_tokens": 987}
    capped: Final = _unmapped_deployment("unmapped-capped", "unmapped-capped-deployment", **capped_limits)
    plain: Final = _unmapped_deployment("unmapped-plain", "unmapped-plain-deployment")
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (_UNMAPPED_BACKEND, "unmapped-capped-deployment", "unmapped-plain-deployment")
    }
    try:
        registry: Final = Router(model_list=[capped, plain] if capped_first else [plain, capped]).registry()
        litellm.get_model_info.cache_clear()

        assert _token_limits(litellm.get_model_info(_UNMAPPED_BACKEND)) == _NO_TOKEN_LIMITS
        assert (
            _token_limits(
                registry.router_model_info(
                    deployment=None, received_model_name="unmapped-plain", id="unmapped-plain-deployment"
                )
            )
            == _NO_TOKEN_LIMITS
        )
        assert (
            _token_limits(
                registry.router_model_info(
                    deployment=None, received_model_name="unmapped-capped", id="unmapped-capped-deployment"
                )
            )
            == capped_limits
        )
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_an_unmapped_deployment_reports_max_tokens_from_its_own_limits_and_its_sibling_none() -> None:
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (_UNMAPPED_BACKEND, "unmapped-capped-deployment", "unmapped-plain-deployment")
    }
    try:
        registry: Final = Router(
            model_list=[
                _unmapped_deployment(
                    "unmapped-capped", "unmapped-capped-deployment", max_input_tokens=60, max_output_tokens=30
                ),
                _unmapped_deployment("unmapped-plain", "unmapped-plain-deployment"),
            ]
        ).registry()

        def reported_max_tokens(name: str) -> object:
            return registry.router_model_info(deployment=None, received_model_name=name, id=f"{name}-deployment")[
                "max_tokens"
            ]

        assert (reported_max_tokens("unmapped-capped"), reported_max_tokens("unmapped-plain")) == (30, None)
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


@pytest.mark.parametrize(
    "written, listed", [("1.5", 1), ("1e9", 1_000_000_000)], ids=["decimal-string", "exponent-string"]
)
def test_a_deployments_numeric_string_limit_is_listed_as_the_number_it_spells(written: str, listed: int) -> None:
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (_UNMAPPED_BACKEND, "unmapped-string-limit-deployment")
    }
    try:
        registry: Final = Router(
            model_list=[
                _unmapped_deployment(
                    "unmapped-string-limit",
                    "unmapped-string-limit-deployment",
                    max_input_tokens=written,
                    max_output_tokens=written,
                )
            ]
        ).registry()

        listing: Final = registry.group("unmapped-string-limit", field="listing_info")

        assert listing is not None
        assert (listing.max_input_tokens, listing.max_output_tokens) == (listed, listed)
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_unmapped_backend_deployments_with_different_limits_each_keep_their_own() -> None:
    first_limits: Final = {"max_input_tokens": 4321, "max_output_tokens": 987, "max_tokens": 987}
    second_limits: Final = {"max_input_tokens": 1234, "max_output_tokens": 456, "max_tokens": 456}
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (_UNMAPPED_BACKEND, "unmapped-first-deployment", "unmapped-second-deployment")
    }
    try:
        Router(
            model_list=[
                _unmapped_deployment("unmapped-first", "unmapped-first-deployment", **first_limits),
                _unmapped_deployment("unmapped-second", "unmapped-second-deployment", **second_limits),
            ]
        )
        litellm.get_model_info.cache_clear()

        assert _token_limits(litellm.get_model_info(_UNMAPPED_BACKEND)) == _NO_TOKEN_LIMITS
        assert _token_limits(litellm.get_model_info("unmapped-first-deployment")) == first_limits
        assert _token_limits(litellm.get_model_info("unmapped-second-deployment")) == second_limits
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_unmapped_backend_token_limit_updates_on_its_own_deployment_when_upserted() -> None:
    model_id: Final = "unmapped-token-limit-updated-deployment"
    model_keys: Final = {key: copy.deepcopy(litellm.model_cost.get(key)) for key in (_UNMAPPED_BACKEND, model_id)}

    def deployment(max_output_tokens: int) -> Deployment:
        return Deployment(
            model_name="unmapped-token-limit-update",
            litellm_params=LiteLLM_Params(
                model=_UNMAPPED_BACKEND, api_base="https://unknown-model.test/v1", api_key="fake-key"
            ),
            model_info=ModelInfo(id=model_id, max_output_tokens=max_output_tokens),
        )

    try:
        router: Final = Router(model_list=[deployment(999).to_json()])
        router.apply(ChangeSet(upsert=[deployment(1500)]))
        litellm.get_model_info.cache_clear()

        assert (
            router.registry().router_model_info(
                deployment=None, received_model_name="unmapped-token-limit-update", id=model_id
            )["max_output_tokens"]
            == 1500
        )
        assert litellm.get_model_info(_UNMAPPED_BACKEND)["max_output_tokens"] is None
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_deleting_one_of_two_unmapped_deployments_leaves_no_limit_on_the_shared_key() -> None:
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (_UNMAPPED_BACKEND, "unmapped-deleted-deployment", "unmapped-kept-deployment")
    }
    try:
        router: Final = Router(
            model_list=[
                _unmapped_deployment("unmapped-deleted", "unmapped-deleted-deployment", max_output_tokens=777),
                _unmapped_deployment("unmapped-kept", "unmapped-kept-deployment"),
            ]
        )
        router.apply(ChangeSet(delete=["unmapped-deleted-deployment"]))
        litellm.get_model_info.cache_clear()

        assert litellm.get_max_tokens(_UNMAPPED_BACKEND) is None
        assert (
            router.registry().router_model_info(
                deployment=None, received_model_name="unmapped-kept", id="unmapped-kept-deployment"
            )["max_tokens"]
            is None
        )
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


@pytest.mark.parametrize("own_limit", [30, "30", 30.0, "3e1"], ids=["int", "quoted", "decimal", "exponent-string"])
def test_modify_params_clamps_max_tokens_to_each_unmapped_deployments_own_limit(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, own_limit: object
) -> None:
    api_base: Final = "http://localhost:12362/v1"
    route: Final = respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-clamped",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "unmapped",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    monkeypatch.setattr(litellm, "modify_params", True)
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (_UNMAPPED_BACKEND, "unmapped-clamped-deployment", "unmapped-unclamped-deployment")
    }
    try:
        router: Final = Router(
            model_list=[
                {
                    "model_name": "unmapped-clamped",
                    "litellm_params": {"model": _UNMAPPED_BACKEND, "api_base": api_base, "api_key": "fake-key"},
                    "model_info": {"id": "unmapped-clamped-deployment", "max_output_tokens": own_limit},
                },
                {
                    "model_name": "unmapped-unclamped",
                    "litellm_params": {"model": _UNMAPPED_BACKEND, "api_base": api_base, "api_key": "fake-key"},
                    "model_info": {"id": "unmapped-unclamped-deployment"},
                },
            ]
        )
        messages: Final = [{"role": "user", "content": "hi"}]

        router.completion(model="unmapped-clamped", messages=messages, max_tokens=4000)
        router.completion(model="unmapped-unclamped", messages=messages, max_tokens=4000)

        assert [json.loads(call.request.content)["max_tokens"] for call in route.calls] == [30, 4000]
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


@pytest.mark.parametrize("own_limit", [None, 30], ids=["no-own-limit", "own-limit"])
def test_modify_params_clamps_a_self_hosted_namesake_of_a_catalog_model_by_the_catalog(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, own_limit: int | None
) -> None:
    api_base: Final = "http://localhost:12364/v1"
    backend_model: Final = "hosted_vllm/gpt-4.1-mini"
    catalog_max_output_tokens: Final = litellm.get_max_tokens("gpt-4.1-mini")
    assert catalog_max_output_tokens is not None
    route: Final = respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-namesake",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "gpt-4.1-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    monkeypatch.setattr(litellm, "modify_params", True)
    namesake: Final = {
        "model_name": "namesake",
        "litellm_params": {"model": backend_model, "api_base": api_base, "api_key": "fake-key"},
        "model_info": {"id": "namesake-deployment"}
        if own_limit is None
        else {"id": "namesake-deployment", "max_output_tokens": own_limit},
    }
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (backend_model, "namesake-deployment")
    }
    try:
        router: Final = Router(model_list=[namesake])

        router.completion(
            model="namesake", messages=[{"role": "user", "content": "hi"}], max_tokens=catalog_max_output_tokens * 2
        )

        assert json.loads(route.calls[0].request.content)["max_tokens"] == catalog_max_output_tokens
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_modify_params_clamps_an_unmapped_hugging_face_deployment_to_its_own_limit_over_the_hub_context_size(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    api_base: Final = "http://localhost:12366"
    hub_model: Final = "litellm-test/unmapped-hf-routing-model"
    backend_model: Final = f"huggingface/{hub_model}"
    respx_mock.get(f"https://huggingface.co/{hub_model}/raw/main/config.json").mock(
        return_value=httpx.Response(status_code=200, json={"max_position_embeddings": 131072})
    )
    route: Final = respx_mock.post(url__regex=rf"{api_base}.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-hf",
                "object": "chat.completion",
                "created": 1712697600,
                "model": hub_model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    monkeypatch.setattr(litellm, "modify_params", True)
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (backend_model, "hf-own-deployment")
    }
    try:
        router: Final = Router(
            model_list=[
                {
                    "model_name": "hf-own",
                    "litellm_params": {"model": backend_model, "api_base": api_base, "api_key": "fake-key"},
                    "model_info": {"id": "hf-own-deployment", "max_output_tokens": 45},
                }
            ]
        )

        router.completion(model="hf-own", messages=[{"role": "user", "content": "hi"}], max_tokens=200000)

        assert json.loads(route.calls[0].request.content)["max_tokens"] == 45
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


@pytest.mark.parametrize(
    "own_limits",
    [{"max_output_tokens": 300}, {"max_input_tokens": 8000, "max_output_tokens": 300}],
    ids=["output-limit", "input-and-output-limits"],
)
@pytest.mark.parametrize(
    "litellm_params, model_name, requested, same_name_deployment",
    [
        ({"model": "hosted_vllm/*"}, "hosted_vllm/*", "hosted_vllm/acme-wild-routing-model", None),
        (
            {"model": "hosted_vllm/*"},
            "hosted_vllm/*",
            "hosted_vllm/acme-wild-routing-model",
            "hosted_vllm/acme-wild-routing-model",
        ),
        (
            {"model": "acme-unmapped-compat-routing-model", "custom_llm_provider": "openai"},
            "compat-capped",
            "compat-capped",
            None,
        ),
    ],
    ids=["wildcard", "wildcard-beside-a-plain-same-name-deployment", "provider-set-apart-from-the-name"],
)
def test_modify_params_clamps_a_wildcard_or_provider_set_deployment_to_its_own_limit(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    own_limits: dict[str, int],
    litellm_params: dict[str, str],
    model_name: str,
    requested: str,
    same_name_deployment: str | None,
) -> None:
    api_base: Final = "http://localhost:12367/v1"
    route: Final = respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-own-limit",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "unmapped",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    monkeypatch.setattr(litellm, "modify_params", True)
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (
            "hosted_vllm/*",
            "hosted_vllm/acme-wild-routing-model",
            "openai/acme-unmapped-compat-routing-model",
            "acme-unmapped-compat-routing-model",
            "own-limit-deployment",
            "same-name-deployment",
        )
    }
    same_name: Final = (
        []
        if same_name_deployment is None
        else [
            {
                "model_name": "same-name-plain",
                "litellm_params": {"model": same_name_deployment, "api_base": api_base, "api_key": "fake-key"},
                "model_info": {"id": "same-name-deployment"},
            }
        ]
    )
    try:
        router: Final = Router(
            model_list=[
                *same_name,
                {
                    "model_name": model_name,
                    "litellm_params": {**litellm_params, "api_base": api_base, "api_key": "fake-key"},
                    "model_info": {"id": "own-limit-deployment", **own_limits},
                },
            ]
        )

        router.completion(model=requested, messages=[{"role": "user", "content": "hi"}], max_tokens=5000)

        assert json.loads(route.calls[0].request.content)["max_tokens"] == 300
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_modify_params_clamps_to_a_deployments_own_limit_on_a_listed_model_whose_row_has_only_an_input_window() -> None:
    from litellm.litellm_core_utils.token_counter import get_modified_max_tokens

    catalog_key: Final = "acme-window-routing-test-model"
    model: Final = f"cohere_chat/{catalog_key}"
    litellm.register_model(
        {catalog_key: {"litellm_provider": "cohere_chat", "max_input_tokens": 128000, "mode": "chat"}}
    )
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (catalog_key, model, "window-deployment")
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "window",
                    "litellm_params": {"model": model, "api_key": "fake-key"},
                    "model_info": {"id": "window-deployment", "max_output_tokens": 4096},
                }
            ]
        )

        assert (
            get_modified_max_tokens(
                model=model,
                base_model=model,
                messages=[{"role": "user", "content": "hi"}],
                user_max_tokens=100000,
                buffer_perc=None,
                buffer_num=None,
                deployment_model_info={"id": "window-deployment", "max_output_tokens": 4096},
            )
            == 4096
        )
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_modify_params_keeps_the_limit_main_found_under_the_bare_name_for_a_deployment_served_by_another_provider() -> (
    None
):
    from litellm.litellm_core_utils.token_counter import get_modified_max_tokens

    catalog_key: Final = "acme-resolved-routing-test-model"
    model: Final = f"openai/{catalog_key}"
    litellm.register_model({catalog_key: {"litellm_provider": "openai", "max_output_tokens": 16384, "mode": "chat"}})
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (catalog_key, model, f"replicate/{model}", "resolved-deployment")
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "resolved",
                    "litellm_params": {"model": model, "custom_llm_provider": "replicate", "api_key": "fake-key"},
                    "model_info": {"id": "resolved-deployment", "max_output_tokens": 500000},
                }
            ]
        )

        assert (
            get_modified_max_tokens(
                model=model,
                base_model=model,
                messages=[{"role": "user", "content": "hi"}],
                user_max_tokens=10000000,
                buffer_perc=None,
                buffer_num=None,
                deployment_model_info={"id": "resolved-deployment", "max_output_tokens": 500000},
                custom_llm_provider="replicate",
            )
            == 16384
        )
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


@pytest.mark.parametrize("custom_llm_provider", [None, "gmi"], ids=["chat-route", "route-passing-the-provider"])
def test_modify_params_clamps_to_a_deployments_own_limit_where_its_listed_row_has_none_and_a_bare_name_does(
    custom_llm_provider: str | None,
) -> None:
    from litellm.litellm_core_utils.token_counter import get_modified_max_tokens

    bare_key: Final = "acme-vendor/acme-bare-limit-routing-model"
    model: Final = f"gmi/{bare_key}"
    litellm.register_model(
        {
            bare_key: {"litellm_provider": "openai", "max_output_tokens": 64000, "mode": "chat"},
            model: {"litellm_provider": "gmi", "max_input_tokens": 128000, "mode": "chat"},
        }
    )
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (bare_key, model, "bare-limit-deployment")
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "bare-limit",
                    "litellm_params": {"model": model, "api_key": "fake-key"},
                    "model_info": {"id": "bare-limit-deployment", "max_output_tokens": 77},
                }
            ]
        )

        assert (
            get_modified_max_tokens(
                model=model,
                base_model=model,
                messages=[{"role": "user", "content": "hi"}],
                user_max_tokens=10000000,
                buffer_perc=None,
                buffer_num=None,
                deployment_model_info={"id": "bare-limit-deployment", "max_output_tokens": 77},
                custom_llm_provider=custom_llm_provider,
            )
            == 77
        )
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_modify_params_leaves_max_tokens_alone_where_main_found_no_catalog_limit_to_clamp_to() -> None:
    from litellm.litellm_core_utils.token_counter import get_modified_max_tokens

    model: Final = "bedrock/converse/us.anthropic.claude-3-7-sonnet-20250219-v1:0"

    assert (
        get_modified_max_tokens(
            model=model,
            base_model=model,
            messages=[{"role": "user", "content": "hi"}],
            user_max_tokens=16000,
            buffer_perc=None,
            buffer_num=None,
        )
        == 16000
    )


@pytest.mark.parametrize("own_limit", [0, -5], ids=["zero", "negative"])
def test_drop_params_ignores_a_zai_deployments_own_limit_of_zero_or_below(
    respx_mock: respx.MockRouter, own_limit: int
) -> None:
    api_base: Final = "http://localhost:12369/api/paas/v4"
    backend_model: Final = "zai/glm-nonpositive-routing-test-model"
    route: Final = respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-zai-nonpositive",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "glm-nonpositive-routing-test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    model_keys: Final = {key: copy.deepcopy(litellm.model_cost.get(key)) for key in (backend_model, "zai-nonpositive")}
    try:
        router: Final = Router(
            model_list=[
                {
                    "model_name": "zai-nonpositive",
                    "litellm_params": {"model": backend_model, "api_base": api_base, "api_key": "fake-key"},
                    "model_info": {"id": "zai-nonpositive", "max_output_tokens": own_limit},
                }
            ]
        )

        router.completion(
            model="zai-nonpositive",
            messages=[{"role": "user", "content": "hi"}],
            max_completion_tokens=500,
            drop_params=True,
        )

        assert json.loads(route.calls[0].request.content)["max_tokens"] == 500
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_drop_params_drops_an_oversized_max_completion_tokens_on_a_zai_wildcard_with_its_own_limit(
    respx_mock: respx.MockRouter,
) -> None:
    api_base: Final = "http://localhost:12368/api/paas/v4"
    route: Final = respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-zai-wildcard",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "glm-wildcard-routing-test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in ("zai/*", "zai/glm-wildcard-routing-test-model", "zai-wildcard-deployment")
    }
    try:
        router: Final = Router(
            model_list=[
                {
                    "model_name": "zai/*",
                    "litellm_params": {"model": "zai/*", "api_base": api_base, "api_key": "fake-key"},
                    "model_info": {"id": "zai-wildcard-deployment", "max_output_tokens": 1024},
                }
            ]
        )

        router.completion(
            model="zai/glm-wildcard-routing-test-model",
            messages=[{"role": "user", "content": "hi"}],
            max_completion_tokens=100000,
            drop_params=True,
        )

        assert "max_tokens" not in json.loads(route.calls[0].request.content)
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


@pytest.mark.parametrize("with_plain_sibling", [False, True], ids=["alone", "beside-a-plain-sibling"])
def test_drop_params_keeps_an_oversized_max_completion_tokens_off_an_unmapped_zai_deployment_with_its_own_limit(
    respx_mock: respx.MockRouter, with_plain_sibling: bool
) -> None:
    api_base: Final = "http://localhost:12365/api/paas/v4"
    backend_model: Final = "zai/glm-unmapped-routing-test-model"
    route: Final = respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-zai",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "glm-unmapped-routing-test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    capped: Final = {
        "model_name": "zai-capped",
        "litellm_params": {"model": backend_model, "api_base": api_base, "api_key": "fake-key"},
        "model_info": {"id": "zai-capped-deployment", "max_output_tokens": 32768},
    }
    plain: Final = {
        "model_name": "zai-plain",
        "litellm_params": {"model": backend_model, "api_base": api_base, "api_key": "fake-key"},
        "model_info": {"id": "zai-plain-deployment"},
    }
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (backend_model, "zai-capped-deployment", "zai-plain-deployment")
    }
    try:
        router: Final = Router(model_list=[capped, plain] if with_plain_sibling else [capped])

        router.completion(
            model="zai-capped",
            messages=[{"role": "user", "content": "hi"}],
            max_completion_tokens=200000,
            drop_params=True,
        )

        assert "max_tokens" not in json.loads(route.calls[0].request.content)
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


_SHARED_BACKEND: Final = "openai/gpt-6-astra-law"


def _ratelimit_headers(response: litellm.ModelResponse) -> Mapping[str, object]:
    sent: Final = response._hidden_params.get("additional_headers") or {}
    return {name: value for name, value in sent.items() if name.startswith("x-ratelimit-limit")}


@pytest.mark.parametrize("team_model_first", [True, False], ids=["team-first", "team-last"])
async def test_a_team_models_rate_limits_leave_another_group_on_its_backend_model_alone(team_model_first: bool) -> None:
    team_model: Final = {
        "model_name": "team-astra",
        "litellm_params": {"model": _SHARED_BACKEND, "api_key": "fake-key", "mock_response": "hi"},
        "model_info": {"id": "team-astra-deployment", "team_id": "team-a", "tpm": 1234, "rpm": 56},
    }
    admin_model: Final = {
        "model_name": "admin-astra",
        "litellm_params": {"model": _SHARED_BACKEND, "api_key": "fake-key", "mock_response": "hi"},
        "model_info": {"id": "admin-astra-deployment"},
    }
    catalog_rate_limits: Final = {
        field: litellm.get_model_info(_SHARED_BACKEND).get(field) for field in ("tpm", "rpm")
    }
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (_SHARED_BACKEND, "gpt-6-astra-law", "team-astra-deployment", "admin-astra-deployment")
    }
    try:
        router: Final = Router(model_list=[team_model, admin_model] if team_model_first else [admin_model])
        if not team_model_first:
            router.apply(ChangeSet(upsert=[Deployment(**team_model)]))
        litellm.get_model_info.cache_clear()
        messages: Final = [{"role": "user", "content": "hi"}]

        admin_group: Final = router.registry().group("admin-astra")
        team_group: Final = router.registry().group("team-astra")
        assert admin_group is not None and team_group is not None
        assert (admin_group.tpm, admin_group.rpm) == (None, None)
        assert (team_group.tpm, team_group.rpm) == (1234, 56)
        assert _ratelimit_headers(await router.acompletion(model="admin-astra", messages=messages)) == {}
        team_call: Final = await router.acompletion(
            model="team-astra", messages=messages, metadata={"user_api_key_team_id": "team-a"}
        )
        assert _ratelimit_headers(team_call) == {
            "x-ratelimit-limit-tokens": 1234,
            "x-ratelimit-limit-requests": 56,
        }
        assert {field: litellm.get_model_info(_SHARED_BACKEND).get(field) for field in ("tpm", "rpm")} == (
            catalog_rate_limits
        )
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_wildcard_zero_cost_request_does_not_poison_named_deployment_pricing():
    """LIT-3991 end to end: a proxy has a named text-embedding-3-small
    deployment relying on built-in pricing plus an ``openai/*`` wildcard with
    explicit zero pricing. One embedding call routed through the wildcard must
    not clobber the shared ``openai/text-embedding-3-small`` pricing; requests
    to the named deployment afterwards must still cost non-zero.
    """
    shared_key = "openai/text-embedding-3-small"
    model_keys = {
        shared_key: copy.deepcopy(litellm.model_cost.get(shared_key)),
        "text-embedding-3-small": copy.deepcopy(litellm.model_cost.get("text-embedding-3-small")),
        "openai/*": copy.deepcopy(litellm.model_cost.get("openai/*")),
        "lit3991-named": litellm.model_cost.get("lit3991-named"),
        "lit3991-wildcard": litellm.model_cost.get("lit3991-wildcard"),
    }
    builtin_input_cost = litellm.get_model_info(model=shared_key)["input_cost_per_token"]
    assert builtin_input_cost > 0

    try:
        router = Router(
            model_list=[
                {
                    "model_name": "text-embedding-3-small",
                    "litellm_params": {
                        "model": "openai/text-embedding-3-small",
                        "api_key": "fake-key-named",
                    },
                    "model_info": {"id": "lit3991-named"},
                },
                {
                    "model_name": "openai/*",
                    "litellm_params": {
                        "model": "openai/*",
                        "api_key": "fake-key-wildcard",
                        "input_cost_per_token": 0.0,
                        "output_cost_per_token": 0.0,
                    },
                    "model_info": {"id": "lit3991-wildcard"},
                },
            ],
        )

        router.embedding(
            model="openai/text-embedding-3-small",
            input=["hello"],
            mock_response=[0.1, 0.2],
        )

        assert litellm.get_model_info(model=shared_key)["input_cost_per_token"] == builtin_input_cost, (
            f"one call through the zero-cost wildcard poisoned the shared {shared_key} pricing for the named deployment"
        )

        named_response = router.embedding(
            model="text-embedding-3-small",
            input=["hello"],
            mock_response=[0.1, 0.2],
        )
        named_cost = litellm.completion_cost(completion_response=named_response, call_type="embedding")
        assert named_cost == pytest.approx(10 * builtin_input_cost)
    finally:
        _restore_model_cost_entries(model_keys)


def test_price_data_reload_preserves_router_registered_model_info(monkeypatch):
    """
    A price-data reload replaces litellm.model_cost wholesale. Deployment
    model_info registered by the Router is not in the fetched catalog, so
    without a replay of runtime registrations the reload silently strips
    max_input_tokens / max_output_tokens from every custom model group and
    /model_group/info starts reporting nulls.
    """

    router = Router(
        model_list=[
            {
                "model_name": "custom-alias",
                "litellm_params": {"model": "hosted_vllm/not-in-the-catalog"},
                "model_info": {
                    "id": "custom-alias-id",
                    "max_input_tokens": 128000,
                    "max_output_tokens": 16384,
                },
            }
        ],
    )

    before = router.get_model_group_info(model_group="custom-alias")
    assert before is not None
    assert before.max_input_tokens == 128000
    assert before.max_output_tokens == 16384

    saved_model_cost = litellm.model_cost
    try:
        _simulate_price_data_reload(
            {"gpt-4o": {"litellm_provider": "openai", "mode": "chat"}},
        )

        after = router.get_model_group_info(model_group="custom-alias")
        assert after is not None
        assert after.max_input_tokens == 128000
        assert after.max_output_tokens == 16384
    finally:
        publish(saved_model_cost)


def test_price_data_reload_preserves_custom_override_of_a_catalog_model(monkeypatch):
    """
    A deployment whose backend model IS in the catalog is the quieter half of
    the same bug: the reload does not blank the metadata, it reverts the
    operator's model_info override to the upstream catalog values.
    """

    router = Router(
        model_list=[
            {
                "model_name": "capped-gpt-4o",
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {
                    "id": "capped-gpt-4o-id",
                    "max_input_tokens": 12345,
                    "max_output_tokens": 678,
                },
            }
        ],
    )

    saved_model_cost = litellm.model_cost
    try:
        _simulate_price_data_reload(
            {
                "openai/gpt-4o": {
                    "litellm_provider": "openai",
                    "mode": "chat",
                    "max_input_tokens": 999999,
                    "max_output_tokens": 888888,
                }
            },
        )

        after = router.get_model_group_info(model_group="capped-gpt-4o")
        assert after is not None
        assert after.max_input_tokens == 12345
        assert after.max_output_tokens == 678
    finally:
        publish(saved_model_cost)


def test_deleted_deployments_are_not_replayed_onto_later_reloads(monkeypatch):
    """
    Runtime registrations are replayed onto every price data reload, so a
    deleted deployment has to be withdrawn or it is re-asserted for the life of
    the process and the registry grows with every create/delete cycle. A backend
    key that another live deployment still points at must survive the same
    deletion.
    """

    router = Router(
        model_list=[
            {
                "model_name": "doomed",
                "litellm_params": {"model": "hosted_vllm/shared-backend"},
                "model_info": {"id": "doomed-id", "max_input_tokens": 111},
            },
            {
                "model_name": "kept",
                "litellm_params": {"model": "hosted_vllm/shared-backend"},
                "model_info": {"id": "kept-id", "max_input_tokens": 222},
            },
            {
                "model_name": "solo",
                "litellm_params": {"model": "hosted_vllm/solo-backend"},
                "model_info": {"id": "solo-id", "max_input_tokens": 333},
            },
        ],
    )

    saved_model_cost = litellm.model_cost
    try:
        assert router.delete_deployment(id="doomed-id") is not None
        assert router.delete_deployment(id="solo-id") is not None

        _simulate_price_data_reload(
            {"gpt-4o": {"litellm_provider": "openai", "mode": "chat"}},
        )

        assert "doomed-id" not in litellm.model_cost
        assert "solo-id" not in litellm.model_cost
        assert "hosted_vllm/solo-backend" not in litellm.model_cost

        surviving = litellm.model_cost["kept-id"]
        assert surviving["max_input_tokens"] == 222
        assert "hosted_vllm/shared-backend" in litellm.model_cost
    finally:
        publish(saved_model_cost)


def test_deleting_a_deployment_leaves_catalog_pricing_for_its_backend_model(monkeypatch):
    """
    A backend key is shared with the fetched catalog, so withdrawing the entries
    a deleted deployment owns must not take real upstream pricing down with it.
    """

    backend_model = "gemini/gemini-2.5-pro"
    catalog_entry = litellm.get_model_info(model=backend_model)
    catalog_input_cost = catalog_entry["input_cost_per_token"]
    assert catalog_input_cost > 0, "Test requires a catalog model with non-zero pricing"

    saved_catalog = litellm.model_cost
    fetched_catalog = copy.deepcopy(litellm.model_cost)
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "doomed-gemini",
                    "litellm_params": {"model": backend_model, "api_key": "sk-fake"},
                    "model_info": {"id": "doomed-gemini-id"},
                }
            ],
        )

        assert router.delete_deployment(id="doomed-gemini-id") is not None

        _simulate_price_data_reload(
            copy.deepcopy(fetched_catalog),
        )

        assert "doomed-gemini-id" not in litellm.model_cost
        assert litellm.model_cost[backend_model]["input_cost_per_token"] == catalog_input_cost
    finally:
        publish(saved_catalog)


def test_repointing_a_deployment_drops_its_previous_backend_key(monkeypatch):
    """
    An update that moves a deployment onto a different backend model leaves the
    old backend key behind, and a replayed registry would re-assert it onto every
    later catalog for the life of the process.
    """

    router = Router(
        model_list=[
            {
                "model_name": "moving-target",
                "litellm_params": {"model": "hosted_vllm/old-backend"},
                "model_info": {"id": "moving-target-id"},
            }
        ],
    )

    saved_model_cost = litellm.model_cost
    try:
        router.upsert_deployment(
            deployment=Deployment(
                model_name="moving-target",
                litellm_params=LiteLLM_Params(model="hosted_vllm/new-backend"),
                model_info=ModelInfo(id="moving-target-id"),
            )
        )

        _simulate_price_data_reload(
            {"gpt-4o": {"litellm_provider": "openai", "mode": "chat"}},
        )

        assert "hosted_vllm/old-backend" not in litellm.model_cost
        assert "hosted_vllm/new-backend" in litellm.model_cost
        assert "moving-target-id" in litellm.model_cost
    finally:
        publish(saved_model_cost)


def test_mantle_chat_deployment_does_not_rewrite_the_shared_responses_row():
    """
    A Bedrock Mantle deployment that pins ``mode: chat`` routes its own chat
    requests to Chat Completions, while the shared cost-map row keeps
    ``mode: responses`` for every other deployment and plain SDK calls.
    """
    from litellm.main import responses_api_bridge_check

    backend_model = "bedrock_mantle/openai.gpt-5.6-sol"
    cost_map: Final = cast(dict[str, dict[str, object]], litellm.model_cost)
    model_keys = {
        key: copy.deepcopy(cost_map.get(key))
        for key in (backend_model, f"bedrock_mantle/{backend_model}", "mantle-chat-pinned")
    }

    try:
        litellm.model_cost[backend_model] = {
            **(model_keys[backend_model] or {}),
            "litellm_provider": "bedrock_mantle",
            "mode": "responses",
        }
        publish(litellm.model_cost)

        Router(
            model_list=[
                {
                    "model_name": "mantle-chat",
                    "litellm_params": {
                        "model": backend_model,
                        "custom_llm_provider": "bedrock_mantle",
                        "api_key": "test-bearer",
                    },
                    "model_info": {"id": "mantle-chat-pinned", "mode": "chat"},
                }
            ]
        )

        assert litellm.model_cost[backend_model]["mode"] == "responses"

        shared_info, _ = responses_api_bridge_check(model=backend_model, custom_llm_provider="bedrock_mantle")
        assert shared_info["mode"] == "responses"
        pinned_info, _ = responses_api_bridge_check(
            model=backend_model,
            custom_llm_provider="bedrock_mantle",
            deployment_model_info={"id": "mantle-chat-pinned", "mode": "chat"},
        )
        assert pinned_info["mode"] == "chat"
    finally:
        _restore_model_cost_entries(model_keys)


def _register_routing_test_row(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    litellm.model_cost["routing-test-model"] = {
        "litellm_provider": "openai",
        "mode": mode,
        "supported_endpoints": ["/v1/chat/completions", "/v1/responses"],
        "max_input_tokens": 1000,
        "input_cost_per_token": 1e-06,
        "output_cost_per_token": 2e-06,
    }
    publish(litellm.model_cost)


@pytest.mark.parametrize("registered_mode, pinned_mode", [("responses", "chat"), ("chat", "responses")])
@pytest.mark.parametrize(
    "model, custom_llm_provider",
    [
        ("openai/routing-test-model", "openai"),
        ("openai/routing-test-model", None),
        ("routing-test-model", "openai"),
        ("openai/responses/routing-test-model", None),
    ],
)
def test_a_deployment_mode_never_rewrites_the_shared_row(
    monkeypatch: pytest.MonkeyPatch,
    registered_mode: str,
    pinned_mode: str,
    model: str,
    custom_llm_provider: str | None,
) -> None:
    """A ``mode`` pin routes only its own deployment. Every key registration merges into the shared
    ``<name>`` row, the ``responses/``-stripped twin included, has to keep the mode the SDK and the
    sibling deployments route by, whichever way the pin points."""
    from litellm.main import responses_api_bridge_check

    _register_routing_test_row(monkeypatch, registered_mode)
    litellm_params: Final = {"model": model, "api_key": "sk-test"} | (
        {"custom_llm_provider": custom_llm_provider} if custom_llm_provider else {}
    )

    Router(
        model_list=[
            {
                "model_name": "pinned",
                "litellm_params": litellm_params,
                "model_info": {"id": "pinned-id", "mode": pinned_mode},
            },
            {"model_name": "sibling", "litellm_params": {"model": "openai/routing-test-model", "api_key": "sk-test"}},
        ]
    )

    assert litellm.model_cost["routing-test-model"]["mode"] == registered_mode
    shared_info, _ = responses_api_bridge_check(model="routing-test-model", custom_llm_provider="openai")
    assert shared_info["mode"] == registered_mode


def test_a_custom_priced_chat_pin_request_leaves_its_unpinned_sibling_on_responses(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    _register_routing_test_row(monkeypatch, "responses")
    chat_route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "routing-test-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    responses_route: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "routing-test-model",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        )
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "priced-chat-pin",
                "litellm_params": {
                    "model": "openai/routing-test-model",
                    "api_key": "sk-test",
                    "input_cost_per_token": 3e-06,
                    "output_cost_per_token": 4e-06,
                },
                "model_info": {"id": "priced-chat-pin-id", "mode": "chat"},
            },
            {"model_name": "sibling", "litellm_params": {"model": "openai/routing-test-model", "api_key": "sk-test"}},
        ]
    )

    router.completion(model="priced-chat-pin", messages=[{"role": "user", "content": "Say ok"}])
    router.completion(model="sibling", messages=[{"role": "user", "content": "Say ok"}])

    assert (chat_route.call_count, responses_route.call_count) == (1, 1)


@pytest.mark.parametrize("provider", ["openai", "azure_ai"])
def test_a_prefixed_deployment_override_leaves_the_shared_row_limits_alone(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    """A deployment that names its provider twice, in ``custom_llm_provider`` and in the model, registers
    under its own key, so its ``max_input_tokens`` override stays off the row its siblings read."""
    _register_routing_test_row(monkeypatch, "responses")
    shared_before: Final = copy.deepcopy(litellm.model_cost["routing-test-model"])

    Router(
        model_list=[
            {
                "model_name": "small-window",
                "litellm_params": {
                    "model": f"{provider}/routing-test-model",
                    "custom_llm_provider": provider,
                    "api_key": "sk-test",
                },
                "model_info": {"id": "small-window-id", "max_input_tokens": 10},
            }
        ]
    )

    assert litellm.model_cost["routing-test-model"] == shared_before


def test_a_served_id_deployments_window_stays_off_the_wildcard_request_for_that_id() -> None:
    """An OpenAI-compatible server's own ``openai/`` id is what ``openai/*`` lists and routes, so a separate
    deployment of that id capping its window keeps the cap to itself."""
    catalog_window: Final = 1000
    litellm.register_model(
        {
            "routing-test-model": {
                "litellm_provider": "openai",
                "mode": "chat",
                "max_input_tokens": catalog_window,
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 2e-06,
            }
        }
    )
    served_id: Final = "openai/openai/routing-test-model"

    router: Final = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "<API_KEY>"},
                "model_info": {"id": "wildcard-id"},
            },
            {
                "model_name": "small-window",
                "litellm_params": {"model": served_id, "api_key": "<API_KEY>"},
                "model_info": {"id": "small-window-id", "max_input_tokens": 10},
            },
        ]
    )

    assert litellm.get_model_info(served_id)["max_input_tokens"] == catalog_window
    assert (
        router.get_router_model_info(id="wildcard-id", deployment=None, received_model_name=served_id)[
            "max_input_tokens"
        ]
        == catalog_window
    )
    assert (
        router.get_router_model_info(id="small-window-id", deployment=None, received_model_name="small-window")[
            "max_input_tokens"
        ]
        == 10
    )


@pytest.mark.parametrize("pins", list(itertools.permutations(("chat", "responses", None))), ids=str)
def test_an_unmapped_model_routes_each_deployment_by_its_own_pin_whichever_registers_first(
    monkeypatch: pytest.MonkeyPatch, pins: tuple[str | None, ...]
) -> None:
    """A model missing from the cost map takes no routing mode from any deployment's pin, so each deployment
    routes by its own pin and one with no pin stays off the Responses API, in any registration order."""
    from litellm.main import responses_api_bridge_check

    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    Router(
        model_list=[
            {
                "model_name": f"pinned-{mode}",
                "litellm_params": {"model": "openai/unmapped-routing-test-model", "api_key": "sk-test"},
                "model_info": {"id": f"pinned-{mode}"} if mode is None else {"id": f"pinned-{mode}", "mode": mode},
            }
            for mode in pins
        ]
    )

    def routed_to_responses(pin: str | None) -> bool:
        return (
            responses_api_bridge_check(
                model="unmapped-routing-test-model",
                custom_llm_provider="openai",
                deployment_model_info=None if pin is None else {"mode": pin},
            )[0].get("mode")
            == "responses"
        )

    assert {pin: routed_to_responses(pin) for pin in pins} == {"chat": False, "responses": True, None: False}


_FINE_TUNE: Final = "openai/ft:gpt-4o-mini-2024-07-18:routing-test::abc123"


def _fine_tune_routing(
    monkeypatch: pytest.MonkeyPatch, pristine_cost_map: dict[str, object], order: tuple[str | None, ...]
) -> tuple[object, ...]:
    from litellm.main import responses_api_bridge_check

    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(pristine_cost_map))
    Router(
        model_list=[
            {
                "model_name": f"ft-{mode}",
                "litellm_params": {"model": _FINE_TUNE, "api_key": "sk-test"},
                "model_info": {"id": f"ft-{mode}"} if mode is None else {"id": f"ft-{mode}", "mode": mode},
            }
            for mode in order
        ]
    )
    return tuple(
        responses_api_bridge_check(
            model=_FINE_TUNE.removeprefix("openai/"),
            custom_llm_provider="openai",
            deployment_model_info=None if mode is None else {"mode": mode},
        )[0].get("mode")
        for mode in (None, "chat", "responses")
    )


@pytest.mark.parametrize("order", list(itertools.permutations(("chat", "responses", None))), ids=str)
def test_a_fine_tune_routes_the_same_whichever_deployment_registers_first(
    monkeypatch: pytest.MonkeyPatch, order: tuple[str | None, ...]
) -> None:
    """A fine-tune missing from the cost map inherits its base model's row on its first registration, so a
    ``responses`` pin must not opt the shared row in only when it happens to register before its siblings."""
    pristine_cost_map: Final = litellm.model_cost

    assert _fine_tune_routing(monkeypatch, pristine_cost_map, order) == _fine_tune_routing(
        monkeypatch, pristine_cost_map, ("responses", "chat", None)
    )


def test_a_non_routing_mode_pin_still_reaches_the_shared_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only ``chat`` and ``responses`` pins are per-deployment routing. Other modes, such as a realtime
    model pinned to ``audio_transcription``, are still read from the shared row by name."""
    _register_routing_test_row(monkeypatch, "chat")

    Router(
        model_list=[
            {
                "model_name": "transcriber",
                "litellm_params": {"model": "openai/routing-test-model", "api_key": "sk-test"},
                "model_info": {"id": "transcriber-id", "mode": "audio_transcription"},
            }
        ]
    )

    assert litellm.get_model_info(model="routing-test-model", custom_llm_provider="openai")["mode"] == (
        "audio_transcription"
    )


@pytest.mark.parametrize(
    "backend_model", ["bedrock_mantle/openai.unmapped-routing-test-model", "perplexity/unmapped-routing-test-model"]
)
def test_a_responses_pin_still_reaches_providers_that_read_it_by_model_name(
    monkeypatch: pytest.MonkeyPatch, backend_model: str
) -> None:
    """Bedrock Mantle and Perplexity read a model's Responses API support off its shared row by name, so a
    ``responses`` pin on the only deployment of such a model missing from the cost map still opts that model in."""
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    Router(
        model_list=[
            {
                "model_name": "pinned-responses",
                "litellm_params": {"model": backend_model, "api_key": "sk-test"},
                "model_info": {"id": "pinned-responses-id", "mode": "responses"},
            }
        ]
    )
    litellm.get_model_info.cache_clear()

    assert litellm.get_model_info(backend_model)["mode"] == "responses"


def test_a_non_routing_mode_pin_leaves_a_responses_row_on_the_responses_api(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.main import responses_api_bridge_check

    _register_routing_test_row(monkeypatch, "responses")

    Router(
        model_list=[
            {
                "model_name": "transcriber",
                "litellm_params": {"model": "openai/routing-test-model", "api_key": "sk-test"},
                "model_info": {"id": "transcriber-id", "mode": "audio_transcription"},
            }
        ]
    )

    shared_info, _ = responses_api_bridge_check(model="routing-test-model", custom_llm_provider="openai")
    assert shared_info["mode"] == "responses"


@pytest.mark.parametrize("registered_mode", ["responses", "chat"])
@pytest.mark.parametrize("malformed_mode", [5, ["chat"], {"mode": "chat"}], ids=["int", "list", "object"])
def test_a_malformed_mode_never_reaches_the_shared_row(
    monkeypatch: pytest.MonkeyPatch, registered_mode: str, malformed_mode: object
) -> None:
    from litellm.main import responses_api_bridge_check

    _register_routing_test_row(monkeypatch, registered_mode)

    Router(
        model_list=[
            {
                "model_name": "malformed",
                "litellm_params": {"model": "openai/routing-test-model", "api_key": "sk-test"},
                "model_info": {"id": "malformed-id", "mode": malformed_mode},
            }
        ]
    )

    assert litellm.model_cost["routing-test-model"]["mode"] == registered_mode
    shared_info, _ = responses_api_bridge_check(model="routing-test-model", custom_llm_provider="openai")
    assert shared_info["mode"] == registered_mode


def test_a_github_copilot_chat_pin_opts_a_dual_endpoint_model_out_of_the_responses_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """``github_copilot`` sends a model listing both endpoints to ``/v1/responses`` unless its row says ``chat``,
    so a ``chat`` pin has to reach the row to keep that model on chat completions."""
    from litellm.llms.github_copilot.responses.transformation import github_copilot_supports_responses_api

    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    (tmp_path / "api-key.json").write_text(json.dumps({"token": "tid=test", "expires_at": _COPILOT_TOKEN_EXPIRES_AT}))
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    litellm.model_cost["github_copilot/routing-test-model"] = {
        "litellm_provider": "github_copilot",
        "supported_endpoints": ["/v1/chat/completions", "/v1/responses"],
        "max_input_tokens": 1000,
    }
    publish(litellm.model_cost)
    assert github_copilot_supports_responses_api("github_copilot/routing-test-model") is True

    Router(
        model_list=[
            {
                "model_name": "copilot",
                "litellm_params": {"model": "github_copilot/routing-test-model"},
                "model_info": {"id": "copilot-chat-pinned", "mode": "chat"},
            }
        ]
    )

    assert github_copilot_supports_responses_api("github_copilot/routing-test-model") is False


@pytest.mark.parametrize("registered_mode, pinned_mode", [("chat", "responses"), ("responses", "chat")])
@pytest.mark.parametrize(
    "model, custom_llm_provider",
    [("github_copilot/routing-test-model", None), ("routing-test-model", "github_copilot")],
)
def test_a_github_copilot_responses_pin_still_opts_the_model_into_the_responses_api(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    registered_mode: str,
    pinned_mode: str,
    model: str,
    custom_llm_provider: str | None,
) -> None:
    """``github_copilot`` dispatches ``/v1/responses`` natively by the shared row's mode, and a ``responses``
    pin is its documented opt-in, while a ``chat`` pin must not move a Responses-only row off it."""
    from litellm.llms.github_copilot.responses.transformation import github_copilot_supports_responses_api

    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    (tmp_path / "api-key.json").write_text(json.dumps({"token": "tid=test", "expires_at": _COPILOT_TOKEN_EXPIRES_AT}))
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    litellm.model_cost["github_copilot/routing-test-model"] = {
        "litellm_provider": "github_copilot",
        "mode": registered_mode,
        "supported_endpoints": ["/v1/responses"] if registered_mode == "responses" else ["/v1/chat/completions"],
        "max_input_tokens": 1000,
    }
    publish(litellm.model_cost)

    Router(
        model_list=[
            {
                "model_name": "copilot",
                "litellm_params": {"model": model}
                | ({"custom_llm_provider": custom_llm_provider} if custom_llm_provider else {}),
                "model_info": {"id": "copilot-pinned", "mode": pinned_mode},
            }
        ]
    )

    assert github_copilot_supports_responses_api("github_copilot/routing-test-model") is True


def test_a_discarded_router_stops_contributing_to_later_reloads(monkeypatch):
    """
    `_route_user_config_request` builds a Router per request from caller-supplied
    config and discards it. Nothing can withdraw entries on its behalf afterwards,
    so a rebuild driven off live routers is what keeps a caller from growing the
    cost map one request at a time.
    """
    saved_model_cost = litellm.model_cost
    try:
        kept = Router(
            model_list=[
                {
                    "model_name": "kept",
                    "litellm_params": {"model": "hosted_vllm/kept-backend"},
                    "model_info": {"id": "kept-router-id", "max_input_tokens": 4242},
                }
            ],
        )
        throwaway = Router(
            model_list=[
                {
                    "model_name": "throwaway",
                    "litellm_params": {"model": "hosted_vllm/throwaway-backend"},
                    "model_info": {"id": "throwaway-router-id", "max_input_tokens": 111},
                }
            ],
        )
        throwaway.discard()

        _simulate_price_data_reload(
            {"gpt-4o": {"litellm_provider": "openai", "mode": "chat"}},
        )

        assert "throwaway-router-id" not in litellm.model_cost
        assert "hosted_vllm/throwaway-backend" not in litellm.model_cost
        assert litellm.model_cost["kept-router-id"]["max_input_tokens"] == 4242
        assert "hosted_vllm/kept-backend" in litellm.model_cost
        assert kept.model_list  # keep the live router referenced for the duration
    finally:
        publish(saved_model_cost)


def test_a_reload_rebuilds_exactly_what_a_fresh_boot_registered() -> None:
    """
    The rebuild is only correct if it reproduces the entries the original
    registration wrote, including the pieces that are derived rather than stored:
    custom pricing carried on litellm_params, and the cache pricing inherited from
    the built-in cost map.
    """
    saved_catalog = litellm.model_cost
    fetched_catalog = copy.deepcopy(litellm.model_cost)
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "priced",
                    "litellm_params": {
                        "model": "openai/gpt-4o",
                        "api_key": "sk-fake",
                        "input_cost_per_token": 0.000123,
                        "output_cost_per_token": 0.000456,
                    },
                    "model_info": {"id": "priced-id", "max_input_tokens": 4242},
                }
            ],
        )
        at_boot = copy.deepcopy(litellm.model_cost["priced-id"])
        assert at_boot["input_cost_per_token"] == 0.000123
        assert at_boot["cache_read_input_token_cost"] is not None
        assert "member_auto_router" not in litellm.model_cost["gpt-4o"]

        _simulate_price_data_reload(
            copy.deepcopy(fetched_catalog),
        )

        rebuilt = litellm.model_cost["priced-id"]
        assert at_boot == rebuilt
        assert "member_auto_router" not in litellm.model_cost["gpt-4o"]
        assert router.model_list
    finally:
        publish(saved_catalog)


def test_deployment_model_cost_payload_folds_in_litellm_params_pricing():
    """
    Custom pricing is configured on litellm_params but has to land in the
    cost-map entry, and setting it pulls in the built-in cache pricing for the
    backend model. Both are what make the entry reproducible from a deployment.
    """
    model_keys = {"payload-id": copy.deepcopy(litellm.model_cost.get("payload-id"))}
    try:
        Router(
            model_list=[
                Deployment(
                    model_name="priced",
                    litellm_params=LiteLLM_Params(
                        model="gemini/gemini-2.5-pro",
                        input_cost_per_token=0.000123,
                    ),
                    model_info=ModelInfo(id="payload-id", max_input_tokens=4242),
                ).to_json(exclude_none=True)
            ]
        )
        payload = litellm.model_cost["payload-id"]

        assert payload["id"] == "payload-id"
        assert payload["max_input_tokens"] == 4242
        assert payload["input_cost_per_token"] == 0.000123
        assert payload["cache_read_input_token_cost"] > 0
    finally:
        _restore_model_cost_entries(model_keys)


def test_deployment_model_cost_payload_includes_builtin_service_tier_pricing() -> None:
    model_id: Final = "tier-priced-payload"
    model_cost_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (_TIER_BACKEND_KEY, _TIER_BACKEND_MODEL, model_id)
    }
    try:
        _register_tier_backend()
        Router(
            model_list=[
                Deployment(
                    model_name="tier-priced-payload",
                    litellm_params=LiteLLM_Params(
                        model=_TIER_BACKEND_MODEL,
                        custom_llm_provider="openai",
                        input_cost_per_token=_CUSTOM_STANDARD_INPUT_RATE,
                        output_cost_per_token=_CUSTOM_STANDARD_OUTPUT_RATE,
                    ),
                    model_info=ModelInfo(id=model_id),
                ).to_json(exclude_none=True)
            ]
        )
        payload: Final = litellm.model_cost[model_id]

        assert payload["input_cost_per_token_ultrafast"] == _TIER_BACKEND_ENTRY["input_cost_per_token_ultrafast"]
        assert payload["output_cost_per_token_ultrafast"] == _TIER_BACKEND_ENTRY["output_cost_per_token_ultrafast"]
        assert payload["input_cost_per_token_balanced"] == _TIER_BACKEND_ENTRY["input_cost_per_token_balanced"]
        assert payload["input_cost_per_token"] == _CUSTOM_STANDARD_INPUT_RATE
        assert payload["output_cost_per_token"] == _CUSTOM_STANDARD_OUTPUT_RATE
    finally:
        _restore_model_cost_entries(model_cost_entries)
        litellm.get_model_info.cache_clear()


def test_register_deployment_in_model_cost_writes_both_key_families():
    """
    A deployment contributes its full model_info under its unique id and the
    cost-map subset under the shared backend key, and the shared key must not
    pick up the deployment's private metadata or its limits.
    """
    model_keys = {
        "both-families-id": copy.deepcopy(litellm.model_cost.get("both-families-id")),
        "hosted_vllm/both-families-backend": copy.deepcopy(litellm.model_cost.get("hosted_vllm/both-families-backend")),
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "both-families",
                    "litellm_params": {"model": "hosted_vllm/both-families-backend"},
                    "model_info": {
                        "id": "both-families-id",
                        "max_input_tokens": 999,
                        "supported_endpoints": ["/v1/chat/completions"],
                    },
                }
            ]
        )

        assert litellm.model_cost["both-families-id"]["max_input_tokens"] == 999
        shared = litellm.model_cost["hosted_vllm/both-families-backend"]
        assert shared["supported_endpoints"] == ["/v1/chat/completions"]
        assert shared.get("max_input_tokens") is None
        assert "id" not in shared
    finally:
        _restore_model_cost_entries(model_keys)


def test_router_registration_keeps_ultrafast_long_context_deployment_pricing() -> None:
    model_id: Final = "ultrafast-long-context-pricing-id"
    backend_key: Final = "openai/gpt-6-astra"
    rates: Final = {
        "input_cost_per_token_above_272k_tokens_ultrafast": 0.00012,
        "output_cost_per_token_above_272k_tokens_ultrafast": 0.00045,
        "cache_read_input_token_cost_above_272k_tokens_ultrafast": 1.2e-05,
        "cache_creation_input_token_cost_above_272k_tokens_ultrafast": 0.00015,
    }
    model_cost_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (model_id, backend_key, "gpt-6-astra")
    }
    try:
        Router(
            model_list=[
                {
                    "model_name": "ultrafast-long-context-pricing",
                    "litellm_params": {"model": backend_key, **rates},
                    "model_info": {"id": model_id},
                }
            ]
        )

        assert {key: litellm.model_cost[model_id][key] for key in rates} == rates
    finally:
        _restore_model_cost_entries(model_cost_entries)


def test_reload_keeps_custom_pricing_configured_on_litellm_params_for_a_db_model():
    """
    A deployment added at runtime, which is what /model/new does, configures its
    custom pricing on litellm_params rather than on model_info. A price data
    reload must not revert that to the catalog's pricing.
    """
    saved_catalog = litellm.model_cost
    fetched_catalog = copy.deepcopy(litellm.model_cost)
    try:
        router = Router(model_list=[])
        router.add_deployment(
            deployment=Deployment(
                model_name="db-priced",
                litellm_params=LiteLLM_Params(
                    model="openai/gpt-4o",
                    api_key="sk-fake",
                    input_cost_per_token=0.000123,
                    output_cost_per_token=0.000456,
                ),
                model_info=ModelInfo(id="db-priced-id"),
            )
        )

        assert litellm.model_cost["db-priced-id"]["input_cost_per_token"] == 0.000123

        _simulate_price_data_reload(
            copy.deepcopy(fetched_catalog),
        )

        assert litellm.model_cost["db-priced-id"]["input_cost_per_token"] == 0.000123
        assert litellm.model_cost["db-priced-id"]["output_cost_per_token"] == 0.000456
    finally:
        publish(saved_catalog)


def test_reload_keeps_custom_pricing_of_a_db_model_on_a_router_built_without_a_model_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A proxy whose config.yaml has no model_list builds its router without one and
    takes every deployment from the DB afterwards. A price data reload must restore
    that deployment's custom pricing exactly as it does for a config router.
    """
    fetched_catalog: Final = copy.deepcopy(litellm.model_cost)
    router: Final = Router()
    router.add_deployment(
        deployment=Deployment(
            model_name="db-only-priced",
            litellm_params=LiteLLM_Params(
                model="openai/gpt-4o",
                api_key="sk-fake",
                input_cost_per_token=0.000123,
                output_cost_per_token=0.000456,
            ),
            model_info=ModelInfo(id="db-only-priced-id"),
        )
    )
    assert litellm.model_cost["db-only-priced-id"]["input_cost_per_token"] == 0.000123

    _simulate_price_data_reload_with_provider_sets(monkeypatch, fetched_catalog)

    assert litellm.model_cost["db-only-priced-id"]["input_cost_per_token"] == 0.000123
    assert litellm.model_cost["db-only-priced-id"]["output_cost_per_token"] == 0.000456


def test_replay_live_router_model_cost_rebuilds_every_live_router():
    """
    A process can hold more than one Router, so the rebuild has to fan out across
    all of them rather than restoring whichever one happens to be reachable.
    """
    saved_model_cost = litellm.model_cost
    try:
        first = Router(
            model_list=[
                {
                    "model_name": "first",
                    "litellm_params": {"model": "hosted_vllm/first-backend"},
                    "model_info": {"id": "first-id", "max_input_tokens": 111},
                }
            ],
        )
        second = Router(
            model_list=[
                {
                    "model_name": "second",
                    "litellm_params": {"model": "hosted_vllm/second-backend"},
                    "model_info": {"id": "second-id", "max_input_tokens": 222},
                }
            ],
        )

        _simulate_price_data_reload({"gpt-4o": {"litellm_provider": "openai", "mode": "chat"}})

        assert litellm.model_cost["first-id"]["max_input_tokens"] == 111
        assert litellm.model_cost["second-id"]["max_input_tokens"] == 222
        assert first.model_list and second.model_list
    finally:
        publish(saved_model_cost)


def test_strategy_router_alias_pricing_never_enters_model_cost(monkeypatch):
    """
    A strategy-router alias is never the deployment actually called or billed,
    so custom pricing configured on it must not be registered under its
    model_id - an explicit zero there makes the budget check treat the alias
    as a genuinely free model while requests bill as a real deployment. The
    strip must also survive a price-data reload, which rebuilds entries by
    walking the live routers.
    """

    router = Router(
        model_list=[
            {
                "model_name": "smart-router",
                "litellm_params": {
                    "model": "auto_router/complexity_router/smart-router",
                    "complexity_router_default_model": "paid-model",
                    "input_cost_per_token": 0.0,
                    "output_cost_per_token": 0.0,
                    "complexity_router_config": {"tiers": {"simple": "paid-model"}},
                },
                "model_info": {"id": "strategy-alias-id", "max_input_tokens": 128000},
            },
            {
                "model_name": "paid-model",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-fake"},
                "model_info": {"id": "strategy-alias-paid-id"},
            },
        ],
    )

    def _assert_alias_unpriced():
        entry = litellm.model_cost.get("strategy-alias-id")
        assert entry is not None, "Alias metadata should still be registered"
        assert entry["max_input_tokens"] == 128000
        assert "input_cost_per_token" not in entry
        assert "output_cost_per_token" not in entry

    _assert_alias_unpriced()

    saved_model_cost = litellm.model_cost
    try:
        _simulate_price_data_reload(
            {"gpt-4o": {"litellm_provider": "openai", "mode": "chat"}},
        )
        _assert_alias_unpriced()
        assert router.model_list
    finally:
        publish(saved_model_cost)


# --- a config.yaml PTU deployment must not also bill per token ------------------

_PTU_MODEL_INFO = {
    "id": "ptu-alpha-eastus",
    "team_id": "team-alpha",
    "ptu_count": 100,
    "cost_per_ptu_per_hour": 0.02,
    "ptu_effective_from": "2026-01-01T00:00:00Z",
}


def _ptu_router(model_info=None, litellm_params=None, ptu_enabled=True):
    """A router built the way loading config.yaml builds one."""
    with patch.dict(os.environ, {"LITELLM_ENABLE_PTU_COST_ATTRIBUTION": "True" if ptu_enabled else ""}, clear=False):
        return Router(
            model_list=[
                {
                    "model_name": "gpt-4o-ptu",
                    "litellm_params": {
                        "model": "anthropic/claude-sonnet-4-5-20250929",
                        "api_key": "sk-not-used",
                        **(litellm_params or {}),
                    },
                    "model_info": dict(_PTU_MODEL_INFO if model_info is None else model_info),
                }
            ]
        )


@pytest.mark.parametrize(
    ("ptu_enabled", "response_headers", "expected_cost"),
    [
        (True, {}, 0.0),
        (True, {"x-ms-is-spilled-over": "true"}, 1000 * 5e-06),
        (False, {}, 1000 * 5e-06),
    ],
    ids=["reserved-capacity-covers-it", "spillover-bills-per-token", "attribution-off-bills-per-token"],
)
def test_a_timed_out_request_on_a_priced_ptu_deployment_bills_its_prompt_only_outside_its_reservation(
    monkeypatch, ptu_enabled, response_headers, expected_cost
):
    monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", "True" if ptu_enabled else "")
    router = _ptu_router(litellm_params={"input_cost_per_token": 5e-06}, ptu_enabled=ptu_enabled)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)

    cost = _estimated_input_cost(
        {
            "model": "gpt-4o-ptu",
            "call_type": "acompletion",
            "litellm_params": {"metadata": {"model_group": "gpt-4o-ptu"}},
        },
        1000,
        deployment_id=_PTU_MODEL_INFO["id"],
        base_model=None,
        response_headers=response_headers,
    )

    assert cost == pytest.approx(expected_cost)


@pytest.mark.parametrize(
    ("ptu_enabled", "expected_cost"),
    [(True, 0.0), (False, 1000 * 5e-06 + 100 * 1.5e-05)],
    ids=["reserved-capacity-covers-it", "attribution-off-bills-per-token"],
)
def test_a_config_ptu_deployment_bills_nothing_per_token(ptu_enabled, expected_cost):
    """Reserved capacity is already billed by the hour, so charging its traffic bills the
    same tokens twice. The deployment keeps the prices its operator wrote."""
    params = {"input_cost_per_token": 5e-06, "output_cost_per_token": 1.5e-05}
    with patch.dict(os.environ, {"LITELLM_ENABLE_PTU_COST_ATTRIBUTION": "True" if ptu_enabled else ""}, clear=False):
        router = _ptu_router(litellm_params=params, ptu_enabled=ptu_enabled)
        response = router.completion(
            model="gpt-4o-ptu",
            messages=[{"role": "user", "content": "ptu whole cost"}],
            metadata={"user_api_key_team_id": _PTU_MODEL_INFO["team_id"]},
            mock_response=litellm.ModelResponse(
                model="gpt-4o", usage=litellm.Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100)
            ),
        )

    assert response._hidden_params["response_cost"] == pytest.approx(expected_cost)
    assert router.model_list[0]["litellm_params"]["input_cost_per_token"] == 5e-06
    assert litellm.model_cost[router.model_list[0]["model_info"]["id"]]["input_cost_per_token"] == 5e-06


def test_a_ptu_deployment_leaves_its_backend_model_priced():
    """A sibling deployment on the same backend must keep billing normally."""
    backend = "anthropic/claude-sonnet-4-5-20250929"
    builtin = litellm.get_model_info(model=backend)["input_cost_per_token"]
    assert builtin > 0

    _ptu_router(litellm_params={"model": backend})

    assert litellm.get_model_info(model=backend)["input_cost_per_token"] == builtin


def test_the_registered_id_is_the_one_the_operator_declared():
    """The id keys cooldowns, budgets, and every spend row already written, so turning
    attribution on must not mint a new one."""
    params = {"input_cost_per_token": 5e-06}
    priced = _ptu_router(litellm_params=params, ptu_enabled=False).model_list[0]["model_info"]["id"]
    attributed = _ptu_router(litellm_params=params).model_list[0]["model_info"]["id"]

    assert priced == attributed == "ptu-alpha-eastus"


@pytest.mark.parametrize("dropped", ["team_id", "ptu_effective_from"], ids=["no team_id", "no ptu_effective_from"])
def test_an_incomplete_reservation_is_refused_rather_than_served(dropped):
    """POST /model/new answers 400 for exactly this config, so config.yaml must not quietly
    accept it. Serving it would bill per token while accruing no flat cost, which is the
    state the operator was trying to leave."""
    incomplete = {k: v for k, v in _PTU_MODEL_INFO.items() if k != dropped}

    with pytest.raises(ValueError, match="PTU configuration on model 'gpt") as raised:
        _ptu_router(model_info=incomplete, litellm_params={"input_cost_per_token": 5e-06})

    assert "gpt-4o-ptu" in str(raised.value)


@pytest.mark.parametrize(
    "dropped, expected",
    [
        ("team_id", "team_id or ptu_shares is required when PTU fields are set"),
        ("cost_per_ptu_per_hour", "ptu_count and cost_per_ptu_per_hour must be set together"),
    ],
    ids=["no team_id", "count without rate"],
)
def test_the_refusal_reason_is_the_one_the_model_endpoint_answers_with(dropped, expected):
    """One rule, stated once. If these drift, an operator gets contradictory guidance
    depending on which path they used."""
    incomplete = {k: v for k, v in _PTU_MODEL_INFO.items() if k != dropped}

    assert ptu_config_error(incomplete) == expected
    with pytest.raises(ValueError, match="PTU configuration on model 'gpt") as raised:
        _ptu_router(model_info=incomplete)

    assert expected in str(raised.value)


@pytest.mark.parametrize("dropped", ["team_id", "ptu_effective_from"], ids=["no team_id", "no ptu_effective_from"])
def test_an_incomplete_reservation_is_left_alone_while_the_feature_is_off(dropped):
    """Nothing accrues with the flag off, so refusing a deployment there would take a
    serving model away from an operator who never opted in."""
    incomplete = {k: v for k, v in _PTU_MODEL_INFO.items() if k != dropped}
    entry = _ptu_router(
        model_info=incomplete, litellm_params={"input_cost_per_token": 5e-06}, ptu_enabled=False
    ).model_list[0]

    assert entry["litellm_params"]["input_cost_per_token"] == 5e-06


@pytest.mark.parametrize("dropped", ["team_id", "ptu_effective_from"], ids=["no team_id", "no ptu_effective_from"])
def test_the_proxy_drops_the_deployment_rather_than_failing_to_boot(dropped):
    """The proxy builds its router with ignore_invalid_deployments, so one bad entry must
    cost that entry and not the whole config."""
    incomplete = {k: v for k, v in _PTU_MODEL_INFO.items() if k != dropped}
    with patch.dict(os.environ, {"LITELLM_ENABLE_PTU_COST_ATTRIBUTION": "True"}, clear=False):
        router = Router(
            model_list=[
                {
                    "model_name": "gpt-4o-ptu",
                    "litellm_params": {"model": "anthropic/claude-sonnet-4-5-20250929", "api_key": "sk-not-used"},
                    "model_info": dict(incomplete),
                },
                {
                    "model_name": "plain-sibling",
                    "litellm_params": {"model": "anthropic/claude-sonnet-4-5-20250929", "api_key": "sk-not-used"},
                },
            ],
            ignore_invalid_deployments=True,
        )

    assert [entry["model_name"] for entry in router.model_list] == ["plain-sibling"]


def test_a_complete_reservation_still_registers():
    """The refusal must be scoped to a broken reservation, not to PTU configuration."""
    entry = _ptu_router().model_list[0]

    assert entry["model_name"] == "gpt-4o-ptu"


def test_nested_custom_model_info_does_not_pollute_shared_backend():
    backend_model = "gpt-4o-search-preview"
    custom_id = "lit5471-search-custom"
    sibling_id = "lit5471-search-sibling"
    builtin_info = copy.deepcopy(litellm.get_model_info(model=backend_model))
    expected_nested = copy.deepcopy(builtin_info["search_context_cost_per_query"])
    model_keys = {
        backend_model: copy.deepcopy(litellm.model_cost.get(backend_model)),
        custom_id: copy.deepcopy(litellm.model_cost.get(custom_id)),
        sibling_id: copy.deepcopy(litellm.model_cost.get(sibling_id)),
    }
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "search-custom",
                    "litellm_params": {"model": backend_model, "api_key": "fake-key"},
                    "model_info": {
                        "id": custom_id,
                        "search_context_cost_per_query": {
                            "search_context_size_low": 0.123,
                        },
                    },
                },
                {
                    "model_name": "search-sibling",
                    "litellm_params": {"model": backend_model, "api_key": "fake-key"},
                    "model_info": {"id": sibling_id},
                },
            ],
        )

        custom_info = router.get_deployment_model_info(model_id=custom_id, model_name=backend_model)
        sibling_info = router.get_deployment_model_info(model_id=sibling_id, model_name=backend_model)

        assert custom_info is not None
        assert custom_info["search_context_cost_per_query"]["search_context_size_low"] == 0.123
        assert litellm.model_cost[backend_model]["search_context_cost_per_query"] == expected_nested
        assert sibling_info is not None
        assert sibling_info["search_context_cost_per_query"] == expected_nested
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_base_model_custom_info_does_not_pollute_cached_base_model():
    base_model = "azure/gpt-4o"
    deployment_id = "lit5471-base-model"
    base_model_info = copy.deepcopy(litellm.get_model_info(model=base_model))
    model_keys = {
        "azure/gpt-4o": copy.deepcopy(litellm.model_cost.get("azure/gpt-4o")),
        deployment_id: copy.deepcopy(litellm.model_cost.get(deployment_id)),
    }
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "azure-custom",
                    "litellm_params": {
                        "model": "gpt-4o",
                        "custom_llm_provider": "azure",
                        "api_key": "fake-key",
                    },
                    "model_info": {
                        "id": deployment_id,
                        "base_model": base_model,
                        "input_cost_per_token": 0.777,
                    },
                }
            ],
        )

        info = router.get_deployment_model_info(model_id=deployment_id, model_name=base_model)

        assert info is not None
        assert info["input_cost_per_token"] == 0.777
        assert litellm.get_model_info(model=base_model) == base_model_info
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_builtin_only_deployment_info_is_not_the_cached_object():
    backend_model = "gpt-4o-search-preview"
    deployment_id = "lit5471-builtin-only"
    litellm.get_model_info.cache_clear()
    model_keys = {deployment_id: copy.deepcopy(litellm.model_cost.get(deployment_id))}
    try:
        cached_info = litellm.get_model_info(model=backend_model)
        assert cached_info["search_context_cost_per_query"]

        info = Router(model_list=[]).get_deployment_model_info(model_id=deployment_id, model_name=backend_model)

        assert info is not None
        assert info["search_context_cost_per_query"] == cached_info["search_context_cost_per_query"]
        assert _nested_container_ids(info).isdisjoint(_nested_container_ids(cached_info))
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_custom_only_deployment_info_is_not_the_registry_entry():
    unknown_backend = "openai/lit5471-unknown-backend"
    deployment_id = "lit5471-custom-only"
    nested_pricing = {"search_context_size_low": 0.123}
    model_keys = {
        unknown_backend: copy.deepcopy(litellm.model_cost.get(unknown_backend)),
        deployment_id: copy.deepcopy(litellm.model_cost.get(deployment_id)),
    }
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "custom-only",
                    "litellm_params": {"model": unknown_backend, "api_key": "fake-key"},
                    "model_info": {"id": deployment_id, "search_context_cost_per_query": dict(nested_pricing)},
                }
            ],
        )
        registry_entry = litellm.model_cost[deployment_id]

        info = router.get_deployment_model_info(model_id=deployment_id, model_name=unknown_backend)

        assert info is not None
        assert info["search_context_cost_per_query"] == nested_pricing
        assert _nested_container_ids(info).isdisjoint(_nested_container_ids(registry_entry))
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


def test_router_model_info_deep_copies_nested_cached_metadata():
    model = "openai/gpt-4o-search-preview"
    litellm.get_model_info.cache_clear()
    try:
        cached_info = litellm.get_model_info(model=model)
        assert cached_info is not None
        expected_nested = copy.deepcopy(cached_info["search_context_cost_per_query"])
        assert expected_nested

        router = Router(model_list=[])
        merged_info = router.get_router_model_info(
            deployment={
                "model_name": "search",
                "litellm_params": {"model": "gpt-4o-search-preview"},
                "model_info": {"id": "lit5471-router-model-info"},
            },
            received_model_name="search",
        )

        assert merged_info["search_context_cost_per_query"] == expected_nested
        assert _nested_container_ids(merged_info).isdisjoint(_nested_container_ids(cached_info))
        assert litellm.get_model_info(model=model)["search_context_cost_per_query"] == expected_nested
    finally:
        litellm.get_model_info.cache_clear()


# --- a config.yaml reservation must carry an id its operator owns --------------------


def test_a_reservation_without_a_declared_id_is_refused():
    """Left underived the id is a hash of the resolved litellm_params, so rotating the
    credential mints a second identity and the catch-up bills the window again under it.
    The flat cost is keyed by that id and a written charge is never retracted, so the
    duplicate is permanent."""
    anonymous = {k: v for k, v in _PTU_MODEL_INFO.items() if k != "id"}

    with pytest.raises(ValueError, match=re.escape("model_info.id is required")):
        _ptu_router(model_info=anonymous)


def test_the_id_rule_does_not_reach_a_deployment_without_ptu_config():
    """An ordinary deployment keeps deriving its id, which is most of every config.yaml."""
    entry = _ptu_router(model_info={"team_id": "team-alpha"}).model_list[0]

    assert entry["model_info"]["id"]


def test_a_reservation_is_left_alone_while_the_feature_is_off():
    anonymous = {k: v for k, v in _PTU_MODEL_INFO.items() if k != "id"}
    entry = _ptu_router(model_info=anonymous, ptu_enabled=False).model_list[0]

    assert entry["model_info"]["id"]


def test_two_reservations_cannot_share_one_id():
    """Both would key the same sentinel row, so the second upsert overwrites the first and
    one reservation is billed at the other's rate."""
    with patch.dict(os.environ, {"LITELLM_ENABLE_PTU_COST_ATTRIBUTION": "True"}, clear=False):
        with pytest.raises(ValueError, match="declared on more than one deployment"):
            Router(
                model_list=[
                    {
                        "model_name": "azure-ptu",
                        "litellm_params": {"model": "azure/gpt-4o", "api_key": "k", "api_base": "https://e.azure.com"},
                        "model_info": dict(_PTU_MODEL_INFO),
                    },
                    {
                        "model_name": "azure-ptu-west",
                        "litellm_params": {"model": "azure/gpt-4o", "api_key": "k", "api_base": "https://w.azure.com"},
                        "model_info": dict(_PTU_MODEL_INFO),
                    },
                ]
            )


def test_two_reservations_with_distinct_ids_both_register():
    """The refusal must be scoped to a collision, not to a team running two regions."""
    with patch.dict(os.environ, {"LITELLM_ENABLE_PTU_COST_ATTRIBUTION": "True"}, clear=False):
        router = Router(
            model_list=[
                {
                    "model_name": "azure-ptu",
                    "litellm_params": {"model": "azure/gpt-4o", "api_key": "k", "api_base": "https://e.azure.com"},
                    "model_info": dict(_PTU_MODEL_INFO),
                },
                {
                    "model_name": "azure-ptu-west",
                    "litellm_params": {"model": "azure/gpt-4o", "api_key": "k", "api_base": "https://w.azure.com"},
                    "model_info": {**_PTU_MODEL_INFO, "id": "ptu-alpha-westus"},
                },
            ]
        )

    assert sorted(m["model_info"]["id"] for m in router.model_list) == ["ptu-alpha-eastus", "ptu-alpha-westus"]


@pytest.mark.parametrize("declared", ["dup-id", 12345], ids=["string id", "numeric id"])
def test_a_duplicate_id_is_caught_whatever_yaml_parsed_it_as(declared):
    """An unquoted id in config.yaml arrives as an int, and ModelInfo stores it as a string,
    so both deployments would still key one flat-cost row."""

    def entry(name, region):
        return {
            "model_name": name,
            "litellm_params": {"model": "azure/gpt-4o", "api_key": "k", "api_base": f"https://{region}.azure.com"},
            "model_info": {**_PTU_MODEL_INFO, "id": declared},
        }

    with patch.dict(os.environ, {"LITELLM_ENABLE_PTU_COST_ATTRIBUTION": "True"}, clear=False):
        with pytest.raises(ValueError, match="declared on more than one deployment"):
            Router(model_list=[entry("a", "eastus"), entry("b", "westus")])


def test_a_bare_yaml_date_bound_does_not_escape_the_id_rule():
    """`ptu_effective_to: 2027-01-01` unquoted loads as a date. While that failed to parse,
    the reservation was invisible to PTU entirely: no id rule, no zeroing, no flat cost."""
    import datetime as _dt

    windowed = {k: v for k, v in _PTU_MODEL_INFO.items() if k != "id"}

    with pytest.raises(ValueError, match=re.escape("model_info.id is required")):
        _ptu_router(model_info={**windowed, "ptu_effective_to": _dt.date(2027, 1, 1)})


def test_a_reservation_declaring_id_zero_registers():
    """0 is stable and unique, so reading it as absent refused a correct config."""
    entry = _ptu_router(model_info={**_PTU_MODEL_INFO, "id": 0}).model_list[0]

    assert entry["model_info"]["id"] == "0"


def test_a_falsy_id_is_still_scanned_for_collisions():
    """The duplicate scan skipped falsy ids, so a reservation on '0' could share its key with
    an ordinary deployment and the id index would keep only the last one registered."""
    with patch.dict(os.environ, {"LITELLM_ENABLE_PTU_COST_ATTRIBUTION": "True"}, clear=False):
        with pytest.raises(ValueError, match="declared on more than one deployment"):
            Router(
                model_list=[
                    {
                        "model_name": "azure-ptu",
                        "litellm_params": {"model": "azure/gpt-4o", "api_key": "k", "api_base": "https://e.azure.com"},
                        "model_info": {**_PTU_MODEL_INFO, "id": "0"},
                    },
                    {
                        "model_name": "plain-sibling",
                        "litellm_params": {"model": "azure/gpt-4o", "api_key": "k", "api_base": "https://w.azure.com"},
                        "model_info": {"id": 0},
                    },
                ]
            )


# --- a reservation declared while the feature is off says so ------------------------


def _ptu_warnings(caplog):
    return tuple(
        record.getMessage()
        for record in caplog.records
        if record.name == "LiteLLM Router" and record.levelno == logging.WARNING and "PTU" in record.getMessage()
    )


def test_a_reservation_declared_while_the_feature_is_off_is_warned_about(caplog):
    """The deployment serves and bills per token, so without this the operator believes they
    reserved capacity and sees no signal anywhere that nothing accrues."""
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        _ptu_router(ptu_enabled=False)

    warnings = _ptu_warnings(caplog)

    assert len(warnings) == 1
    assert "gpt-4o-ptu" in warnings[0]
    assert "LITELLM_ENABLE_PTU_COST_ATTRIBUTION" in warnings[0]


def test_a_reservation_is_not_warned_about_while_the_feature_is_on(caplog):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        _ptu_router()

    assert _ptu_warnings(caplog) == ()


def test_a_deployment_carrying_no_ptu_field_is_not_warned_about(caplog):
    """Most of every config.yaml, so warning here would fire on proxies that never asked."""
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        _ptu_router(model_info={"team_id": "team-alpha"}, ptu_enabled=False)

    assert _ptu_warnings(caplog) == ()


def test_a_half_written_reservation_is_warned_about(caplog):
    """A count with no rate is not a chargeable reservation, but the operator still meant to
    declare one, so what they wrote is what decides whether they hear about it."""
    half_written = {k: v for k, v in _PTU_MODEL_INFO.items() if k != "cost_per_ptu_per_hour"}

    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        _ptu_router(model_info=half_written, ptu_enabled=False)

    assert len(_ptu_warnings(caplog)) == 1


@pytest.mark.parametrize(
    "typo",
    [
        {"ptu_count": 0},
        {"ptu_count": 0, "cost_per_ptu_per_hour": 0, "ptu_effective_from": None},
    ],
    ids=["count out of range", "every value still a zero placeholder"],
)
def test_a_reservation_dropped_by_a_typo_is_warned_about(caplog, typo):
    """An out-of-range value fails ModelInfo before the flag is ever consulted, so the
    deployment stops serving on a proxy that never enabled PTU. The warning is what tells the
    operator which feature the entry that vanished belonged to.

    Built the way proxy_server builds it, since dropping rather than raising is what
    ``ignore_invalid_deployments`` does and config.yaml is loaded with it on.
    """
    with patch.dict(os.environ, {"LITELLM_ENABLE_PTU_COST_ATTRIBUTION": ""}, clear=False):
        with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
            router = Router(
                ignore_invalid_deployments=True,
                model_list=[
                    {
                        "model_name": "gpt-4o-ptu",
                        "litellm_params": {"model": "azure/gpt-4o", "api_key": "k", "api_base": "https://e.azure.com"},
                        "model_info": {**_PTU_MODEL_INFO, **typo},
                    }
                ],
            )

    assert router.model_list == []
    assert len(_ptu_warnings(caplog)) == 1


def test_a_db_backed_reservation_is_not_warned_about(caplog):
    """/model/new already answered the caller with a 400, so repeating it on every reload
    would report the operator's own rejected write back to them as a standing problem."""
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        _ptu_router(model_info={**_PTU_MODEL_INFO, "db_model": True}, ptu_enabled=False)

    assert _ptu_warnings(caplog) == ()


def test_every_declaring_deployment_is_named(caplog):
    """One line naming all of them, so a reload does not bury the config in repeats."""
    with patch.dict(os.environ, {"LITELLM_ENABLE_PTU_COST_ATTRIBUTION": ""}, clear=False):
        with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
            Router(
                model_list=[
                    {
                        "model_name": "azure-ptu-east",
                        "litellm_params": {"model": "azure/gpt-4o", "api_key": "k", "api_base": "https://e.azure.com"},
                        "model_info": dict(_PTU_MODEL_INFO),
                    },
                    {
                        "model_name": "azure-ptu-west",
                        "litellm_params": {"model": "azure/gpt-4o", "api_key": "k", "api_base": "https://w.azure.com"},
                        "model_info": {**_PTU_MODEL_INFO, "id": "ptu-alpha-westus"},
                    },
                    {
                        "model_name": "plain-gpt-4o",
                        "litellm_params": {"model": "azure/gpt-4o", "api_key": "k", "api_base": "https://p.azure.com"},
                        "model_info": {"id": "plain"},
                    },
                ]
            )

    warnings = _ptu_warnings(caplog)

    assert len(warnings) == 1
    assert "azure-ptu-east" in warnings[0]
    assert "azure-ptu-west" in warnings[0]
    assert "plain-gpt-4o" not in warnings[0]


def _simulate_price_data_reload_with_provider_sets(monkeypatch, fetched_catalog):
    """Like `_simulate_price_data_reload`, plus the provider model-set refresh the proxy's
    `_install` does before replaying, so bare names in the new catalog resolve."""
    monkeypatch.setattr(litellm, "model_cost", fetched_catalog)
    publish(litellm.model_cost)
    litellm.add_known_models(model_cost_map=fetched_catalog)
    reapply_runtime_model_cost_registrations()


def test_a_config_deployment_dropped_by_a_stale_cost_map_comes_back_on_reload(monkeypatch):
    """
    Booting on the bundled backup, a bare model that only the remote catalog knows
    cannot be provider-resolved, so the proxy router (ignore_invalid_deployments) drops
    it. Once a reload brings in a catalog that knows the model, the deployment must be
    served again with its access groups, and exactly once however many reloads follow.
    """
    backend = "lit-5766-only-in-remote-catalog"
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "new-model",
                    "litellm_params": {"model": backend, "api_key": "k"},
                    "model_info": {"id": "new-id", "access_groups": ["team-models"]},
                },
                {
                    "model_name": "control-model",
                    "litellm_params": {"model": "hosted_vllm/control-backend", "api_key": "k"},
                    "model_info": {"id": "control-id", "access_groups": ["team-models"]},
                },
            ],
            ignore_invalid_deployments=True,
        )
        assert router.get_model_names() == ["control-model"]
        assert router.get_model_access_groups(model_name="new-model") == {}

        fresh_catalog = {**litellm.model_cost, backend: {"litellm_provider": "openai", "mode": "chat"}}
        _simulate_price_data_reload_with_provider_sets(monkeypatch, fresh_catalog)
        _simulate_price_data_reload_with_provider_sets(monkeypatch, fresh_catalog)

        assert sorted(router.get_model_names()) == ["control-model", "new-model"]
        assert router.get_model_access_groups(model_name="new-model") == {"team-models": ["new-model"]}
        assert [d["model_info"]["id"] for d in router.model_list] == ["control-id", "new-id"]
        assert "new-id" in litellm.model_cost
    finally:
        litellm.open_ai_chat_completion_models.discard(backend)
        litellm.models_by_provider["openai"].discard(backend)


def test_a_config_deployment_dropped_for_a_permanent_reason_is_not_retried_on_reload(monkeypatch):
    """
    Only provider-resolution drops can be healed by a fresh catalog. A deployment that
    fails after its provider resolved (here a pass-through vertex entry with no project)
    has already touched router state, so replaying it on every reload would leak into
    `deployment_names` each time.
    """
    router = Router(
        model_list=[
            {
                "model_name": "vertex-passthrough",
                "litellm_params": {"model": "vertex_ai/gemini-2.5-flash", "use_in_pass_through": True},
                "model_info": {"id": "vertex-id"},
            },
            {
                "model_name": "control-model",
                "litellm_params": {"model": "hosted_vllm/control-backend", "api_key": "k"},
                "model_info": {"id": "control-id"},
            },
        ],
        ignore_invalid_deployments=True,
    )
    assert router.get_model_names() == ["control-model"]
    names_after_boot = list(router.deployment_names)

    _simulate_price_data_reload_with_provider_sets(monkeypatch, dict(litellm.model_cost))

    assert router.get_model_names() == ["control-model"]
    assert router.deployment_names == names_after_boot


def test_price_data_reload_refreshes_the_cached_model_group_and_deployment_info(monkeypatch):
    """
    Budget reservation reads pricing through the router's lru-cached group and
    deployment lookups. A reload swaps the catalog without touching model_list, so
    unless the replay clears those caches the next reservation prices against the
    old catalog until some unrelated model-list change happens to evict it.
    """
    router = Router(
        model_list=[
            {
                "model_name": "grp",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "k"},
                "model_info": {"id": "dep-a"},
            }
        ]
    )
    old_price = router.cached_model_group_info("grp").input_cost_per_token
    assert router.cached_deployment_model_info("dep-a", "openai/gpt-4o")["input_cost_per_token"] == old_price

    new_price = old_price * 10
    fresh_catalog = copy.deepcopy(litellm.model_cost)
    fresh_catalog["gpt-4o"]["input_cost_per_token"] = new_price
    _simulate_price_data_reload_with_provider_sets(monkeypatch, fresh_catalog)

    assert router.cached_model_group_info("grp").input_cost_per_token == new_price
    assert router.cached_deployment_model_info("dep-a", "openai/gpt-4o")["input_cost_per_token"] == new_price


def test_price_data_reload_keeps_geo_deployments_priced_while_requests_register_pricing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    catalog: Final = litellm.get_model_cost_map(url="")
    monkeypatch.setattr(litellm, "model_cost", dict(catalog))
    publish(litellm.model_cost)
    backends: Final = tuple(
        f"bedrock/au.anthropic.{model}"
        for model in ("claude-sonnet-5", "claude-opus-5", "claude-haiku-4-5-20251001-v1:0", "claude-sonnet-4-6")
    )
    canonical_prices: Final = MappingProxyType(
        {backend: catalog[backend.removeprefix("bedrock/")]["input_cost_per_token"] for backend in backends}
    )
    assert all(price > 0 for price in canonical_prices.values())
    router: Final = Router(
        model_list=[
            {
                "model_name": backend.rsplit(".", 1)[-1],
                "litellm_params": {"model": backend, "aws_region_name": "ap-southeast-2"},
                "model_info": {"id": f"lit-5853-dep-{index}"},
            }
            for index, backend in enumerate(backends)
        ]
    )
    stop: Final = threading.Event()
    writer_outcome: Final[queue.SimpleQueue[int | Exception]] = queue.SimpleQueue()

    def register_until_stopped() -> None:
        try:
            for i in itertools.count():
                if stop.is_set():
                    writer_outcome.put(i)
                    return
                litellm.register_model(
                    {
                        f"lit-5853-writer-{i}": {
                            "litellm_provider": "lit-5853-writer",
                            "mode": "chat",
                            "input_cost_per_token": 1e-07,
                            "output_cost_per_token": 4e-07,
                            "cache_read_input_token_cost": 1e-08,
                        }
                    },
                    persist_across_reloads=False,
                )
        except Exception as failure:
            writer_outcome.put(failure)

    writer: Final = threading.Thread(target=register_until_stopped, daemon=True)
    saved_switch_interval: Final = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    writer.start()
    try:
        for _ in range(10):
            _simulate_price_data_reload_with_provider_sets(monkeypatch, dict(catalog))
    finally:
        stop.set()
        writer.join()
        sys.setswitchinterval(saved_switch_interval)

    registrations_landed: Final = writer_outcome.get(timeout=5)
    try:
        assert isinstance(registrations_landed, int) and registrations_landed > 0, registrations_landed
        assert tuple(backend for backend in backends if backend in litellm.model_cost) == ()
        for backend in backends:
            assert litellm.get_model_info(backend)["input_cost_per_token"] == canonical_prices[backend]
        assert tuple(router.get_model_names()) == tuple(backend.rsplit(".", 1)[-1] for backend in backends)
    finally:
        publish(litellm.model_cost)


_COLLIDING_BUILTIN_KEY: Final = "baseten/zai-org/GLM-5.2"
_COLLIDING_SHARED_OPENAI_KEY: Final = "openai/zai-org/GLM-5.2"
_COLLIDING_MODEL_INFO: Final = {
    "input_cost_per_token": 0.00000096,
    "output_cost_per_token": 0.00000302,
    "cache_read_input_token_cost": 0.00000010,
    "mode": "chat",
}


def _colliding_id_deployment(model_id: str, custom_llm_provider: str) -> DeploymentTypedDict:
    litellm_params: Final = LiteLLMParamsTypedDict(
        model="zai-org/GLM-5.2",
        api_base="https://inference.baseten.co/v1",
        custom_llm_provider=custom_llm_provider,
    )
    model_info: Final[dict] = {"id": model_id, **_COLLIDING_MODEL_INFO}
    return DeploymentTypedDict(
        model_name="nvidia/zai-org/glm-5.2",
        litellm_params=litellm_params,
        model_info=model_info,
    )


@pytest.mark.parametrize("model_id", ("baseten/zai-org/glm-5.2",))
def test_deployment_id_colliding_with_another_providers_catalog_key_keeps_its_own_pricing(model_id: str) -> None:
    """A deployment id equal to another provider's catalog key must not merge
    into that row: the merge leaves litellm_provider=baseten on the entry, which
    _check_provider_match then rejects for the openai request, billing $0."""
    builtin_row_before: Final = copy.deepcopy(litellm.model_cost[_COLLIDING_BUILTIN_KEY])
    model_cost_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (model_id, _COLLIDING_BUILTIN_KEY, _COLLIDING_SHARED_OPENAI_KEY)
    }
    try:
        router: Final = Router(model_list=[_colliding_id_deployment(model_id, "openai")])

        response: Final = router.completion(
            model="nvidia/zai-org/glm-5.2",
            messages=[{"role": "user", "content": "colliding id pricing"}],
            mock_response=litellm.ModelResponse(
                model="zai-org/GLM-5.2",
                usage=litellm.Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
            ),
        )

        assert isinstance(response, litellm.ModelResponse)
        assert response._hidden_params["response_cost"] == pytest.approx(1000 * 0.00000096 + 500 * 0.00000302)
        assert litellm.model_cost[_COLLIDING_BUILTIN_KEY] == builtin_row_before
    finally:
        _restore_model_cost_entries(model_cost_entries)
        litellm.get_model_info.cache_clear()


def test_deployment_id_matching_its_own_providers_catalog_key_still_merges() -> None:
    """Same-provider collision keeps today's merge behavior: the deployment's
    custom prices land on the baseten row the openai-compatible baseten request
    matches against."""
    model_id: Final = "baseten/zai-org/glm-5.2"
    model_cost_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key)) for key in (model_id, _COLLIDING_BUILTIN_KEY)
    }
    try:
        router: Final = Router(model_list=[_colliding_id_deployment(model_id, "baseten")])

        response: Final = router.completion(
            model="nvidia/zai-org/glm-5.2",
            messages=[{"role": "user", "content": "same provider pricing"}],
            mock_response=litellm.ModelResponse(
                model="zai-org/GLM-5.2",
                usage=litellm.Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
            ),
        )

        assert isinstance(response, litellm.ModelResponse)
        assert response._hidden_params["response_cost"] == pytest.approx(1000 * 0.00000096 + 500 * 0.00000302)
    finally:
        _restore_model_cost_entries(model_cost_entries)
        litellm.get_model_info.cache_clear()


_CAPACITY_TEST_DEPLOYMENTS: Final = (
    (
        "bedrock",
        "bedrock/converse/anthropic.claude-router-capacity-test",
        "bedrock/us-east-1/anthropic.claude-router-capacity-test",
    ),
    (
        "bedrock_mantle",
        "bedrock_mantle/openai.router-capacity-test",
        "bedrock_mantle/us-east-1/openai.router-capacity-test",
    ),
    ("openai", "openai/router-capacity-test", "openai/us/router-capacity-test"),
)


def _capacity_test_metadata(provider: str, max_input_tokens: int) -> dict[str, object]:
    return {
        "litellm_provider": provider,
        "mode": "chat",
        "max_input_tokens": max_input_tokens,
        "max_output_tokens": 512,
        "max_tokens": 512,
        "input_cost_per_token": 0,
        "output_cost_per_token": 0,
    }


def _capacity_test_router(route: str, base: str, base_location: str | None, explicit_limit: int | None) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "capacity-test",
                "litellm_params": {
                    "model": route,
                    **({"base_model": base} if base_location == "litellm_params" else {}),
                },
                "model_info": {
                    "id": "capacity-test",
                    **({"base_model": base} if base_location == "model_info" else {}),
                    **({"max_input_tokens": explicit_limit} if explicit_limit is not None else {}),
                },
            }
        ],
        enable_pre_call_checks=True,
    )


def _deployments_allowed_for_2048_input_tokens(router: Router) -> int:
    try:
        return len(
            router._pre_call_checks(
                model="capacity-test",
                healthy_deployments=router.model_list,
                input="synthetic input",
                input_token_count=2048,
            )
        )
    except litellm.ContextWindowExceededError:
        return 0


def _effective_max_input_tokens(router: Router) -> object:
    return router.get_router_model_info(id="capacity-test", deployment=None, received_model_name="capacity-test")[
        "max_input_tokens"
    ]


@pytest.mark.parametrize(("provider", "route", "base"), _CAPACITY_TEST_DEPLOYMENTS)
@pytest.mark.parametrize("base_location", ("model_info", "litellm_params", None))
@pytest.mark.parametrize("explicit_limit", (None, 4096))
def test_router_capacity_widens_to_a_larger_base_model_window(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    route: str,
    base: str,
    base_location: str | None,
    explicit_limit: int | None,
) -> None:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            route: _capacity_test_metadata(provider, 1024),
            base: _capacity_test_metadata(provider, 8192),
        },
    )
    publish(litellm.model_cost)
    router: Final = _capacity_test_router(route, base, base_location, explicit_limit)
    expected: Final = explicit_limit if explicit_limit is not None else (1024 if base_location is None else 8192)
    assert _effective_max_input_tokens(router) == expected
    assert _deployments_allowed_for_2048_input_tokens(router) == (1 if expected >= 2048 else 0)
    publish(litellm.model_cost)


@pytest.mark.parametrize(("provider", "route", "base"), _CAPACITY_TEST_DEPLOYMENTS)
@pytest.mark.parametrize("base_location", ("model_info", "litellm_params"))
def test_router_capacity_never_narrows_to_a_smaller_base_model_window(
    monkeypatch: pytest.MonkeyPatch, provider: str, route: str, base: str, base_location: str
) -> None:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            route: _capacity_test_metadata(provider, 8192),
            base: _capacity_test_metadata(provider, 1024),
        },
    )
    publish(litellm.model_cost)
    router: Final = _capacity_test_router(route, base, base_location, None)
    assert _effective_max_input_tokens(router) == 8192
    assert _deployments_allowed_for_2048_input_tokens(router) == 1
    publish(litellm.model_cost)


@pytest.mark.parametrize(("provider", "route", "base"), _CAPACITY_TEST_DEPLOYMENTS)
def test_router_capacity_never_takes_a_window_from_base_model_when_the_route_is_unmapped(
    monkeypatch: pytest.MonkeyPatch, provider: str, route: str, base: str
) -> None:
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, base: _capacity_test_metadata(provider, 1024)})
    publish(litellm.model_cost)
    router: Final = _capacity_test_router(f"{route}-not-in-cost-map", base, "model_info", None)
    assert _deployments_allowed_for_2048_input_tokens(router) == 1
    publish(litellm.model_cost)


@pytest.mark.parametrize(("provider", "route", "base"), _CAPACITY_TEST_DEPLOYMENTS)
def test_router_capacity_never_takes_a_window_from_base_model_when_the_route_declares_none(
    monkeypatch: pytest.MonkeyPatch, provider: str, route: str, base: str
) -> None:
    route_without_window: Final = {
        key: value
        for key, value in _capacity_test_metadata(provider, 0).items()
        if key not in ("max_input_tokens", "max_tokens")
    }
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {**litellm.model_cost, route: route_without_window, base: _capacity_test_metadata(provider, 1024)},
    )
    publish(litellm.model_cost)
    router: Final = _capacity_test_router(route, base, "model_info", None)
    assert _effective_max_input_tokens(router) is None
    assert _deployments_allowed_for_2048_input_tokens(router) == 1
    publish(litellm.model_cost)


_SAME_MODEL_ROUTE: Final = "bedrock/converse/anthropic.claude-routercapacitytest-9-9"
_SAME_MODEL_GLOBAL_ROUTE: Final = "bedrock/converse/global.anthropic.claude-routercapacitytest-9-9"
_SAME_MODEL_QUALIFIED_ROUTE: Final = "bedrock/converse/anthropic.claude-routercapacitytest-9-9@first"


@pytest.mark.parametrize(
    ("route", "base_model", "expected"),
    (
        (_SAME_MODEL_ROUTE, "bedrock/us-east-1/anthropic.claude-routercapacitytest-9-9", 8192),
        (_SAME_MODEL_ROUTE, "us-east-1/anthropic.claude-routercapacitytest-9-9", 1024),
        (_SAME_MODEL_ROUTE, "anthropic.claude-routercapacitytest-9-9", 1024),
        (_SAME_MODEL_GLOBAL_ROUTE, "bedrock/us-east-1/anthropic.claude-routercapacitytest-9-9", 8192),
        (_SAME_MODEL_ROUTE, "bedrock/anthropic.claude-routercapacitytest-9-9@global:us-east-1", 8192),
        (_SAME_MODEL_GLOBAL_ROUTE, "bedrock/anthropic.claude-routercapacitytest-9-9@global:us-east-1", 8192),
        (_SAME_MODEL_QUALIFIED_ROUTE, "bedrock/us-east-1/anthropic.claude-routercapacitytest-9-9@first", 8192),
        (_SAME_MODEL_QUALIFIED_ROUTE, "bedrock/us-east-1/anthropic.claude-routercapacitytest-9-9@second", 1024),
        (_SAME_MODEL_ROUTE, "bedrock/us-east-1/anthropic.claude-routercapacitytest-*", 1024),
        (_SAME_MODEL_ROUTE, "bedrock/us-east-1/anthropic.claude-routercapacitystandin-9-9", 1024),
        (_SAME_MODEL_ROUTE, "bedrock/us-east-1/anthropic.claude-routercapacitytest-9-9-extended", 1024),
        (_SAME_MODEL_ROUTE, "bedrock/eu-west-1/anthropic.claude-routercapacitytest-9-9", 1024),
    ),
)
def test_router_capacity_widens_only_for_an_exact_base_model_entry_of_the_same_model(
    monkeypatch: pytest.MonkeyPatch, route: str, base_model: str, expected: int
) -> None:
    larger_window: Final = _capacity_test_metadata("bedrock", 8192)
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            _SAME_MODEL_ROUTE: _capacity_test_metadata("bedrock", 1024),
            _SAME_MODEL_GLOBAL_ROUTE: _capacity_test_metadata("bedrock", 1024),
            _SAME_MODEL_QUALIFIED_ROUTE: _capacity_test_metadata("bedrock", 1024),
            "bedrock/us-east-1/anthropic.claude-routercapacitytest-9-9@first": larger_window,
            "bedrock/us-east-1/anthropic.claude-routercapacitytest-9-9@second": larger_window,
            "bedrock/us-east-1/anthropic.claude-routercapacitytest-9-9": larger_window,
            "anthropic.claude-routercapacitytest-9-9": _capacity_test_metadata("bedrock", 1024),
            "bedrock/anthropic.claude-routercapacitytest-9-9": larger_window,
            "bedrock/anthropic.claude-routercapacitytest-9-9@global:us-east-1": larger_window,
            "bedrock/us-east-1/anthropic.claude-routercapacitytest-*": larger_window,
            "bedrock/us-east-1/anthropic.claude-routercapacitystandin-9-9": larger_window,
            "bedrock/us-east-1/anthropic.claude-routercapacitytest-9-9-extended": larger_window,
        },
    )
    publish(litellm.model_cost)
    router: Final = _capacity_test_router(route, base_model, "model_info", None)
    assert _effective_max_input_tokens(router) == expected
    assert _deployments_allowed_for_2048_input_tokens(router) == (1 if expected >= 2048 else 0)
    publish(litellm.model_cost)


def test_router_capacity_reads_a_model_info_base_model_before_a_litellm_params_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            **litellm.model_cost,
            _SAME_MODEL_ROUTE: _capacity_test_metadata("bedrock", 1024),
            "bedrock/us-east-1/anthropic.claude-routercapacitytest-9-9": _capacity_test_metadata("bedrock", 8192),
            "bedrock/us-east-1/anthropic.claude-routercapacitystandin-9-9": _capacity_test_metadata("bedrock", 8192),
        },
    )
    publish(litellm.model_cost)
    router: Final = Router(
        model_list=[
            {
                "model_name": "capacity-test",
                "litellm_params": {
                    "model": _SAME_MODEL_ROUTE,
                    "base_model": "bedrock/us-east-1/anthropic.claude-routercapacitytest-9-9",
                },
                "model_info": {
                    "id": "capacity-test",
                    "base_model": "bedrock/us-east-1/anthropic.claude-routercapacitystandin-9-9",
                },
            }
        ],
        enable_pre_call_checks=True,
    )
    assert _effective_max_input_tokens(router) == 1024
    assert _deployments_allowed_for_2048_input_tokens(router) == 0
    publish(litellm.model_cost)


def test_deployment_id_equal_to_another_providers_catalog_key_bills_its_own_prices_under_pricing_provider() -> None:
    """Resolving the id by name under the routing provider lands on the other provider's row and the
    provider check rejects it, billing $0. ``pricing_provider`` names the row's provider, so the
    deployment's own prices (merged into that row) bill."""
    model_cost_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (_COLLIDING_BUILTIN_KEY, _COLLIDING_SHARED_OPENAI_KEY)
    }
    try:
        router: Final = Router(
            model_list=[
                _pricing_provider_deployment(
                    _COLLIDING_BUILTIN_KEY,
                    {"input_cost_per_token": 0.00000096, "output_cost_per_token": 0.00000302},
                )
            ]
        )

        response: Final = _glm_completion(router)

        assert response._hidden_params["response_cost"] == pytest.approx(1000 * 0.00000096 + 500 * 0.00000302)
    finally:
        _restore_model_cost_entries(model_cost_entries)
        litellm.get_model_info.cache_clear()


def _pricing_provider_deployment(model_id: str, model_info: dict) -> DeploymentTypedDict:
    litellm_params: Final = LiteLLMParamsTypedDict(
        model="zai-org/GLM-5.2",
        api_base="https://inference.baseten.co/v1",
        custom_llm_provider="openai",
    )
    return DeploymentTypedDict(
        model_name="nvidia/zai-org/glm-5.2",
        litellm_params=litellm_params,
        model_info={"id": model_id, "pricing_provider": "baseten", **model_info},
    )


def _glm_completion(router: Router) -> litellm.ModelResponse:
    response: Final = router.completion(
        model="nvidia/zai-org/glm-5.2",
        messages=[{"role": "user", "content": "priced under another provider"}],
        mock_response=litellm.ModelResponse(
            model="zai-org/GLM-5.2",
            usage=litellm.Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
        ),
    )
    assert isinstance(response, litellm.ModelResponse)
    return response


def test_pricing_provider_without_custom_prices_bills_that_providers_catalog_rate() -> None:
    """An openai-compatible deployment pointed at another provider's host can name that provider for
    pricing: the request is priced from its catalog row, where the routing provider has none."""
    model_id: Final = "glm52-priced-as-baseten"
    catalog_row: Final = litellm.model_cost[_COLLIDING_BUILTIN_KEY]
    model_cost_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (model_id, _COLLIDING_BUILTIN_KEY, _COLLIDING_SHARED_OPENAI_KEY)
    }
    try:
        response: Final = _glm_completion(Router(model_list=[_pricing_provider_deployment(model_id, {})]))

        assert response._hidden_params["response_cost"] == pytest.approx(
            1000 * catalog_row["input_cost_per_token"] + 500 * catalog_row["output_cost_per_token"]
        )
    finally:
        _restore_model_cost_entries(model_cost_entries)
        litellm.get_model_info.cache_clear()


def test_pricing_provider_fills_unset_rates_from_that_providers_catalog_row() -> None:
    """Rates the deployment sets win, rates it leaves out come from the pricing provider's row for the
    backend model rather than defaulting to 0 because the routing provider has no row."""
    model_id: Final = "glm52-priced-as-baseten-custom"
    catalog_row: Final = copy.deepcopy(litellm.model_cost[_COLLIDING_BUILTIN_KEY])
    model_cost_entries: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (model_id, _COLLIDING_BUILTIN_KEY, _COLLIDING_SHARED_OPENAI_KEY)
    }
    rates: Final = {"input_cost_per_token": 0.00000096, "output_cost_per_token": 0.00000302}
    try:
        router: Final = Router(model_list=[_pricing_provider_deployment(model_id, rates)])

        registered: Final = litellm.model_cost[model_id]
        assert {key: registered[key] for key in rates} == rates
        assert registered["cache_read_input_token_cost"] == catalog_row["cache_read_input_token_cost"]
        assert _glm_completion(router)._hidden_params["response_cost"] == pytest.approx(
            1000 * 0.00000096 + 500 * 0.00000302
        )
        assert litellm.model_cost[_COLLIDING_BUILTIN_KEY] == catalog_row
    finally:
        _restore_model_cost_entries(model_cost_entries)
        litellm.get_model_info.cache_clear()


@pytest.mark.parametrize(
    "response",
    (
        httpx.Response(200, json={"models": [{"key": "org/model", "loaded_instances": []}]}),
        httpx.Response(200, json={"models": []}),
    ),
)
@pytest.mark.parametrize("input_limit", (None, 1000))
async def test_lm_studio_refresh_clears_active_limits_but_preserves_explicit_overrides(
    response: httpx.Response,
    input_limit: int | None,
    local_model_cost_map: None,
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "alias",
                "litellm_params": {"model": "lm_studio/org/model", "api_base": "https://backend.test/v1"},
                "model_info": {"id": "lm-deployment", "max_output_tokens": 123, "max_input_tokens": input_limit},
            }
        ]
    )
    responses: Final = iter(
        (
            httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "key": "org/model",
                            "loaded_instances": [{"id": "org/model", "config": {"context_length": 4096}}],
                        }
                    ]
                },
            ),
            response,
        )
    )
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: next(responses))) as client:
        handler.client = client
        await router.aapply(ChangeSet(refresh_model_info=True, refresh_client=handler))
        assert router.registry().group("alias", field="token_limits") == (input_limit or 4096, 123)
        router.cache.in_memory_cache.flush_cache()
        await router.aapply(ChangeSet(refresh_model_info=True, refresh_client=handler))
        assert router.registry().group("alias", field="token_limits") == (input_limit, 123)


@pytest.mark.parametrize(
    ("version", "malformed_card"),
    (
        ("v1", {"key": "org/model"}),
        ("v1", {"key": "org/model", "loaded_instances": [{"id": "org/model", "config": {}}]}),
        (
            "v1",
            {
                "key": "org/model",
                "loaded_instances": [{"id": "org/model", "config": {"context_length": "4096"}}],
            },
        ),
        ("v0", {"id": "org/model", "state": "loaded"}),
        ("v0", {"id": "org/model", "state": "loaded", "loaded_context_length": False}),
        ("v0", {"id": "org/model", "state": "loading"}),
    ),
)
async def test_lm_studio_malformed_metadata_preserves_limits_until_recovery(
    version: str, malformed_card: dict[str, object], local_model_cost_map: None
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "alias",
                "litellm_params": {"model": "lm_studio/org/model", "api_base": "https://backend.test/v1"},
                "model_info": {"id": "lm-deployment", "max_output_tokens": 123},
            }
        ]
    )

    def loaded(context: int) -> dict[str, object]:
        if version == "v0":
            return {"id": "org/model", "state": "loaded", "loaded_context_length": context}
        return {"key": "org/model", "loaded_instances": [{"id": "org/model", "config": {"context_length": context}}]}

    cards: Final = iter(([loaded(4096)], [malformed_card], [loaded(2048)], []))

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path != f"/api/{version}/models":
            return httpx.Response(404)
        return httpx.Response(200, json={"models" if version == "v1" else "data": next(cards)})

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        handler.client = client
        for expected in (4096, 4096, 2048, None):
            router.health().store.in_memory_cache.flush_cache()
            await router.aapply(ChangeSet(refresh_model_info=True, refresh_client=handler))
            assert router.registry().group("alias", field="token_limits") == (expected, 123)


async def test_lm_studio_discovery_reports_only_the_loaded_input_window(local_model_cost_map: None) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "alias",
                "litellm_params": {"model": "lm_studio/org/model", "api_base": "https://backend.test/v1"},
                "model_info": {"id": "lm-deployment"},
            }
        ]
    )
    loaded: Final = {
        "models": [{"key": "org/model", "loaded_instances": [{"id": "org/model", "config": {"context_length": 4096}}]}]
    }
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=loaded))
    ) as client:
        handler.client = client
        await router.aapply(ChangeSet(refresh_model_info=True, refresh_client=handler))
    shown: Final = router.get_router_model_info(id="lm-deployment", deployment=None, received_model_name="alias")
    assert (shown["max_input_tokens"], shown.get("max_output_tokens"), shown.get("max_tokens")) == (4096, None, None)
    assert router.registry().group("alias", field="token_limits") == (4096, None)
    assert router.model_list[0]["model_info"].get("max_input_tokens") is None
    assert litellm.model_cost.get("lm_studio/org/model", {}).get("max_input_tokens") is None


async def test_lm_studio_refresh_without_server_does_not_send_api_key(
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    monkeypatch.delenv("LM_STUDIO_API_BASE", raising=False)
    monkeypatch.setenv("LM_STUDIO_API_KEY", "local-only-key")
    router: Final = Router(
        model_list=[
            {
                "model_name": "alias",
                "litellm_params": {"model": "lm_studio/org/model"},
            }
        ]
    )
    responder: Final = Mock(side_effect=AssertionError("LM Studio credentials must not reach a default endpoint"))
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as client:
        handler.client = client
        await router.aapply(ChangeSet(refresh_model_info=True, refresh_client=handler))
        assert router.registry().group("alias", field="token_limits") == (None, None)
        assert responder.call_count == 0


def test_a_routers_cached_deployment_price_follows_a_scheduled_switch_of_its_backend_row() -> None:
    litellm.register_model(
        {
            "lit-scheduled-backend": {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 1.0,
                "output_cost_per_token": 1.0,
                "scheduled_pricing": [{"effective_at": "2026-12-01T00:00:00Z", "input_cost_per_token": 2.0}],
            }
        }
    )
    router = Router(
        model_list=[
            {
                "model_name": "scheduled-group",
                "litellm_params": {"model": "azure/lit-deployment", "api_key": "k", "api_base": "https://example.com"},
                "model_info": {"id": "lit-scheduled-id", "base_model": "lit-scheduled-backend"},
            }
        ]
    )

    def shown() -> tuple[object, object]:
        deployment = router.registry().deployment_model_info("lit-scheduled-id", "azure/lit-deployment", cached=True)
        group = router.registry().group("scheduled-group")
        assert deployment is not None and group is not None
        return deployment["input_cost_per_token"], group.input_cost_per_token

    switch = datetime(2026, 12, 1, tzinfo=timezone.utc)
    with time_machine.travel(switch - timedelta(hours=1), tick=False):
        before = shown()
    with time_machine.travel(switch, tick=False):
        after = shown()

    assert (before, after) == ((1.0, 1.0), (2.0, 2.0))


def test_an_earlier_timed_out_attempt_on_a_ptu_deployment_is_not_billed_from_the_final_attempts_spillover(monkeypatch):
    from litellm.proxy.utils import _billed_earlier_attempts

    monkeypatch.setenv("LITELLM_ENABLE_PTU_COST_ATTRIBUTION", "True")
    router = _ptu_router(litellm_params={"input_cost_per_token": 5e-06})
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    deployment_id = _PTU_MODEL_INFO["id"]

    attempts = _billed_earlier_attempts(
        model_call_details={
            "model": "gpt-4o-ptu",
            "call_type": "acompletion",
            "response_headers": {"x-ms-is-spilled-over": "true"},
        },
        litellm_params={
            "metadata": {
                "attempted_retries": 1,
                "previous_models": (
                    {"deployment_id": deployment_id, "exception_type": "Timeout", "attempted_retries": 0},
                    {"deployment_id": deployment_id, "exception_type": "Timeout", "attempted_retries": 1},
                ),
            }
        },
        estimated_usage=litellm.Usage(prompt_tokens=1000, completion_tokens=0, total_tokens=1000),
        base_model=None,
        deployment_id=deployment_id,
    )

    assert [attempt.attempted_retries for attempt in attempts] == [0]
    assert attempts[0].response_cost == 0.0


@pytest.mark.parametrize("price_source", ("litellm_params", "model_info"))
def test_a_price_removed_from_a_deployment_is_not_billed_after_the_update(price_source: str) -> None:
    from litellm.cost.entry import completion_cost
    from litellm.types.utils import ModelResponse, Usage

    model: Final = "openai/a-model-with-no-cost-map-row"
    deployment_id: Final = f"removed-price-deployment-{price_source}"

    def deployment(**prices: float) -> Deployment:
        return Deployment(
            model_name="removed-price",
            litellm_params=LiteLLM_Params(model=model, **(prices if price_source == "litellm_params" else {})),
            model_info=ModelInfo(id=deployment_id, **(prices if price_source == "model_info" else {})),
        )

    def billed() -> float:
        return completion_cost(
            model=model,
            completion_response=ModelResponse(
                model=model, usage=Usage(prompt_tokens=100, completion_tokens=3, total_tokens=103)
            ),
            custom_llm_provider="openai",
            custom_pricing=True,
            router_model_id=deployment_id,
        )

    router: Final = Router(model_list=[deployment(output_cost_per_token=0.02).to_json(exclude_none=True)])
    with_the_output_price: Final = billed()
    router.upsert_deployment(deployment(input_cost_per_token=0.01))

    assert with_the_output_price == pytest.approx(3 * 0.02)
    assert billed() == pytest.approx(100 * 0.01), "the removed output price is still billed"


@pytest.mark.parametrize(
    "own_limit, own_value, requested, sent",
    [
        ("max_output_tokens", lambda limit: limit // 4, lambda limit: limit // 2, lambda limit: limit // 2),
        ("max_output_tokens", lambda limit: limit * 2, lambda limit: limit + limit // 4, lambda limit: limit),
        ("max_input_tokens", lambda limit: limit, lambda limit: limit - 1, lambda limit: limit - 1),
    ],
    ids=["own-output-below-catalog", "own-output-above-catalog", "own-input-equal-to-catalog-output"],
)
def test_modify_params_keeps_the_catalog_clamp_for_a_mapped_deployment_with_its_own_limit(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    own_limit: str,
    own_value: Callable[[int], int],
    requested: Callable[[int], int],
    sent: Callable[[int], int],
) -> None:
    api_base: Final = "http://localhost:12363/v1"
    backend_model: Final = "openai/gpt-4.1-mini"
    catalog_max_output_tokens: Final = litellm.get_max_tokens(backend_model)
    assert catalog_max_output_tokens is not None
    route: Final = respx_mock.post(url__regex=rf"{api_base}/chat/completions.*").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-catalog-clamp",
                "object": "chat.completion",
                "created": 1712697600,
                "model": "gpt-4.1-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    monkeypatch.setattr(litellm, "modify_params", True)
    model_keys: Final = {
        key: copy.deepcopy(litellm.model_cost.get(key))
        for key in (backend_model, "gpt-4.1-mini", "mapped-own-limit-deployment")
    }
    try:
        router: Final = Router(
            model_list=[
                {
                    "model_name": "mapped-own-limit",
                    "litellm_params": {"model": backend_model, "api_base": api_base, "api_key": "fake-key"},
                    "model_info": {
                        "id": "mapped-own-limit-deployment",
                        own_limit: own_value(catalog_max_output_tokens),
                    },
                }
            ]
        )

        router.completion(
            model="mapped-own-limit",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=requested(catalog_max_output_tokens),
        )

        assert json.loads(route.calls[0].request.content)["max_tokens"] == sent(catalog_max_output_tokens)
    finally:
        _restore_model_cost_entries(model_keys)
        litellm.get_model_info.cache_clear()


_SHARED_BACKEND: Final = "openai/gpt-6-astra-law"
