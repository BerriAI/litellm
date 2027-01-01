"""Behavior pins for ``proxy_server.py`` model-info routes.

Pins (PR2):
    - GET /v2/model/info
    - GET /v1/model/info
    - GET /model/info
    - GET /model_group/info
"""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.litellm_core_utils.model_cost_table import changed_in_place, publish
from litellm.llms.bedrock.common_utils import bedrock_chat_uses_native_structured_output
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.proxy import proxy_server
from litellm.router_api import ChangeSet
from litellm.types.router import Deployment
from litellm.proxy._types import LiteLLM_ProxyModelTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.router_api import ChangeSet
from litellm.types.router import Deployment

from .conftest import normalize, route_entry_points_to_stubs  # type: ignore[import-not-found]


@pytest.mark.parametrize(
    ("backend_model", "base_model"),
    (
        ("azure/hosted-model", "fallback-model"),
        ("openai/org/fallback-model", None),
        ("openai/hosted-model", "fallback-model"),
        ("openai/fallback-model", "unknown-base-model"),
    ),
)
@pytest.mark.parametrize("advertised_limit", (None, 2048))
async def test_discovery_preserves_model_info_fallbacks(
    backend_model: str, base_model: str | None, advertised_limit: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "local",
                "litellm_params": {
                    "model": backend_model,
                    "api_base": "https://fallback.test/v1",
                    "api_key": "local-key",
                },
                "model_info": {"id": "fallback-deployment", "base_model": base_model, "max_output_tokens": 333},
            }
        ]
    )
    builtin: Final = {
        "litellm_provider": "openai",
        "mode": "chat",
        "max_input_tokens": 7000,
        "max_output_tokens": 2000,
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.002,
    }
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {
            "fallback-model": builtin,
            "openai/fallback-model": builtin,
            "fallback-deployment": {"litellm_provider": "openai", "mode": "chat"},
        },
    )
    publish(litellm.model_cost)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": backend_model.split("/", 1)[1],
                            "max_model_len": advertised_limit,
                        }
                    ]
                },
            )
        )
    ) as client:
        handler.client = client
        await router.arefresh_model_info(client=handler)
    deployment: Final = {
        **router.model_list[0],
        "model_info": {**router.model_list[0]["model_info"], "mode": None},
    }
    enriched_models: Final = (
        proxy_server._get_proxy_model_info(copy.deepcopy(deployment)),
        proxy_server._enrich_model_info_with_litellm_data(copy.deepcopy(deployment), llm_router=router),
    )
    expected_input: Final = (
        advertised_limit
        if advertised_limit is not None and backend_model.startswith("openai/")
        else builtin["max_input_tokens"]
    )
    for enriched in enriched_models:
        info: Final = enriched["model_info"]
        assert info.get("max_input_tokens") == expected_input
        assert info["max_output_tokens"] == 333
        assert info["input_cost_per_token"] == builtin["input_cost_per_token"]
        assert info["output_cost_per_token"] == builtin["output_cost_per_token"]
        assert info["mode"] is None
    publish(litellm.model_cost)


async def test_upstream_limits_reach_model_info_routes(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "local",
                "litellm_params": {
                    "model": "hosted_vllm/org/local-model",
                    "api_base": "https://backend.test/v1",
                    "api_key": "local-key",
                },
                "model_info": {"id": "local-deployment", "max_output_tokens": 512, "max_input_tokens": None},
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "org/local-model", "max_model_len": 4096}]})

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as upstream:
        handler.client = upstream
        litellm.in_memory_llm_clients_cache.set_cache("async_httpx_clientopenai", handler)
        await proxy_server.ProxyStartupEvent.refresh_model_info()
        with auth_as():
            for path in ("/v1/model/info", "/model/info"):
                response: Final = client.get(path)
                assert response.status_code == 200, response.text
                info: Final = response.json()["data"][0]["model_info"]
                assert (info["max_input_tokens"], info["max_output_tokens"]) == (4096, 512)
            group_response: Final = client.get("/model_group/info")
            assert group_response.status_code == 200, group_response.text
            assert group_response.json()["data"][0]["max_input_tokens"] == 4096
    publish(litellm.model_cost)


async def test_openrouter_catalog_limits_reach_every_model_info_route(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "named",
                "litellm_params": {"model": "openrouter/vendor/capped", "api_key": "openrouter-key"},
                "model_info": {"id": "named-deployment"},
            },
            {
                "model_name": "overridden",
                "litellm_params": {"model": "openrouter/vendor/capped", "api_key": "openrouter-key"},
                "model_info": {"id": "overridden-deployment", "max_output_tokens": 512},
            },
            {
                "model_name": "openrouter/*",
                "litellm_params": {"model": "openrouter/*", "api_key": "openrouter-key"},
                "model_info": {"id": "wildcard-deployment"},
            },
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    catalog: Final = {
        "data": [
            {"id": "vendor/capped", "context_length": 4096, "top_provider": {"max_completion_tokens": 1024}},
            {"id": "vendor/uncapped", "context_length": 8192, "top_provider": {"max_completion_tokens": None}},
        ]
    }
    expected: Final = {
        "named": (4096, 1024),
        "overridden": (4096, 512),
        "openrouter/vendor/capped": (4096, 1024),
        "openrouter/vendor/uncapped": (8192, None),
    }

    def limits_by_name(rows: list[dict[str, object]], name_key: str) -> dict[object, tuple[object, object]]:
        return {
            row[name_key]: (row.get("max_input_tokens"), row.get("max_output_tokens"))
            for row in rows
            if row[name_key] in expected
        }

    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=catalog))
    ) as upstream:
        handler.client = upstream
        litellm.in_memory_llm_clients_cache.set_cache("async_httpx_clientopenrouter", handler)
        await proxy_server.ProxyStartupEvent.refresh_model_info()
        with respx.mock(assert_all_called=False) as sync_upstream, auth_as():
            sync_upstream.get("https://openrouter.ai/api/v1/models/user").mock(
                return_value=httpx.Response(200, json=catalog)
            )
            for path in ("/v1/model/info", "/model/info"):
                info_response: Final = client.get(path)
                assert info_response.status_code == 200, info_response.text
                assert (
                    limits_by_name(
                        [
                            {"model_name": row["model_name"], **row["model_info"]}
                            for row in info_response.json()["data"]
                        ],
                        "model_name",
                    )
                    == expected
                )
            group_response: Final = client.get("/model_group/info")
            assert group_response.status_code == 200, group_response.text
            assert limits_by_name(group_response.json()["data"], "model_group") == expected
            models_response: Final = client.get("/v1/models")
            assert models_response.status_code == 200, models_response.text
            assert limits_by_name(models_response.json()["data"], "id") == expected
    changed_in_place()


@pytest.mark.parametrize("path", ("/v1/model/info", "/model/info"))
async def test_cached_upstream_metadata_follows_updated_field_selection(
    path: str,
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    deployment: Final = {
        "model_name": "local",
        "litellm_params": {"model": "openai/local-card", "api_base": "https://backend.test/v1", "api_key": "<API_KEY>"},
        "model_info": {"id": "local-card-id", "upstream_model_info_fields": ["description", "meta.hints"]},
    }
    router: Final = litellm.Router(model_list=[deployment])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    def displayed_fields() -> dict[str, object]:
        with auth_as():
            response: Final = client.get(path, params={"litellm_model_id": "local-card-id"})
        assert response.status_code == 200, response.text
        info: Final = response.json()["data"][0]["model_info"]
        assert (info["max_input_tokens"], info["max_output_tokens"]) == (4096, 4096)
        return {field: info[field] for field in ("description", "meta") if field in info}

    responder: Final = MagicMock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "local-card",
                        "context_length": 4096,
                        "description": "Upstream description",
                        "meta": {"hints": {"effort": "high", "samples": 0}},
                    }
                ]
            },
        )
    )
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as upstream:
        handler.client = upstream
        await router.arefresh_model_info(client=handler)
        assert displayed_fields() == {
            "description": "Upstream description",
            "meta": {"hints": {"effort": "high", "samples": 0}},
        }

        narrowed: Final = Deployment.model_validate(
            {**deployment, "model_info": {"id": "local-card-id", "upstream_model_info_fields": ["meta.hints.effort"]}}
        )
        router.apply(ChangeSet(upsert=[narrowed]))
        assert displayed_fields() == {"meta": {"hints": {"effort": "high"}}}

        cleared: Final = Deployment.model_validate({**deployment, "model_info": {"id": "local-card-id"}})
        router.apply(ChangeSet(upsert=[cleared]))
        assert displayed_fields() == {}

        responder.reset_mock()
        responder.return_value = httpx.Response(503)
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        responder.assert_called_once()
        assert displayed_fields() == {}


# ---------------------------------------------------------------------------
# GET /v2/model/info
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("local_model_cost_map")
async def test_selected_upstream_metadata_follows_deployment_and_refresh(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployments: Final = (
        (
            "selected",
            {
                "upstream_model_info_fields": [
                    "name",
                    "description",
                    "meta.hints.effort",
                    "meta.*",
                    "meta",
                    "access_groups",
                ]
            },
        ),
        (
            "configured",
            {
                "upstream_model_info_fields": ["description", "meta.hints.effort", "meta.hints.samples"],
                "description": "",
                "meta": {},
                "max_output_tokens": 512,
            },
        ),
        ("default", {}),
        ("samples", {"upstream_model_info_fields": ["meta.hints.samples"]}),
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/local-card",
                    "api_base": "https://backend.test/v1",
                    "api_key": "local-key",
                },
                "model_info": {"id": name, **configured},
            }
            for name, configured in deployments
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    initial: Final = httpx.Response(
        200,
        json={
            "data": [
                {
                    "id": "local-card",
                    "context_length": 4096,
                    "name": "Upstream name",
                    "description": "Upstream description",
                    "meta": {"hints": {"effort": "high", "samples": 0}, "internal": "do not publish"},
                    "access_groups": ["upstream-group"],
                }
            ]
        },
    )
    updated: Final = httpx.Response(
        200,
        json={
            "data": [
                {
                    "id": "local-card",
                    "context_length": 4096,
                    "name": 999,
                    "meta": {"hints": {"effort": "low"}},
                }
            ]
        },
    )
    expected: Final = {
        "selected": {
            "name": "Upstream name",
            "description": "Upstream description",
            "meta": {"hints": {"effort": "high"}},
        },
        "configured": {"description": "", "meta": {}},
        "default": {},
        "samples": {"meta": {"hints": {"samples": 0}}},
    }

    def displayed_info(
        path: str, deployment_id: str | None = None, *, check_limits: bool = True
    ) -> dict[str, dict[str, object]]:
        with auth_as():
            response: Final = client.get(path, params={"litellm_model_id": deployment_id} if deployment_id else None)
        assert response.status_code == 200, response.text
        rows: Final = response.json()["data"]
        for row in rows:
            info: Final = row["model_info"]
            if check_limits:
                assert info["max_input_tokens"] == 4096
                assert info["max_output_tokens"] == (512 if row["model_name"] == "configured" else 4096)
        return {
            row["model_name"]: {
                field: row["model_info"][field]
                for field in ("name", "description", "meta", "access_groups")
                if field in row["model_info"]
            }
            for row in rows
        }

    responder: Final = MagicMock(return_value=initial)
    handler: Final = AsyncHTTPHandler()
    await handler.client.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as upstream:
        handler.client = upstream
        await router.arefresh_model_info(client=handler)
        assert displayed_info("/v1/model/info") == expected
        assert displayed_info("/model/info", "selected") == {"selected": expected["selected"]}

        responder.return_value = httpx.Response(503)
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        assert displayed_info("/v1/model/info") == expected

        responder.return_value = updated
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        assert displayed_info("/v1/model/info") == {
            **expected,
            "selected": {"meta": {"hints": {"effort": "low"}}},
            "samples": {},
        }

        responder.return_value = httpx.Response(200, json={"data": [{"id": "other-card", "name": "Other model"}]})
        router.cache.in_memory_cache.flush_cache()
        await router.arefresh_model_info(client=handler)
        assert displayed_info("/v1/model/info", check_limits=False) == {**expected, "selected": {}, "samples": {}}


# ---------------------------------------------------------------------------
# GET /v2/model/info
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("team_model_added_later", [False, True], ids=["configured-together", "team-model-added-later"])
def test_a_team_model_leaves_another_groups_limits_on_its_backend_model_alone(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    team_model_added_later: bool,
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    backend: Final = {"model": "openai/gpt-6-astra-law", "api_key": "fake-key", "mock_response": "hi"}
    admin_model: Final = {"model_name": "admin-astra", "litellm_params": backend, "model_info": {"id": "admin-astra-id"}}
    team_model: Final = {
        "model_name": "team-astra",
        "litellm_params": backend,
        "model_info": {"id": "team-astra-id", "team_id": "team-a", "tpm": 1234, "rpm": 56},
    }
    router: Final = litellm.Router(model_list=[admin_model] if team_model_added_later else [admin_model, team_model])
    if team_model_added_later:
        router.apply(ChangeSet(upsert=[Deployment(**team_model)]))
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    def group_limits(model_group: str) -> tuple[object, object]:
        response: Final = client.get("/model_group/info", params={"model_group": model_group})
        assert response.status_code == 200, response.text
        group: Final = response.json()["data"][0]
        return group["tpm"], group["rpm"]

    team_group: Final = router.registry().group("team-astra")
    assert team_group is not None and (team_group.tpm, team_group.rpm) == (1234, 56)
    with auth_as():
        assert group_limits("admin-astra") == (None, None)
        chat: Final = client.post(
            "/v1/chat/completions", json={"model": "admin-astra", "messages": [{"role": "user", "content": "hi"}]}
        )
    assert chat.status_code == 200, chat.text
    assert {name for name in chat.headers if name.startswith("x-ratelimit-limit")} == set()
    publish(litellm.model_cost)


@pytest.fixture
def empty_router(monkeypatch):
    router = route_entry_points_to_stubs(MagicMock())
    router.model_list = []
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", [])
    yield router


@pytest.fixture
def null_router(monkeypatch):
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(proxy_server, "llm_model_list", None)
    yield


def test_v2_model_info_empty_router_happy_path(client, auth_as, empty_router):
    """Pins ``GET /v2/model/info`` (empty router branch returns deterministic shape)."""
    with auth_as():
        response = client.get("/v2/model/info")
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "data": [],
        "total_count": 0,
        "current_page": 1,
        "total_pages": 0,
        "size": 50,
    }


def test_v2_model_info_invalid_page_returns_422(client, auth_as, empty_router):
    """Pins ``GET /v2/model/info`` (error: invalid page parameter)."""
    with auth_as():
        response = client.get("/v2/model/info", params={"page": 0})
    assert response.status_code == 422
    assert "detail" in response.json()


@pytest.mark.parametrize("encoded", [False, True])
def test_deleted_model_params_stay_absent_after_reload_and_another_save(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    mock_prisma: MagicMock,
    encoded: bool,
) -> None:
    from litellm.proxy.management_endpoints.model_management_endpoints import update_db_model
    from litellm.types.proxy.management_endpoints.model_management_endpoints import PatchModelRequest
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo, updateDeployment, updateLiteLLMParams

    configured: Final = {
        "model": "openai/test-model", "api_key": "synthetic-runtime-secret",
        "use_litellm_proxy": True, "use_in_pass_through": True, "use_chat_completions_api": False,
        "litellm_image_enabled": True, "timeout": 30, "input_cost_per_token": 0.003,
        "team_id": "param-only-team", "temperature": 0, "metadata": {},
    }
    original: Final = Deployment(
        model_name="editor-model", litellm_params=LiteLLM_Params.model_validate(configured),
        model_info=ModelInfo(id="editor-model", team_id="owner-team", access_groups=["retained-group"]),
    )
    removals: Final = ("litellm_image_enabled", "use_litellm_proxy", "input_cost_per_token", "team_id")
    deleted: Final = update_db_model(
        db_model=original,
        updated_patch=PatchModelRequest(
            litellm_params=updateLiteLLMParams(max_retries=0), litellm_params_to_remove=removals,
            model_info=ModelInfo(id="editor-model", input_cost_per_token=0.003),
        ),
    )
    saved_params: Final = json.loads(deleted["litellm_params"])
    saved_info: Final = json.loads(deleted["model_info"])
    assert saved_params == {**{key: value for key, value in configured.items() if key not in removals}, "max_retries": 0}
    assert "input_cost_per_token" not in saved_info
    assert saved_info["team_id"] == "owner-team"
    assert saved_info["access_groups"] == ["retained-group"]
    reloaded: Final = Deployment.model_validate(
        {"model_name": original.model_name, "litellm_params": saved_params, "model_info": saved_info}
    )
    router: Final = litellm.Router(model_list=[{
        "model_name": "editor-model", "litellm_params": saved_params,
        "model_info": {"id": "editor-model", "db_model": True},
    }])
    stored_params: Final = {**saved_params, "api_key": "synthetic-stored-secret"}
    mock_prisma.db.litellm_proxymodeltable.find_unique.return_value = LiteLLM_ProxyModelTable(
        model_id="editor-model", model_name="editor-model",
        litellm_params=json.dumps(stored_params) if encoded else stored_params,
        model_info={"id": "editor-model"},
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "prisma_client", mock_prisma)

    with auth_as():
        normal: Final = client.get("/v2/model/info", params={"modelId": "editor-model"})
        editor: Final = client.get("/v2/model/info", params={"modelId": "editor-model", "use_stored_params": "true"})

    assert normal.status_code == editor.status_code == 200, editor.text
    normal_params: Final = normal.json()["data"][0]["litellm_params"]
    assert "use_litellm_proxy" in normal_params
    assert editor.json()["data"][0]["litellm_params"] == {
        key: value for key, value in normal_params.items() if key in saved_params
    }
    assert editor.json()["data"][0]["litellm_params"]["use_chat_completions_api"] is False
    assert "synthetic-runtime-secret" not in editor.text
    assert "synthetic-stored-secret" not in editor.text
    assert "use_litellm_proxy" in router.model_list[0]["litellm_params"]

    saved_again: Final = update_db_model(
        db_model=reloaded, updated_patch=updateDeployment(litellm_params=updateLiteLLMParams(rpm=10, timeout=None))
    )
    persisted: Final = json.loads(saved_again["litellm_params"])
    assert persisted == {**saved_params, "rpm": 10}


def test_v2_model_info_in_openapi_schema():
    """``GET /v2/model/info`` is published in the proxy OpenAPI/Swagger spec."""
    from litellm.proxy.proxy_server import get_openapi_schema

    schema = get_openapi_schema()
    assert "/v2/model/info" in schema["paths"]
    assert "get" in schema["paths"]["/v2/model/info"]


# ---------------------------------------------------------------------------
# GET /v1/model/info, GET /model/info
# ---------------------------------------------------------------------------


@pytest.fixture
def configured_router(monkeypatch):
    deployment = MagicMock()
    deployment.model_dump = MagicMock(
        return_value={
            "model_name": "gpt-4",
            "litellm_params": {"model": "gpt-4"},
            "model_info": {"id": "abc", "db_model": False},
        }
    )
    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment = MagicMock(return_value=deployment)
    router.get_model_names = MagicMock(return_value=["gpt-4"])
    router.get_model_access_groups = MagicMock(return_value={})
    router.get_model_list = MagicMock(return_value=[])
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", [{"model_name": "gpt-4"}])
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "_get_proxy_model_info", lambda model, caller_aliases: model)
    yield router


@pytest.mark.parametrize("path", ["/v1/model/info", "/model/info"])
def test_a_proxy_started_on_one_model_lists_the_cost_map_prices_its_calls_bill(client, auth_as, monkeypatch, path):
    monkeypatch.setattr(proxy_server, "user_model", "gpt-4o-mini")

    with auth_as():
        response = client.get(path)

    assert response.status_code == 200, response.text
    row = response.json()["data"]
    pricing = row["runtime_pricing"]
    assert pricing["billed_from"] == "cost_map"
    assert pricing["cost_map_key"] == "gpt-4o-mini"
    assert {price["source"] for price in pricing["prices"]} == {"cost_map"}
    assert {price["field"]: price["value"] for price in pricing["prices"]}["input_cost_per_token"] == (
        row["model_info"]["input_cost_per_token"]
    )


@pytest.mark.parametrize("path", ["/v1/model/info", "/model/info"])
def test_v1_model_info_specific_id_happy(client, auth_as, configured_router, path):
    """Pins ``GET /v1/model/info`` and ``GET /model/info`` (happy: specific id).

    Includes ``litellm_model_id`` so the early-return branch produces a
    deterministic ``{"data": [<one deployment>]}`` body without touching
    the full model-info enrichment pipeline.
    """
    with auth_as():
        response = client.get(path, params={"litellm_model_id": "abc"})
    assert response.status_code == 200
    body = normalize(response.json())
    assert body == {
        "data": [
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4"},
                "model_info": {"id": "<VOLATILE>", "db_model": False},
            }
        ]
    }


@pytest.mark.parametrize("path", ["/v1/model/info", "/model/info"])
def test_v1_model_info_no_model_list_error(client, auth_as, null_router, path):
    """Pins ``GET /v1/model/info`` and ``GET /model/info`` (error: no model list)."""
    with auth_as():
        response = client.get(path)
    assert response.status_code == 500
    assert "LLM Model List not loaded" in response.text


def test_get_proxy_model_info_surfaces_supports_parallel_function_calling(local_model_cost_map):
    """``GET /v1/model/info`` enriches each deployment through ``_get_proxy_model_info``; a registry
    entry declaring parallel function calling must land in ``model_info`` instead of null."""
    enriched = proxy_server._get_proxy_model_info(
        model={
            "model_name": "glm-5.3-flash",
            "litellm_params": {"model": "together_ai/zai-org/GLM-5.3-Flash"},
            "model_info": {"id": "glm-deployment", "db_model": False},
        }
    )
    assert enriched["model_info"]["supports_parallel_function_calling"] is True


@pytest.mark.parametrize("limits", [(100, 25), ("100", "25")], ids=["numbers", "numeric-strings"])
def test_model_info_derives_max_tokens_from_an_unmapped_deployments_own_limits(
    monkeypatch: pytest.MonkeyPatch, limits: tuple[object, object]
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    max_input_tokens, max_output_tokens = limits
    deployment: Final = {
        "model_name": "unmapped-limits",
        "litellm_params": {"model": "hosted_vllm/unmapped-limits-model", "api_base": "https://vllm.test/v1"},
        "model_info": {
            "id": "unmapped-limits-id",
            "max_input_tokens": max_input_tokens,
            "max_output_tokens": max_output_tokens,
        },
    }
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=[deployment]))

    enriched: Final = proxy_server._get_proxy_model_info(model=deployment)["model_info"]

    assert enriched["max_tokens"] == 25 and isinstance(enriched["max_tokens"], int)
    publish(litellm.model_cost)


@pytest.mark.parametrize("own_limit", ["max_output_tokens", "max_input_tokens"])
def test_model_info_never_shows_an_own_limit_as_max_tokens_where_the_catalog_sets_that_limit(
    monkeypatch: pytest.MonkeyPatch, own_limit: str
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    catalog_key: Final = "acme-namesake-routing-test-model"
    litellm.register_model(
        {
            catalog_key: {
                "litellm_provider": "openai",
                "max_input_tokens": 128000,
                "max_output_tokens": 16384,
                "mode": "chat",
            }
        }
    )
    deployment: Final = {
        "model_name": "namesake-own-limit",
        "litellm_params": {"model": f"hosted_vllm/{catalog_key}", "api_base": "https://vllm.test/v1"},
        "model_info": {"id": "namesake-own-limit-id", own_limit: 30},
    }
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=[deployment]))

    enriched: Final = proxy_server._get_proxy_model_info(model=deployment)["model_info"]

    assert enriched["max_tokens"] in (None, 16384)
    publish(litellm.model_cost)


@pytest.mark.parametrize("own_output_limit", [0, -5], ids=["zero", "negative"])
def test_model_info_never_derives_max_tokens_from_an_own_output_limit_the_clamp_ignores(
    monkeypatch: pytest.MonkeyPatch, own_output_limit: int
) -> None:
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    deployment: Final = {
        "model_name": "ignored-own-limit",
        "litellm_params": {"model": "hosted_vllm/ignored-own-limit-model", "api_base": "https://vllm.test/v1"},
        "model_info": {"id": "ignored-own-limit-id", "max_output_tokens": own_output_limit, "max_input_tokens": 8192},
    }
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=[deployment]))

    enriched: Final = proxy_server._get_proxy_model_info(model=deployment)["model_info"]

    assert enriched.get("max_tokens") is None
    publish(litellm.model_cost)


def _enriched_model_info(monkeypatch, litellm_params: dict, model_info: dict) -> dict:
    monkeypatch.setattr(proxy_server, "llm_router", None)
    enriched: Final = proxy_server._get_proxy_model_info(
        model={"model_name": "gpt-5.6", "litellm_params": litellm_params, "model_info": model_info}
    )
    return enriched["model_info"]


def test_get_proxy_model_info_reports_no_pricing_overrides_for_a_cost_map_priced_deployment(
    monkeypatch, local_model_cost_map
):
    """LIT-8064. A deployment with no price of its own follows the cost map, and ``/model/info``
    says so with an empty ``pricing_overrides``."""
    info = _enriched_model_info(monkeypatch, {"model": "openai/gpt-5.6"}, {"id": "dep-synced", "db_model": True})
    assert info["pricing_overrides"] == ()
    assert info["input_cost_per_token"] == litellm.model_cost["gpt-5.6"]["input_cost_per_token"]


def test_get_proxy_model_info_shows_litellm_params_pricing_and_names_it_as_an_override(
    monkeypatch, local_model_cost_map
):
    """A price on ``litellm_params`` is what the deployment bills at, so the model page shows that
    value rather than the cost map's and lists the field under ``pricing_overrides``."""
    info = _enriched_model_info(
        monkeypatch,
        {"model": "openai/gpt-5.6", "input_cost_per_token_batches": 1e-09},
        {"id": "dep-batches", "db_model": True},
    )
    assert info["pricing_overrides"] == ("input_cost_per_token_batches",)
    assert info["input_cost_per_token_batches"] == 1e-09
    assert info["input_cost_per_token"] == litellm.model_cost["gpt-5.6"]["input_cost_per_token"]


def test_get_proxy_model_info_names_config_model_info_pricing_as_an_override(monkeypatch, local_model_cost_map):
    """Pricing declared under ``model_info`` in config.yaml overrides the cost map too."""
    info = _enriched_model_info(
        monkeypatch,
        {"model": "openai/gpt-5.6"},
        {"id": "dep-config", "db_model": False, "output_cost_per_token": 7e-06},
    )
    assert info["pricing_overrides"] == ("output_cost_per_token",)
    assert info["output_cost_per_token"] == 7e-06


def test_v2_model_info_reports_pricing_overrides_to_the_admin_ui(client, auth_as, monkeypatch, local_model_cost_map):
    """LIT-8064. The Admin UI model page reads ``GET /v2/model/info``, so the override report
    has to ride that route too, not only ``/model/info``."""
    model_list: Final = [
        {
            "model_name": "gpt-5.6",
            "litellm_params": {"model": "openai/gpt-5.6", "input_cost_per_token": 3e-06},
            "model_info": {"id": "dep-typed", "db_model": True},
        },
        {
            "model_name": "gpt-5.6",
            "litellm_params": {"model": "openai/gpt-5.6"},
            "model_info": {"id": "dep-synced", "db_model": True},
        },
    ]
    router: Final = route_entry_points_to_stubs(MagicMock())
    router.model_list = model_list
    router.get_discovered_model_info = MagicMock(return_value={})
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server.proxy_config, "get_config", AsyncMock(return_value={}))
    monkeypatch.setattr(
        proxy_server,
        "_apply_search_filter_to_models",
        AsyncMock(side_effect=lambda all_models, **kw: (all_models, len(all_models))),
    )
    import litellm.proxy.agent_endpoints.model_list_helpers as mlh

    monkeypatch.setattr(mlh, "append_agents_to_model_info", AsyncMock(side_effect=lambda models, **kw: models))

    with auth_as():
        response = client.get("/v2/model/info")

    assert response.status_code == 200, response.text
    by_id: Final = {m["model_info"]["id"]: m["model_info"] for m in response.json()["data"]}
    assert by_id["dep-typed"]["pricing_overrides"] == ["input_cost_per_token"]
    assert by_id["dep-typed"]["input_cost_per_token"] == 3e-06
    assert by_id["dep-synced"]["pricing_overrides"] == []
    assert by_id["dep-synced"]["input_cost_per_token"] == litellm.model_cost["gpt-5.6"]["input_cost_per_token"]


def test_model_info_reports_null_cost_for_unpriced_deployment_and_zero_for_declared_zero():
    """A deployment configured with no cost fields must not surface the 0 that ``get_model_info``
    defaults to, since the zero-cost budget bypass only honours a declared zero. The declared zero
    and a catalog price still come through."""
    import litellm

    router = litellm.Router(
        model_list=[
            {
                "model_name": "vllm-unpriced",
                "litellm_params": {"model": "openai/vllm-unpriced", "api_key": "x", "api_base": "http://vllm"},
            },
            {
                "model_name": "vllm-free",
                "litellm_params": {
                    "model": "openai/vllm-free",
                    "api_key": "x",
                    "api_base": "http://vllm",
                    "input_cost_per_token": 0,
                    "output_cost_per_token": 0,
                },
            },
            {"model_name": "gpt-priced", "litellm_params": {"model": "gpt-4o", "api_key": "x"}},
        ]
    )

    def enriched_cost(model_name: str) -> tuple:
        deployment = router.get_model_list(model_name=model_name)[0]
        info = proxy_server._enrich_model_info_with_litellm_data(
            {**deployment, "model_info": dict(deployment["model_info"])}
        )["model_info"]
        return info.get("input_cost_per_token"), info.get("output_cost_per_token")

    assert enriched_cost("vllm-unpriced") == (None, None)
    assert enriched_cost("vllm-free") == (0, 0)
    input_cost, output_cost = enriched_cost("gpt-priced")
    assert input_cost > 0 and output_cost > 0


@pytest.mark.parametrize(
    ("deployment_model_info", "native"),
    [
        ({}, True),
        ({"supports_bedrock_native_structured_output": False}, False),
        ({"supports_native_structured_output": True, "supports_bedrock_native_structured_output": False}, True),
    ],
    ids=["native-by-default", "bedrock-opt-out", "explicit-generic-flag"],
)
def test_model_info_reports_a_deployment_bedrock_native_output_opt_out(
    local_model_cost_map: None, deployment_model_info: dict[str, object], native: bool
) -> None:
    info: Final = proxy_server._enrich_model_info_with_litellm_data(
        {
            "model_name": "sonnet",
            "litellm_params": {"model": "bedrock/us.anthropic.claude-sonnet-5"},
            "model_info": {"id": "sonnet-deployment", **deployment_model_info},
        }
    )["model_info"]

    assert info["supports_native_structured_output"] is native


@pytest.mark.parametrize(
    "by_default_key",
    ["supports_bedrock_native_structured_output_by_default", "bedrock_supports_native_structured_output_by_default_v2"],
    ids=["legacy-key", "v2-key"],
)
@pytest.mark.parametrize(
    ("model", "by_default"),
    [
        ("bedrock/us.anthropic.claude-opus-4-7", True),
        ("bedrock/us.anthropic.claude-sonnet-5", False),
        ("bedrock/us.anthropic.claude-opus-4-1-20250805-v1:0", True),
    ],
    ids=[
        "set-on-a-model-the-cost-map-leaves-on-the-json-tool",
        "unset-on-a-model-the-cost-map-makes-native",
        "set-on-a-model-the-cost-map-gives-no-default",
    ],
)
def test_model_info_ignores_a_deployment_by_default_key_the_router_reads_only_from_the_cost_map(
    local_model_cost_map: None, model: str, by_default: bool, by_default_key: str
) -> None:
    def reported_native(deployment_model_info: dict[str, object]) -> object:
        return proxy_server._enrich_model_info_with_litellm_data(
            {
                "model_name": "claude",
                "litellm_params": {"model": model},
                "model_info": {"id": "claude-deployment", **deployment_model_info},
            }
        )["model_info"]["supports_native_structured_output"]

    assert reported_native({by_default_key: by_default}) is reported_native({})


@pytest.mark.parametrize(
    "model",
    ["bedrock/us.anthropic.claude-sonnet-5", "bedrock/us-gov-west-1/anthropic.claude-opus-5"],
    ids=["native-by-default", "json-tool-by-default"],
)
@pytest.mark.parametrize("deprecated_flag", [True, False], ids=["deprecated-opt-in", "deprecated-opt-out"])
def test_model_info_reports_the_output_path_chat_takes_for_a_deprecated_deployment_flag(
    local_model_cost_map: None, model: str, deprecated_flag: bool
) -> None:
    deployment_model_info: Final = {"supports_bedrock_native_structured_output": deprecated_flag}
    info: Final = proxy_server._enrich_model_info_with_litellm_data(
        {
            "model_name": "claude",
            "litellm_params": {"model": model},
            "model_info": {"id": "claude-deployment", **deployment_model_info},
        }
    )["model_info"]

    assert info["supports_native_structured_output"] is bedrock_chat_uses_native_structured_output(
        model, "bedrock", deployment_model_info
    )


def test_model_info_id_lookup_reports_the_same_cost_as_the_list(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``GET /model/info?litellm_model_id=`` must agree with the ``GET /model/info`` list, so an
    unpriced deployment cannot read as null in the list and as free on the id lookup."""
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    declared: Final = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}
    free: Final = {"input_cost_per_token": 0, "output_cost_per_token": 0}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": f"openai/{name}", "api_key": "x", "api_base": "http://vllm", **costs},
                "model_info": {"id": f"{name}-id"},
            }
            for name, costs in (("vllm-unpriced", {}), ("vllm-free", free), ("vllm-priced", declared))
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    def costs_of(response: httpx.Response) -> dict[str, tuple[object, object]]:
        assert response.status_code == 200, response.text
        return {
            row["model_info"]["id"]: (
                row["model_info"].get("input_cost_per_token"),
                row["model_info"].get("output_cost_per_token"),
            )
            for row in response.json()["data"]
        }

    with auth_as():
        listed: Final = costs_of(client.get("/model/info"))
        by_id: Final = {
            model_id: costs_of(client.get("/model/info", params={"litellm_model_id": model_id}))[model_id]
            for model_id in listed
        }

    assert listed == {
        "vllm-unpriced-id": (None, None),
        "vllm-free-id": (0, 0),
        "vllm-priced-id": (declared["input_cost_per_token"], declared["output_cost_per_token"]),
    }
    assert by_id == listed
    publish(litellm.model_cost)


def _discoverable_models(monkeypatch: pytest.MonkeyPatch, models: Mapping[str, list[str]]) -> None:
    for provider, provider_models in models.items():
        monkeypatch.setitem(litellm.models_by_provider, provider, provider_models)


async def test_v1_model_info_star_wildcard_filter_keeps_provider_expansion(monkeypatch):
    from litellm.proxy._types import SpecialModelNames, UserAPIKeyAuth
    from litellm.proxy.auth import model_checks

    def fake_get_provider_models(provider, litellm_params=None):
        if provider == "openai":
            return ["gpt-4o"]
        return []

    deployment = {
        "model_name": "*",
        "litellm_params": {"model": "openai/*", "api_key": "sk-star"},
    }
    router = litellm.Router(model_list=[deployment])
    monkeypatch.setattr(model_checks, "get_provider_models", fake_get_provider_models)

    expanded_deployments = proxy_server.expand_wildcard_deployments_for_model_info(router.get_model_list(), router)
    allowed_model_names = await proxy_server._get_v1_model_info_allowed_model_names_with_access_groups(
        user_api_key_dict=UserAPIKeyAuth(
            api_key="sk-test",
            models=[SpecialModelNames.all_proxy_models.value],
        ),
        llm_router=router,
        prisma_client=None,
        user_api_key_cache=None,
        proxy_logging_obj=None,
    )

    result = proxy_server._filter_v1_model_info_deployments(
        all_models=expanded_deployments,
        allowed_model_names=allowed_model_names,
    )

    assert [(model["model_name"], model["litellm_params"]["model"]) for model in result] == [("gpt-4o", "openai/gpt-4o")]
    assert router.registry().names("gpt-4o", kind="wildcard") == frozenset({"openai/gpt-4o"})


@pytest.mark.parametrize(
    ("key_models", "expected_names", "expected_listings"),
    [(["qwen-open"], ["qwen-open"], 0), (["hosted_vllm/*"], ["hosted_vllm/qwen2.5"], 1)],
    ids=["key-without-the-wildcard", "key-granted-the-wildcard"],
)
def test_v1_model_info_asks_a_wildcard_server_only_for_keys_that_can_call_it(
    client, auth_as, monkeypatch, request, key_models, expected_names, expected_listings
):
    from litellm.proxy._types import LitellmUserRoles

    wildcard_server: Final = f"http://vllm-{request.node.callspec.id}.test:8000/v1"
    other_alias_server: Final = f"http://vllm-secure-{request.node.callspec.id}.test:8000/v1"
    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "qwen-open",
                "litellm_params": {"model": "hosted_vllm/qwen2.5", "api_base": "http://vllm-open.test:8000/v1"},
            },
            {"model_name": "hosted_vllm/*", "litellm_params": {"model": "hosted_vllm/*", "api_base": wildcard_server}},
            {
                "model_name": "vllm-secure/*",
                "litellm_params": {"model": "hosted_vllm/*", "api_base": other_alias_server},
            },
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "prisma_client", None)

    with respx.mock(assert_all_called=False) as upstream:
        listing: Final = upstream.get(f"{wildcard_server}/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "qwen2.5"}]})
        )
        other_alias_listing: Final = upstream.get(f"{other_alias_server}/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "qwen2.5"}]})
        )
        with auth_as(role=LitellmUserRoles.INTERNAL_USER, models=key_models):
            response: Final = client.get("/v1/model/info")

    assert response.status_code == 200, response.text
    assert (
        [model["model_name"] for model in response.json()["data"]],
        listing.call_count,
        other_alias_listing.call_count,
    ) == (expected_names, expected_listings, 0)


def test_model_info_prices_expanded_wildcard_rows_as_the_model_their_calls_route_to(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    """A catch-all over Fireworks lists ``acme-chat``, which also names a DeepSeek entry, and a
    prefixed OpenAI wildcard lists ``my-openai/gpt-acme``, which names no entry at all. Each row must
    show the provider and price its calls are billed at."""

    catalog: Final = {
        "fireworks_ai/accounts/fireworks/models/acme-chat": {
            "input_cost_per_token": 1e-07,
            "output_cost_per_token": 2e-07,
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
        },
        "acme-chat": {
            "input_cost_per_token": 9e-07,
            "output_cost_per_token": 9e-06,
            "litellm_provider": "deepseek",
            "mode": "chat",
        },
        "gpt-acme": {
            "input_cost_per_token": 3e-07,
            "output_cost_per_token": 4e-07,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, **catalog})
    publish(litellm.model_cost)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "*",
                "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/*", "api_key": "x"},
                "model_info": {"id": "fireworks-wildcard"},
            },
            {
                "model_name": "my-openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "x"},
                "model_info": {"id": "openai-wildcard"},
            },
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    _discoverable_models(
        monkeypatch,
        {
            "fireworks_ai": ["fireworks_ai/accounts/fireworks/models/acme-chat"],
            "openai": ["gpt-acme"],
        },
    )
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    with auth_as():
        response: Final = client.get("/model/info")

    assert response.status_code == 200, response.text
    listed: Final = {
        row["model_name"]: (
            row["litellm_params"]["model"],
            row["model_info"].get("litellm_provider"),
            row["model_info"].get("input_cost_per_token"),
            row["model_info"].get("output_cost_per_token"),
        )
        for row in response.json()["data"]
    }
    assert listed == {
        "acme-chat": ("fireworks_ai/accounts/fireworks/models/acme-chat", "fireworks_ai", 1e-07, 2e-07),
        "my-openai/gpt-acme": ("openai/gpt-acme", "openai", 3e-07, 4e-07),
    }
    calls: Final = {
        model_name: router.completion(
            model=model_name, messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
        )
        for model_name in listed
    }
    assert {model_name: call._hidden_params["response_cost"] for model_name, call in calls.items()} == pytest.approx(
        {
            model_name: listed[model_name][2] * call.usage.prompt_tokens
            + listed[model_name][3] * call.usage.completion_tokens
            for model_name, call in calls.items()
        }
    )
    publish(litellm.model_cost)


def test_model_info_prices_a_wildcard_row_as_the_other_deployment_its_calls_reach(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    """``acme-pro`` is an alias of the ``acme-lite`` deployment and ``acme-max`` is a routing group over it, so
    calls to those names never reach the catch-all, which still lists them. Such a row shows the provider and
    price of the deployment its calls reach, even where another provider's model goes by the listed name."""

    catalog: Final = {
        "fireworks_ai/accounts/fireworks/models/acme-lite": {
            "input_cost_per_token": 5e-07,
            "output_cost_per_token": 6e-07,
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
        },
        "fireworks_ai/accounts/fireworks/models/acme-pro": {
            "input_cost_per_token": 1.5e-07,
            "output_cost_per_token": 2.5e-07,
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
        },
        "fireworks_ai/accounts/fireworks/models/acme-max": {
            "input_cost_per_token": 3.5e-07,
            "output_cost_per_token": 4.5e-07,
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
        },
        "deepseek/acme-lite": {
            "input_cost_per_token": 7e-07,
            "output_cost_per_token": 8e-07,
            "litellm_provider": "deepseek",
            "mode": "chat",
        },
        "acme-pro": {
            "input_cost_per_token": 9e-07,
            "output_cost_per_token": 1e-06,
            "litellm_provider": "deepseek",
            "mode": "chat",
        },
        "acme-max": {
            "input_cost_per_token": 1.1e-06,
            "output_cost_per_token": 1.2e-06,
            "litellm_provider": "deepseek",
            "mode": "chat",
        },
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, **catalog})
    publish(litellm.model_cost)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "*",
                "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/*", "api_key": "x"},
                "model_info": {"id": "fireworks-wildcard"},
            },
            {
                "model_name": "acme-lite",
                "litellm_params": {"model": "deepseek/acme-lite", "api_key": "x"},
                "model_info": {"id": "deepseek-acme-lite"},
            },
        ],
        model_group_alias={"acme-pro": "acme-lite"},
        routing_groups=[{"group_name": "acme-max", "models": ["acme-lite"], "routing_strategy": "simple-shuffle"}],
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    _discoverable_models(
        monkeypatch,
        {
            "fireworks_ai": [
                "fireworks_ai/accounts/fireworks/models/acme-lite",
                "fireworks_ai/accounts/fireworks/models/acme-pro",
                "fireworks_ai/accounts/fireworks/models/acme-max",
            ],
        },
    )
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    with auth_as():
        response: Final = client.get("/model/info")

    assert response.status_code == 200, response.text
    listed: Final = {
        (row["model_info"]["id"], row["model_name"]): (
            row["model_info"].get("input_cost_per_token"),
            row["model_info"].get("output_cost_per_token"),
        )
        for row in response.json()["data"]
        if "*" not in row["model_name"]
    }
    assert sorted(listed) == [
        ("deepseek-acme-lite", "acme-lite"),
        ("deepseek-acme-lite", "acme-pro"),
        ("fireworks-wildcard", "acme-max"),
        ("fireworks-wildcard", "acme-pro"),
    ]
    shown_models: Final = {
        (row["model_info"]["id"], row["model_name"]): (
            row["model_info"].get("litellm_provider"),
            row["model_info"].get("key"),
        )
        for row in response.json()["data"]
        if "*" not in row["model_name"] and row["model_info"]["id"] != "deepseek-acme-lite"
    }
    assert {provider for provider, _ in shown_models.values()} == {"deepseek"}
    assert listed[("deepseek-acme-lite", "acme-lite")] == (7e-07, 8e-07)
    assert {key: prices for key, prices in listed.items() if key[0] != "deepseek-acme-lite"} == {
        ("fireworks-wildcard", "acme-max"): (7e-07, 8e-07),
        ("fireworks-wildcard", "acme-pro"): (7e-07, 8e-07),
    }
    calls: Final = {
        model_name: router.completion(
            model=model_name, messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
        )
        for _, model_name in listed
    }
    assert {key: calls[key[1]]._hidden_params["response_cost"] for key in listed} == pytest.approx(
        {
            key: input_cost * calls[key[1]].usage.prompt_tokens + output_cost * calls[key[1]].usage.completion_tokens
            for key, (input_cost, output_cost) in listed.items()
        }
    )
    publish(litellm.model_cost)


def _catch_all_and_shadowed_wildcard_router(monkeypatch: pytest.MonkeyPatch) -> litellm.Router:

    catalog: Final = {
        "gpt-5.6-acme": {
            "input_cost_per_token": 3e-07,
            "output_cost_per_token": 4e-07,
            "litellm_provider": "openai",
            "mode": "chat",
        },
        "fireworks_ai/accounts/fireworks/models/acme-pro": {
            "input_cost_per_token": 1.5e-07,
            "output_cost_per_token": 2.5e-07,
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
        },
        "fireworks_ai/accounts/fireworks/models/acme-max": {
            "input_cost_per_token": 9e-07,
            "output_cost_per_token": 9.5e-07,
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
        },
        "fireworks_ai/accounts/fireworks/models/acme-mini": {
            "input_cost_per_token": 5e-08,
            "output_cost_per_token": 6e-08,
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
        },
        "deepseek/acme-lite": {
            "input_cost_per_token": 7e-07,
            "output_cost_per_token": 8e-07,
            "litellm_provider": "deepseek",
            "mode": "chat",
        },
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, **catalog})
    publish(litellm.model_cost)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "*",
                "litellm_params": {"model": "openai/*", "api_key": "x"},
                "model_info": {"id": "openai-catch-all"},
            },
            {
                "model_name": "my-fw/*",
                "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/*", "api_key": "x"},
                "model_info": {"id": "fireworks-wildcard"},
            },
            {
                "model_name": "acme-lite",
                "litellm_params": {"model": "deepseek/acme-lite", "api_key": "x"},
                "model_info": {"id": "deepseek-acme-lite"},
            },
        ],
        model_group_alias={"my-fw/acme-pro": "acme-lite", "my-fw/acme-max": "my-fw/acme-mini"},
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    _discoverable_models(
        monkeypatch,
        {
            "openai": ["gpt-5.6-acme"],
            "fireworks_ai": [
                "fireworks_ai/accounts/fireworks/models/acme-pro",
                "fireworks_ai/accounts/fireworks/models/acme-max",
                "fireworks_ai/accounts/fireworks/models/acme-mini",
            ],
        },
    )
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)
    return router


def _expanded_wildcard_rows(client: TestClient) -> dict[str, dict[str, object]]:
    response: Final = client.get("/model/info")
    assert response.status_code == 200, response.text
    return {
        row["model_name"]: row
        for row in response.json()["data"]
        if row["model_info"]["id"] != "deepseek-acme-lite" and "*" not in row["model_name"]
    }


def test_model_info_prices_a_wildcard_row_aliased_to_a_sibling_name_as_the_alias_target(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    """An alias from ``my-fw/acme-max`` to ``my-fw/acme-mini`` still reaches the same wildcard, but calls run
    ``acme-mini``, so the ``my-fw/acme-max`` row must show the price those calls are billed at."""
    router: Final = _catch_all_and_shadowed_wildcard_router(monkeypatch)

    with auth_as():
        rows: Final = _expanded_wildcard_rows(client)

    shown: Final = rows["my-fw/acme-max"]["model_info"]
    call: Final = router.completion(
        model="my-fw/acme-max", messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
    )
    assert call._hidden_params["response_cost"] == pytest.approx(
        shown["input_cost_per_token"] * call.usage.prompt_tokens
        + shown["output_cost_per_token"] * call.usage.completion_tokens
    )
    publish(litellm.model_cost)


def test_model_info_prices_a_wildcard_row_the_proxy_renames_as_the_model_its_calls_reach(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    """The proxy renames a requested model through the global ``model_alias_map``, the key's ``aliases`` and the
    key's ``router_settings.model_group_alias`` before the router sees it. A row renamed to another deployment
    shows that deployment's price and provider, and a row renamed to a sibling name of its own wildcard shows
    that sibling's price."""
    _catch_all_and_shadowed_wildcard_router(monkeypatch)
    monkeypatch.setattr(litellm, "model_alias_map", {"my-fw/acme-max": "acme-lite"})

    with auth_as(
        aliases={"gpt-5.6-acme": "acme-lite"},
        router_settings={"model_group_alias": {"my-fw/acme-pro": "my-fw/acme-mini"}},
    ):
        rows: Final = _expanded_wildcard_rows(client)

    shown: Final = {
        name: (
            row["model_info"].get("input_cost_per_token"),
            row["model_info"].get("output_cost_per_token"),
            row["model_info"].get("litellm_provider"),
        )
        for name, row in rows.items()
    }
    assert shown == {
        "my-fw/acme-max": (7e-07, 8e-07, "deepseek"),
        "my-fw/acme-mini": (5e-08, 6e-08, "fireworks_ai"),
        "my-fw/acme-pro": (5e-08, 6e-08, "fireworks_ai"),
        "gpt-5.6-acme": (7e-07, 8e-07, "deepseek"),
    }
    publish(litellm.model_cost)


def test_model_info_prices_a_wildcard_row_whose_team_alias_targets_a_deleted_team_deployment(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    """Calls skip a team alias whose target team deployment was deleted, so the row that alias names keeps the
    price its calls through the wildcard are billed at, while the team's live aliases still apply."""
    from litellm.proxy.litellm_pre_call_utils import _update_model_if_team_alias_exists

    _catch_all_and_shadowed_wildcard_router(monkeypatch)
    caller: Final = {
        "team_id": "team-a",
        "team_model_aliases": {"my-fw/acme-mini": "model_name_team-a_deleted", "gpt-5.6-acme": "my-fw/acme-mini"},
    }

    with auth_as(**caller):
        rows: Final = _expanded_wildcard_rows(client)

    stale_request: Final = {"model": "my-fw/acme-mini"}
    live_request: Final = {"model": "gpt-5.6-acme"}
    _update_model_if_team_alias_exists(data=stale_request, user_api_key_dict=UserAPIKeyAuth(**caller))
    _update_model_if_team_alias_exists(data=live_request, user_api_key_dict=UserAPIKeyAuth(**caller))
    shown: Final = rows["my-fw/acme-mini"]["model_info"]
    live_alias_row: Final = rows["gpt-5.6-acme"]["model_info"]
    assert (stale_request["model"], live_request["model"]) == ("my-fw/acme-mini", "my-fw/acme-mini")
    assert (
        shown.get("input_cost_per_token"),
        shown.get("output_cost_per_token"),
        shown.get("litellm_provider"),
    ) == (5e-08, 6e-08, "fireworks_ai")
    assert (live_alias_row.get("input_cost_per_token"), live_alias_row.get("litellm_provider")) == (
        5e-08,
        "fireworks_ai",
    )
    publish(litellm.model_cost)


def _fireworks_wildcard_rows(client: TestClient) -> dict[str, dict[str, object]]:
    response: Final = client.get("/model/info")
    assert response.status_code == 200, response.text
    return {
        row["model_name"]: row["model_info"]
        for row in response.json()["data"]
        if row["model_info"]["id"] == "fireworks-wildcard" and "*" not in row["model_name"]
    }


_FIREWORKS_WILDCARD: Final = {
    "model_name": "my-fw/*",
    "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/*", "api_key": "x"},
    "model_info": {"id": "fireworks-wildcard"},
}


def test_model_info_prices_a_wildcard_row_as_the_deployment_the_callers_team_publishes_under_its_name(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    """Team ``team-a`` publishes ``my-fw/acme-mini`` on its own DeepSeek deployment, so a team-a key's calls to that
    name skip the global wildcard and the wildcard's row shows that key the DeepSeek price, while a key outside
    the team still sees the Fireworks price its calls bill."""
    _catch_all_and_shadowed_wildcard_router(monkeypatch)
    router: Final = litellm.Router(
        model_list=[
            _FIREWORKS_WILDCARD,
            {
                "model_name": "model_name_team-a_acme-mini",
                "litellm_params": {"model": "deepseek/acme-lite", "api_key": "x"},
                "model_info": {"id": "team-deepseek", "team_id": "team-a", "team_public_model_name": "my-fw/acme-mini"},
            },
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    _discoverable_models(monkeypatch, {"fireworks_ai": ["fireworks_ai/accounts/fireworks/models/acme-mini"]})
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())

    with auth_as(team_id="team-a"):
        team_rows: Final = _fireworks_wildcard_rows(client)
    with auth_as():
        other_rows: Final = _fireworks_wildcard_rows(client)

    assert team_rows["my-fw/acme-mini"].get("input_cost_per_token") == 7e-07
    assert other_rows["my-fw/acme-mini"].get("input_cost_per_token") == 5e-08
    publish(litellm.model_cost)


def _call_cost_at_row_rates(call: litellm.ModelResponse, row: Mapping[str, float]) -> float:
    return (
        row["input_cost_per_token"] * call.usage.prompt_tokens
        + row["output_cost_per_token"] * call.usage.completion_tokens
    )


@pytest.mark.parametrize(
    ("wildcards", "row_ids"),
    [
        pytest.param(
            (("gpt-*", "openai/gpt-*", "narrow"), ("*", "openai/*", "catch-all")),
            {"narrow", "catch-all"},
            id="catch_all_row_a_narrower_wildcard_serves",
        ),
        pytest.param(
            (("oa/*", "openai/*", "wide"), ("oa/gpt-*", "openai/gpt-*", "narrow")),
            {"wide", "narrow"},
            id="overlapping_wildcards",
        ),
    ],
)
def test_model_info_keeps_the_price_and_limits_of_a_row_another_wildcard_serves(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
    wildcards: tuple[tuple[str, str, str], ...],
    row_ids: set[str],
) -> None:
    """Two wildcards can list one name while calls reach only one of them. Each row keeps the price and limits of
    the model those calls bill, so a client that reads the first row by name still gets them."""
    entry: Final = {
        "input_cost_per_token": 3e-07,
        "output_cost_per_token": 4e-07,
        "max_input_tokens": 4321,
        "litellm_provider": "openai",
        "mode": "chat",
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, "gpt-5.6-acme": entry})
    publish(litellm.model_cost)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {"model": litellm_model, "api_key": "x"},
                "model_info": {"id": model_id},
            }
            for model_name, litellm_model, model_id in wildcards
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    _discoverable_models(monkeypatch, {"openai": ["gpt-5.6-acme"]})
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    with auth_as():
        response: Final = client.get("/model/info")

    assert response.status_code == 200, response.text
    rows: Final = [row for row in response.json()["data"] if "*" not in row["model_name"]]
    assert {row["model_info"]["id"] for row in rows} == row_ids
    assert {(row["model_info"]["input_cost_per_token"], row["model_info"]["max_input_tokens"]) for row in rows} == {
        (3e-07, 4321)
    }
    call: Final = router.completion(
        model=rows[0]["model_name"], messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
    )
    assert call._hidden_params["response_cost"] == pytest.approx(_call_cost_at_row_rates(call, rows[0]["model_info"]))
    publish(litellm.model_cost)


def test_model_info_prices_an_aliased_wildcard_row_as_the_model_the_other_wildcard_bills(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    """``based/gpt-5.6-acme`` is aliased to a name another wildcard serves, so its row shows the price of the model
    the other wildcard fills in from the name, which is what its calls bill."""
    catalog: Final = {
        "gpt-5.6-acme": {
            "input_cost_per_token": 3e-07,
            "output_cost_per_token": 4e-07,
            "litellm_provider": "openai",
            "mode": "chat",
        },
        "gpt-5.6-acme-mini": {
            "input_cost_per_token": 3e-08,
            "output_cost_per_token": 4e-08,
            "litellm_provider": "openai",
            "mode": "chat",
        },
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, **catalog})
    publish(litellm.model_cost)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": name_pattern,
                "litellm_params": {"model": "openai/*", "api_key": "x"},
                "model_info": {"id": name_pattern},
            }
            for name_pattern in ("based/*", "other/*")
        ],
        model_group_alias={"based/gpt-5.6-acme": "other/gpt-5.6-acme-mini"},
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    _discoverable_models(monkeypatch, {"openai": ["gpt-5.6-acme"]})
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    with auth_as():
        response: Final = client.get("/model/info")

    assert response.status_code == 200, response.text
    aliased: Final = next(row for row in response.json()["data"] if row["model_name"] == "based/gpt-5.6-acme")
    call: Final = router.completion(
        model="based/gpt-5.6-acme", messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
    )
    assert aliased["model_info"]["input_cost_per_token"] == 3e-08
    assert call._hidden_params["response_cost"] == pytest.approx(_call_cost_at_row_rates(call, aliased["model_info"]))
    publish(litellm.model_cost)


def test_model_info_keeps_the_price_of_a_wildcard_row_whose_listed_name_no_route_serves(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    """``my-*`` expands to provider-prefixed names no route matches, so nothing says the row's price is wrong and
    the row keeps the price of the model it lists."""
    entry: Final = {
        "input_cost_per_token": 3e-07,
        "output_cost_per_token": 4e-07,
        "litellm_provider": "openai",
        "mode": "chat",
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, "gpt-5.6-acme": entry})
    publish(litellm.model_cost)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "my-*",
                "litellm_params": {"model": "openai/*", "api_key": "x"},
                "model_info": {"id": "my-wildcard"},
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    _discoverable_models(monkeypatch, {"openai": ["gpt-5.6-acme"]})
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    with auth_as():
        response: Final = client.get("/model/info")

    assert response.status_code == 200, response.text
    assert {
        row["model_info"].get("input_cost_per_token") for row in response.json()["data"] if "*" not in row["model_name"]
    } == {3e-07}
    publish(litellm.model_cost)


@pytest.mark.parametrize(
    "targets",
    [
        pytest.param(
            (
                {
                    "litellm_params": {"model": "deepseek/acme-lite", "api_key": "x", "input_cost_per_token": 9e-06},
                    "model_info": {"id": "target"},
                },
            ),
            id="target_with_its_own_rate",
        ),
        pytest.param(
            (
                {"litellm_params": {"model": "deepseek/acme-lite", "api_key": "x"}, "model_info": {"id": "target-a"}},
                {"litellm_params": {"model": "deepseek/acme-big", "api_key": "x"}, "model_info": {"id": "target-b"}},
            ),
            id="targets_that_bill_different_models",
        ),
    ],
)
def test_model_info_shows_no_wildcard_price_when_the_cost_map_cannot_say_what_calls_bill(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
    targets: tuple[Mapping[str, object], ...],
) -> None:
    """An alias sends ``my-fw/acme-mini`` to a group whose bill the cost map cannot state as one price, so the
    wildcard's row shows no price rather than one calls are not billed at."""
    catalog: Final = {
        "deepseek/acme-lite": {
            "input_cost_per_token": 7e-07,
            "output_cost_per_token": 8e-07,
            "litellm_provider": "deepseek",
            "mode": "chat",
        },
        "deepseek/acme-big": {
            "input_cost_per_token": 1.7e-06,
            "output_cost_per_token": 1.8e-06,
            "litellm_provider": "deepseek",
            "mode": "chat",
        },
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, **catalog})
    publish(litellm.model_cost)
    router: Final = litellm.Router(
        model_list=[_FIREWORKS_WILDCARD, *({"model_name": "acme-target", **target} for target in targets)],
        model_group_alias={"my-fw/acme-mini": "acme-target"},
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    _discoverable_models(monkeypatch, {"fireworks_ai": ["fireworks_ai/accounts/fireworks/models/acme-mini"]})
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    with auth_as():
        rows: Final = _fireworks_wildcard_rows(client)

    assert rows["my-fw/acme-mini"].get("input_cost_per_token") is None
    publish(litellm.model_cost)


def test_model_info_prices_a_wildcard_row_aliased_to_an_aliased_group_as_the_group_its_calls_reach(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    """``my-fw/acme-mini`` is aliased to ``acme-target``, a group that is itself aliased onward. Calls follow one
    alias and reach ``acme-target``'s deployment, so the row shows that deployment's price, not the onward one's."""
    catalog: Final = {
        "deepseek/acme-lite": {
            "input_cost_per_token": 7e-07,
            "output_cost_per_token": 8e-07,
            "litellm_provider": "deepseek",
            "mode": "chat",
        },
        "deepseek/acme-big": {
            "input_cost_per_token": 1.7e-06,
            "output_cost_per_token": 1.8e-06,
            "litellm_provider": "deepseek",
            "mode": "chat",
        },
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, **catalog})
    publish(litellm.model_cost)
    router: Final = litellm.Router(
        model_list=[
            _FIREWORKS_WILDCARD,
            {
                "model_name": "acme-target",
                "litellm_params": {"model": "deepseek/acme-lite", "api_key": "x"},
                "model_info": {"id": "target"},
            },
            {
                "model_name": "acme-onward",
                "litellm_params": {"model": "deepseek/acme-big", "api_key": "x"},
                "model_info": {"id": "onward"},
            },
        ],
        model_group_alias={"my-fw/acme-mini": "acme-target", "acme-target": "acme-onward"},
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    _discoverable_models(monkeypatch, {"fireworks_ai": ["fireworks_ai/accounts/fireworks/models/acme-mini"]})
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    with auth_as():
        rows: Final = _fireworks_wildcard_rows(client)

    call: Final = router.completion(
        model="my-fw/acme-mini", messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
    )
    assert rows["my-fw/acme-mini"].get("input_cost_per_token") is not None
    assert call._hidden_params["response_cost"] == pytest.approx(_call_cost_at_row_rates(call, rows["my-fw/acme-mini"]))
    publish(litellm.model_cost)


def test_model_info_prices_a_wildcard_row_aliased_to_another_deployment_as_that_deployment_not_the_wildcards_base_model(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    """The wildcard declares a ``base_model`` for its own calls, but ``my-fw/acme-mini`` is aliased to another
    deployment, so the row shows the price that deployment bills."""
    catalog: Final = {
        "deepseek/acme-lite": {
            "input_cost_per_token": 7e-07,
            "output_cost_per_token": 8e-07,
            "litellm_provider": "deepseek",
            "mode": "chat",
        },
        "deepseek/acme-base": {
            "input_cost_per_token": 9e-06,
            "output_cost_per_token": 9.5e-06,
            "litellm_provider": "deepseek",
            "mode": "chat",
        },
    }
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, **catalog})
    publish(litellm.model_cost)
    router: Final = litellm.Router(
        model_list=[
            {**_FIREWORKS_WILDCARD, "model_info": {"id": "fireworks-wildcard", "base_model": "deepseek/acme-base"}},
            {
                "model_name": "acme-target",
                "litellm_params": {"model": "deepseek/acme-lite", "api_key": "x"},
                "model_info": {"id": "target"},
            },
        ],
        model_group_alias={"my-fw/acme-mini": "acme-target"},
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    _discoverable_models(monkeypatch, {"fireworks_ai": ["fireworks_ai/accounts/fireworks/models/acme-mini"]})
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)

    with auth_as():
        rows: Final = _fireworks_wildcard_rows(client)

    call: Final = router.completion(
        model="my-fw/acme-mini", messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
    )
    assert rows["my-fw/acme-mini"].get("input_cost_per_token") is not None
    assert call._hidden_params["response_cost"] == pytest.approx(_call_cost_at_row_rates(call, rows["my-fw/acme-mini"]))
    publish(litellm.model_cost)


def test_saving_a_replayed_model_info_wildcard_row_stores_none_of_its_shown_metadata(
    client: TestClient,
    auth_as: Callable[[], AbstractContextManager[object]],
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    """An API client that saves a ``/model/info`` row back unchanged, apart from one edit, must not pin the
    cost-map metadata the row showed onto the wildcard, whether the row is a catch-all name or a name an alias
    sends to a sibling name or to another deployment."""
    from litellm.proxy.management_endpoints.model_management_endpoints import update_db_model
    from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo, updateDeployment

    router: Final = _catch_all_and_shadowed_wildcard_router(monkeypatch)
    with auth_as():
        rows: Final = _expanded_wildcard_rows(client)

    assert sorted(rows) == ["gpt-5.6-acme", "my-fw/acme-max", "my-fw/acme-mini", "my-fw/acme-pro"]
    sources: Final = {
        deployment["model_info"]["id"]: deployment for deployment in router.get_model_list() or []
    }
    stored: Final = {
        name: json.loads(
            update_db_model(
                db_model=Deployment(
                    model_name=sources[row["model_info"]["id"]]["model_name"],
                    litellm_params=LiteLLM_Params(model=sources[row["model_info"]["id"]]["litellm_params"]["model"]),
                    model_info=ModelInfo(id=row["model_info"]["id"]),
                ),
                updated_patch=updateDeployment(
                    model_name=name, model_info=ModelInfo(**{**row["model_info"], "access_groups": ["prod"]})
                ),
                llm_router=router,
            )["model_info"]
        )
        for name, row in rows.items()
    }
    shown_metadata: Final = {
        name: set(row["model_info"]) - set(sources[row["model_info"]["id"]]["model_info"]) for name, row in rows.items()
    }
    assert sorted(name for name, row in rows.items() if row["model_info"].get("key")) == [
        "gpt-5.6-acme",
        "my-fw/acme-max",
        "my-fw/acme-mini",
        "my-fw/acme-pro",
    ]
    assert {name: info["access_groups"] for name, info in stored.items()} == dict.fromkeys(rows, ["prod"])
    assert {name: shown_metadata[name] & set(info) for name, info in stored.items()} == dict.fromkeys(rows, set())
    publish(litellm.model_cost)


# ---------------------------------------------------------------------------
# GET /model/info — team BYOK scoping (issue #30983)
# ---------------------------------------------------------------------------

_BYOK_TEAM_ID = "team-abc"
_BYOK_PUBLIC_NAME = "my-byok-gpt-4"
_BYOK_INTERNAL_NAME = f"model_name_{_BYOK_TEAM_ID}_0123456789abcdef"


@pytest.fixture
def byok_team_router(monkeypatch):
    """Router holding one team-scoped BYOK deployment for team `team-abc`.

    Mirrors how a team's own-key BYOK model lives in the router: the routing
    key is an internal mangled name while the public name lives in
    `model_info.team_public_model_name`.
    """
    byok_deployment = {
        "model_name": _BYOK_INTERNAL_NAME,
        "litellm_params": {"model": "openai/gpt-4"},
        "model_info": {
            "id": "byok-deployment-id",
            "db_model": True,
            "team_id": _BYOK_TEAM_ID,
            "team_public_model_name": _BYOK_PUBLIC_NAME,
        },
    }

    router = route_entry_points_to_stubs(MagicMock())
    router.model_list = [byok_deployment]
    router.get_model_list_from_model_alias = MagicMock(return_value=[])
    router.get_model_names = MagicMock(return_value=[])
    router.get_model_access_groups = MagicMock(return_value={})
    router.get_model_ids = MagicMock(return_value=[])

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", [byok_deployment])
    monkeypatch.setattr(proxy_server, "user_model", None)
    yield router


@pytest.mark.parametrize("path", ["/v1/model/info", "/model/info"])
def test_model_info_team_key_sees_own_byok_model(client, auth_as, byok_team_router, mock_prisma, monkeypatch, path):
    """Regression for #30983: a team key (user_id=None) must see its own
    team's BYOK model under the public name.

    Before the fix `_get_caller_byok_team_scope` keyed only off the bound
    user's team memberships, returned an empty set for a team key, and the
    BYOK row was dropped -> `{"data": []}`.
    """
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(proxy_server, "prisma_client", mock_prisma)
    mock_prisma.db.litellm_usertable.find_unique.return_value = None

    with auth_as(
        role=LitellmUserRoles.INTERNAL_USER,
        user_id=None,
        team_id=_BYOK_TEAM_ID,
        team_models=[_BYOK_PUBLIC_NAME],
    ):
        response = client.get(path)

    assert response.status_code == 200
    data = response.json()["data"]
    surfaced_names = [m.get("model_name") for m in data]
    assert _BYOK_PUBLIC_NAME in surfaced_names
    assert _BYOK_INTERNAL_NAME not in surfaced_names


@pytest.mark.parametrize("path", ["/v1/model/info", "/model/info"])
def test_model_info_team_key_cannot_see_other_teams_byok_model(
    client, auth_as, byok_team_router, mock_prisma, monkeypatch, path
):
    """A team key for a different team must NOT see team-abc's BYOK row.

    Guards the fix from over-broadening into a cross-team metadata leak.
    """
    from litellm.proxy._types import LitellmUserRoles

    monkeypatch.setattr(proxy_server, "prisma_client", mock_prisma)
    mock_prisma.db.litellm_usertable.find_unique.return_value = None

    with auth_as(
        role=LitellmUserRoles.INTERNAL_USER,
        user_id=None,
        team_id="other-team",
        team_models=[_BYOK_PUBLIC_NAME],
    ):
        response = client.get(path)

    assert response.status_code == 200
    data = response.json()["data"]
    surfaced_names = [m.get("model_name") for m in data]
    assert _BYOK_PUBLIC_NAME not in surfaced_names
    assert _BYOK_INTERNAL_NAME not in surfaced_names


_ACCESS_GROUP_TEAM_ID = "team-with-access-group"
_ACCESS_GROUP_ID = "ag-group-models"


@pytest.fixture
def access_group_team(monkeypatch, mock_prisma):
    from litellm.models.access_group import LiteLLM_AccessGroupTable
    from litellm.models.team import LiteLLM_TeamTableCachedObj
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject

    router: Final = litellm.Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-unused"}}
            for name in ("model-direct", "model-group", "model-other")
        ]
    )
    cache: Final = UserApiKeyCache()

    def seed_team(models: list[str]) -> None:
        cache.set_cache(
            key=AuthObject.team(_ACCESS_GROUP_TEAM_ID),
            value=LiteLLM_TeamTableCachedObj(
                team_id=_ACCESS_GROUP_TEAM_ID, models=models, access_group_ids=[_ACCESS_GROUP_ID]
            ),
            model_type=LiteLLM_TeamTableCachedObj,
        )

    cache.set_cache(
        key=AuthObject.access_group(_ACCESS_GROUP_ID),
        value=LiteLLM_AccessGroupTable(
            access_group_id=_ACCESS_GROUP_ID,
            access_group_name="group-models",
            access_model_names=["model-group"],
            assigned_team_ids=[_ACCESS_GROUP_TEAM_ID],
        ),
        model_type=LiteLLM_AccessGroupTable,
    )
    mock_prisma.db.litellm_usertable.find_unique.return_value = None
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.get_model_list())
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "prisma_client", mock_prisma)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    return seed_team


@pytest.mark.parametrize(
    ("path", "name_field"),
    [
        ("/v1/model/info", "model_name"),
        ("/model/info", "model_name"),
        ("/v1/models", "id"),
        ("/model_group/info", "model_group"),
    ],
)
@pytest.mark.parametrize(
    ("key_models", "team_models", "expected_names"),
    [
        (["all-team-models"], ["no-default-models"], ["model-group"]),
        ([], ["model-direct"], ["model-direct", "model-group"]),
        (["model-direct"], ["model-direct"], ["model-direct"]),
    ],
    ids=["team-key-gets-access-group-models", "team-models-plus-access-group", "key-own-list-stays-narrow"],
)
def test_model_listing_routes_list_team_access_group_models_the_key_can_call(
    client, auth_as, access_group_team, path, name_field, key_models, team_models, expected_names
):
    from litellm.proxy._types import LitellmUserRoles

    access_group_team(team_models)
    with auth_as(
        role=LitellmUserRoles.INTERNAL_USER,
        user_id=None,
        team_id=_ACCESS_GROUP_TEAM_ID,
        models=key_models,
        team_models=team_models,
    ):
        response: Final = client.get(path)

    assert response.status_code == 200, response.text
    assert sorted(model[name_field] for model in response.json()["data"]) == expected_names


def test_v1_model_info_unrestricted_admin_key_still_lists_team_byok_rows(
    client, auth_as, byok_team_router, mock_prisma, monkeypatch
):
    monkeypatch.setattr(proxy_server, "prisma_client", mock_prisma)
    with auth_as():
        response: Final = client.get("/v1/model/info")

    assert response.status_code == 200, response.text
    assert [model["model_name"] for model in response.json()["data"]] == [_BYOK_PUBLIC_NAME]


@pytest.mark.parametrize(
    ("key_models", "expected_names"),
    [([], ["model-direct"]), (["model-direct", "model-other"], ["model-direct"])],
    ids=["no-key-list", "own-key-list"],
)
def test_v1_model_info_scopes_a_personal_key_to_its_owner_teams(
    client, auth_as, access_group_team, monkeypatch, key_models, expected_names
):
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj, LiteLLM_UserTable, LitellmUserRoles
    from litellm.proxy.auth import auth_checks

    async def owner(**_: object) -> LiteLLM_UserTable:
        return LiteLLM_UserTable(user_id="owner", teams=[_ACCESS_GROUP_TEAM_ID])

    async def owner_team(team_id: str, **_: object) -> LiteLLM_TeamTableCachedObj:
        return LiteLLM_TeamTableCachedObj(team_id=team_id, models=["model-direct"])

    async def no_membership(**_: object) -> None:
        return None

    access_group_team(["model-direct"])
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    monkeypatch.setattr(auth_checks, "get_user_object", owner)
    monkeypatch.setattr(auth_checks, "get_team_object", owner_team)
    monkeypatch.setattr(auth_checks, "get_team_membership", no_membership)
    with auth_as(role=LitellmUserRoles.INTERNAL_USER, user_id="owner", models=key_models):
        response: Final = client.get("/v1/model/info")

    assert response.status_code == 200, response.text
    assert sorted(model["model_name"] for model in response.json()["data"]) == expected_names


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ceiling_models", "expected"),
    [(frozenset({"model-direct"}), frozenset({"model-direct"})), (None, None)],
    ids=["capped-agent", "agent-without-access-groups"],
)
async def test_v1_model_info_caps_an_agent_key_with_no_model_list_to_its_access_groups(
    access_group_team, ceiling_models, expected
):
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.agent_endpoints.auth.agent_access_groups import AgentAccessGroupCeiling

    async def ceiling(agent_id: str) -> AgentAccessGroupCeiling | None:
        assert agent_id == "agent-1"
        if ceiling_models is None:
            return None
        return AgentAccessGroupCeiling(
            access_group_ids=("agent-group",),
            models=ceiling_models,
            mcp_server_ids=frozenset(),
            agent_ids=frozenset(),
        )

    allowed: Final = await proxy_server._get_v1_model_info_allowed_model_names_with_access_groups(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-agent", agent_id="agent-1", models=[]),
        llm_router=proxy_server.llm_router,
        prisma_client=None,
        user_api_key_cache=None,
        proxy_logging_obj=None,
        resolve_agent_ceiling=ceiling,
    )

    assert allowed == expected


@dataclass
class ModelServers:
    answer: Callable[[httpx.Request], httpx.Response] = field(default=lambda _: httpx.Response(404))
    requests: list[httpx.Request] = field(default_factory=list)

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.answer(request)


@pytest.fixture
def model_servers(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModelServers]:
    """Every local model server, answering the lookups LiteLLM sends it with ``answer``."""
    servers: Final = ModelServers()
    monkeypatch.setattr(litellm, "model_cost", copy.deepcopy(litellm.model_cost))
    with httpx.Client(transport=httpx.MockTransport(servers.respond), timeout=600) as client:
        monkeypatch.setattr(litellm, "module_level_client", HTTPHandler(client=client))
        yield servers
    publish(litellm.model_cost)


def _serve(monkeypatch: pytest.MonkeyPatch, model_list: list[dict[str, object]]) -> None:
    router: Final = litellm.Router(model_list=copy.deepcopy(model_list))
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "user_model", None)


async def _listed_limits() -> list[object]:
    response: Final = await proxy_server.model_info_v1(
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed", user_role=LitellmUserRoles.PROXY_ADMIN)
    )
    return [row["model_info"].get("max_input_tokens") for row in json.loads(response.body)["data"]]


def _lemonade_deployment(server: str, name: str = "unlisted-lemonade-model") -> dict[str, object]:
    return {
        "model_name": name,
        "litellm_params": {"model": f"lemonade/{name}", "api_base": f"http://{server}", "api_key": "none"},
    }


async def test_model_info_leaves_the_event_loop_free_and_asks_every_server_at_once(
    monkeypatch: pytest.MonkeyPatch, model_servers: ModelServers
) -> None:
    """No server answers until all of them have been asked and the event loop has run something else."""
    hosts: Final = ("one.test", "two.test", "three.test")
    everyone: Final = threading.Barrier(len(hosts) + 1)

    def answer(request: httpx.Request) -> httpx.Response:
        everyone.wait(timeout=5)
        return httpx.Response(200, json={"max_input_tokens": 1000 + hosts.index(request.url.host)})

    model_servers.answer = answer
    _serve(monkeypatch, [_lemonade_deployment(host) for host in hosts])

    listed, _ = await asyncio.gather(
        _listed_limits(),
        asyncio.to_thread(everyone.wait, timeout=5),
        return_exceptions=True,
    )

    assert listed == [1000, 1001, 1002]


async def test_model_info_asks_each_of_a_hundred_servers_once_and_remembers_the_answers(
    monkeypatch: pytest.MonkeyPatch, model_servers: ModelServers
) -> None:
    hosts: Final = tuple(f"server-{number}.test" for number in range(100))
    model_servers.answer = lambda request: httpx.Response(
        200, json={"max_input_tokens": 1000 + hosts.index(request.url.host)}
    )
    _serve(monkeypatch, [_lemonade_deployment(host) for host in (*hosts, *hosts)])

    loads: Final = [await _listed_limits() for _ in range(2)]

    assert loads == [[1000 + number for number in (*range(100), *range(100))]] * 2
    assert Counter(request.url.host for request in model_servers.requests) == dict.fromkeys(hosts, 1)


@pytest.mark.parametrize(
    ("own_params", "base_model"),
    [
        ({"model": "openai/unlisted-tune"}, "ollama/unlisted-tune"),
        ({"model": "ollama/unlisted-tune"}, None),
        ({"model": "ollama_chat/unlisted-tune"}, None),
    ],
)
async def test_model_info_asks_ollama_once_when_the_deployment_uses_ollamas_openai_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    model_servers: ModelServers,
    own_params: dict[str, str],
    base_model: str | None,
) -> None:
    model_servers.answer = lambda request: (
        httpx.Response(200, json={"model_info": {"llama.context_length": 8192}})
        if request.url.path == "/api/show"
        else httpx.Response(404)
    )

    _serve(
        monkeypatch,
        [
            {
                "model_name": "tune",
                "litellm_params": {**own_params, "api_base": "http://ollama.test:11434/v1", "api_key": "none"},
                "model_info": {"base_model": base_model},
            }
        ],
    )

    assert await _listed_limits() == [8192]
    assert [str(request.url) for request in model_servers.requests if request.url.host == "ollama.test"] == [
        "http://ollama.test:11434/api/show"
    ]


# ---------------------------------------------------------------------------
# GET /model_group/info
# ---------------------------------------------------------------------------


def test_model_group_info_no_models_happy(client, auth_as, null_router):
    """Pins ``GET /model_group/info`` (happy: empty list when no models)."""
    with auth_as():
        response = client.get("/model_group/info")
    assert response.status_code == 200
    summary = {
        "status_code": response.status_code,
        "body": normalize(response.json()),
        "object_kind": "model_group_info",
    }
    assert summary == {
        "status_code": 200,
        "body": {"data": []},
        "object_kind": "model_group_info",
    }


def test_model_group_info_invalid_method(client, auth_as, null_router):
    """Pins ``GET /model_group/info`` (error: method not allowed)."""
    with auth_as():
        response = client.post("/model_group/info", json={})
    assert response.status_code == 405
    assert len(response.content) > 0


@pytest.fixture
def model_group_info_router(monkeypatch):
    from litellm.types.proxy.management_endpoints.model_management_endpoints import ModelGroupInfoProxy

    model_names = ["gpt-4", "claude-3"]
    router = route_entry_points_to_stubs(MagicMock())
    router.get_model_names.return_value = model_names
    router.get_model_access_groups.return_value = {}
    router.get_model_list.return_value = []

    def model_group_info(*, llm_router, all_models_str, model_group, team_id=None):
        return [ModelGroupInfoProxy(model_group=name, providers=[]) for name in all_models_str]

    async def append_agents_to_model_group(*, model_groups, user_api_key_dict):
        return model_groups

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", [{"model_name": name} for name in model_names])
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", None)
    monkeypatch.setattr(proxy_server, "get_model_group_info", model_group_info)

    from litellm.proxy.agent_endpoints import model_list_helpers

    monkeypatch.setattr(
        model_list_helpers,
        "append_agents_to_model_group",
        AsyncMock(side_effect=append_agents_to_model_group),
    )
    return router


@pytest.mark.parametrize("admin_role", ["proxy_admin", "proxy_admin_viewer"])
def test_model_group_info_proxy_admin_ignores_key_model_restriction(
    client, auth_as, model_group_info_router, admin_role
):
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles(admin_role), models=["no-default-models"]):
        response = client.get("/model_group/info")

    assert response.status_code == 200
    assert [model["model_group"] for model in response.json()["data"]] == ["gpt-4", "claude-3"]


@pytest.mark.parametrize("admin_role", ["proxy_admin", "proxy_admin_viewer"])
def test_model_group_info_proxy_admin_expands_wildcard_deployments(
    client, auth_as, model_group_info_router, admin_role
):
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    model_group_info_router.get_model_names.return_value = ["gpt-4", "anthropic/*"]
    known_anthropic_models = get_known_models_from_wildcard(wildcard_model="anthropic/*")
    assert known_anthropic_models

    with auth_as(LitellmUserRoles(admin_role), models=["no-default-models"]):
        response = client.get("/model_group/info")

    assert response.status_code == 200
    assert [model["model_group"] for model in response.json()["data"]] == ["gpt-4", *known_anthropic_models]


def test_model_group_info_internal_user_key_model_restriction_applies(client, auth_as, model_group_info_router):
    from litellm.proxy._types import LitellmUserRoles

    with auth_as(LitellmUserRoles.INTERNAL_USER, models=["gpt-4"]):
        response = client.get("/model_group/info")

    assert response.status_code == 200
    assert [model["model_group"] for model in response.json()["data"]] == ["gpt-4"]


def _azure_group_deployment(sku_host: str, mode: str, **model_info: object) -> dict[str, object]:
    return {
        "model_name": "gpt-mixed",
        "litellm_params": {
            "model": f"azure/{sku_host}",
            "api_base": f"https://{sku_host}.openai.azure.com",
            "api_key": "dummy-key",
            "api_version": "2025-04-01-preview",
        },
        "model_info": {"mode": mode, **model_info},
    }


@pytest.mark.parametrize(("team_id", "lists_batch"), [(None, False), ("team-a", True)])
def test_model_group_info_lists_batch_only_to_the_team_that_owns_the_batch_deployment(
    client, auth_as, monkeypatch, team_id: str | None, lists_batch: bool
):
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.agent_endpoints import model_list_helpers

    router: Final = litellm.Router(
        model_list=[
            _azure_group_deployment("chat-sku", "chat", supported_endpoints=["/v1/chat/completions"]),
            _azure_group_deployment("batch-sku", "batch", team_id="team-a"),
        ]
    )

    async def append_agents_to_model_group(*, model_groups, user_api_key_dict):
        return model_groups

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.model_list)
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(
        model_list_helpers, "append_agents_to_model_group", AsyncMock(side_effect=append_agents_to_model_group)
    )

    with auth_as(LitellmUserRoles.PROXY_ADMIN, team_id=team_id):
        response: Final = client.get("/model_group/info")

    assert response.status_code == 200
    groups: Final = {group["model_group"]: group for group in response.json()["data"]}
    assert ("/v1/batch" in (groups["gpt-mixed"]["supported_endpoints"] or ())) is lists_batch


@pytest.mark.parametrize(("team_id", "efforts"), [(_BYOK_TEAM_ID, ["low", "high", "max"]), ("team-other", None)])
def test_model_group_info_describes_a_team_model_under_the_public_name_its_team_calls(
    client, auth_as, monkeypatch, team_id: str, efforts: list[str] | None
):
    """A team's own model is listed under its public name, so its row must describe the team's deployment
    behind that name instead of a placeholder, and only for the team that owns it."""
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.agent_endpoints import model_list_helpers

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": _BYOK_INTERNAL_NAME,
                "litellm_params": {"model": "hosted_vllm/qa-local-coder", "api_base": "https://vllm.example/v1"},
                "model_info": {
                    "team_id": _BYOK_TEAM_ID,
                    "team_public_model_name": _BYOK_PUBLIC_NAME,
                    "supports_reasoning": True,
                    "reasoning_effort_levels": ["low", "high", "max"],
                },
            }
        ]
    )

    async def append_agents_to_model_group(*, model_groups, user_api_key_dict):
        return model_groups

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.model_list)
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(
        model_list_helpers, "append_agents_to_model_group", AsyncMock(side_effect=append_agents_to_model_group)
    )

    with auth_as(LitellmUserRoles.INTERNAL_USER, user_id=None, team_id=team_id, team_models=[_BYOK_PUBLIC_NAME]):
        response: Final = client.get("/model_group/info")

    assert response.status_code == 200
    groups: Final = {group["model_group"]: group for group in response.json()["data"]}
    assert groups[_BYOK_PUBLIC_NAME]["supported_reasoning_efforts"] == efforts


@pytest.mark.parametrize(
    ("team_id", "providers", "efforts", "custom_tags"),
    [
        (_BYOK_TEAM_ID, ["fireworks_ai"], ["low", "high", "max"], ["team-tag"]),
        ("team-other", ["openai"], [], ["global-tag"]),
    ],
)
def test_model_group_info_describes_the_deployments_a_shared_name_routes_the_team_to(
    client, auth_as, monkeypatch, team_id: str, providers: list[str], efforts: list[str], custom_tags: list[str]
):
    """A team model whose public name is also a global model's name routes the team's requests to the
    team's deployment, so the team's row must describe that deployment in every field, while another
    team still sees the global model."""
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.agent_endpoints import model_list_helpers

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": _BYOK_PUBLIC_NAME,
                "litellm_params": {"model": "openai/gpt-4.1-mini"},
                "model_info": {"supports_reasoning": False, "custom_tags": ["global-tag"]},
            },
            {
                "model_name": _BYOK_INTERNAL_NAME,
                "litellm_params": {"model": "fireworks_ai/accounts/fireworks/models/kimi-k3"},
                "model_info": {
                    "team_id": _BYOK_TEAM_ID,
                    "team_public_model_name": _BYOK_PUBLIC_NAME,
                    "supports_reasoning": True,
                    "reasoning_effort_levels": ["low", "high", "max"],
                    "custom_tags": ["team-tag"],
                },
            },
        ]
    )

    async def append_agents_to_model_group(*, model_groups, user_api_key_dict):
        return model_groups

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.model_list)
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(
        model_list_helpers, "append_agents_to_model_group", AsyncMock(side_effect=append_agents_to_model_group)
    )

    with auth_as(LitellmUserRoles.INTERNAL_USER, user_id=None, team_id=team_id, team_models=[_BYOK_PUBLIC_NAME]):
        response: Final = client.get("/model_group/info")

    assert response.status_code == 200
    group: Final = {group["model_group"]: group for group in response.json()["data"]}[_BYOK_PUBLIC_NAME]
    assert (group["providers"], group["supported_reasoning_efforts"], group["custom_tags"]) == (
        providers,
        efforts,
        custom_tags,
    )


@pytest.fixture
def byok_team_listing(monkeypatch, mock_prisma):
    from litellm.models.team import LiteLLM_TeamTableCachedObj, Member
    from litellm.proxy.agent_endpoints import model_list_helpers
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject

    router: Final = litellm.Router(
        model_list=[
            {"model_name": "proxy-model", "litellm_params": {"model": "openai/gpt-4.1-mini"}},
            {
                "model_name": _BYOK_INTERNAL_NAME,
                "litellm_params": {"model": "anthropic/claude-haiku-4-5"},
                "model_info": {
                    "team_id": _BYOK_TEAM_ID,
                    "team_public_model_name": _BYOK_PUBLIC_NAME,
                    "supports_reasoning": True,
                    "reasoning_effort_levels": ["low", "high", "max"],
                },
            },
        ]
    )
    cache: Final = UserApiKeyCache()
    cache.set_cache(
        key=AuthObject.team(_BYOK_TEAM_ID),
        value=LiteLLM_TeamTableCachedObj(
            team_id=_BYOK_TEAM_ID,
            models=[_BYOK_PUBLIC_NAME],
            members_with_roles=[Member(user_id="member", role="user")],
        ),
        model_type=LiteLLM_TeamTableCachedObj,
    )

    async def append_agents_to_model_group(*, model_groups, user_api_key_dict):
        return model_groups

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.model_list)
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prisma_client", mock_prisma)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(
        model_list_helpers, "append_agents_to_model_group", AsyncMock(side_effect=append_agents_to_model_group)
    )


@pytest.mark.parametrize(
    ("role", "user_id", "params", "expected"),
    [
        ("internal_user", "member", {"team_id": _BYOK_TEAM_ID}, {_BYOK_PUBLIC_NAME: ["low", "high", "max"]}),
        ("proxy_admin", "admin", {"team_id": _BYOK_TEAM_ID}, {_BYOK_PUBLIC_NAME: ["low", "high", "max"]}),
        ("internal_user", "member", {}, {"proxy-model": []}),
        ("proxy_admin", "admin", {}, {"proxy-model": []}),
        ("internal_user", "member", {"team_id": ""}, {"proxy-model": []}),
        ("proxy_admin", "admin", {"team_id": ""}, {"proxy-model": []}),
    ],
    ids=[
        "member-scoped-to-team",
        "admin-scoped-to-team",
        "member-unscoped",
        "admin-unscoped",
        "member-empty-team-id",
        "admin-empty-team-id",
    ],
)
def test_model_group_info_scoped_to_a_team_lists_what_that_team_can_call(
    client, auth_as, byok_team_listing, role: str, user_id: str, params: dict[str, str], expected: dict
):
    """An Auto Router for a team picks its tier models from this listing, so with `team_id` it must list the
    team's own models under the names the team calls them, with their capabilities, and drop proxy models
    the team cannot call, while the listing without `team_id` stays what the caller's own key sees."""
    with auth_as(role, user_id=user_id):
        response: Final = client.get("/model_group/info", params=params)

    assert response.status_code == 200, response.text
    assert {group["model_group"]: group["supported_reasoning_efforts"] for group in response.json()["data"]} == expected


def test_model_group_info_scoped_to_a_team_refuses_a_caller_outside_that_team(client, auth_as, byok_team_listing):
    with auth_as("internal_user", user_id="outsider"):
        response: Final = client.get("/model_group/info", params={"team_id": _BYOK_TEAM_ID})

    assert response.status_code == 403, response.text
    assert _BYOK_PUBLIC_NAME not in response.text


# ---------------------------------------------------------------------------
# GET /v2/model/info?exclude_auto_routers
# ---------------------------------------------------------------------------


@pytest.fixture
def mixed_auto_router_router(monkeypatch):
    """Router carrying one ordinary deployment per auto-router strategy plus two plain ones."""
    model_list = [
        {
            "model_name": "gpt-4o-mini",
            "litellm_params": {"model": "openai/gpt-4o-mini"},
            "model_info": {"id": "plain-1", "db_model": False},
        },
        {
            "model_name": "tri-tier-router",
            "litellm_params": {"model": "auto_router/complexity_router"},
            "model_info": {"id": "auto-complexity", "db_model": True},
        },
        {
            "model_name": "support-router",
            "litellm_params": {"model": "auto_router/support-router"},
            "model_info": {"id": "auto-semantic", "db_model": True},
        },
        {
            "model_name": "adaptive-router",
            "litellm_params": {"model": "auto_router/adaptive_router"},
            "model_info": {"id": "auto-adaptive", "db_model": True},
        },
        {
            "model_name": "claude-opus",
            "litellm_params": {"model": "anthropic/claude-opus-4-6"},
            "model_info": {"id": "plain-2", "db_model": False},
        },
    ]
    from unittest.mock import AsyncMock

    router = route_entry_points_to_stubs(MagicMock())
    router.model_list = model_list
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server.proxy_config, "get_config", AsyncMock(return_value={}))
    monkeypatch.setattr(
        proxy_server,
        "_apply_search_filter_to_models",
        AsyncMock(side_effect=lambda all_models, **kw: (all_models, len(all_models))),
    )
    monkeypatch.setattr(proxy_server, "_enrich_model_info_with_litellm_data", lambda model, **kw: model)

    import litellm.proxy.agent_endpoints.model_list_helpers as mlh

    monkeypatch.setattr(mlh, "append_agents_to_model_info", AsyncMock(side_effect=lambda models, **kw: models))
    yield router


def _model_names(payload) -> list:
    return [m["model_name"] for m in payload["data"]]


def test_v2_model_info_includes_auto_routers_by_default(client, auth_as, mixed_auto_router_router):
    """The new param is opt-in; omitting it must not change what any existing caller sees."""
    with auth_as():
        response = client.get("/v2/model/info")
    assert response.status_code == 200
    payload = response.json()
    assert "tri-tier-router" in _model_names(payload)
    assert payload["total_count"] == 5


def test_v2_model_info_excludes_every_auto_router_strategy(client, auth_as, mixed_auto_router_router):
    """All four `auto_router/*` strategies go, not just the semantic one that
    Router._is_auto_router_deployment recognises."""
    with auth_as():
        response = client.get("/v2/model/info", params={"exclude_auto_routers": "true"})
    assert response.status_code == 200
    payload = response.json()
    assert _model_names(payload) == ["gpt-4o-mini", "claude-opus"]


def test_v2_model_info_exclude_auto_routers_shrinks_total_count(client, auth_as, mixed_auto_router_router):
    """The filter must run before the count, or the table pages off a total that
    includes rows it never renders (49 shown, 50 claimed)."""
    with auth_as():
        response = client.get("/v2/model/info", params={"exclude_auto_routers": "true"})
    payload = response.json()
    assert payload["total_count"] == 2
    assert len(payload["data"]) == payload["total_count"]


def test_v2_model_info_exclude_auto_routers_paginates_over_the_filtered_set(client, auth_as, mixed_auto_router_router):
    """Page size applies to the filtered list, so no page silently comes back short."""
    with auth_as():
        response = client.get("/v2/model/info", params={"exclude_auto_routers": "true", "page": 1, "size": 1})
    payload = response.json()
    assert payload["total_count"] == 2
    assert payload["total_pages"] == 2
    assert len(payload["data"]) == 1


# ---------------------------------------------------------------------------
# GET /v2/model/info?blocked
# ---------------------------------------------------------------------------


@pytest.fixture
def routing_status_router(monkeypatch):
    """Router with one paused (blocked) deployment and two active ones.

    The real `_apply_search_filter_to_models` runs (its search path is what
    the combined search+status tests exercise); only the bounded DB fetch is
    stubbed so tests don't need Prisma.
    """
    model_list = [
        {
            "model_name": "paused-model",
            "litellm_params": {"model": "openai/paused-model"},
            "model_info": {"id": "paused-1", "db_model": True, "blocked": True},
        },
        {
            "model_name": "active-model",
            "litellm_params": {"model": "openai/active-model"},
            "model_info": {"id": "active-1", "db_model": True, "blocked": False},
        },
        {
            "model_name": "another-active",
            "litellm_params": {"model": "openai/another-active"},
            "model_info": {"id": "active-2", "db_model": False},
        },
    ]
    from unittest.mock import AsyncMock

    router = route_entry_points_to_stubs(MagicMock())
    router.model_list = model_list
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server.proxy_config, "get_config", AsyncMock(return_value={}))

    async def fake_fetch_db_models_for_search(**kwargs):
        return [], 0

    monkeypatch.setattr(proxy_server, "_fetch_db_models_for_search", fake_fetch_db_models_for_search)
    monkeypatch.setattr(proxy_server, "_enrich_model_info_with_litellm_data", lambda model, **kw: model)

    import litellm.proxy.agent_endpoints.model_list_helpers as mlh

    monkeypatch.setattr(mlh, "append_agents_to_model_info", AsyncMock(side_effect=lambda models, **kw: models))
    yield router


def test_v2_model_info_blocked_filter_returns_only_paused(client, auth_as, routing_status_router):
    """`?blocked=true` keeps just the paused deployments."""
    with auth_as():
        response = client.get("/v2/model/info", params={"blocked": "true"})
    assert response.status_code == 200
    payload = response.json()
    assert _model_names(payload) == ["paused-model"]
    assert payload["total_count"] == 1


def test_v2_model_info_blocked_filter_returns_only_active(client, auth_as, routing_status_router):
    """`?blocked=false` keeps just the active deployments."""
    with auth_as():
        response = client.get("/v2/model/info", params={"blocked": "false"})
    assert response.status_code == 200
    payload = response.json()
    assert _model_names(payload) == ["active-model", "another-active"]
    assert payload["total_count"] == 2


def test_v2_model_info_search_and_blocked_filter_combine(client, auth_as, routing_status_router):
    """`search` + `blocked` compose: matches of the other status are excluded
    and the totals describe exactly the filtered set."""
    with auth_as():
        response = client.get("/v2/model/info", params={"search": "openai", "blocked": "true"})
    assert response.status_code == 200
    payload = response.json()
    assert _model_names(payload) == ["paused-model"]
    assert payload["total_count"] == 1


def test_fetch_db_models_for_search_pushes_blocked_into_the_where(monkeypatch):
    """The bounded DB fetch must filter by routing status itself, or rows of
    the other status consume the page budget before status filtering runs."""
    captured: dict = {}

    class FakeTable:
        async def count(self, where=None):
            captured["count_where"] = where
            return 0

        async def find_many(self, where=None, take=None):
            captured["find_where"] = where
            return []

    class FakeRepository:
        def __init__(self, client):
            self.table = FakeTable()

    monkeypatch.setattr(proxy_server, "ModelRepository", FakeRepository)

    async def run():
        await proxy_server._fetch_db_models_for_search(
            prisma_client=MagicMock(),
            proxy_config=MagicMock(),
            search_lower="openai",
            db_model_ids_in_router=set(),
            router_models_count=0,
            page=1,
            size=50,
            sort_by=None,
            is_byok_outside_caller_teams=lambda info: False,
            blocked=True,
        )

    asyncio.run(run())

    where = captured["count_where"]
    assert {"blocked": True} in where["AND"]
    assert {"blocked": False} not in where["AND"]


def test_v2_model_info_search_matches_litellm_model_name(client, auth_as, monkeypatch):
    """`search` also hits the underlying LiteLLM model name (e.g. a provider
    prefix), not just the public model name."""
    model_list = [
        {
            "model_name": "paused-model",
            "litellm_params": {"model": "openai/paused-model"},
            "model_info": {"id": "paused-1", "db_model": True, "blocked": True},
        },
        {
            "model_name": "active-model",
            "litellm_params": {"model": "openai/active-model"},
            "model_info": {"id": "active-1", "db_model": True, "blocked": False},
        },
    ]
    from unittest.mock import AsyncMock

    router = route_entry_points_to_stubs(MagicMock())
    router.model_list = model_list
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server.proxy_config, "get_config", AsyncMock(return_value={}))

    async def fake_fetch_db_models_for_search(**kwargs):
        return [], 0

    monkeypatch.setattr(proxy_server, "_fetch_db_models_for_search", fake_fetch_db_models_for_search)
    monkeypatch.setattr(proxy_server, "_enrich_model_info_with_litellm_data", lambda model, **kw: model)

    import litellm.proxy.agent_endpoints.model_list_helpers as mlh

    monkeypatch.setattr(mlh, "append_agents_to_model_info", AsyncMock(side_effect=lambda models, **kw: models))

    with auth_as():
        response = client.get("/v2/model/info", params={"search": "openai/paused"})
    assert response.status_code == 200
    assert _model_names(response.json()) == ["paused-model"]


@pytest.mark.asyncio
async def test_model_info_v2_query_sentinel_does_not_filter(monkeypatch, mixed_auto_router_router):
    """Called directly (not through FastAPI) the default arrives as a truthy Query object.
    Guarding on `is True` is what stops every direct-call test from silently filtering."""
    from unittest.mock import AsyncMock

    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server.proxy_config, "get_config", AsyncMock(return_value={}))
    monkeypatch.setattr(
        proxy_server,
        "_apply_search_filter_to_models",
        AsyncMock(side_effect=lambda all_models, **kw: (all_models, len(all_models))),
    )
    monkeypatch.setattr(proxy_server, "_enrich_model_info_with_litellm_data", lambda model, **kw: model)

    import litellm.proxy.agent_endpoints.model_list_helpers as mlh

    monkeypatch.setattr(mlh, "append_agents_to_model_info", AsyncMock(side_effect=lambda models, **kw: models))

    admin = UserAPIKeyAuth(user_id="u", user_role=LitellmUserRoles.PROXY_ADMIN)
    # Deliberately omit exclude_auto_routers, exactly as the pre-existing direct-call tests do.
    resp = await proxy_server.model_info_v2(
        user_api_key_dict=admin,
        model=None,
        user_models_only=False,
        include_team_models=False,
        debug=False,
        page=1,
        size=50,
        search=None,
        modelId=None,
        teamId=None,
        sortBy=None,
        sortOrder="asc",
    )

    assert "tri-tier-router" in [m["model_name"] for m in resp["data"]]


# ---------------------------------------------------------------------------
# GET /v2/model/info?access_group / ?wildcard_only
# ---------------------------------------------------------------------------


@pytest.fixture
def access_group_router(monkeypatch):
    """Router with one sales-team deployment, one wildcard sales-team deployment and one ungrouped one."""
    model_list = [
        {
            "model_name": "gpt-4o-mini",
            "litellm_params": {"model": "openai/gpt-4o-mini"},
            "model_info": {"id": "sales-1", "db_model": False, "access_groups": ["sales-team"]},
        },
        {
            "model_name": "openai/*",
            "litellm_params": {"model": "openai/*"},
            "model_info": {"id": "sales-wildcard", "db_model": False, "access_groups": ["sales-team", "eng"]},
        },
        {
            "model_name": "claude-opus",
            "litellm_params": {"model": "anthropic/claude-opus-4-6"},
            "model_info": {"id": "plain-1", "db_model": False},
        },
    ]
    from unittest.mock import AsyncMock

    router = route_entry_points_to_stubs(MagicMock())
    router.model_list = model_list
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server.proxy_config, "get_config", AsyncMock(return_value={}))
    monkeypatch.setattr(
        proxy_server,
        "_apply_search_filter_to_models",
        AsyncMock(side_effect=lambda all_models, **kw: (all_models, len(all_models))),
    )
    monkeypatch.setattr(proxy_server, "_enrich_model_info_with_litellm_data", lambda model, **kw: model)

    import litellm.proxy.agent_endpoints.model_list_helpers as mlh

    monkeypatch.setattr(mlh, "append_agents_to_model_info", AsyncMock(side_effect=lambda models, **kw: models))
    yield router


def test_v2_model_info_without_new_filters_returns_everything(client, auth_as, access_group_router):
    with auth_as():
        response = client.get("/v2/model/info")
    payload = response.json()
    assert payload["total_count"] == 3
    assert len(payload["data"]) == 3


@pytest.mark.parametrize(
    ("params", "enriched_ids"),
    [
        ({"page": 2, "size": 1}, ["sales-wildcard"]),
        ({"page": 2, "size": 1, "sortBy": "model_name"}, ["sales-1"]),
        ({"page": 2, "size": 1, "sortBy": "costs"}, ["sales-1", "sales-wildcard", "plain-1"]),
    ],
)
def test_v2_model_info_enriches_the_returned_page_unless_the_sort_reads_enriched_fields(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    access_group_router: None,
    monkeypatch: pytest.MonkeyPatch,
    params: Mapping[str, int | str],
    enriched_ids: list[str],
) -> None:
    seen: Final[list[str]] = []

    def enrich(model: Mapping[str, Mapping[str, str]], **kw: object) -> dict[str, object]:
        seen.append(model["model_info"]["id"])
        return {**model, "enriched": True}

    monkeypatch.setattr(proxy_server, "_enrich_model_info_with_litellm_data", enrich)
    with auth_as():
        payload: Final[Mapping[str, list[dict[str, object]] | int]] = client.get("/v2/model/info", params=params).json()
    rows: Final = payload["data"]
    assert isinstance(rows, list)
    assert [row.get("enriched") for row in rows] == [True], payload
    assert payload["total_count"] == 3
    assert seen == enriched_ids, "cost-map enrichment must run for the returned page only, not every deployment"


def test_v2_model_info_debug_log_omits_credentials_of_rows_outside_the_page(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    access_group_router: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    header_value: Final = "-".join(["opaque", "upstream", "token"])
    proxy_server.llm_model_list[0]["litellm_params"]["extra_headers"] = {"X-Auth-Token": header_value}
    logged: Final[list[str]] = []

    def record(msg: str, *args: object, **kw: object) -> None:
        logged.append(msg % args)

    monkeypatch.setattr(proxy_server.verbose_proxy_logger, "debug", record)
    with auth_as():
        payload: Final[dict[str, list[dict[str, dict[str, str]]]]] = client.get(
            "/v2/model/info", params={"page": 2, "size": 1}
        ).json()
    assert [row["model_info"]["id"] for row in payload["data"]] == ["sales-wildcard"], payload
    assert header_value not in "\n".join(logged), "rows left unmasked for a later page must not reach the debug log"


def test_v2_model_info_access_group_filters_rows_and_total(client, auth_as, access_group_router):
    """The table pages off total_count, so the filter must shrink the total, not only the page."""
    with auth_as():
        response = client.get("/v2/model/info", params={"access_group": "sales-team"})
    payload = response.json()
    assert _model_names(payload) == ["gpt-4o-mini", "openai/*"]
    assert payload["total_count"] == 2


def test_v2_model_info_unknown_access_group_is_empty(client, auth_as, access_group_router):
    with auth_as():
        response = client.get("/v2/model/info", params={"access_group": "nobody"})
    payload = response.json()
    assert payload["data"] == []
    assert payload["total_count"] == 0


def test_v2_model_info_wildcard_only_filters_rows_and_total(client, auth_as, access_group_router):
    with auth_as():
        response = client.get("/v2/model/info", params={"wildcard_only": "true"})
    payload = response.json()
    assert _model_names(payload) == ["openai/*"]
    assert payload["total_count"] == 1


def test_v2_model_info_access_group_paginates_over_the_filtered_set(client, auth_as, access_group_router):
    with auth_as():
        response = client.get("/v2/model/info", params={"access_group": "sales-team", "page": 2, "size": 1})
    payload = response.json()
    assert _model_names(payload) == ["openai/*"]
    assert payload["total_count"] == 2
    assert payload["total_pages"] == 2
