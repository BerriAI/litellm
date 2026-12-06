"""
Tests for the opt-in health filter on the model listing endpoints: the
per-request `healthy_only` query parameter and the proxy-wide
`general_settings.model_list_healthy_only` setting, across GET /v1/models
(`model_list`), GET /v1/models/{id} (`model_info`) and GET /v1/model/info
(`model_info_v1`), plus `general_settings.model_metadata_healthy_only`, which
narrows GET /model_group/info and the /v1/model/info filter to single deployments.
"""

import json
import time
from unittest.mock import DEFAULT, AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from litellm import Router
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.common_utils.healthy_model_filter import without_unhealthy_deployment_rows

HEALTHY_ONLY_SETTING = {"model_list_healthy_only": True}


@pytest.fixture
def patched_model_list(monkeypatch):
    """Stub router + utility helpers used by `model_list`."""
    from litellm.proxy import utils as proxy_utils

    router = MagicMock()
    router.get_fully_blocked_model_names = MagicMock(return_value=set())
    router.health.return_value.fully_blocked_model_names = MagicMock(return_value=set())
    router.health.return_value.fully_unhealthy_model_names = AsyncMock(
        return_value={"claude-sonnet"}
    )

    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})

    async def _fake_get_available_models_for_user(**kwargs):
        return ["gpt-4", "claude-sonnet"]

    monkeypatch.setattr(
        proxy_utils,
        "get_available_models_for_user",
        _fake_get_available_models_for_user,
    )

    def _fake_create_model_info_response(model_id, provider="openai", **kwargs):
        return {"id": model_id, "object": "model", "created": 0, "owned_by": provider}

    monkeypatch.setattr(
        proxy_utils, "create_model_info_response", _fake_create_model_info_response
    )

    return router


@pytest.fixture
def patched_model_info_v1(monkeypatch):
    """Stub router + globals used by the `/v1/model/info` list path."""
    healthy_row = {
        "model_name": "gpt-4",
        "litellm_params": {"model": "gpt-4"},
        "model_info": {"id": "healthy-id", "db_model": False},
    }
    unhealthy_row = {
        "model_name": "claude-sonnet",
        "litellm_params": {"model": "anthropic/claude-sonnet"},
        "model_info": {"id": "unhealthy-id", "db_model": False},
    }
    router = MagicMock()
    router.model_list = [healthy_row, unhealthy_row]
    router.get_model_list_from_model_alias.return_value = []
    router.get_model_names.return_value = ["gpt-4", "claude-sonnet"]
    router.get_model_access_groups.return_value = {}
    registry = router.registry.return_value
    registry.all.return_value = router.model_list
    registry.deployments.side_effect = lambda *_, source="group", **__: [] if source == "alias" else DEFAULT
    registry.names.return_value = ["gpt-4", "claude-sonnet"]
    registry.access_groups.return_value = {}
    router.health.return_value.fully_blocked_model_names = MagicMock(return_value=set())
    router.health.return_value.fully_unhealthy_model_names = AsyncMock(return_value={"claude-sonnet"})

    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.model_list)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "_enrich_model_info_with_litellm_data", lambda model, **kw: model)
    return router


def _admin_key() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="sk-test",
        user_id="u",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        team_models=[],
    )


@pytest.mark.asyncio
async def test_model_list_healthy_only_hides_fully_unhealthy_models(
    patched_model_list,
):
    response = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        healthy_only=True,
    )
    assert [m["id"] for m in response["data"]] == ["gpt-4"]


@pytest.mark.asyncio
async def test_model_list_default_keeps_unhealthy_models(patched_model_list):
    response = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )
    assert [m["id"] for m in response["data"]] == ["gpt-4", "claude-sonnet"]
    patched_model_list.health.return_value.fully_unhealthy_model_names.assert_not_awaited()


@pytest.mark.asyncio
async def test_model_list_healthy_only_applies_to_scope_expand(
    patched_model_list, monkeypatch
):
    from litellm.proxy.auth import model_checks
    from litellm.proxy.management_endpoints import common_utils

    async def _fake_admin(**kwargs):
        return True

    monkeypatch.setattr(common_utils, "user_has_admin_privileges", _fake_admin)
    monkeypatch.setattr(
        model_checks,
        "get_complete_model_list",
        lambda **kwargs: ["gpt-4", "claude-sonnet"],
    )
    patched_model_list.get_model_names = MagicMock(
        return_value=["gpt-4", "claude-sonnet"]
    )
    patched_model_list.get_model_access_groups = MagicMock(return_value={})

    response = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        scope="expand",
        healthy_only=True,
    )
    assert [m["id"] for m in response["data"]] == ["gpt-4"]


@pytest.mark.asyncio
async def test_model_list_general_setting_hides_unhealthy_models(patched_model_list, monkeypatch):
    """`model_list_healthy_only: true` filters callers that pass no query param."""
    monkeypatch.setattr(proxy_server, "general_settings", HEALTHY_ONLY_SETTING)

    response = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )
    assert [m["id"] for m in response["data"]] == ["gpt-4"]


@pytest.mark.asyncio
async def test_model_list_general_setting_applies_to_scope_expand(patched_model_list, monkeypatch):
    from litellm.proxy.auth import model_checks
    from litellm.proxy.management_endpoints import common_utils

    async def _fake_admin(**kwargs):
        return True

    monkeypatch.setattr(common_utils, "user_has_admin_privileges", _fake_admin)
    monkeypatch.setattr(
        model_checks,
        "get_complete_model_list",
        lambda **kwargs: ["gpt-4", "claude-sonnet"],
    )
    monkeypatch.setattr(proxy_server, "general_settings", HEALTHY_ONLY_SETTING)
    patched_model_list.get_model_names = MagicMock(return_value=["gpt-4", "claude-sonnet"])
    patched_model_list.get_model_access_groups = MagicMock(return_value={})

    response = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        scope="expand",
    )
    assert [m["id"] for m in response["data"]] == ["gpt-4"]


@pytest.mark.asyncio
async def test_model_list_general_setting_false_keeps_unhealthy_models(patched_model_list, monkeypatch):
    """Explicit `false` must behave exactly like the unset default."""
    monkeypatch.setattr(proxy_server, "general_settings", {"model_list_healthy_only": False})

    response = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )
    assert [m["id"] for m in response["data"]] == ["gpt-4", "claude-sonnet"]
    patched_model_list.health.return_value.fully_unhealthy_model_names.assert_not_awaited()


@pytest.mark.asyncio
async def test_model_list_non_boolean_general_setting_does_not_filter(patched_model_list, monkeypatch):
    """A quoted YAML value is not a bool; never filter on an ambiguous value."""
    monkeypatch.setattr(proxy_server, "general_settings", {"model_list_healthy_only": "true"})

    response = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )
    assert [m["id"] for m in response["data"]] == ["gpt-4", "claude-sonnet"]
    patched_model_list.health.return_value.fully_unhealthy_model_names.assert_not_awaited()


@pytest.mark.asyncio
async def test_model_list_blocked_models_hidden_without_health_filter(
    patched_model_list,
):
    """Blocked-model hiding is independent of the health filter."""
    patched_model_list.health.return_value.fully_blocked_model_names = MagicMock(return_value={"gpt-4"})

    response = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )
    assert [m["id"] for m in response["data"]] == ["claude-sonnet"]


@pytest.mark.asyncio
async def test_model_list_no_router_does_not_filter(patched_model_list, monkeypatch):
    """No router means no health state; fail open rather than hiding everything."""
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(proxy_server, "general_settings", HEALTHY_ONLY_SETTING)

    response = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )
    assert [m["id"] for m in response["data"]] == ["gpt-4", "claude-sonnet"]


@pytest.mark.asyncio
async def test_model_list_general_setting_no_health_state_keeps_all_models(patched_model_list, monkeypatch):
    """Setting on but no background health checks running: hide nothing."""
    monkeypatch.setattr(proxy_server, "general_settings", HEALTHY_ONLY_SETTING)
    patched_model_list.health.return_value.fully_unhealthy_model_names = AsyncMock(return_value=set())

    response = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )
    assert [m["id"] for m in response["data"]] == ["gpt-4", "claude-sonnet"]


@pytest.mark.asyncio
async def test_retrieve_model_general_setting_hides_unhealthy_model(patched_model_list, monkeypatch):
    """GET /v1/models/{id} must not serve a model the listing hides."""
    monkeypatch.setattr(proxy_server, "general_settings", HEALTHY_ONLY_SETTING)

    with pytest.raises(HTTPException) as exc_info:
        await proxy_server.model_info(
            model_id="claude-sonnet",
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )
    assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_retrieve_model_default_serves_unhealthy_model(patched_model_list, monkeypatch):
    """Without the opt-in, retrieve keeps serving unhealthy models."""
    import litellm

    deployment = MagicMock()
    deployment.litellm_params.model = "anthropic/claude-sonnet"
    patched_model_list.get_deployment_by_model_group_name.return_value = deployment
    monkeypatch.setattr(litellm, "get_llm_provider", lambda model: (model, "anthropic", None, None))

    response = await proxy_server.model_info(
        model_id="claude-sonnet",
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )
    assert response["id"] == "claude-sonnet"
    patched_model_list.health.return_value.fully_unhealthy_model_names.assert_not_awaited()


@pytest.mark.asyncio
async def test_model_info_v1_healthy_only_hides_unhealthy_deployments(
    patched_model_info_v1,
):
    response = await proxy_server.model_info_v1(
        user_api_key_dict=_admin_key(),
        litellm_model_id=None,
        healthy_only=True,
    )
    assert [m["model_name"] for m in json.loads(response.body)["data"]] == ["gpt-4"]


@pytest.mark.asyncio
async def test_model_info_v1_general_setting_hides_unhealthy_deployments(patched_model_info_v1, monkeypatch):
    monkeypatch.setattr(proxy_server, "general_settings", HEALTHY_ONLY_SETTING)

    response = await proxy_server.model_info_v1(
        user_api_key_dict=_admin_key(),
        litellm_model_id=None,
    )
    assert [m["model_name"] for m in json.loads(response.body)["data"]] == ["gpt-4"]


@pytest.mark.asyncio
async def test_model_info_v1_default_keeps_unhealthy_deployments(
    patched_model_info_v1,
):
    response = await proxy_server.model_info_v1(
        user_api_key_dict=_admin_key(),
        litellm_model_id=None,
    )
    assert [m["model_name"] for m in json.loads(response.body)["data"]] == ["gpt-4", "claude-sonnet"]
    patched_model_info_v1.health.return_value.fully_unhealthy_model_names.assert_not_awaited()


@pytest.mark.asyncio
async def test_model_info_v1_litellm_model_id_lookup_ignores_health_filter(patched_model_info_v1, monkeypatch):
    """The by-id lookup backs the dashboard's model detail view; turning the
    proxy-wide filter on must not make an unhealthy model unopenable there."""
    monkeypatch.setattr(proxy_server, "general_settings", HEALTHY_ONLY_SETTING)
    deployment = MagicMock()
    deployment.model_dump.return_value = {
        "model_name": "claude-sonnet",
        "litellm_params": {"model": "anthropic/claude-sonnet"},
        "model_info": {"id": "unhealthy-id"},
    }
    patched_model_info_v1.registry.return_value.deployment.return_value = deployment

    response = await proxy_server.model_info_v1(
        user_api_key_dict=_admin_key(),
        litellm_model_id="unhealthy-id",
    )
    assert [m["model_name"] for m in json.loads(response.body)["data"]] == ["claude-sonnet"]


METADATA_HEALTHY_ONLY_SETTING = {"model_metadata_healthy_only": True}


def _local_deployment(deployment_id: str, model: str, max_input_tokens: int) -> dict[str, object]:
    return {
        "model_name": "active_model",
        "litellm_params": {"model": model, "api_key": "sk-fake", "api_base": f"http://{deployment_id}:8000/v1"},
        "model_info": {"id": deployment_id, "max_input_tokens": max_input_tokens, "max_output_tokens": 32768},
    }


def _unhealthy(*deployment_ids: str) -> dict[str, dict[str, object]]:
    return {i: {"is_healthy": False, "timestamp": time.time(), "reason": "probe failed"} for i in deployment_ids}


@pytest.fixture
def shared_gpu_router(monkeypatch) -> Router:
    """Two mutually exclusive local backends published under one model name, as in the issue."""
    router = Router(
        model_list=[
            _local_deployment("llama-cpp", "openai/local-llama", 262144),
            _local_deployment("vllm", "hosted_vllm/local-qwen", 524288),
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.registry().all())
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "general_settings", METADATA_HEALTHY_ONLY_SETTING)
    monkeypatch.setattr(proxy_server, "user_model", None)
    return router


async def _active_model_group(router: Router, *unhealthy_ids: str) -> dict[str, object]:
    router.health().health_checks.set_deployment_health_states(_unhealthy(*unhealthy_ids))  # pyright: ignore[reportArgumentType]  # health states
    response = await proxy_server.model_group_info(user_api_key_dict=_admin_key(), model_group="active_model")
    [row] = response["data"]
    return row.model_dump()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unhealthy_id", "providers", "max_input_tokens"),
    [("vllm", ["openai"], 262144), ("llama-cpp", ["hosted_vllm"], 524288)],
)
async def test_model_group_info_describes_only_the_healthy_deployment(
    shared_gpu_router, unhealthy_id, providers, max_input_tokens
):
    row = await _active_model_group(shared_gpu_router, unhealthy_id)

    assert (row["providers"], row["max_input_tokens"]) == (providers, max_input_tokens), row


@pytest.mark.asyncio
async def test_model_group_info_follows_the_backend_that_is_up_after_a_swap(shared_gpu_router):
    before_swap = await _active_model_group(shared_gpu_router, "vllm")
    shared_gpu_router.health().health_checks.set_deployment_health_states(
        {"vllm": {"is_healthy": True, "timestamp": time.time(), "reason": ""}}
    )
    after_swap = await _active_model_group(shared_gpu_router, "llama-cpp")

    assert (before_swap["max_input_tokens"], after_swap["max_input_tokens"]) == (262144, 524288)


@pytest.mark.asyncio
async def test_model_group_info_merges_every_deployment_without_the_setting(shared_gpu_router, monkeypatch):
    monkeypatch.setattr(proxy_server, "general_settings", {"model_list_healthy_only": True})

    row = await _active_model_group(shared_gpu_router, "vllm")

    assert (sorted(row["providers"]), row["max_input_tokens"]) == (["hosted_vllm", "openai"], 524288), row


@pytest.mark.asyncio
async def test_model_group_info_keeps_every_deployment_when_none_is_healthy(shared_gpu_router):
    row = await _active_model_group(shared_gpu_router, "vllm", "llama-cpp")

    assert (sorted(row["providers"]), row["max_input_tokens"]) == (["hosted_vllm", "openai"], 524288), row


async def _model_info_v1_ids(healthy_only: bool) -> list[str]:
    response = await proxy_server.model_info_v1(
        user_api_key_dict=_admin_key(), litellm_model_id=None, healthy_only=healthy_only
    )
    return [m["model_info"]["id"] for m in json.loads(response.body)["data"]]


@pytest.mark.asyncio
async def test_model_info_v1_healthy_only_hides_the_unhealthy_deployment_of_a_served_model(shared_gpu_router):
    shared_gpu_router.health().health_checks.set_deployment_health_states(_unhealthy("vllm"))  # pyright: ignore[reportArgumentType]  # health states

    assert await _model_info_v1_ids(healthy_only=True) == ["llama-cpp"]


@pytest.mark.asyncio
async def test_model_info_v1_keeps_unhealthy_deployments_without_healthy_only(shared_gpu_router):
    shared_gpu_router.health().health_checks.set_deployment_health_states(_unhealthy("vllm"))  # pyright: ignore[reportArgumentType]  # health states

    assert await _model_info_v1_ids(healthy_only=False) == ["llama-cpp", "vllm"]


@pytest.mark.asyncio
async def test_model_info_v1_by_id_lookup_still_serves_the_unhealthy_deployment(shared_gpu_router):
    shared_gpu_router.health().health_checks.set_deployment_health_states(_unhealthy("vllm"))  # pyright: ignore[reportArgumentType]  # health states

    response = await proxy_server.model_info_v1(
        user_api_key_dict=_admin_key(), litellm_model_id="vllm", healthy_only=True
    )

    assert [m["model_info"]["id"] for m in json.loads(response.body)["data"]] == ["vllm"]


def test_unhealthy_deployment_rows_are_dropped_only_where_their_model_keeps_a_healthy_one():
    rows = (
        {"model_name": "active_model", "model_info": {"id": "llama-cpp"}},
        {"model_name": "active_model", "model_info": {"id": "vllm"}},
        {"model_name": "solo", "model_info": {"id": "solo-down"}},
    )

    kept = without_unhealthy_deployment_rows(rows, frozenset({"vllm", "solo-down"}))

    assert kept == (rows[0], rows[2])
