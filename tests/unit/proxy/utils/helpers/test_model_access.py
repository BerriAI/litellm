import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from fastapi import HTTPException

import litellm
from litellm import ModelResponse, Router
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.agent_endpoints.auth.agent_access_groups import CeilingResolver
from litellm.proxy.auth.model_checks import ModelListing
from litellm.types.router import RouterModelGroupAliasItem
from litellm.proxy.utils import (
    create_model_info_response,
    get_available_models_for_user,
    hash_token,
    is_known_model,
    is_known_vector_store_index,
    model_dump_with_preserved_fields,
    validate_model_access,
)


def normalize(value):
    return value


def _router_with_models(model_names):
    router = MagicMock()
    router.registry.return_value.names.return_value = model_names
    router.registry.return_value.access_groups.return_value = {}
    return router


def test_is_known_model_happy_path_returns_true_when_in_router():
    router = _router_with_models(["gpt-4o", "claude-haiku"])
    summary = {
        "result": is_known_model("gpt-4o", router),
        "model": "gpt-4o",
        "router_models": ["gpt-4o", "claude-haiku"],
    }
    assert summary == {
        "result": True,
        "model": "gpt-4o",
        "router_models": ["gpt-4o", "claude-haiku"],
    }


def test_is_known_model_returns_false_when_not_in_router():
    router = _router_with_models(["gpt-4o"])
    summary = {
        "result": is_known_model("claude-haiku", router),
        "model": "claude-haiku",
        "router_models": ["gpt-4o"],
    }
    assert summary == {
        "result": False,
        "model": "claude-haiku",
        "router_models": ["gpt-4o"],
    }


def test_is_known_model_error_path_none_model():
    router = _router_with_models(["gpt-4o"])
    assert is_known_model(None, router) is False


def test_is_known_model_error_path_none_router():
    assert is_known_model("gpt-4o", None) is False


def test_is_known_vector_store_index_happy_path(monkeypatch):
    registry = MagicMock()
    registry.get_vector_store_indexes.return_value = ["index-a", "index-b"]
    monkeypatch.setattr(litellm, "vector_store_index_registry", registry)
    summary = {
        "result": is_known_vector_store_index("index-a"),
        "indexes": ["index-a", "index-b"],
        "input": "index-a",
    }
    assert summary == {
        "result": True,
        "indexes": ["index-a", "index-b"],
        "input": "index-a",
    }


def test_is_known_vector_store_index_returns_false_when_missing(monkeypatch):
    registry = MagicMock()
    registry.get_vector_store_indexes.return_value = ["index-a"]
    monkeypatch.setattr(litellm, "vector_store_index_registry", registry)
    summary = {
        "result": is_known_vector_store_index("missing"),
        "indexes": ["index-a"],
        "input": "missing",
    }
    assert summary == {
        "result": False,
        "indexes": ["index-a"],
        "input": "missing",
    }


def test_is_known_vector_store_index_error_path_no_registry(monkeypatch):
    monkeypatch.setattr(litellm, "vector_store_index_registry", None)
    assert is_known_vector_store_index("anything") is False


def test_create_model_info_response_happy_path_no_metadata():
    result = create_model_info_response(model_id="gpt-4o", provider="openai")
    snapshot = {
        "id": result["id"],
        "object": result["object"],
        "owned_by": result["owned_by"],
        "created_is_int": isinstance(result["created"], int),
        "metadata_absent": "metadata" not in result,
        "max_input_tokens_positive_int": isinstance(result["max_input_tokens"], int) and result["max_input_tokens"] > 0,
        "max_output_tokens_positive_int": isinstance(result["max_output_tokens"], int)
        and result["max_output_tokens"] > 0,
    }
    assert snapshot == {
        "id": "gpt-4o",
        "object": "model",
        "owned_by": "openai",
        "created_is_int": True,
        "metadata_absent": True,
        "max_input_tokens_positive_int": True,
        "max_output_tokens_positive_int": True,
    }


def test_create_model_info_response_with_metadata_default_general(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.auth.model_checks.get_all_fallbacks",
        lambda **_kwargs: [{"model": "fallback-1"}],
    )
    result = create_model_info_response(
        model_id="gpt-4o",
        provider="openai",
        include_metadata=True,
    )
    snapshot = {
        "id": result["id"],
        "owned_by": result["owned_by"],
        "object": result["object"],
        "fallbacks": result["metadata"]["fallbacks"],
    }
    assert snapshot == {
        "id": "gpt-4o",
        "owned_by": "openai",
        "object": "model",
        "fallbacks": [{"model": "fallback-1"}],
    }


def test_create_model_info_response_with_explicit_fallback_type(monkeypatch):
    captured = {}

    def _capture(model, llm_router, fallback_type):
        captured["fallback_type"] = fallback_type
        return ["x"]

    monkeypatch.setattr("litellm.proxy.auth.model_checks.get_all_fallbacks", _capture)
    result = create_model_info_response(
        model_id="gpt-4o",
        provider="openai",
        include_metadata=True,
        fallback_type="context_window",
    )
    snapshot = {
        "id": result["id"],
        "fallbacks": result["metadata"]["fallbacks"],
        "captured_fallback_type": captured["fallback_type"],
        "owned_by": result["owned_by"],
    }
    assert snapshot == {
        "id": "gpt-4o",
        "fallbacks": ["x"],
        "captured_fallback_type": "context_window",
        "owned_by": "openai",
    }


def test_create_model_info_response_invalid_fallback_type_raises():
    with pytest.raises(HTTPException) as exc_info:
        create_model_info_response(
            model_id="gpt-4o",
            provider="openai",
            include_metadata=True,
            fallback_type="bogus",
        )
    assert exc_info.value.status_code == 400
    assert "Invalid fallback_type" in str(exc_info.value.detail)


def test_validate_model_access_happy_path_single_model_in_list():
    summary = {
        "result": validate_model_access("gpt-4o", ["gpt-4o", "claude-haiku"]),
        "model": "gpt-4o",
        "available": ["gpt-4o", "claude-haiku"],
    }
    assert summary == {
        "result": None,
        "model": "gpt-4o",
        "available": ["gpt-4o", "claude-haiku"],
    }


def test_validate_model_access_happy_path_batch_all_accessible():
    summary = {
        "result": validate_model_access("gpt-4o,claude-haiku", ["gpt-4o", "claude-haiku", "gemini"]),
        "input": "gpt-4o,claude-haiku",
        "available": ["gpt-4o", "claude-haiku", "gemini"],
    }
    assert summary == {
        "result": None,
        "input": "gpt-4o,claude-haiku",
        "available": ["gpt-4o", "claude-haiku", "gemini"],
    }


def test_validate_model_access_single_model_not_accessible_raises():
    with pytest.raises(HTTPException) as exc_info:
        validate_model_access("missing-model", ["gpt-4o"])
    assert exc_info.value.status_code == 404
    assert "missing-model" in str(exc_info.value.detail)


def test_validate_model_access_batch_partial_inaccessible_raises():
    with pytest.raises(HTTPException) as exc_info:
        validate_model_access("gpt-4o,unknown-x", ["gpt-4o"])
    assert exc_info.value.status_code == 404
    assert "unknown-x" in str(exc_info.value.detail)
    assert "gpt-4o" not in str(exc_info.value.detail).split("not accessible:")[1]


def _make_model_response():
    return ModelResponse(
        id="resp-123",
        choices=[
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "do_thing", "arguments": "{}"},
                        }
                    ],
                },
                "index": 0,
                "finish_reason": "tool_calls",
            }
        ],
        model="gpt-4o",
    )


def test_model_dump_with_preserved_fields_restores_none_content():
    resp = _make_model_response()
    result = model_dump_with_preserved_fields(resp)
    message = result["choices"][0]["message"]
    snapshot = {
        "content_is_none": message["content"] is None,
        "role": message["role"],
        "has_tool_calls": "tool_calls" in message,
        "model": result["model"],
    }
    assert snapshot == {
        "content_is_none": True,
        "role": "assistant",
        "has_tool_calls": True,
        "model": "gpt-4o",
    }


def test_model_dump_with_preserved_fields_no_choices_returns_plain_dump():
    class _Bare:
        def model_dump(self, **_kwargs):
            return {"id": "x", "object": "y", "extra": "z"}

    bare = _Bare()
    result = model_dump_with_preserved_fields(bare)
    assert result == {"id": "x", "object": "y", "extra": "z"}


def test_model_dump_with_preserved_fields_error_path_invalid_obj_raises():
    with pytest.raises(AttributeError):
        model_dump_with_preserved_fields(None)


@pytest.mark.asyncio
async def test_get_available_models_for_user_happy_path_returns_complete_list(
    monkeypatch,
):
    monkeypatch.setattr(
        "litellm.proxy.auth.model_checks.get_key_models",
        lambda **_k: ["gpt-4o"],
    )
    monkeypatch.setattr(
        "litellm.proxy.auth.model_checks.get_team_models",
        lambda **_k: ["claude-haiku"],
    )
    monkeypatch.setattr(
        "litellm.proxy.auth.model_checks.get_complete_model_listing",
        lambda **_k: ModelListing(("gpt-4o", "claude-haiku", "gemini")),
    )
    router = _router_with_models(["gpt-4o", "claude-haiku", "gemini"])
    user_api_key_dict = UserAPIKeyAuth(
        api_key="sk-test-key",
        user_id="user-1",
        team_id=None,
        team_models=[],
    )
    result = await get_available_models_for_user(
        user_api_key_dict=user_api_key_dict,
        llm_router=router,
        general_settings={},
        user_model=None,
    )
    summary = {
        "result_sorted": sorted(result),
        "count": len(result),
        "user_id": user_api_key_dict.user_id,
        "router_set": True,
    }
    assert summary == {
        "result_sorted": ["claude-haiku", "gemini", "gpt-4o"],
        "count": 3,
        "user_id": "user-1",
        "router_set": True,
    }


@pytest.mark.asyncio
async def test_get_available_models_for_user_with_none_router(monkeypatch):
    monkeypatch.setattr(
        "litellm.proxy.auth.model_checks.get_key_models",
        lambda **_k: [],
    )
    monkeypatch.setattr(
        "litellm.proxy.auth.model_checks.get_team_models",
        lambda **_k: [],
    )
    monkeypatch.setattr(
        "litellm.proxy.auth.model_checks.get_complete_model_listing",
        lambda **_k: ModelListing(("user-model",)),
    )
    user_api_key_dict = UserAPIKeyAuth(
        api_key="sk-test-key",
        user_id="user-1",
        team_id=None,
        team_models=[],
    )
    result = await get_available_models_for_user(
        user_api_key_dict=user_api_key_dict,
        llm_router=None,
        general_settings={},
        user_model="user-model",
    )
    summary = {
        "result": result,
        "router_is_none": True,
        "user_model": "user-model",
        "count": len(result),
    }
    assert summary == {
        "result": ["user-model"],
        "router_is_none": True,
        "user_model": "user-model",
        "count": 1,
    }


@pytest.mark.asyncio
async def test_get_available_models_for_user_error_path_complete_list_raises(
    monkeypatch,
):
    monkeypatch.setattr(
        "litellm.proxy.auth.model_checks.get_key_models",
        lambda **_k: [],
    )
    monkeypatch.setattr(
        "litellm.proxy.auth.model_checks.get_team_models",
        lambda **_k: [],
    )

    def _boom(**_kwargs):
        raise RuntimeError("downstream failure")

    monkeypatch.setattr("litellm.proxy.auth.model_checks.get_complete_model_listing", _boom)
    user_api_key_dict = UserAPIKeyAuth(
        api_key="sk-test-key",
        user_id="user-1",
        team_id=None,
        team_models=[],
    )
    with pytest.raises(RuntimeError):
        await get_available_models_for_user(
            user_api_key_dict=user_api_key_dict,
            llm_router=None,
            general_settings={},
            user_model=None,
        )


@pytest.mark.asyncio
async def test_get_available_models_for_user_resolves_team_access_group_models(
    monkeypatch,
):
    from litellm.models.access_group import LiteLLM_AccessGroupTable
    from litellm.models.team import LiteLLM_TeamTableCachedObj

    team = LiteLLM_TeamTableCachedObj(
        team_id="team-1",
        models=["no-default-models"],
        access_group_ids=["ag-1"],
    )
    access_group = LiteLLM_AccessGroupTable(
        access_group_id="ag-1",
        access_group_name="repro-group",
        access_model_names=["model-a", "model-b"],
        assigned_team_ids=["team-1"],
    )

    async def _get_team_object(**_kwargs):
        return team

    async def _get_access_object(**_kwargs):
        return access_group

    monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_team_object", _get_team_object)
    monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_access_object", _get_access_object)

    result = await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(
            api_key="sk-test-key",
            user_id="user-1",
            team_id="team-1",
            models=["all-team-models"],
            team_models=["no-default-models"],
        ),
        llm_router=_router_with_models(["model-a", "model-b", "model-c"]),
        general_settings={},
        user_model=None,
        prisma_client=MagicMock(),
        proxy_logging_obj=MagicMock(),
        user_api_key_cache=MagicMock(),
    )
    assert sorted(result) == ["model-a", "model-b"]


@pytest.mark.asyncio
async def test_get_available_models_for_user_lists_team_access_group_models_only_where_auth_grants_them(
    monkeypatch,
):
    from litellm.models.access_group import LiteLLM_AccessGroupTable
    from litellm.models.team import LiteLLM_TeamTableCachedObj
    from litellm.proxy._types import Member

    teams = {
        "team-1": LiteLLM_TeamTableCachedObj(team_id="team-1", models=["model-a"], access_group_ids=["ag-1"]),
        "team-2": LiteLLM_TeamTableCachedObj(
            team_id="team-2", models=["model-c"], members_with_roles=[Member(user_id="user-1", role="user")]
        ),
    }

    async def _get_team_object(team_id: str, **_kwargs):
        return teams[team_id]

    async def _get_access_object(**_kwargs):
        return LiteLLM_AccessGroupTable(
            access_group_id="ag-1",
            access_group_name="team-group",
            access_model_names=["model-b"],
            assigned_team_ids=["team-1"],
        )

    monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_team_object", _get_team_object)
    monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_access_object", _get_access_object)

    async def _list_for(key_models: list[str], config: dict[str, list[str]] | None = None, team_id: str | None = None):
        return sorted(
            await get_available_models_for_user(
                user_api_key_dict=UserAPIKeyAuth(
                    api_key="sk-test-key",
                    user_id="user-1",
                    team_id="team-1",
                    models=key_models,
                    team_models=["model-a"],
                    config=config or {},
                ),
                llm_router=_router_with_models(["model-a", "model-b", "model-c"]),
                general_settings={},
                user_model=None,
                prisma_client=MagicMock(),
                proxy_logging_obj=MagicMock(),
                user_api_key_cache=MagicMock(),
                team_id=team_id,
            )
        )

    assert await _list_for(["model-a"]) == ["model-a"]
    assert await _list_for(["model-a"], team_id="team-1") == ["model-a"]
    assert await _list_for(["model-a"], team_id="team-2") == ["model-c"]
    assert await _list_for(["model-a"], config={"model_list": []}) == ["model-a"]
    assert await _list_for(["all-team-models"]) == ["model-a", "model-b"]
    assert await _list_for([]) == ["model-a", "model-b"]


@pytest.mark.asyncio
async def test_get_available_models_for_user_without_access_groups_grants_nothing(
    monkeypatch,
):
    from litellm.models.team import LiteLLM_TeamTableCachedObj

    async def _get_team_object(**_kwargs):
        return LiteLLM_TeamTableCachedObj(team_id="team-1", models=["no-default-models"])

    monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_team_object", _get_team_object)

    result = await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(
            api_key="sk-test-key",
            user_id="user-1",
            team_id="team-1",
            models=["all-team-models"],
            team_models=["no-default-models"],
        ),
        llm_router=_router_with_models(["model-a", "model-b"]),
        general_settings={},
        user_model=None,
        prisma_client=MagicMock(),
        proxy_logging_obj=MagicMock(),
        user_api_key_cache=MagicMock(),
    )
    assert result == []


@pytest.mark.asyncio
async def test_get_available_models_for_user_resolves_key_access_group_models(
    monkeypatch,
):
    from litellm.models.access_group import LiteLLM_AccessGroupTable
    from litellm.models.team import LiteLLM_TeamTableCachedObj

    async def _get_team_object(**_kwargs):
        return LiteLLM_TeamTableCachedObj(team_id="team-1", models=["no-default-models"])

    async def _get_access_object(**_kwargs):
        return LiteLLM_AccessGroupTable(
            access_group_id="ag-1",
            access_group_name="key-group",
            access_model_names=["model-b"],
            assigned_key_ids=[hash_token("sk-test-key")],
        )

    monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_team_object", _get_team_object)
    monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_access_object", _get_access_object)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", MagicMock())

    result = await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(
            api_key="sk-test-key",
            user_id="user-1",
            team_id="team-1",
            models=["no-default-models"],
            team_models=["no-default-models"],
            access_group_ids=["ag-1"],
        ),
        llm_router=_router_with_models(["model-a", "model-b"]),
        general_settings={},
        user_model=None,
        prisma_client=MagicMock(),
        proxy_logging_obj=MagicMock(),
        user_api_key_cache=MagicMock(),
    )
    assert result == ["model-b"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_access_group_ids", "key_models", "key_access_group_ids"),
    [
        pytest.param(["ag-1"], [], [], id="team_access_group"),
        pytest.param(["ag-1"], ["all-team-models"], [], id="team_access_group_all_team_models_key"),
        pytest.param([], ["no-default-models"], ["ag-1"], id="key_access_group"),
    ],
)
async def test_get_available_models_for_user_lists_the_models_of_a_tag_inside_an_access_group(
    monkeypatch: pytest.MonkeyPatch,
    team_access_group_ids: list[str],
    key_models: list[str],
    key_access_group_ids: list[str],
) -> None:
    from litellm.models.access_group import LiteLLM_AccessGroupTable
    from litellm.models.team import LiteLLM_TeamTableCachedObj
    from litellm.proxy.auth.auth_checks import cache_access_object, cache_team_object
    from litellm.proxy.utils import ProxyLogging, UserApiKeyCache

    key_hash: Final = hash_token("test-key")
    user_api_key_cache: Final = UserApiKeyCache()
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=user_api_key_cache)
    await cache_team_object(
        team_id="team-1",
        team_table=LiteLLM_TeamTableCachedObj(
            team_id="team-1", models=["no-default-models"], access_group_ids=team_access_group_ids
        ),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await cache_access_object(
        access_group_id="ag-1",
        access_group_table=LiteLLM_AccessGroupTable(
            access_group_id="ag-1",
            access_group_name="tag-group",
            access_model_names=["my-tag"],
            assigned_team_ids=["team-1"] if team_access_group_ids else [],
            assigned_key_ids=[key_hash] if key_access_group_ids else [],
        ),
        user_api_key_cache=user_api_key_cache,
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache)
    router: Final = Router(
        model_list=[
            {
                "model_name": "tagged-model",
                "litellm_params": {"model": "openai/tagged", "mock_response": "pong"},
                "model_info": {"access_groups": ["my-tag"]},
            },
            {"model_name": "other-model", "litellm_params": {"model": "openai/other", "mock_response": "pong"}},
        ]
    )

    result: Final = await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=key_hash,
            user_id="user-1",
            team_id="team-1",
            models=key_models,
            team_models=["no-default-models"],
            access_group_ids=key_access_group_ids,
        ),
        llm_router=router,
        general_settings={},
        user_model=None,
        prisma_client=MagicMock(),
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_cache=user_api_key_cache,
    )
    assert result == ["tagged-model"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_models", "team_access_group_ids", "key_access_group_ids"),
    [
        pytest.param(["no-default-models"], ["ag-1"], [], id="tag_in_team_access_group"),
        pytest.param(["no-default-models"], [], ["ag-1"], id="tag_in_key_access_group"),
        pytest.param(["my-tag"], [], [], id="tag_on_team"),
    ],
)
async def test_get_available_models_for_user_lists_no_model_of_another_team_behind_a_tag(
    monkeypatch: pytest.MonkeyPatch,
    team_models: list[str],
    team_access_group_ids: list[str],
    key_access_group_ids: list[str],
) -> None:
    from litellm.models.access_group import LiteLLM_AccessGroupTable
    from litellm.models.team import LiteLLM_TeamTableCachedObj
    from litellm.proxy.auth.auth_checks import cache_access_object, cache_team_object
    from litellm.proxy.utils import ProxyLogging, UserApiKeyCache

    user_api_key_cache: Final = UserApiKeyCache()
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=user_api_key_cache)
    await cache_team_object(
        team_id="team-1",
        team_table=LiteLLM_TeamTableCachedObj(
            team_id="team-1", models=team_models, access_group_ids=team_access_group_ids
        ),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    await cache_access_object(
        access_group_id="ag-1",
        access_group_table=LiteLLM_AccessGroupTable(
            access_group_id="ag-1",
            access_group_name="tag-group",
            access_model_names=["my-tag"],
            assigned_team_ids=["team-1"] if team_access_group_ids else [],
            assigned_key_ids=[hash_token("test-key")] if key_access_group_ids else [],
        ),
        user_api_key_cache=user_api_key_cache,
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache)
    router: Final = Router(
        model_list=[
            {
                "model_name": "tagged-model",
                "litellm_params": {"model": "openai/tagged", "mock_response": "pong"},
                "model_info": {"access_groups": ["my-tag"]},
            },
            {
                "model_name": "model_name_team-1_internal",
                "litellm_params": {"model": "openai/own", "mock_response": "pong"},
                "model_info": {
                    "access_groups": ["my-tag"],
                    "team_id": "team-1",
                    "team_public_model_name": "own-team-model",
                },
            },
            {
                "model_name": "model_name_team-2_internal",
                "litellm_params": {"model": "openai/other", "mock_response": "pong"},
                "model_info": {
                    "access_groups": ["my-tag"],
                    "team_id": "team-2",
                    "team_public_model_name": "other-team-model",
                },
            },
            *(
                {
                    "model_name": f"model_name_{team_id}_legacy",
                    "litellm_params": {"model": "openai/legacy", "mock_response": "pong"},
                    "model_info": {"access_groups": ["my-tag"], "team_id": team_id},
                }
                for team_id in ("team-1", "team-2")
            ),
        ]
    )

    result: Final = await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=hash_token("test-key"),
            user_id="user-1",
            team_id="team-1",
            models=[],
            team_models=team_models,
            access_group_ids=key_access_group_ids,
        ),
        llm_router=router,
        general_settings={},
        user_model=None,
        prisma_client=MagicMock(),
        proxy_logging_obj=proxy_logging_obj,
        user_api_key_cache=user_api_key_cache,
    )
    assert result == ["tagged-model", "model_name_team-1_legacy", "own-team-model"]


@pytest.mark.asyncio
async def test_get_available_models_for_user_lists_nothing_for_all_team_models_in_the_access_group_of_a_key_without_a_team(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.models.access_group import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import cache_access_object
    from litellm.proxy.utils import ProxyLogging, UserApiKeyCache

    key_hash: Final = hash_token("test-key")
    user_api_key_cache: Final = UserApiKeyCache()
    await cache_access_object(
        access_group_id="ag-1",
        access_group_table=LiteLLM_AccessGroupTable(
            access_group_id="ag-1",
            access_group_name="sentinel-group",
            access_model_names=["all-team-models"],
            assigned_key_ids=[key_hash],
        ),
        user_api_key_cache=user_api_key_cache,
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", user_api_key_cache)
    router: Final = Router(
        model_list=[
            {"model_name": "model-a", "litellm_params": {"model": "openai/a", "mock_response": "pong"}},
            {"model_name": "model-b", "litellm_params": {"model": "openai/b", "mock_response": "pong"}},
        ]
    )

    result: Final = await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(
            api_key=key_hash, user_id="user-1", models=["model-a"], access_group_ids=["ag-1"]
        ),
        llm_router=router,
        general_settings={},
        user_model=None,
        prisma_client=MagicMock(),
        proxy_logging_obj=ProxyLogging(user_api_key_cache=user_api_key_cache),
        user_api_key_cache=user_api_key_cache,
    )
    assert result == ["model-a"]


def _agent_ceiling(models: frozenset[str] | None):
    from litellm.proxy.agent_endpoints.auth.agent_access_groups import AgentAccessGroupCeiling

    async def resolve(agent_id: str) -> AgentAccessGroupCeiling | None:
        if models is None:
            return None
        return AgentAccessGroupCeiling(
            access_group_ids=("ag-agent",), models=models, mcp_server_ids=frozenset(), agent_ids=frozenset()
        )

    return resolve


def _agent_key(models: list[str]) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-agent-key", user_id="user-1", agent_id="agent-1", models=models)


@pytest.mark.asyncio
async def test_agent_key_listing_is_capped_to_its_access_groups():
    result = await get_available_models_for_user(
        user_api_key_dict=_agent_key(["model-a", "model-b", "model-c"]),
        llm_router=_router_with_models(["model-a", "model-b", "model-c"]),
        general_settings={},
        user_model=None,
        resolve_agent_ceiling=_agent_ceiling(frozenset({"model-b", "model-d"})),
    )
    assert result == ["model-b"]


@pytest.mark.asyncio
async def test_agent_key_listing_is_empty_when_its_groups_grant_no_model():
    result = await get_available_models_for_user(
        user_api_key_dict=_agent_key(["model-a"]),
        llm_router=_router_with_models(["model-a"]),
        general_settings={},
        user_model=None,
        resolve_agent_ceiling=_agent_ceiling(frozenset()),
    )
    assert result == []


@pytest.mark.asyncio
async def test_agent_ceiling_expands_a_model_access_group_name_for_listing():
    router = _router_with_models(["model-a", "model-b"])
    router.registry.return_value.access_groups.return_value = {"fast-models": ["model-b"]}
    result = await get_available_models_for_user(
        user_api_key_dict=_agent_key(["model-a", "model-b"]),
        llm_router=router,
        general_settings={},
        user_model=None,
        resolve_agent_ceiling=_agent_ceiling(frozenset({"fast-models"})),
    )
    assert result == ["model-b"]


@pytest.mark.asyncio
async def test_listing_is_unchanged_without_an_agent_or_without_attached_groups():
    router = _router_with_models(["model-a", "model-b"])
    plain_key = await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-plain", user_id="user-1", models=["model-a", "model-b"]),
        llm_router=router,
        general_settings={},
        user_model=None,
        resolve_agent_ceiling=_agent_ceiling(frozenset({"model-a"})),
    )
    agent_without_groups = await get_available_models_for_user(
        user_api_key_dict=_agent_key(["model-a", "model-b"]),
        llm_router=router,
        general_settings={},
        user_model=None,
        resolve_agent_ceiling=_agent_ceiling(None),
    )
    assert (plain_key, agent_without_groups) == (["model-a", "model-b"], ["model-a", "model-b"])


OPENROUTER_BASE: Final = "https://openrouter.ai/api/v1"


@dataclass(frozen=True, slots=True)
class _CatalogHeldUntilTheLoopRuns:
    requested: threading.Event = field(default_factory=threading.Event)
    released: threading.Event = field(default_factory=threading.Event)

    def answer(self, _request: httpx.Request) -> httpx.Response:
        self.requested.set()
        if not self.released.wait(timeout=30):
            return httpx.Response(504)
        return httpx.Response(200, json={"data": [{"id": "openai/gpt-5.4-mini"}]})

    async def release_from_the_loop(self) -> None:
        assert await asyncio.to_thread(self.requested.wait, 30)
        self.released.set()


def test_get_available_models_for_user_fetches_a_live_catalog_without_holding_the_event_loop_or_its_default_pool(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    catalog: Final = _CatalogHeldUntilTheLoopRuns()
    router: Final = Router(
        model_list=[
            {
                "model_name": "openrouter/*",
                "litellm_params": {
                    "model": "openrouter/*",
                    "api_key": "sk-or-available-models-off-loop",
                    "api_base": OPENROUTER_BASE,
                },
            }
        ]
    )

    async def list_models_on_a_one_thread_default_pool() -> list[str]:
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        listing: Final = asyncio.ensure_future(
            get_available_models_for_user(
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-test-key", user_id="user-1"),
                llm_router=router,
                general_settings={},
                user_model=None,
            )
        )
        await catalog.release_from_the_loop()
        return await listing

    with respx.mock() as respx_mock:
        catalog_route: Final = respx_mock.get(f"{OPENROUTER_BASE}/models/user").mock(side_effect=catalog.answer)
        models: Final = asyncio.run(list_models_on_a_one_thread_default_pool())

    assert catalog_route.calls.last.response.status_code == 200
    assert models == ["openrouter/openai/gpt-5.4-mini"]


def _team_tagged_deployment(team_id: str, public_name: str) -> dict[str, object]:
    return {
        "model_name": f"model_name_{team_id}_{public_name}",
        "litellm_params": {"model": "openai/team", "mock_response": "pong"},
        "model_info": {"access_groups": ["my-tag"], "team_id": team_id, "team_public_model_name": public_name},
    }


async def _models_listed_for_a_team_key_granted_my_tag(
    router: Router, user_api_key_dict: UserAPIKeyAuth, resolve_agent_ceiling: CeilingResolver | None = None
) -> list[str]:
    from litellm.proxy.utils import ProxyLogging, UserApiKeyCache

    user_api_key_cache: Final = UserApiKeyCache()
    return await get_available_models_for_user(
        user_api_key_dict=user_api_key_dict,
        llm_router=router,
        general_settings={},
        user_model=None,
        prisma_client=None,
        proxy_logging_obj=ProxyLogging(user_api_key_cache=user_api_key_cache),
        user_api_key_cache=user_api_key_cache,
        **({} if resolve_agent_ceiling is None else {"resolve_agent_ceiling": resolve_agent_ceiling}),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_models", "team_models"),
    [
        pytest.param([], ["my-tag"], id="tag_on_team"),
        pytest.param(["my-tag"], [], id="tag_on_key"),
    ],
)
async def test_get_available_models_for_user_lists_nothing_for_a_tag_that_only_another_team_serves(
    key_models: list[str], team_models: list[str]
) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "untagged-model", "litellm_params": {"model": "openai/untagged", "mock_response": "pong"}},
            _team_tagged_deployment("team-2", "other-team-model"),
        ]
    )

    result: Final = await _models_listed_for_a_team_key_granted_my_tag(
        router,
        UserAPIKeyAuth(
            api_key=hash_token("test-key"),
            user_id="user-1",
            team_id="team-1",
            models=key_models,
            team_models=team_models,
        ),
    )

    assert result == []


@pytest.mark.asyncio
async def test_get_available_models_for_user_lists_a_tagged_team_model_named_like_an_untagged_shared_model() -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "same-name", "litellm_params": {"model": "openai/shared", "mock_response": "pong"}},
            {"model_name": "untagged-model", "litellm_params": {"model": "openai/untagged", "mock_response": "pong"}},
            _team_tagged_deployment("team-1", "same-name"),
        ]
    )

    result: Final = await _models_listed_for_a_team_key_granted_my_tag(
        router,
        UserAPIKeyAuth(
            api_key=hash_token("test-key"), user_id="user-1", team_id="team-1", models=[], team_models=["my-tag"]
        ),
    )

    assert result == ["same-name"]


@pytest.mark.asyncio
@pytest.mark.parametrize("agent_id", [None, "agent-1"])
@pytest.mark.parametrize("untagged_team_models", [0, 100], ids=["few-models", "many-untagged-team-models"])
async def test_team_tag_lists_only_own_models_without_public_names(
    agent_id: str | None, untagged_team_models: int
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": f"model_name_{team_id}_legacy",
                "litellm_params": {"model": "openai/team", "mock_response": "pong"},
                "model_info": {"access_groups": ["my-tag"], "team_id": team_id},
            }
            for team_id in ("team-1", "team-2")
        ]
        + [
            {
                "model_name": "dup-name",
                "litellm_params": {"model": "openai/team", "mock_response": "pong"},
                "model_info": {"access_groups": [access_group], "team_id": team_id},
            }
            for team_id, access_group in (("team-1", "other-tag"), ("team-2", "my-tag"))
        ]
        + [
            {
                "model_name": f"model_name_team-1_untagged_{index}",
                "litellm_params": {"model": "openai/team", "mock_response": "pong"},
                "model_info": {"team_id": "team-1"},
            }
            for index in range(untagged_team_models)
        ]
    )

    result: Final = await _models_listed_for_a_team_key_granted_my_tag(
        router,
        UserAPIKeyAuth(
            api_key=hash_token("test-key"),
            user_id="user-1",
            agent_id=agent_id,
            team_id="team-1",
            models=[],
            team_models=["my-tag"],
        ),
        resolve_agent_ceiling=_agent_ceiling(frozenset({"my-tag"})),
    )

    assert result == ["model_name_team-1_legacy"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("team_id", "lists_wildcard"), [("team-1", True), ("team-2", False)])
async def test_team_tag_lists_a_wildcard_model_only_to_its_own_team(team_id: str, lists_wildcard: bool) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "team1-openai/*",
                "litellm_params": {"model": "openai/*"},
                "model_info": {"access_groups": ["my-tag"], "team_id": "team-1"},
            }
        ]
    )

    result: Final = await _models_listed_for_a_team_key_granted_my_tag(
        router,
        UserAPIKeyAuth(
            api_key=hash_token("test-key"), user_id="user-1", team_id=team_id, models=[], team_models=["my-tag"]
        ),
    )

    assert bool(result) is lists_wildcard
    assert all(name.startswith("team1-openai/") for name in result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("public_name", "alias", "team1_tag", "listed_for_owner"),
    [
        (None, "model_name_team-1_legacy", "my-tag", True),
        ("team1-public", "model_name_team-1_legacy", "my-tag", True),
        ("team1-public", "team1-public", "my-tag", True),
        ("team1-public", "team1-public", "other-tag", False),
        ("team1-public", RouterModelGroupAliasItem(model="team1-public", hidden=True), "my-tag", False),
    ],
)
@pytest.mark.parametrize("team_id", ["team-1", "team-2"])
async def test_team_tag_lists_a_router_alias_of_a_team_model_only_to_its_own_team(
    team_id: str,
    public_name: str | None,
    alias: str | RouterModelGroupAliasItem,
    team1_tag: str,
    listed_for_owner: bool,
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": f"model_name_{owner}_legacy",
                "litellm_params": {"model": "openai/team", "mock_response": "pong"},
                "model_info": {
                    "access_groups": [team1_tag if owner == "team-1" else "my-tag"],
                    "team_id": owner,
                    **({"team_public_model_name": public_name} if owner == "team-1" and public_name else {}),
                },
            }
            for owner in ("team-1", "team-2")
        ],
        model_group_alias={"team1-alias": alias},
    )

    result: Final = await _models_listed_for_a_team_key_granted_my_tag(
        router,
        UserAPIKeyAuth(
            api_key=hash_token("test-key"), user_id="user-1", team_id=team_id, models=[], team_models=["my-tag"]
        ),
    )

    assert ("team1-alias" in result) is (listed_for_owner and team_id == "team-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", ["team1-openai/*", "model_name_team-1_wildcard"])
async def test_team_tag_lists_no_router_alias_of_a_team_wildcard_model(model_name: str) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {"model": "openai/*"},
                "model_info": {
                    "access_groups": ["my-tag"],
                    "team_id": "team-1",
                    **({} if model_name == "team1-openai/*" else {"team_public_model_name": "team1-openai/*"}),
                },
            }
        ],
        model_group_alias={"team1-wild-alias": "team1-openai/*"},
    )

    result: Final = await _models_listed_for_a_team_key_granted_my_tag(
        router,
        UserAPIKeyAuth(
            api_key=hash_token("test-key"), user_id="user-1", team_id="team-1", models=[], team_models=["my-tag"]
        ),
    )

    assert result
    assert "team1-wild-alias" not in result


@pytest.mark.asyncio
async def test_a_router_alias_that_is_neither_a_name_nor_an_item_leaves_the_model_list_working() -> None:
    router: Final = Router(
        model_list=[{"model_name": "shared", "litellm_params": {"model": "openai/shared", "mock_response": "pong"}}],
        model_group_alias={"shared-alias": "shared", "list-alias": ["shared"], "number-alias": 7},  # pyright: ignore[reportArgumentType]  # a config value outside the declared alias type
    )

    result: Final = await _models_listed_for_a_team_key_granted_my_tag(
        router, UserAPIKeyAuth(api_key=hash_token("test-key"), user_id="user-1", models=[])
    )

    assert {"shared", "shared-alias"} <= set(result)


@pytest.mark.asyncio
async def test_agent_ceiling_on_a_tag_keeps_the_model_the_team_of_the_key_serves_under_it() -> None:
    router: Final = Router(model_list=[_team_tagged_deployment("team-1", "own-team-model")])

    result: Final = await _models_listed_for_a_team_key_granted_my_tag(
        router,
        UserAPIKeyAuth(
            api_key=hash_token("test-key"),
            user_id="user-1",
            agent_id="agent-1",
            team_id="team-1",
            models=[],
            team_models=["my-tag"],
        ),
        resolve_agent_ceiling=_agent_ceiling(frozenset({"my-tag"})),
    )

    assert result == ["own-team-model"]
