import json
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Request

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.vector_store_integrations.vector_store_pre_call_hook import (
    LiteLLM_ManagedVectorStore,
)
from litellm.llms.base_llm.vector_store.transformation import (
    LiteLLMVectorStoreEmbeddingExecutor,
    RouterVectorStoreEmbeddingExecutor,
)
from litellm.proxy._types import CommonProxyErrors, LitellmUserRoles, UserAPIKeyAuth
from litellm.vector_stores.search_query import with_caller_query_params
from litellm.proxy.vector_store_endpoints.endpoints import (
    _update_request_data_with_litellm_managed_vector_store_registry,
    build_request_data_from_managed_vector_store,
    index_create,
    index_list,
)
from litellm.proxy.vector_store_endpoints.management_endpoints import (
    _check_vector_store_access,
    create_vector_store_in_db,
    new_vector_store,
)
from litellm.proxy.vector_store_endpoints.utils import (
    check_vector_store_permission,
    is_allowed_to_call_vector_store_endpoint,
    is_allowed_to_call_vector_store_files_endpoint,
)
from litellm.proxy.vector_store_files_endpoints.endpoints import (
    _update_request_data_with_model_routing_hint,
)
from litellm.types.router import DeploymentTypedDict
from litellm.types.utils import EmbeddingResponse, LlmProviders
from litellm.types.vector_stores import IndexCreateRequest, IndexListResponse
from litellm.vector_stores.main import _direct_vector_store_embedding_executor
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs

if TYPE_CHECKING:
    import httpx

    from litellm.proxy._types import LiteLLM_UserTable


def _serialize_litellm_params(litellm_params):
    """Serialize ``litellm_params`` to a string for substring assertions.

    The redact helper preserves the persisted shape — string in, string
    out; dict in, dict out — so callers that just want to assert "this
    secret never appears" need a single text representation either way.
    """
    import json

    if isinstance(litellm_params, str):
        return litellm_params
    return json.dumps(litellm_params or {})


def test_direct_vector_store_embedding_executor_rejects_invalid_value():
    with pytest.raises(TypeError, match="Invalid direct vector store embedding executor"):
        _direct_vector_store_embedding_executor(object(), None, {})


def test_router_vector_store_search_injects_executor_and_request_metadata():
    router = litellm.Router(model_list=[])

    with patch(  # test-quality-ok: isolates the SDK search the router dispatches to
        "litellm.vector_stores.main.search", return_value="searched"
    ) as search:
        assert (
            router.vector_store_search(
                vector_store_id="store",
                query="query",
                custom_llm_provider="valkey",
                litellm_metadata={"user_api_key_team_id": "team-a"},
            )
            == "searched"
        )

    call_kwargs = search.call_args.kwargs
    assert call_kwargs["custom_llm_provider"] == "valkey"
    executor = call_kwargs["_direct_vector_store_embedding_executor"]
    assert isinstance(executor, RouterVectorStoreEmbeddingExecutor)
    assert executor.metadata == {"user_api_key_team_id": "team-a"}

    with patch(  # test-quality-ok: isolates the SDK create the router dispatches to
        "litellm.vector_stores.main.create", return_value="created"
    ) as create:
        assert router.vector_store_create(name="store") == "created"
    create.assert_called_once_with(name="store")


@pytest.mark.asyncio
async def test_vector_store_embedding_executors_preserve_explicit_configuration():
    response = EmbeddingResponse(data=[{"embedding": [0.1], "index": 0, "object": "embedding"}])
    sdk_executor = LiteLLMVectorStoreEmbeddingExecutor()

    with (
        patch(  # test-quality-ok: isolates SDK dispatch from external embedding providers
            "litellm.embedding", return_value=response
        ) as embedding,
        patch(  # test-quality-ok: isolates async SDK dispatch from external embedding providers
            "litellm.aembedding", new=AsyncMock(return_value=response)
        ) as aembedding,
    ):
        assert sdk_executor.embed("openai/model", "sync", {"api_key": "explicit"}) is response
        assert await sdk_executor.aembed("openai/model", "async", {"api_key": "explicit"}) is response

    embedding.assert_called_once_with(model="openai/model", input=["sync"], api_key="explicit")
    aembedding.assert_awaited_once_with(model="openai/model", input=["async"], api_key="explicit")

    mock_router = MagicMock()
    mock_router.embedding.return_value = response
    mock_router.aembedding = AsyncMock(return_value=response)
    router_executor = RouterVectorStoreEmbeddingExecutor(
        router=mock_router,
        metadata={"user_api_key_team_id": "team-a"},
    )

    assert router_executor.embed("team-alias", "query", {}) is response
    mock_router.embedding.assert_called_once_with(
        model="team-alias",
        input=["query"],
        metadata={"user_api_key_team_id": "team-a"},
        proxy_server_request={"caller_aws_fields": ()},
    )

    with (
        patch(  # test-quality-ok: verifies explicit store configuration at the SDK boundary
            "litellm.embedding", return_value=response
        ) as explicit_embedding,
        patch(  # test-quality-ok: verifies async explicit store configuration at the SDK boundary
            "litellm.aembedding", new=AsyncMock(return_value=response)
        ) as explicit_aembedding,
    ):
        assert router_executor.embed("openai/model", "query", {"api_key": "store-key"}) is response
        assert await router_executor.aembed("openai/model", "query", {"api_key": "store-key"}) is response

    explicit_embedding.assert_not_called()
    explicit_aembedding.assert_not_awaited()
    assert mock_router.embedding.call_args.kwargs == {
        "model": "openai/model",
        "input": ["query"],
        "api_key": "store-key",
        "metadata": {"user_api_key_team_id": "team-a"},
        "proxy_server_request": {"caller_aws_fields": ()},
    }
    mock_router.aembedding.assert_awaited_once_with(
        model="openai/model",
        input=["query"],
        api_key="store-key",
        metadata={"user_api_key_team_id": "team-a"},
        proxy_server_request={"caller_aws_fields": ()},
    )


@pytest.mark.asyncio
async def test_router_avector_store_search_passes_correct_args():
    """
    Test that router.avector_store_search() passes the correct arguments
    to downstream litellm.vector_stores.asearch() with custom_llm_provider and query.
    """
    # Create a router
    router = litellm.Router(model_list=[])

    with patch(  # test-quality-ok: isolates the SDK search the router dispatches to
        "litellm.vector_stores.main.asearch",
        new=AsyncMock(
            return_value={
                "object": "vector_store.search_results.page",
                "search_query": "test query",
                "data": [],
            }
        ),
    ) as asearch:
        await router.avector_store_search(
            vector_store_id="test_store_id",
            query="test query",
            custom_llm_provider="bedrock",
            metadata={"user_api_key_team_id": "team-a"},
        )

    asearch.assert_awaited_once()
    call_kwargs = asearch.call_args.kwargs
    assert call_kwargs["vector_store_id"] == "test_store_id"
    assert call_kwargs["query"] == "test query"
    assert call_kwargs["custom_llm_provider"] == "bedrock"
    executor = call_kwargs["_direct_vector_store_embedding_executor"]
    assert isinstance(executor, RouterVectorStoreEmbeddingExecutor)
    assert executor.metadata["user_api_key_team_id"] == "team-a"


@pytest.mark.asyncio
async def test_vector_store_embedding_executor_uses_team_scoped_router_deployment():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "shared-embedding",
                "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "team-a-key"},
                "model_info": {"team_id": "team-a", "team_public_model_name": "shared-embedding"},
            },
            {
                "model_name": "shared-embedding",
                "litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "team-b-key"},
                "model_info": {"team_id": "team-b", "team_public_model_name": "shared-embedding"},
            },
        ]
    )
    executor = RouterVectorStoreEmbeddingExecutor(
        router=router,
        metadata={"user_api_key_team_id": "team-b"},
    )
    response = EmbeddingResponse(data=[{"embedding": [0.1], "index": 0, "object": "embedding"}])

    with patch("litellm.aembedding", new=AsyncMock(return_value=response)) as mock_aembedding:
        result = await executor.aembed("shared-embedding", "query", {})

    assert result is response
    assert mock_aembedding.await_args.kwargs["api_key"] == "team-b-key"


@pytest.mark.asyncio
async def test_router_avector_store_file_list_passes_correct_args():
    with patch(
        "litellm.vector_store_files.main.alist",
        new=AsyncMock(return_value={"object": "list", "data": []}),
    ) as mock_alist:
        router = litellm.Router(model_list=[])

        result = await router.avector_store_file_list(
            vector_store_id="test_store_id",
            limit=5,
            order="asc",
            custom_llm_provider="openai",
        )

        assert result == {"object": "list", "data": []}
        mock_alist.assert_called_once()
        call_kwargs = mock_alist.call_args.kwargs
        assert call_kwargs["vector_store_id"] == "test_store_id"
        assert call_kwargs["limit"] == 5
        assert call_kwargs["order"] == "asc"
        assert call_kwargs["custom_llm_provider"] == "openai"


def test_router_vector_store_file_delete_passes_correct_args():
    with patch(
        "litellm.vector_store_files.main.delete",
        return_value={"deleted": True},
    ) as mock_delete:
        router = litellm.Router(model_list=[])

        result = router.vector_store_file_delete(
            vector_store_id="test_store_id",
            file_id="file-123",
            custom_llm_provider="openai",
        )

        assert result == {"deleted": True}
        mock_delete.assert_called_once()
        call_kwargs = mock_delete.call_args.kwargs
        assert call_kwargs["vector_store_id"] == "test_store_id"
        assert call_kwargs["file_id"] == "file-123"
        assert call_kwargs["custom_llm_provider"] == "openai"


@pytest.mark.asyncio
async def test_vector_store_file_list_resolves_credentials_from_model_query_param():
    request = MagicMock(spec=Request)
    request.query_params = {"model": "team-openai"}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.get_deployment_credentials_with_provider.return_value = {
        "api_key": "sk-team-openai",
        "api_base": "https://api.openai.com/v1",
        "custom_llm_provider": "openai",
        "model": "openai/gpt-4o-mini",
    }

    data = {
        "vector_store_id": "vs_123",
        "limit": "20",
    }

    result = await _update_request_data_with_model_routing_hint(
        data=data,
        request=request,
        llm_router=llm_router,
    )

    assert result["api_key"] == "sk-team-openai"
    assert result["api_base"] == "https://api.openai.com/v1"
    assert result["model"] == "openai/gpt-4o-mini"
    assert "custom_llm_provider" not in result
    llm_router.get_deployment_credentials_with_provider.assert_called_once_with(
        model_id="team-openai"
    )


@pytest.mark.parametrize("blank", [None, ""])
@pytest.mark.asyncio
async def test_vector_store_file_list_treats_a_blank_api_key_as_no_caller_credential(blank):
    request = MagicMock(spec=Request)
    request.query_params = {"model": "team-openai"}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.get_deployment_credentials_with_provider.return_value = {
        "api_key": "team-openai-key",
        "api_base": "https://api.openai.com/v1",
        "custom_llm_provider": "openai",
        "model": "openai/gpt-4o-mini",
    }

    result = await _update_request_data_with_model_routing_hint(
        data={"vector_store_id": "vs_123", "api_key": blank, "api_base": blank},
        request=request,
        llm_router=llm_router,
    )

    assert result["api_key"] == "team-openai-key"
    assert result["api_base"] == "https://api.openai.com/v1"


@pytest.mark.asyncio
async def test_vector_store_file_list_registry_routed_model_skips_key_model_grant():
    request = MagicMock(spec=Request)
    request.query_params = {}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.get_deployment_credentials_with_provider.return_value = {
        "api_key": "sk-team-openai",
        "api_base": "https://api.openai.com/v1",
        "custom_llm_provider": "openai",
        "model": "openai/gpt-4o-mini",
    }

    data = {"vector_store_id": "vs_123", "model": "team-openai"}
    user_api_key_dict = UserAPIKeyAuth(
        models=["restricted-deployment"],
        team_models=["restricted-deployment"],
    )

    result = await _update_request_data_with_model_routing_hint(
        data=data,
        request=request,
        llm_router=llm_router,
        user_api_key_dict=user_api_key_dict,
    )

    assert result["api_key"] == "sk-team-openai"
    assert result["model"] == "openai/gpt-4o-mini"
    llm_router.get_deployment_credentials_with_provider.assert_called_once_with(
        model_id="team-openai"
    )


@pytest.mark.asyncio
async def test_vector_store_file_list_resolves_single_openai_team_deployment():
    request = MagicMock(spec=Request)
    request.query_params = {}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.get_deployment_credentials_with_provider.return_value = {
        "api_key": "sk-team-openai",
        "api_base": "https://api.openai.com/v1",
        "custom_llm_provider": "openai",
        "model": "openai/gpt-4o-mini",
    }

    data = {"vector_store_id": "vs_123"}
    user_api_key_dict = UserAPIKeyAuth(team_models=["team-openai"])

    result = await _update_request_data_with_model_routing_hint(
        data=data,
        request=request,
        llm_router=llm_router,
        user_api_key_dict=user_api_key_dict,
    )

    assert result["api_key"] == "sk-team-openai"
    assert result["api_base"] == "https://api.openai.com/v1"
    assert result["model"] == "openai/gpt-4o-mini"
    assert "custom_llm_provider" not in result
    llm_router.get_deployment_credentials_with_provider.assert_called_once_with(
        model_id="team-openai", team_id=None
    )


@pytest.mark.asyncio
async def test_vector_store_file_list_wildcard_model_hint_falls_back_to_team_deployment():
    request = MagicMock(spec=Request)
    request.query_params = {"model": "openai/*"}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.model_group_alias = {}
    llm_router.get_deployment_credentials_with_provider.side_effect = [
        None,
        None,
        {
            "api_key": "sk-team-openai",
            "api_base": "https://api.openai.com/v1",
            "custom_llm_provider": "openai",
            "model": "openai/gpt-4o-mini",
        },
    ]

    data = {"vector_store_id": "vs_123", "model": "openai/*"}
    user_api_key_dict = UserAPIKeyAuth(team_models=["openai/*", "team-openai"])

    result = await _update_request_data_with_model_routing_hint(
        data=data,
        request=request,
        llm_router=llm_router,
        user_api_key_dict=user_api_key_dict,
    )

    assert result["api_key"] == "sk-team-openai"
    assert result["api_base"] == "https://api.openai.com/v1"
    assert result["model"] == "openai/gpt-4o-mini"
    assert "custom_llm_provider" not in result
    assert llm_router.get_deployment_credentials_with_provider.call_count == 3


@pytest.mark.asyncio
async def test_vector_store_file_list_authorizes_wildcard_query_param_before_credentials():
    from litellm.proxy.auth.auth_checks import ProxyException

    request = MagicMock(spec=Request)
    request.query_params = {"model": "openai/*"}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.model_group_alias = {}
    data = {"vector_store_id": "vs_123"}
    user_api_key_dict = UserAPIKeyAuth(
        models=["restricted-deployment"],
        team_models=["openai/*"],
    )

    with pytest.raises(ProxyException):
        await _update_request_data_with_model_routing_hint(
            data=data,
            request=request,
            llm_router=llm_router,
            user_api_key_dict=user_api_key_dict,
        )

    llm_router.get_deployment_credentials_with_provider.assert_not_called()


@pytest.mark.asyncio
async def test_vector_store_file_list_uses_single_team_model_for_router_routing():
    request = MagicMock(spec=Request)
    request.query_params = {}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.get_model_access_groups.return_value = {}
    llm_router.get_deployment_credentials_with_provider.return_value = None

    data = {"vector_store_id": "vs_123"}
    user_api_key_dict = UserAPIKeyAuth(
        team_id="team-123",
        team_models=["provider/*", "all-proxy-models"],
    )

    result = await _update_request_data_with_model_routing_hint(
        data=data,
        request=request,
        llm_router=llm_router,
        user_api_key_dict=user_api_key_dict,
    )

    assert result["model"] == "provider/*"
    assert "api_key" not in result
    assert "api_base" not in result


def _family_wildcard_of_a_model_in(known_models: set[str]) -> str:
    family, _, _ = min(model for model in known_models if "-" in model and "/" not in model).partition("-")
    return f"{family}-*"


def _team_openai_deployment(public_model_name: str, model: str, api_key: str) -> DeploymentTypedDict:
    return {
        "model_name": public_model_name,
        "litellm_params": {"model": model, "api_key": api_key},
        "model_info": {"id": f"team-a-{api_key}", "team_id": "team-a", "team_public_model_name": public_model_name},
    }


async def _list_fallback_data_for_a_key_wildcard_over(
    key_provider_models: set[str], other_team_deployments: tuple[DeploymentTypedDict, ...] = ()
) -> dict[str, object]:
    llm_router: Final = litellm.Router(
        model_list=[*other_team_deployments, _team_openai_deployment("openai/*", "openai/*", "sk-team-openai")]
    )
    return await _update_request_data_with_model_routing_hint(
        data={"vector_store_id": "vs_123"},
        request=Request(scope={"type": "http", "query_string": b"", "headers": []}),
        llm_router=llm_router,
        user_api_key_dict=UserAPIKeyAuth(
            api_key="test-key",
            team_id="team-a",
            team_models=[*(deployment["model_name"] for deployment in other_team_deployments), "openai/*"],
            models=[_family_wildcard_of_a_model_in(key_provider_models)],
        ),
    )


@pytest.mark.asyncio
async def test_vector_store_file_list_gives_a_key_wildcard_the_team_openai_wildcard_serving_its_models():
    result: Final = await _list_fallback_data_for_a_key_wildcard_over(litellm.open_ai_chat_completion_models)

    assert result["api_key"] == "sk-team-openai"


@pytest.mark.asyncio
async def test_vector_store_file_list_skips_a_team_openai_model_the_key_wildcard_cannot_use():
    result: Final = await _list_fallback_data_for_a_key_wildcard_over(
        litellm.open_ai_chat_completion_models,
        other_team_deployments=(_team_openai_deployment("team-shared", "openai/team-shared", "sk-team-shared"),),
    )

    assert result["api_key"] == "sk-team-openai"


@pytest.mark.asyncio
async def test_vector_store_file_list_refuses_the_team_openai_wildcard_to_a_key_wildcard_of_another_provider():
    from litellm.proxy.auth.auth_checks import ProxyException

    with pytest.raises(ProxyException):
        await _list_fallback_data_for_a_key_wildcard_over(litellm.anthropic_models)


@pytest.mark.asyncio
async def test_vector_store_file_list_refuses_the_proxy_openai_wildcard_to_a_key_that_does_not_name_it():
    from litellm.proxy.auth.auth_checks import ProxyException

    proxy_openai_wildcard: Final[DeploymentTypedDict] = {
        "model_name": "openai/*",
        "litellm_params": {"model": "openai/*", "api_key": "sk-proxy-openai"},
    }

    with pytest.raises(ProxyException):
        await _update_request_data_with_model_routing_hint(
            data={"vector_store_id": "vs_123"},
            request=Request(scope={"type": "http", "query_string": b"", "headers": []}),
            llm_router=litellm.Router(model_list=[proxy_openai_wildcard]),
            user_api_key_dict=UserAPIKeyAuth(
                api_key="test-key", team_id="team-a", team_models=["openai/*"], models=["gpt-4o-mini"]
            ),
        )


@pytest.mark.asyncio
async def test_vector_store_file_list_authorizes_inferred_team_model():
    from litellm.proxy.auth.auth_checks import ProxyException

    request = MagicMock(spec=Request)
    request.query_params = {}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.model_group_alias = {}
    llm_router.get_deployment_credentials_with_provider.return_value = {
        "api_key": "sk-team-openai",
        "api_base": "https://api.openai.com/v1",
        "custom_llm_provider": "openai",
        "model": "openai/gpt-4o-mini",
    }

    data = {"vector_store_id": "vs_123"}
    user_api_key_dict = UserAPIKeyAuth(
        models=["restricted-deployment"],
        team_models=["team-openai"],
    )

    with pytest.raises(ProxyException):
        await _update_request_data_with_model_routing_hint(
            data=data,
            request=request,
            llm_router=llm_router,
            user_api_key_dict=user_api_key_dict,
        )


@pytest.mark.asyncio
async def test_vector_store_file_list_does_not_guess_ambiguous_team_deployment():
    request = MagicMock(spec=Request)
    request.query_params = {}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.get_deployment_credentials_with_provider.side_effect = [
        {
            "api_key": "sk-team-openai-1",
            "custom_llm_provider": "openai",
            "model": "openai/gpt-4o-mini",
        },
        {
            "api_key": "sk-team-openai-2",
            "custom_llm_provider": "openai",
            "model": "openai/gpt-4.1-mini",
        },
    ]

    data = {"vector_store_id": "vs_123"}
    user_api_key_dict = UserAPIKeyAuth(team_models=["team-openai-1", "team-openai-2"])

    result = await _update_request_data_with_model_routing_hint(
        data=data,
        request=request,
        llm_router=llm_router,
        user_api_key_dict=user_api_key_dict,
    )

    assert "api_key" not in result
    assert "api_base" not in result
    assert llm_router.get_deployment_credentials_with_provider.call_count == 2


@pytest.mark.asyncio
async def test_vector_store_file_list_does_not_override_existing_credentials():
    request = MagicMock(spec=Request)
    request.query_params = {"model": "team-openai"}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    data = {
        "vector_store_id": "vs_123",
        "api_key": "sk-explicit",
        "api_base": "https://example.com/v1",
    }

    result = await _update_request_data_with_model_routing_hint(
        data=data,
        request=request,
        llm_router=llm_router,
    )

    assert result["api_key"] == "sk-explicit"
    assert result["api_base"] == "https://example.com/v1"
    llm_router.get_deployment_credentials_with_provider.assert_not_called()


@pytest.mark.asyncio
async def test_vector_store_file_list_requires_explicit_openai_provider_for_team_fallback():
    request = MagicMock(spec=Request)
    request.query_params = {}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.get_deployment_credentials_with_provider.return_value = {
        "api_key": "sk-unknown-provider",
        "api_base": "https://example.com/v1",
        "model": "gpt-4o",
    }

    data = {"vector_store_id": "vs_123"}
    user_api_key_dict = UserAPIKeyAuth(team_models=["team-deployment"])

    result = await _update_request_data_with_model_routing_hint(
        data=data,
        request=request,
        llm_router=llm_router,
        user_api_key_dict=user_api_key_dict,
    )

    assert "api_key" not in result
    assert "api_base" not in result


@pytest.mark.asyncio
async def test_vector_store_file_list_authorizes_model_query_param_before_credentials():
    from litellm.proxy.auth.auth_checks import ProxyException

    request = MagicMock(spec=Request)
    request.query_params = {"model": "restricted-deployment"}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.model_group_alias = {}
    data = {"vector_store_id": "vs_123"}
    user_api_key_dict = UserAPIKeyAuth(
        models=["allowed-deployment"],
        team_models=["allowed-deployment"],
    )

    with pytest.raises(ProxyException):
        await _update_request_data_with_model_routing_hint(
            data=data,
            request=request,
            llm_router=llm_router,
            user_api_key_dict=user_api_key_dict,
        )

    llm_router.get_deployment_credentials_with_provider.assert_not_called()


@pytest.mark.asyncio
async def test_vector_store_file_list_model_query_param_enforces_project_model_grant():
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj, LiteLLM_TeamTableCachedObj
    from litellm.proxy.auth.auth_checks import ProxyException
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject

    request = MagicMock(spec=Request)
    request.query_params = {"model": "team-openai"}
    request.headers = {}

    llm_router = route_entry_points_to_stubs(MagicMock())
    llm_router.model_group_alias = {}
    cache = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.team("team-123"),
        value=LiteLLM_TeamTableCachedObj(team_id="team-123", models=["team-openai"]),
    )
    await cache.async_set_cache(
        key=AuthObject.project("proj-1"),
        value=LiteLLM_ProjectTableCachedObj(project_id="proj-1", models=["other-deployment"]),
    )
    user_api_key_dict = UserAPIKeyAuth(team_id="team-123", team_models=["team-openai"], project_id="proj-1")

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),  # test-quality-ok: proxy_server global, no seam
        patch("litellm.proxy.proxy_server.user_api_key_cache", cache),  # test-quality-ok: proxy_server global, no seam
    ):
        with pytest.raises(ProxyException):
            await _update_request_data_with_model_routing_hint(
                data={"vector_store_id": "vs_123"},
                request=request,
                llm_router=llm_router,
                user_api_key_dict=user_api_key_dict,
            )

    llm_router.get_deployment_credentials_with_provider.assert_not_called()


@pytest.mark.asyncio
async def test_update_request_data_with_litellm_managed_vector_store_registry():
    """
    Test that _update_request_data_with_litellm_managed_vector_store_registry
    correctly updates request data with vector store registry information.
    """
    # Setup test data
    data = {"existing_key": "existing_value"}
    vector_store_id = "test_store_id"

    # Mock vector store registry
    mock_vector_store: LiteLLM_ManagedVectorStore = {
        "vector_store_id": "test_store_id",
        "custom_llm_provider": "bedrock",
        "litellm_credential_name": "test_credential",
        "litellm_params": {"api_key": "test_key", "aws_region_name": "us-east-1"},
    }

    mock_registry = MagicMock()
    mock_registry.get_litellm_managed_vector_store_from_registry.return_value = (
        mock_vector_store
    )

    # Test with vector store registry
    with patch.object(litellm, "vector_store_registry", mock_registry):
        result = await _update_request_data_with_litellm_managed_vector_store_registry(
            data=data, vector_store_id=vector_store_id
        )

        # Verify the data was updated correctly
        assert result["existing_key"] == "existing_value"  # Original data preserved
        assert result["custom_llm_provider"] == "bedrock"
        assert result["litellm_credential_name"] == "test_credential"
        assert result["api_key"] == "test_key"
        assert result["aws_region_name"] == "us-east-1"

        # Verify registry was called correctly
        mock_registry.get_litellm_managed_vector_store_from_registry.assert_called_once_with(
            vector_store_id="test_store_id"
        )

    # Test with no vector store registry or DB fallback
    with (
        patch.object(litellm, "vector_store_registry", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
    ):
        original_data = {"existing_key": "existing_value"}
        result = await _update_request_data_with_litellm_managed_vector_store_registry(
            data=original_data, vector_store_id=vector_store_id
        )

        # Verify data remains unchanged when no registry
        assert result == original_data


@pytest.mark.asyncio
async def test_managed_vector_store_keeps_embedding_reference_and_explicit_config():
    explicit_config = {"api_key": "store-specific-key", "api_base": "https://embedding.example"}
    managed_vector_store: LiteLLM_ManagedVectorStore = {
        "vector_store_id": "test_store",
        "custom_llm_provider": "valkey",
        "litellm_params": {
            "litellm_embedding_model": "team-embedding-alias",
            "litellm_embedding_config": explicit_config,
        },
    }
    mock_registry = MagicMock()
    mock_registry.get_litellm_managed_vector_store_from_registry.return_value = managed_vector_store

    with patch.object(litellm, "vector_store_registry", mock_registry):
        result = await _update_request_data_with_litellm_managed_vector_store_registry(
            data={},
            vector_store_id="test_store",
        )

    assert result["litellm_embedding_model"] == "team-embedding-alias"
    assert result["litellm_embedding_config"] == explicit_config
    assert managed_vector_store["litellm_params"]["litellm_embedding_config"] == explicit_config



class TestCheckVectorStorePermission:
    """Test suite for check_vector_store_permission function."""

    def test_permission_allowed_in_key_metadata(self):
        """Test that permission is allowed when found in key metadata."""
        key_metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["read", "write"]}
            ]
        }

        result = check_vector_store_permission(
            index_name="my-index",
            permission="read",
            key_metadata=key_metadata,
            team_metadata=None,
        )

        assert result is True

    def test_permission_allowed_in_team_metadata(self):
        """Test that permission is allowed when found in team metadata."""
        team_metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "team-index", "index_permissions": ["write"]}
            ]
        }

        result = check_vector_store_permission(
            index_name="team-index",
            permission="write",
            key_metadata=None,
            team_metadata=team_metadata,
        )

        assert result is True

    def test_permission_denied_wrong_permission(self):
        """Test that permission is denied when index exists but wrong permission."""
        key_metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["read"]}
            ]
        }

        result = check_vector_store_permission(
            index_name="my-index",
            permission="write",
            key_metadata=key_metadata,
            team_metadata=None,
        )

        assert result is False

    def test_permission_denied_index_not_found(self):
        """Test that permission is denied when index doesn't exist."""
        key_metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "other-index", "index_permissions": ["read", "write"]}
            ]
        }

        result = check_vector_store_permission(
            index_name="my-index",
            permission="read",
            key_metadata=key_metadata,
            team_metadata=None,
        )

        assert result is False

    def test_permission_denied_no_metadata(self):
        """Test that permission is denied when no metadata provided."""
        result = check_vector_store_permission(
            index_name="my-index",
            permission="read",
            key_metadata=None,
            team_metadata=None,
        )

        assert result is False

    def test_permission_denied_no_allowed_indexes_field(self):
        """Test that permission is denied when metadata has no allowed_vector_store_indexes."""
        key_metadata = {"some_other_field": "value"}

        result = check_vector_store_permission(
            index_name="my-index",
            permission="read",
            key_metadata=key_metadata,
            team_metadata=None,
        )

        assert result is False

    def test_key_metadata_takes_precedence(self):
        """Test that key metadata is checked and returns permission successfully."""
        key_metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["read"]}
            ]
        }
        team_metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["write"]}
            ]
        }

        # Should find permission in key_metadata (checked first)
        result = check_vector_store_permission(
            index_name="my-index",
            permission="read",
            key_metadata=key_metadata,
            team_metadata=team_metadata,
        )

        assert result is True

    def test_team_metadata_as_fallback(self):
        """Test that team metadata is checked when key metadata doesn't have permission."""
        key_metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "other-index", "index_permissions": ["read"]}
            ]
        }
        team_metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["write"]}
            ]
        }

        # Should find permission in team_metadata
        result = check_vector_store_permission(
            index_name="my-index",
            permission="write",
            key_metadata=key_metadata,
            team_metadata=team_metadata,
        )

        assert result is True

    def test_multiple_indexes_in_metadata(self):
        """Test handling multiple indexes in metadata."""
        key_metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "index-1", "index_permissions": ["read"]},
                {"index_name": "index-2", "index_permissions": ["write"]},
                {"index_name": "index-3", "index_permissions": ["read", "write"]},
            ]
        }

        # Test each index
        assert (
            check_vector_store_permission("index-1", "read", key_metadata, None) is True
        )
        assert (
            check_vector_store_permission("index-1", "write", key_metadata, None)
            is False
        )
        assert (
            check_vector_store_permission("index-2", "write", key_metadata, None)
            is True
        )
        assert (
            check_vector_store_permission("index-2", "read", key_metadata, None)
            is False
        )
        assert (
            check_vector_store_permission("index-3", "read", key_metadata, None) is True
        )
        assert (
            check_vector_store_permission("index-3", "write", key_metadata, None)
            is True
        )

    def test_invalid_metadata_structure(self):
        """Test handling of invalid metadata structures."""
        # Test when allowed_vector_store_indexes is not a list
        key_metadata = {"allowed_vector_store_indexes": "not-a-list"}

        result = check_vector_store_permission(
            index_name="my-index",
            permission="read",
            key_metadata=key_metadata,
            team_metadata=None,
        )

        assert result is False

        # Test when index config is not a dict
        key_metadata = {
            "allowed_vector_store_indexes": [
                "not-a-dict",
                {"index_name": "my-index", "index_permissions": ["read"]},
            ]
        }

        result = check_vector_store_permission(
            index_name="my-index",
            permission="read",
            key_metadata=key_metadata,
            team_metadata=None,
        )

        # Should still work because it skips invalid entries
        assert result is True

    def test_missing_index_permissions_field(self):
        """Test when index_permissions field is missing."""
        key_metadata = {
            "allowed_vector_store_indexes": [
                {
                    "index_name": "my-index"
                    # Missing index_permissions field
                }
            ]
        }

        result = check_vector_store_permission(
            index_name="my-index",
            permission="read",
            key_metadata=key_metadata,
            team_metadata=None,
        )

        assert result is False


class TestIsAllowedToCallVectorStoreEndpoint:
    """Test suite for is_allowed_to_call_vector_store_endpoint function."""

    def test_read_permission_allowed(self):
        """Test read permission is checked correctly."""
        # Mock request
        mock_request = MagicMock(spec=Request)
        mock_request.method = "GET"
        mock_request.url.path = "/v1/vector_stores/my-index/search"

        # Mock user API key with permissions
        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["read"]}
            ]
        }
        mock_user_api_key.team_metadata = None

        # Mock provider config
        mock_provider_config = MagicMock()
        mock_provider_config.get_vector_store_endpoints_by_type.return_value = {
            "read": [("GET", "/search")],
            "write": [("POST", "/create")],
        }

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=mock_provider_config,
        ):
            result = is_allowed_to_call_vector_store_endpoint(
                provider=LlmProviders.OPENAI,
                index_name="my-index",
                request=mock_request,
                user_api_key_dict=mock_user_api_key,
            )

        assert result is True

    def test_write_permission_allowed(self):
        """Test write permission is checked correctly."""
        # Mock request
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.url.path = "/v1/vector_stores/my-index/create"

        # Mock user API key with permissions
        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["write"]}
            ]
        }
        mock_user_api_key.team_metadata = None

        # Mock provider config
        mock_provider_config = MagicMock()
        mock_provider_config.get_vector_store_endpoints_by_type.return_value = {
            "read": [("GET", "/search")],
            "write": [("POST", "/create")],
        }

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=mock_provider_config,
        ):
            result = is_allowed_to_call_vector_store_endpoint(
                provider=LlmProviders.OPENAI,
                index_name="my-index",
                request=mock_request,
                user_api_key_dict=mock_user_api_key,
            )

        assert result is True

    def test_permission_denied_wrong_permission(self):
        """Test permission denied when user has read but tries write."""
        # Mock request for write operation
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.url.path = "/v1/vector_stores/my-index/create"

        # Mock user API key with only read permissions
        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["read"]}
            ]
        }
        mock_user_api_key.team_metadata = None

        # Mock provider config
        mock_provider_config = MagicMock()
        mock_provider_config.get_vector_store_endpoints_by_type.return_value = {
            "read": [("GET", "/search")],
            "write": [("POST", "/create")],
        }

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=mock_provider_config,
        ):
            with pytest.raises(HTTPException) as exc_info:
                result = is_allowed_to_call_vector_store_endpoint(
                    provider=LlmProviders.OPENAI,
                    index_name="my-index",
                    request=mock_request,
                    user_api_key_dict=mock_user_api_key,
                )

        assert exc_info.value.status_code == 403

    def test_provider_config_not_found(self):
        """Test when provider config is not found."""
        mock_request = MagicMock(spec=Request)
        mock_request.method = "GET"
        mock_request.url.path = "/v1/vector_stores/my-index/search"

        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = {}
        mock_user_api_key.team_metadata = None

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=None,
        ):
            result = is_allowed_to_call_vector_store_endpoint(
                provider=LlmProviders.OPENAI,
                index_name="my-index",
                request=mock_request,
                user_api_key_dict=mock_user_api_key,
            )

        assert result is None

    def test_endpoint_not_recognized(self):
        """Test when endpoint doesn't match any read or write patterns."""
        # Mock request with unrecognized path
        mock_request = MagicMock(spec=Request)
        mock_request.method = "DELETE"
        mock_request.url.path = "/v1/vector_stores/my-index/unknown"

        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["read", "write"]}
            ]
        }
        mock_user_api_key.team_metadata = None

        # Mock provider config
        mock_provider_config = MagicMock()
        mock_provider_config.get_vector_store_endpoints_by_type.return_value = {
            "read": [("GET", "/search")],
            "write": [("POST", "/create")],
        }

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=mock_provider_config,
        ):
            with pytest.raises(HTTPException) as exc_info:
                is_allowed_to_call_vector_store_endpoint(
                    provider=LlmProviders.OPENAI,
                    index_name="my-index",
                    request=mock_request,
                    user_api_key_dict=mock_user_api_key,
                )

        assert exc_info.value.status_code == 403

    def test_delete_index_requires_admin(self):
        """Non-admin users must not delete managed search indexes via pass-through."""
        mock_request = MagicMock(spec=Request)
        mock_request.method = "DELETE"
        mock_request.url.path = "/azure_ai/indexes/my-index"

        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["read", "write"]}
            ]
        }
        mock_user_api_key.team_metadata = None

        mock_provider_config = MagicMock()
        mock_provider_config.get_vector_store_endpoints_by_type.return_value = {
            "read": [("GET", "/docs/search"), ("POST", "/docs/search")],
            "write": [("PUT", "/docs")],
        }

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=mock_provider_config,
        ):
            with pytest.raises(HTTPException) as exc_info:
                is_allowed_to_call_vector_store_endpoint(
                    provider=LlmProviders.AZURE_AI,
                    index_name="my-index",
                    request=mock_request,
                    user_api_key_dict=mock_user_api_key,
                )

        assert exc_info.value.status_code == 403
        assert "Only proxy admins can delete" in exc_info.value.detail

    def test_delete_index_allowed_for_admin(self):
        """Proxy admins can delete managed search indexes via pass-through."""
        mock_request = MagicMock(spec=Request)
        mock_request.method = "DELETE"
        mock_request.url.path = "/azure_ai/indexes/my-index"

        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = LitellmUserRoles.PROXY_ADMIN

        mock_provider_config = MagicMock()
        mock_provider_config.get_vector_store_endpoints_by_type.return_value = {
            "read": [("GET", "/docs/search"), ("POST", "/docs/search")],
            "write": [("PUT", "/docs")],
        }

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=mock_provider_config,
        ):
            result = is_allowed_to_call_vector_store_endpoint(
                provider=LlmProviders.AZURE_AI,
                index_name="my-index",
                request=mock_request,
                user_api_key_dict=mock_user_api_key,
            )

        assert result is True

    def test_update_index_requires_admin_with_update_message(self):
        """Non-admin users get an update-specific message for index replacement."""
        mock_request = MagicMock(spec=Request)
        mock_request.method = "PUT"
        mock_request.url.path = "/azure_ai/indexes/my-index"

        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["read", "write"]}
            ]
        }
        mock_user_api_key.team_metadata = None

        mock_provider_config = MagicMock()
        mock_provider_config.get_vector_store_endpoints_by_type.return_value = {
            "read": [("GET", "/docs/search"), ("POST", "/docs/search")],
            "write": [("PUT", "/docs")],
        }

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=mock_provider_config,
        ):
            with pytest.raises(HTTPException) as exc_info:
                is_allowed_to_call_vector_store_endpoint(
                    provider=LlmProviders.AZURE_AI,
                    index_name="my-index",
                    request=mock_request,
                    user_api_key_dict=mock_user_api_key,
                )

        assert exc_info.value.status_code == 403
        assert "Only proxy admins can update" in exc_info.value.detail

    def test_index_name_prefix_does_not_match_lifecycle_request(self):
        """An index name that is only a path prefix must not trigger lifecycle checks."""
        mock_request = MagicMock(spec=Request)
        mock_request.method = "DELETE"
        mock_request.url.path = "/azure_ai/indexes/my-index-archive"

        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = None
        mock_user_api_key.team_metadata = None

        mock_provider_config = MagicMock()
        mock_provider_config.get_vector_store_endpoints_by_type.return_value = {
            "read": [],
            "write": [],
        }

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=mock_provider_config,
        ):
            with pytest.raises(HTTPException) as exc_info:
                is_allowed_to_call_vector_store_endpoint(
                    provider=LlmProviders.AZURE_AI,
                    index_name="my-index",
                    request=mock_request,
                    user_api_key_dict=mock_user_api_key,
                )

        assert exc_info.value.status_code == 403
        assert "Only proxy admins" not in exc_info.value.detail

    def test_team_metadata_permissions(self):
        """Test that team metadata permissions work."""
        # Mock request
        mock_request = MagicMock(spec=Request)
        mock_request.method = "GET"
        mock_request.url.path = "/v1/vector_stores/team-index/search"

        # Mock user API key with no key metadata but team metadata
        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = None
        mock_user_api_key.team_metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "team-index", "index_permissions": ["read"]}
            ]
        }

        # Mock provider config
        mock_provider_config = MagicMock()
        mock_provider_config.get_vector_store_endpoints_by_type.return_value = {
            "read": [("GET", "/search")],
            "write": [("POST", "/create")],
        }

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=mock_provider_config,
        ):
            result = is_allowed_to_call_vector_store_endpoint(
                provider=LlmProviders.OPENAI,
                index_name="team-index",
                request=mock_request,
                user_api_key_dict=mock_user_api_key,
            )

        assert result is True

    def test_no_permissions_configured(self):
        """Test when user has no vector store permissions configured."""

        mock_request = MagicMock(spec=Request)
        mock_request.method = "GET"
        mock_request.url.path = "/v1/vector_stores/my-index/search"

        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = {}
        mock_user_api_key.team_metadata = {}

        # Mock provider config
        mock_provider_config = MagicMock()
        mock_provider_config.get_vector_store_endpoints_by_type.return_value = {
            "read": [("GET", "/search")],
            "write": [("POST", "/create")],
        }

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=mock_provider_config,
        ):
            with pytest.raises(HTTPException) as exc_info:
                result = is_allowed_to_call_vector_store_endpoint(
                    provider=LlmProviders.OPENAI,
                    index_name="my-index",
                    request=mock_request,
                    user_api_key_dict=mock_user_api_key,
                )

        assert exc_info.value.status_code == 403

    def test_azure_ai_permission_allowed(self):
        from datetime import datetime, timezone
        from unittest.mock import MagicMock

        from fastapi import HTTPException

        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.types.utils import LlmProviders

        mock_request = MagicMock()
        mock_request.method = "GET"
        mock_request.url.path = "/azure_ai/indexes/dall-e-4/docs/search"
        mock_user_api_key = UserAPIKeyAuth(
            token="sk-test-mock-token-404",
            key_name="sk-...plNQ",
            metadata={
                "allowed_vector_store_indexes": [
                    {"index_name": "dall-e-4", "index_permissions": ["write"]}
                ]
            },
            spend=0.015,
        )
        mock_provider_config = MagicMock()
        mock_provider_config.get_vector_store_endpoints_by_type.return_value = {
            "read": [("GET", "/docs/search")],
            "write": [("POST", "/create")],
        }

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=mock_provider_config,
        ):
            with pytest.raises(HTTPException) as exc_info:
                is_allowed_to_call_vector_store_endpoint(
                    provider=LlmProviders.AZURE_AI,
                    index_name="dall-e-4",
                    request=mock_request,
                    user_api_key_dict=mock_user_api_key,
                )

        assert exc_info.value.status_code == 403


class TestIndexCreate:
    @pytest.mark.asyncio
    async def test_index_create_requires_admin(self):
        """Non-admin users must not register managed vector store indexes."""
        request = IndexCreateRequest(
            index_name="test-index",
            litellm_params={
                "vector_store_index": "real-index",
                "vector_store_name": "azure-ai-search",
            },
        )
        mock_request = MagicMock(spec=Request)
        mock_response = MagicMock()

        with pytest.raises(HTTPException) as exc_info:
            await index_create(
                request=mock_request,
                index_create_request=request,
                fastapi_response=mock_response,
                user_api_key_dict=UserAPIKeyAuth(
                    token="sk-test",
                    key_name="sk-...test",
                    user_role=LitellmUserRoles.INTERNAL_USER,
                ),
            )

        assert exc_info.value.status_code == 403
        assert "Only proxy admins can create" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_index_create_allowed_for_admin(self):
        """Proxy admins can register managed vector store indexes."""
        create_request = IndexCreateRequest(
            index_name="test-index",
            litellm_params={
                "vector_store_index": "real-index",
                "vector_store_name": "azure-ai-search",
            },
        )
        mock_request = MagicMock(spec=Request)
        mock_response = MagicMock()
        mock_row = MagicMock()
        mock_row.model_dump.return_value = {
            "index_name": "test-index",
            "litellm_params": create_request.litellm_params.model_dump(),
        }

        mock_prisma = MagicMock()
        mock_prisma.db.litellm_managedvectorstoreindextable.find_unique = AsyncMock(
            return_value=None
        )
        mock_prisma.db.litellm_managedvectorstoreindextable.create = AsyncMock(
            return_value=mock_row
        )

        with patch(
            "litellm.proxy.proxy_server.prisma_client",
            mock_prisma,
        ):
            result = await index_create(
                request=mock_request,
                index_create_request=create_request,
                fastapi_response=mock_response,
                user_api_key_dict=UserAPIKeyAuth(
                    token="sk-test",
                    key_name="sk-...test",
                    user_role=LitellmUserRoles.PROXY_ADMIN,
                    user_id="admin-user",
                ),
            )

        assert result["index_name"] == "test-index"
        mock_prisma.db.litellm_managedvectorstoreindextable.create.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("fresh_vector_store_read_throughs")
    async def test_index_created_here_resolves_while_the_table_reload_is_cooling_down(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from litellm.proxy import proxy_server
        from litellm.proxy.common_utils.registry_read_through import lookup_vector_store_index
        from tests.unit.proxy.conftest import FakeVectorStoreIndexRow

        prisma_client = MagicMock()
        index_table = prisma_client.db.litellm_managedvectorstoreindextable
        index_table.find_many = AsyncMock(return_value=[])
        index_table.find_unique = AsyncMock(return_value=None)
        index_table.create = AsyncMock(return_value=FakeVectorStoreIndexRow("kb-made-here", "azure-ai-search"))
        monkeypatch.setattr(proxy_server, "prisma_client", prisma_client)
        monkeypatch.setattr(proxy_server, "store_model_in_db", True)

        assert await lookup_vector_store_index("kb-made-here") == "unmanaged"
        await index_create(
            request=MagicMock(spec=Request),
            index_create_request=IndexCreateRequest(
                index_name="kb-made-here",
                litellm_params={"vector_store_index": "kb-made-here", "vector_store_name": "azure-ai-search"},
            ),
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(
                token="sk-test", key_name="sk-...test", user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin-user"
            ),
        )

        assert await lookup_vector_store_index("kb-made-here") == "managed"
        assert index_table.find_many.await_count == 1


class TestIndexList:
    def _admin(self) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(
            token="sk-test",
            key_name="sk-...test",
            user_role=LitellmUserRoles.PROXY_ADMIN,
            user_id="admin-user",
        )

    def _index_row(self, index_id: str, index_name: str) -> dict:
        return {
            "id": index_id,
            "index_name": index_name,
            "litellm_params": {
                "vector_store_index": f"real-{index_name}",
                "vector_store_name": "azure-ai-search",
            },
            "index_info": None,
            "created_at": datetime(2026, 1, 2, tzinfo=timezone.utc),
            "created_by": "admin-user",
            "updated_at": datetime(2026, 1, 2, tzinfo=timezone.utc),
            "updated_by": "admin-user",
        }

    @pytest.mark.asyncio
    async def test_index_list_requires_admin(self):
        """Index topology must never reach non-admins, not even via a DB read."""
        mock_prisma = MagicMock()
        mock_prisma.db.litellm_managedvectorstoreindextable.find_many = AsyncMock()

        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
            with pytest.raises(HTTPException) as exc_info:
                await index_list(
                    user_api_key_dict=UserAPIKeyAuth(
                        token="sk-test",
                        key_name="sk-...test",
                        user_role=LitellmUserRoles.INTERNAL_USER,
                    )
                )

        assert exc_info.value.status_code == 403
        assert "Only proxy admins can list" in exc_info.value.detail
        mock_prisma.db.litellm_managedvectorstoreindextable.find_many.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_index_list_requires_db_connection(self):
        with patch("litellm.proxy.proxy_server.prisma_client", None):
            with pytest.raises(HTTPException) as exc_info:
                await index_list(user_api_key_dict=self._admin())

        assert exc_info.value.status_code == 500
        assert CommonProxyErrors.db_not_connected_error.value in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_index_list_returns_db_rows_newest_first(self):
        """Rows round-trip into typed models and DB ordering (created_at desc) is requested."""
        rows = [
            self._index_row("idx-2", "index-b"),
            self._index_row("idx-1", "index-a"),
        ]
        mock_prisma = MagicMock()
        mock_prisma.db.litellm_managedvectorstoreindextable.find_many = AsyncMock(return_value=rows)

        with patch("litellm.proxy.proxy_server.prisma_client", mock_prisma):
            result = await index_list(user_api_key_dict=self._admin())

        assert isinstance(result, IndexListResponse)
        assert result.object == "list"
        assert [index.index_name for index in result.data] == ["index-b", "index-a"]
        assert result.data[0].litellm_params.vector_store_index == "real-index-b"
        assert result.data[0].litellm_params.vector_store_name == "azure-ai-search"
        assert result.data[1].litellm_params.vector_store_index == "real-index-a"
        mock_prisma.db.litellm_managedvectorstoreindextable.find_many.assert_awaited_once_with(
            order={"created_at": "desc"}
        )

    def test_get_v1_indexes_route_registered(self):
        from litellm.proxy.vector_store_endpoints.endpoints import router

        routes = [
            (method, getattr(route, "path", None))
            for route in router.routes
            for method in (getattr(route, "methods", None) or ())
        ]
        assert ("GET", "/v1/indexes") in routes


class TestIsAllowedToCallVectorStoreFilesEndpoint:
    def _mock_provider_config(self):
        provider_config = MagicMock()
        provider_config.get_vector_store_file_endpoints_by_type.return_value = {
            "read": (("GET", "/vector_stores/{vector_store_id}/files"),),
            "write": (
                ("POST", "/vector_stores/{vector_store_id}/files"),
                ("DELETE", "/vector_stores/{vector_store_id}/files/{file_id}"),
            ),
        }
        return provider_config

    def test_allows_access_with_permissions(self):
        mock_request = MagicMock(spec=Request)
        mock_request.method = "GET"
        mock_request.url.path = "/v1/vector_stores/my-index/files"

        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["read", "write"]}
            ]
        }
        mock_user_api_key.team_metadata = None

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_store_files_config",
            return_value=self._mock_provider_config(),
        ):
            result = is_allowed_to_call_vector_store_files_endpoint(
                provider=LlmProviders.OPENAI,
                vector_store_id="my-index",
                request=mock_request,
                user_api_key_dict=mock_user_api_key,
            )

        assert result is True

    def test_raises_when_permission_missing(self):
        mock_request = MagicMock(spec=Request)
        mock_request.method = "POST"
        mock_request.url.path = "/v1/vector_stores/my-index/files"

        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = {
            "allowed_vector_store_indexes": [
                {"index_name": "my-index", "index_permissions": ["read"]}
            ]
        }
        mock_user_api_key.team_metadata = None

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_store_files_config",
            return_value=self._mock_provider_config(),
        ):
            with pytest.raises(HTTPException) as exc_info:
                is_allowed_to_call_vector_store_files_endpoint(
                    provider=LlmProviders.OPENAI,
                    vector_store_id="my-index",
                    request=mock_request,
                    user_api_key_dict=mock_user_api_key,
                )

        assert exc_info.value.status_code == 403

    def test_returns_none_when_provider_not_supported(self):
        mock_request = MagicMock(spec=Request)
        mock_request.method = "GET"
        mock_request.url.path = "/v1/vector_stores/my-index/files"

        mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key.user_role = None
        mock_user_api_key.metadata = {}
        mock_user_api_key.team_metadata = {}

        with patch(
            "litellm.proxy.vector_store_endpoints.utils.ProviderConfigManager.get_provider_vector_store_files_config",
            return_value=None,
        ):
            result = is_allowed_to_call_vector_store_files_endpoint(
                provider=LlmProviders.OPENAI,
                vector_store_id="my-index",
                request=mock_request,
                user_api_key_dict=mock_user_api_key,
            )

        assert result is None


class TestVectorStoreManagementEndpointsExist:
    def test_vector_store_management_endpoints_exist_on_proxy_startup(self):
        """
        Test that all vector store management endpoints are registered on proxy app startup.

        Verifies the following endpoints exist in the proxy_server app:
        - POST /vector_store/new
        - GET /vector_store/list
        - POST /vector_store/delete
        - POST /vector_store/info
        - POST /vector_store/update
        """
        import importlib

        from litellm.proxy._lazy_features import LAZY_FEATURES
        from litellm.proxy.proxy_server import app

        # Force-register the lazy vector_store_management routes so the
        # assertions can find them.
        already_registered = any(
            getattr(r, "path", None) == "/vector_store/new" for r in app.routes
        )
        if not already_registered:
            for feat in LAZY_FEATURES:
                if feat.name == "vector_store_management":
                    module = importlib.import_module(feat.module_path)
                    feat.register_fn(app, module)
                    break

        # Define expected endpoints
        expected_endpoints = [
            ("POST", "/vector_store/new"),
            ("GET", "/vector_store/list"),
            ("POST", "/vector_store/delete"),
            ("POST", "/vector_store/info"),
            ("POST", "/vector_store/update"),
        ]

        # Get all routes from the app
        app_routes = []
        for route in app.routes:
            methods = getattr(route, "methods", None)
            path = getattr(route, "path", None)
            if methods is not None and path is not None:
                for method in methods:
                    app_routes.append((method, path))

        # Verify each expected endpoint exists
        for method, path in expected_endpoints:
            assert (method, path) in app_routes, (
                f"Expected endpoint {method} {path} not found in registered routes. "
                f"Available routes: {app_routes}"
            )


@pytest.mark.asyncio
async def test_vector_store_synchronization_across_instances():
    """
    Test that vector stores are properly synchronized across multiple instances.

    This test simulates the scenario where:
    1. Instance 1 creates a vector store (writes to DB, updates its own cache)
    2. Instance 2 should be able to find it (via database fallback)
    3. Instance 1 deletes the vector store (removes from DB, updates its own cache)
    4. Instance 2 should not show it in the list (database is source of truth)
    """
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock, MagicMock

    from litellm.types.vector_stores import (
        LiteLLM_ManagedVectorStore,
        VectorStoreDeleteRequest,
    )
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

    # Simulate two instances with separate in-memory registries
    instance_1_registry = VectorStoreRegistry(vector_stores=[])
    instance_2_registry = VectorStoreRegistry(vector_stores=[])

    # Mock database that both instances share
    mock_db_vector_stores = []

    async def mock_find_unique(where):
        """Mock find_unique for checking if vector store exists"""
        vector_store_id = where.get("vector_store_id")
        for vs in mock_db_vector_stores:
            if vs.get("vector_store_id") == vector_store_id:
                # Create a simple object that dict() can convert
                class MockVectorStore:
                    def __init__(self, data):
                        for key, value in data.items():
                            setattr(self, key, value)
                        self._data = data

                    def __iter__(self):
                        return iter(self._data.items())

                return MockVectorStore(vs)
        return None

    async def mock_find_many(order=None):
        """Mock find_many for listing vector stores"""
        # Return objects that can be converted to dict using dict()
        # The _get_vector_stores_from_db uses dict(vector_store), so we need to make it work
        result = []
        for vs in mock_db_vector_stores:
            # Create a simple object that dict() can convert
            class MockVectorStore:
                def __init__(self, data):
                    for key, value in data.items():
                        setattr(self, key, value)
                    self._data = data

                def __iter__(self):
                    return iter(self._data.items())

            result.append(MockVectorStore(vs))
        return result

    async def mock_create(data):
        """Mock create for adding vector store to DB"""
        vector_store = data.copy()
        mock_db_vector_stores.append(vector_store)
        mock_obj = MagicMock()
        mock_obj.model_dump.return_value = vector_store
        for key, value in vector_store.items():
            setattr(mock_obj, key, value)
        return mock_obj

    async def mock_delete(where):
        """Mock delete for removing vector store from DB"""
        vector_store_id = where.get("vector_store_id")
        mock_db_vector_stores[:] = [
            vs
            for vs in mock_db_vector_stores
            if vs.get("vector_store_id") != vector_store_id
        ]
        return None

    # Create mock prisma client
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_managedvectorstorestable.find_unique = AsyncMock(
        side_effect=mock_find_unique
    )
    mock_prisma_client.db.litellm_managedvectorstorestable.find_many = AsyncMock(
        side_effect=mock_find_many
    )
    mock_prisma_client.db.litellm_managedvectorstorestable.create = AsyncMock(
        side_effect=mock_create
    )
    mock_prisma_client.db.litellm_managedvectorstorestable.delete = AsyncMock(
        side_effect=mock_delete
    )

    # Test vector store data
    test_vector_store_id = "test-sync-store-001"
    test_vector_store: LiteLLM_ManagedVectorStore = {
        "vector_store_id": test_vector_store_id,
        "custom_llm_provider": "bedrock",
        "vector_store_name": "Test Sync Store",
        "vector_store_description": "Testing synchronization",
        "litellm_params": {
            "vector_store_id": test_vector_store_id,
            "custom_llm_provider": "bedrock",
            "region_name": "us-east-1",
        },
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }

    # Step 1: Create vector store on Instance 1
    # (Simulate what happens in new_vector_store endpoint)
    await mock_prisma_client.db.litellm_managedvectorstorestable.create(
        data=test_vector_store
    )
    instance_1_registry.add_vector_store_to_registry(vector_store=test_vector_store)

    # Verify it's in Instance 1's memory
    assert (
        instance_1_registry.get_litellm_managed_vector_store_from_registry(
            test_vector_store_id
        )
        is not None
    ), "Vector store should be in Instance 1's memory"

    # Verify it's in the database
    db_store = await mock_prisma_client.db.litellm_managedvectorstorestable.find_unique(
        where={"vector_store_id": test_vector_store_id}
    )
    assert db_store is not None, "Vector store should be in database"

    # Step 2: Instance 2 should be able to find it via database fallback
    # (Simulate what happens in pop_vector_stores_to_run_with_db_fallback)
    found_store = (
        await instance_2_registry.get_litellm_managed_vector_store_from_registry_or_db(
            vector_store_id=test_vector_store_id, prisma_client=mock_prisma_client
        )
    )
    assert found_store is not None, "Instance 2 should find vector store from database"
    assert found_store.get("vector_store_id") == test_vector_store_id

    # Verify it's now cached in Instance 2's memory
    assert (
        instance_2_registry.get_litellm_managed_vector_store_from_registry(
            test_vector_store_id
        )
        is not None
    ), "Vector store should now be cached in Instance 2's memory"

    # Step 3: Test that Instance 2 can list vector stores from database
    # (Simulate what happens in list_vector_stores endpoint - using DB as source of truth)
    vector_stores_from_db = await VectorStoreRegistry.get_vector_stores_from_db(
        prisma_client=mock_prisma_client
    )

    # Verify vector store appears in the database list
    vector_store_ids = [vs.get("vector_store_id") for vs in vector_stores_from_db]
    assert (
        test_vector_store_id in vector_store_ids
    ), "Instance 2 should see vector store from database"

    # Verify the list endpoint logic: only show DB stores (filter out stale cache)
    # This simulates what list_vector_stores does
    db_vector_store_ids = {
        vs.get("vector_store_id")
        for vs in vector_stores_from_db
        if vs.get("vector_store_id")
    }

    # Instance 2's in-memory cache should only contain stores that exist in DB
    # (This is what the list endpoint cleanup does)
    for vs in list(instance_2_registry.vector_stores):
        vs_id = vs.get("vector_store_id")
        if vs_id and vs_id not in db_vector_store_ids:
            instance_2_registry.delete_vector_store_from_registry(vector_store_id=vs_id)

    # After cleanup, instance 2 should still have the vector store (it's in DB)
    assert (
        instance_2_registry.get_litellm_managed_vector_store_from_registry(
            test_vector_store_id
        )
        is not None
    ), "Instance 2 should still have vector store (it exists in DB)"

    # Step 4: Delete vector store on Instance 1
    # (Simulate what happens in delete_vector_store endpoint)
    await mock_prisma_client.db.litellm_managedvectorstorestable.delete(
        where={"vector_store_id": test_vector_store_id}
    )
    instance_1_registry.delete_vector_store_from_registry(
        vector_store_id=test_vector_store_id
    )

    # Verify it's removed from Instance 1's memory
    assert (
        instance_1_registry.get_litellm_managed_vector_store_from_registry(
            test_vector_store_id
        )
        is None
    ), "Vector store should be removed from Instance 1's memory"

    # Verify it's removed from database
    db_store_after_delete = (
        await mock_prisma_client.db.litellm_managedvectorstorestable.find_unique(
            where={"vector_store_id": test_vector_store_id}
        )
    )
    assert db_store_after_delete is None, "Vector store should be removed from database"

    # Step 5: Instance 2 should NOT show it in the list (database is source of truth)
    # The list endpoint logic should clean up stale cache entries
    vector_stores_from_db_after_delete = (
        await VectorStoreRegistry.get_vector_stores_from_db(
            prisma_client=mock_prisma_client
        )
    )

    # Verify vector store does NOT appear in the database list
    vector_store_ids_after_delete = [
        vs.get("vector_store_id") for vs in vector_stores_from_db_after_delete
    ]
    assert (
        test_vector_store_id not in vector_store_ids_after_delete
    ), "Deleted vector store should not be in database"

    # Simulate list endpoint cleanup logic
    db_vector_store_ids_after_delete = {
        vs.get("vector_store_id")
        for vs in vector_stores_from_db_after_delete
        if vs.get("vector_store_id")
    }

    # Remove any in-memory vector stores that no longer exist in database
    for vs in list(instance_2_registry.vector_stores):
        vs_id = vs.get("vector_store_id")
        if vs_id and vs_id not in db_vector_store_ids_after_delete:
            instance_2_registry.delete_vector_store_from_registry(vector_store_id=vs_id)

    # Verify it was removed from Instance 2's cache
    assert (
        instance_2_registry.get_litellm_managed_vector_store_from_registry(
            test_vector_store_id
        )
        is None
    ), "Deleted vector store should be removed from Instance 2's cache"

    # Step 6: Test that using a deleted vector store fails gracefully
    # (Simulate what happens in pop_vector_stores_to_run_with_db_fallback)
    non_default_params = {"vector_store_ids": [test_vector_store_id]}
    vector_stores_to_run = (
        await instance_2_registry.pop_vector_stores_to_run_with_db_fallback(
            non_default_params=non_default_params,
            tools=None,
            prisma_client=mock_prisma_client,
        )
    )

    assert (
        len(vector_stores_to_run) == 0
    ), "Deleted vector store should not be returned when trying to use it"


@pytest.mark.asyncio
async def test_vector_store_update_and_list_synchronization():
    """
    Test that vector store updates are properly synchronized across multiple instances.

    This test simulates the scenario where:
    1. Instance 1 creates a vector store
    2. Instance 2 caches it in memory
    3. Instance 1 updates the vector store in the database
    4. Instance 2 should see the updated data when listing (database is source of truth)

    This is a regression test to prevent the bug where Instance 2 would show
    stale cached data instead of the updated database version.
    """
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock, MagicMock

    from litellm.types.vector_stores import LiteLLM_ManagedVectorStore
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

    # Simulate two instances with separate in-memory registries
    instance_1_registry = VectorStoreRegistry(vector_stores=[])
    instance_2_registry = VectorStoreRegistry(vector_stores=[])

    # Mock database that both instances share
    mock_db_vector_stores = []

    async def mock_find_many(order=None):
        """Mock find_many for listing vector stores"""
        result = []
        for vs in mock_db_vector_stores:

            class MockVectorStore:
                def __init__(self, data):
                    for key, value in data.items():
                        setattr(self, key, value)
                    self._data = data

                def __iter__(self):
                    return iter(self._data.items())

            result.append(MockVectorStore(vs))
        return result

    async def mock_create(data):
        """Mock create for adding vector store to DB"""
        vector_store = data.copy()
        mock_db_vector_stores.append(vector_store)
        mock_obj = MagicMock()
        mock_obj.model_dump.return_value = vector_store
        return mock_obj

    async def mock_update(where, data):
        """Mock update for modifying vector store in DB"""
        vector_store_id = where.get("vector_store_id")
        for i, vs in enumerate(mock_db_vector_stores):
            if vs.get("vector_store_id") == vector_store_id:
                # Update the vector store
                mock_db_vector_stores[i].update(data)
                mock_obj = MagicMock()
                mock_obj.model_dump.return_value = mock_db_vector_stores[i]
                return mock_obj
        raise Exception(f"Vector store {vector_store_id} not found")

    # Create mock prisma client
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_managedvectorstorestable.find_many = AsyncMock(
        side_effect=mock_find_many
    )
    mock_prisma_client.db.litellm_managedvectorstorestable.create = AsyncMock(
        side_effect=mock_create
    )
    mock_prisma_client.db.litellm_managedvectorstorestable.update = AsyncMock(
        side_effect=mock_update
    )

    # Test vector store data
    test_vector_store_id = "test-update-store-001"
    original_name = "Original Name"
    updated_name = "Updated Name"

    test_vector_store: LiteLLM_ManagedVectorStore = {
        "vector_store_id": test_vector_store_id,
        "custom_llm_provider": "bedrock",
        "vector_store_name": original_name,
        "vector_store_description": "Testing update synchronization",
        "litellm_params": {
            "vector_store_id": test_vector_store_id,
            "custom_llm_provider": "bedrock",
            "region_name": "us-east-1",
        },
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }

    # Step 1: Create vector store on Instance 1
    await mock_prisma_client.db.litellm_managedvectorstorestable.create(
        data=test_vector_store
    )
    instance_1_registry.add_vector_store_to_registry(vector_store=test_vector_store)

    # Step 2: Instance 2 fetches and caches the vector store
    vector_stores_from_db = await VectorStoreRegistry.get_vector_stores_from_db(
        prisma_client=mock_prisma_client
    )
    for vs in vector_stores_from_db:
        if vs.get("vector_store_id") == test_vector_store_id:
            instance_2_registry.add_vector_store_to_registry(vector_store=vs)

    # Verify both instances have the original data
    instance_1_vs = instance_1_registry.get_litellm_managed_vector_store_from_registry(
        test_vector_store_id
    )
    instance_2_vs = instance_2_registry.get_litellm_managed_vector_store_from_registry(
        test_vector_store_id
    )
    assert instance_1_vs.get("vector_store_name") == original_name
    assert instance_2_vs.get("vector_store_name") == original_name

    # Step 3: Instance 1 updates the vector store in the database
    # (Simulating what happens in update_vector_store endpoint)
    update_data = {"vector_store_name": updated_name}
    await mock_prisma_client.db.litellm_managedvectorstorestable.update(
        where={"vector_store_id": test_vector_store_id}, data=update_data
    )

    # Instance 1 updates its own cache
    updated_vs_instance_1 = test_vector_store.copy()
    updated_vs_instance_1["vector_store_name"] = updated_name
    instance_1_registry.update_vector_store_in_registry(
        vector_store_id=test_vector_store_id, updated_data=updated_vs_instance_1
    )

    # Verify Instance 1 has the updated data
    instance_1_vs_after_update = (
        instance_1_registry.get_litellm_managed_vector_store_from_registry(
            test_vector_store_id
        )
    )
    assert instance_1_vs_after_update.get("vector_store_name") == updated_name

    # Verify Instance 2 still has stale data in cache
    instance_2_vs_before_list = (
        instance_2_registry.get_litellm_managed_vector_store_from_registry(
            test_vector_store_id
        )
    )
    assert (
        instance_2_vs_before_list.get("vector_store_name") == original_name
    ), "Instance 2 should still have stale cached data before list operation"

    # Step 4: Instance 2 calls list endpoint (which should sync with database)
    # This simulates what list_vector_stores endpoint does
    vector_stores_from_db_after_update = (
        await VectorStoreRegistry.get_vector_stores_from_db(
            prisma_client=mock_prisma_client
        )
    )

    # Build map from database vector stores (database is source of truth)
    vector_store_map = {}
    for vector_store in vector_stores_from_db_after_update:
        vector_store_id = vector_store.get("vector_store_id")
        if vector_store_id:
            vector_store_map[vector_store_id] = vector_store

            # Update in-memory registry with database versions (this is the key fix)
            instance_2_registry.update_vector_store_in_registry(
                vector_store_id=vector_store_id, updated_data=vector_store
            )

    # Step 5: Verify Instance 2 now has the updated data
    instance_2_vs_after_list = (
        instance_2_registry.get_litellm_managed_vector_store_from_registry(
            test_vector_store_id
        )
    )
    assert (
        instance_2_vs_after_list.get("vector_store_name") == updated_name
    ), "Instance 2 should have updated data after list operation syncs with database"

    # Verify the list returned the correct data
    combined_vector_stores = list(vector_store_map.values())
    assert len(combined_vector_stores) == 1
    assert combined_vector_stores[0].get("vector_store_id") == test_vector_store_id
    assert (
        combined_vector_stores[0].get("vector_store_name") == updated_name
    ), "List should return updated data from database"


@pytest.mark.asyncio
async def test_new_vector_store_persists_embedding_reference_without_credentials():
    import json

    from litellm.types.vector_stores import LiteLLM_ManagedVectorStore

    mock_prisma_client = MagicMock()

    # Mock vector store request with embedding_model but no embedding_config
    vector_store_data: LiteLLM_ManagedVectorStore = {
        "vector_store_id": "test-store-001",
        "custom_llm_provider": "openai",
        "litellm_params": {
            "litellm_embedding_model": "text-embedding-ada-002",
            # Note: litellm_embedding_config is not provided
        },
    }

    # Mock user API key
    mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
    mock_user_api_key.user_role = None
    mock_user_api_key.team_id = None
    mock_user_api_key.user_id = None

    # Mock database operations
    mock_prisma_client.db.litellm_managedvectorstorestable.find_unique = AsyncMock(
        return_value=None  # Vector store doesn't exist yet
    )
    # Track what was passed to create
    captured_create_data = {}

    async def mock_create(*args, **kwargs):
        captured_create_data.update(kwargs.get("data", {}))
        mock_created_vector_store = MagicMock()
        mock_created_vector_store.model_dump.return_value = {
            "vector_store_id": "test-store-001",
            "custom_llm_provider": "openai",
            "litellm_params": kwargs.get("data", {}).get("litellm_params"),
        }
        return mock_created_vector_store

    mock_prisma_client.db.litellm_managedvectorstorestable.create = AsyncMock(
        side_effect=mock_create
    )

    mock_registry = MagicMock()
    mock_registry.add_vector_store_to_registry = MagicMock()
    mock_registry.is_config_vector_store.return_value = False

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
        patch.object(litellm, "vector_store_registry", mock_registry),
    ):
        result = await new_vector_store(vector_store=vector_store_data, user_api_key_dict=mock_user_api_key)

    assert result["status"] == "success"
    litellm_params_json = captured_create_data.get("litellm_params")
    assert litellm_params_json is not None
    litellm_params_dict = json.loads(litellm_params_json)
    assert "litellm_embedding_config" not in litellm_params_dict
    assert litellm_params_dict["litellm_embedding_model"] == "text-embedding-ada-002"

    response_vs = result["vector_store"]
    assert "api_key" not in _serialize_litellm_params(response_vs.get("litellm_params"))


def _sap_embedding_config_naming_server_files() -> dict[str, object]:
    return {
        "api_key": json.dumps(
            {
                "clientid": "vector-store-client",
                "url": "https://sap.example/auth",
                "serviceurls": {"AI_API_URL": "https://sap.example/api"},
                "cert_file_path": "/etc/litellm/cert.pem",
                "key_file_path": "/etc/litellm/key.pem",
            }
        )
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_role", "saved"),
    [(LitellmUserRoles.INTERNAL_USER, False), (LitellmUserRoles.TEAM, False), (LitellmUserRoles.PROXY_ADMIN, True)],
)
async def test_only_a_proxy_admin_can_save_a_vector_store_whose_embedding_key_names_server_files(user_role, saved):
    from litellm.proxy._types import ProxyException

    prisma = MagicMock()
    prisma.db.litellm_managedvectorstorestable.find_unique = AsyncMock(return_value=None)
    created = MagicMock()
    created.model_dump.return_value = {"vector_store_id": "sap-files-store", "custom_llm_provider": "milvus"}
    prisma.db.litellm_managedvectorstorestable.create = AsyncMock(return_value=created)
    registry = MagicMock()
    registry.is_config_vector_store.return_value = False
    vector_store: Final = {
        "vector_store_id": "sap-files-store",
        "custom_llm_provider": "milvus",
        "litellm_params": {
            "litellm_embedding_model": "sap/text-embedding-3-small",
            "litellm_embedding_config": _sap_embedding_config_naming_server_files(),
        },
    }
    caller: Final = UserAPIKeyAuth(user_role=user_role, user_id="vector-store-writer")

    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma),  # test-quality-ok: proxy_server global, no seam
        patch.object(litellm, "vector_store_registry", registry),
    ):
        if saved:
            result = await new_vector_store(vector_store=vector_store, user_api_key_dict=caller)
            assert result["status"] == "success"
        else:
            with pytest.raises(ProxyException) as exc_info:
                await new_vector_store(vector_store=vector_store, user_api_key_dict=caller)
            assert (exc_info.value.code, exc_info.value.param) == ("403", "api_key")

    assert prisma.db.litellm_managedvectorstorestable.create.await_count == (1 if saved else 0)


@pytest.mark.asyncio
async def test_a_non_admin_can_still_save_a_vector_store_whose_embedding_key_carries_inline_pem():
    prisma = MagicMock()
    prisma.db.litellm_managedvectorstorestable.find_unique = AsyncMock(return_value=None)
    created = MagicMock()
    created.model_dump.return_value = {"vector_store_id": "sap-inline-store", "custom_llm_provider": "milvus"}
    prisma.db.litellm_managedvectorstorestable.create = AsyncMock(return_value=created)
    registry = MagicMock()
    registry.is_config_vector_store.return_value = False
    inline_key: Final = json.dumps(
        {
            "clientid": "vector-store-client",
            "url": "https://sap.example/auth",
            "serviceurls": {"AI_API_URL": "https://sap.example/api"},
            "certificate": "inline-certificate-text",
            "key": "inline-key-text",
        }
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma),  # test-quality-ok: proxy_server global, no seam
        patch.object(litellm, "vector_store_registry", registry),
    ):
        result = await new_vector_store(
            vector_store={
                "vector_store_id": "sap-inline-store",
                "custom_llm_provider": "milvus",
                "litellm_params": {
                    "litellm_embedding_model": "sap/text-embedding-3-small",
                    "litellm_embedding_config": {"api_key": inline_key},
                },
            },
            user_api_key_dict=UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER, user_id="vector-store-writer"),
        )

    assert result["status"] == "success"
    prisma.db.litellm_managedvectorstorestable.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_new_vector_store_auto_resolves_from_router():
    """Test that new_vector_store auto-resolves embedding config from router when model is config-defined."""
    import json

    from litellm.types.router import Deployment, LiteLLM_Params
    from litellm.types.vector_stores import LiteLLM_ManagedVectorStore

    mock_prisma_client = MagicMock()

    # Mock vector store request with embedding_model but no embedding_config
    vector_store_data: LiteLLM_ManagedVectorStore = {
        "vector_store_id": "test-store-router-001",
        "custom_llm_provider": "openai",
        "litellm_params": {
            "litellm_embedding_model": "config-embedding-model",
            # Note: litellm_embedding_config is not provided
        },
    }

    # Mock router with the model
    mock_router = MagicMock()
    mock_litellm_params = MagicMock(spec=LiteLLM_Params)
    mock_litellm_params.api_key = "router-resolved-api-key"
    mock_litellm_params.api_base = "https://router-resolved-base.com"
    mock_litellm_params.api_version = "2024-03-01"

    mock_deployment = MagicMock(spec=Deployment)
    mock_deployment.litellm_params = mock_litellm_params

    mock_router.get_deployment_by_model_group_name.return_value = mock_deployment

    # Mock user API key
    mock_user_api_key = MagicMock(spec=UserAPIKeyAuth)
    mock_user_api_key.user_role = None
    mock_user_api_key.team_id = None
    mock_user_api_key.user_id = None

    # Mock database operations
    mock_prisma_client.db.litellm_managedvectorstorestable.find_unique = AsyncMock(
        return_value=None  # Vector store doesn't exist yet
    )

    # Track what was passed to create
    captured_create_data = {}

    async def mock_create(*args, **kwargs):
        captured_create_data.update(kwargs.get("data", {}))
        mock_created_vector_store = MagicMock()
        mock_created_vector_store.model_dump.return_value = {
            "vector_store_id": "test-store-router-001",
            "custom_llm_provider": "openai",
            "litellm_params": kwargs.get("data", {}).get("litellm_params"),
        }
        return mock_created_vector_store

    mock_prisma_client.db.litellm_managedvectorstorestable.create = AsyncMock(side_effect=mock_create)

    mock_registry = MagicMock()
    mock_registry.add_vector_store_to_registry = MagicMock()
    mock_registry.is_config_vector_store.return_value = False

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
        patch("litellm.proxy.proxy_server.llm_router", mock_router),
        patch.object(litellm, "vector_store_registry", mock_registry),
    ):
        result = await new_vector_store(
            vector_store=vector_store_data, user_api_key_dict=mock_user_api_key
        )

    assert result["status"] == "success"
    # Resolution against the router happens at request-handling time now,
    # not at row creation. The persisted ``litellm_params`` carries only
    # the model reference, never the cleartext credential.
    litellm_params_json = captured_create_data.get("litellm_params")
    assert litellm_params_json is not None
    litellm_params_dict = json.loads(litellm_params_json)
    assert "litellm_embedding_config" not in litellm_params_dict
    assert litellm_params_dict["litellm_embedding_model"] == "config-embedding-model"

    response_vs = result["vector_store"]
    assert "router-resolved-api-key" not in _serialize_litellm_params(
        response_vs.get("litellm_params")
    )


def _stub_user_api_key(
    *,
    team_id=None,
    user_role=None,
    object_permission=None,
    object_permission_id=None,
    team_object_permission_id=None,
):
    user = UserAPIKeyAuth(team_id=team_id, user_role=user_role)
    user.object_permission = object_permission
    user.object_permission_id = object_permission_id
    user.team_object_permission_id = team_object_permission_id
    return user


class TestCheckVectorStoreAccess:
    """Test suite for _check_vector_store_access function."""

    @pytest.mark.asyncio
    async def test_access_granted_when_no_team_id(self):
        """Test that access is granted when vector store has no team_id (legacy behavior)."""
        vector_store: LiteLLM_ManagedVectorStore = {
            "vector_store_id": "test-store",
            "custom_llm_provider": "openai",
            # No team_id field
        }

        user = _stub_user_api_key(team_id="team-123")
        result = await _check_vector_store_access(vector_store, user)
        assert result is True

    @pytest.mark.asyncio
    async def test_access_granted_when_team_ids_match(self):
        """Test that access is granted when user's team_id matches vector store's team_id."""
        vector_store: LiteLLM_ManagedVectorStore = {
            "vector_store_id": "test-store",
            "custom_llm_provider": "openai",
            "team_id": "team-123",
        }

        user = _stub_user_api_key(team_id="team-123")
        result = await _check_vector_store_access(vector_store, user)
        assert result is True

    @pytest.mark.asyncio
    async def test_access_denied_when_team_ids_dont_match(self):
        """Test that access is denied when user's team_id doesn't match vector store's team_id."""
        vector_store: LiteLLM_ManagedVectorStore = {
            "vector_store_id": "test-store",
            "custom_llm_provider": "openai",
            "team_id": "team-123",
        }

        user = _stub_user_api_key(team_id="team-456")
        result = await _check_vector_store_access(vector_store, user)
        assert result is False

    @pytest.mark.asyncio
    async def test_access_denied_when_vector_store_has_team_id_but_user_doesnt(self):
        """Test that access is denied when vector store has team_id but user doesn't."""
        vector_store: LiteLLM_ManagedVectorStore = {
            "vector_store_id": "test-store",
            "custom_llm_provider": "openai",
            "team_id": "team-123",
        }

        user = _stub_user_api_key(team_id=None)
        result = await _check_vector_store_access(vector_store, user)
        assert result is False


@pytest.mark.asyncio
async def test_create_vector_store_in_db():
    """Test that create_vector_store_in_db correctly creates a vector store in the database."""
    from datetime import datetime, timezone

    mock_prisma_client = MagicMock()

    # Mock vector store data
    vector_store_id = "test-create-store-001"
    custom_llm_provider = "openai"
    vector_store_name = "Test Store"
    vector_store_description = "Test Description"
    vector_store_metadata = {"key": "value"}
    litellm_params = {"api_key": "test-key"}
    team_id = "team-123"
    user_id = "user-456"

    # Mock database operations
    mock_prisma_client.db.litellm_managedvectorstorestable.find_unique = AsyncMock(
        return_value=None  # Vector store doesn't exist yet
    )

    created_vector_store_data = {
        "vector_store_id": vector_store_id,
        "custom_llm_provider": custom_llm_provider,
        "vector_store_name": vector_store_name,
        "vector_store_description": vector_store_description,
        "vector_store_metadata": '{"key": "value"}',
        "litellm_params": '{"api_key": "test-key"}',
        "team_id": team_id,
        "user_id": user_id,
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }

    mock_created_vector_store = MagicMock()
    mock_created_vector_store.model_dump.return_value = created_vector_store_data

    mock_prisma_client.db.litellm_managedvectorstorestable.create = AsyncMock(
        return_value=mock_created_vector_store
    )

    mock_registry = MagicMock()
    mock_registry.add_vector_store_to_registry = MagicMock()

    with patch.object(litellm, "vector_store_registry", mock_registry):
        result = await create_vector_store_in_db(
            vector_store_id=vector_store_id,
            custom_llm_provider=custom_llm_provider,
            prisma_client=mock_prisma_client,
            vector_store_name=vector_store_name,
            vector_store_description=vector_store_description,
            vector_store_metadata=vector_store_metadata,
            litellm_params=litellm_params,
            team_id=team_id,
            user_id=user_id,
        )

    # Verify the result
    assert result is not None
    assert result["vector_store_id"] == vector_store_id
    assert result["custom_llm_provider"] == custom_llm_provider

    # Verify database was called correctly
    mock_prisma_client.db.litellm_managedvectorstorestable.find_unique.assert_called_once_with(
        where={"vector_store_id": vector_store_id}
    )
    mock_prisma_client.db.litellm_managedvectorstorestable.create.assert_called_once()

    # Verify registry was updated
    mock_registry.add_vector_store_to_registry.assert_called_once()

    # Verify that create was called with correct data structure
    create_call_args = (
        mock_prisma_client.db.litellm_managedvectorstorestable.create.call_args
    )
    create_data = create_call_args.kwargs.get("data", {})
    assert create_data["vector_store_id"] == vector_store_id
    assert create_data["custom_llm_provider"] == custom_llm_provider
    assert create_data["vector_store_name"] == vector_store_name
    assert create_data["vector_store_description"] == vector_store_description
    assert create_data["team_id"] == team_id
    assert create_data["user_id"] == user_id


@pytest.mark.asyncio
async def test_create_vector_store_in_db_raises_when_exists():
    """Test that create_vector_store_in_db raises HTTPException when vector store already exists."""
    mock_prisma_client = MagicMock()

    vector_store_id = "existing-store"

    # Mock that vector store already exists
    existing_vector_store = MagicMock()
    mock_prisma_client.db.litellm_managedvectorstorestable.find_unique = AsyncMock(
        return_value=existing_vector_store
    )

    with pytest.raises(HTTPException) as exc_info:
        await create_vector_store_in_db(
            vector_store_id=vector_store_id,
            custom_llm_provider="openai",
            prisma_client=mock_prisma_client,
        )

    assert exc_info.value.status_code == 400
    assert "already exists" in exc_info.value.detail.lower()

    # Verify create was not called
    mock_prisma_client.db.litellm_managedvectorstorestable.create.assert_not_called()


@pytest.mark.asyncio
async def test_create_vector_store_in_db_raises_when_no_db():
    """Test that create_vector_store_in_db raises HTTPException when database is not connected."""
    with pytest.raises(HTTPException) as exc_info:
        await create_vector_store_in_db(
            vector_store_id="test-store",
            custom_llm_provider="openai",
            prisma_client=None,
        )

    assert exc_info.value.status_code == 500
    assert "database not connected" in exc_info.value.detail.lower()


class TestRedactSensitiveLitellmParams:
    """
    ``litellm_params`` on a managed vector store carries the upstream
    provider credential (OpenAI ``api_key``, AWS ``aws_secret_access_key``,
    GCP ``vertex_credentials``, etc.). The list/info endpoints must redact
    those values before returning them to any caller — including read-only
    users and narrowly-scoped keys.
    """

    def test_redacts_well_known_credential_keys(self):
        from litellm.constants import REDACTED_BY_LITELM_STRING
        from litellm.proxy.vector_store_endpoints.management_endpoints import (
            _redact_sensitive_litellm_params,
        )

        params = {
            "api_key": "sk-real-openai-key-12345",
            "aws_access_key_id": "AKIAIOSFODNN7EXAMPLE",
            "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "vertex_credentials": (
                '{"type":"service_account","private_key":"-----BEGIN PRIVATE KEY-----..."}'
            ),
            "azure_authorization_token": "Bearer eyJhbGciOi...",
        }
        out = _redact_sensitive_litellm_params(params)
        for k in params:
            assert (
                out[k] == REDACTED_BY_LITELM_STRING
            ), f"{k} should be redacted, got {out[k]!r}"

    def test_preserves_non_sensitive_keys(self):
        from litellm.proxy.vector_store_endpoints.management_endpoints import (
            _redact_sensitive_litellm_params,
        )

        params = {
            "api_base": "https://api.openai.com/v1",
            "model": "text-embedding-3-large",
            "region": "us-east-1",
            "vector_store_id": "vs_abc123",
            "api_version": "2023-05-15",
        }
        out = _redact_sensitive_litellm_params(params)
        for k, v in params.items():
            assert out[k] == v, f"{k} should be preserved verbatim"

    def test_redacts_wire_protocol_connection_strings(self):
        """
        A MongoDB vector store's whole credential is its connection string:
        ``mongodb+srv://<user>:<password>@<cluster>`` embeds the database
        password, and none of the default api_key/secret/token patterns match
        the key name, so an unextended masker returns it verbatim to every
        caller of /vector_store/list and /vector_store/info.
        """
        from litellm.constants import REDACTED_BY_LITELM_STRING
        from litellm.proxy.vector_store_endpoints.management_endpoints import (
            _redact_sensitive_litellm_params,
        )

        password = "hunter2-not-for-callers"
        params = {
            "mongodb_connection_string": f"mongodb+srv://dbuser:{password}@cluster0.mongodb.net",
            "mongodb_database": "sample_mflix",
            "mongodb_collection": "embedded_movies",
            "mongodb_embedding_field": "plot_embedding",
            "mongodb_text_field": "plot",
            "litellm_embedding_model": "openai/text-embedding-ada-002",
        }
        out = _redact_sensitive_litellm_params(params)

        assert out["mongodb_connection_string"] == REDACTED_BY_LITELM_STRING
        assert password not in json.dumps(out)
        for k in (
            "mongodb_database",
            "mongodb_collection",
            "mongodb_embedding_field",
            "mongodb_text_field",
            "litellm_embedding_model",
        ):
            assert out[k] == params[k], f"{k} is not a credential and must survive redaction"

    def test_handles_none_and_empty(self):
        from litellm.proxy.vector_store_endpoints.management_endpoints import (
            _redact_sensitive_litellm_params,
        )

        assert _redact_sensitive_litellm_params(None) is None
        assert _redact_sensitive_litellm_params({}) == {}

    def test_redaction_does_not_mutate_input_litellm_params(self):
        from litellm.proxy.vector_store_endpoints.management_endpoints import (
            _redact_sensitive_litellm_params,
        )

        original = {
            "api_key": "sk-real-openai-key-12345",
            "api_base": "https://api.openai.com/v1",
        }
        snapshot = dict(original)
        _redact_sensitive_litellm_params(original)
        assert original == snapshot, "input dict must not be mutated"

    def test_redacts_nested_credentials_in_embedding_config(self):
        """
        ``/vector_store/new`` and ``/vector_store/update`` auto-resolve
        ``litellm_embedding_config`` from the model registry and store it
        as a nested dict inside ``litellm_params``. The nested dict carries
        its own ``api_key`` / ``aws_*`` / ``vertex_credentials``, and a
        non-recursive redactor would leak them.
        """
        from litellm.constants import REDACTED_BY_LITELM_STRING
        from litellm.proxy.vector_store_endpoints.management_endpoints import (
            _redact_sensitive_litellm_params,
        )

        params = {
            "model": "openai/text-embedding-3-large",
            "api_base": "https://api.openai.com/v1",
            "litellm_embedding_config": {
                "api_key": "sk-nested-secret",
                "api_base": "https://nested.example.com",
                "vertex_credentials": '{"private_key":"-----BEGIN..."}',
            },
        }
        out = _redact_sensitive_litellm_params(params)
        nested = out["litellm_embedding_config"]
        assert nested["api_key"] == REDACTED_BY_LITELM_STRING
        assert nested["vertex_credentials"] == REDACTED_BY_LITELM_STRING
        assert nested["api_base"] == "https://nested.example.com"
        # Top-level non-secrets preserved
        assert out["api_base"] == "https://api.openai.com/v1"
        assert out["model"] == "openai/text-embedding-3-large"

    def test_redacts_json_string_litellm_params(self):
        """
        The in-memory registry occasionally holds ``litellm_params`` as a
        JSON-serialized string rather than a dict. The redactor must parse,
        redact, and re-serialize so callers don't get the raw string back.
        """
        import json as _json

        from litellm.constants import REDACTED_BY_LITELM_STRING
        from litellm.proxy.vector_store_endpoints.management_endpoints import (
            _redact_sensitive_litellm_params,
        )

        params_json = _json.dumps(
            {
                "api_key": "sk-secret-from-json-string",
                "api_base": "https://api.openai.com/v1",
            }
        )
        out = _redact_sensitive_litellm_params(params_json)
        assert isinstance(out, str)
        parsed = _json.loads(out)
        assert parsed["api_key"] == REDACTED_BY_LITELM_STRING
        assert parsed["api_base"] == "https://api.openai.com/v1"

    def test_redacts_unparseable_string_litellm_params(self):
        """
        If ``litellm_params`` is a string that isn't valid JSON, the
        redactor must NOT echo the value back verbatim — it could contain
        opaque credential material.
        """
        from litellm.constants import REDACTED_BY_LITELM_STRING
        from litellm.proxy.vector_store_endpoints.management_endpoints import (
            _redact_sensitive_litellm_params,
        )

        out = _redact_sensitive_litellm_params(
            "this is not json but might contain a secret"
        )
        assert out == REDACTED_BY_LITELM_STRING


class TestUpdateVectorStoreAccessControlAndRedaction:
    """
    ``/vector_store/update`` previously skipped per-store access control
    (only the premium-feature gate ran), letting any authenticated
    premium principal mutate *any* vector store. It also returned the
    full DB row including ``litellm_params``, leaking provider
    credentials to the caller. Both are fixed at the endpoint level.
    """

    @pytest.mark.asyncio
    async def test_update_denied_when_caller_cannot_access_store(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.vector_store_endpoints.management_endpoints import (
            update_vector_store,
        )
        from litellm.types.vector_stores import VectorStoreUpdateRequest

        existing_row = MagicMock()
        existing_row.model_dump = MagicMock(
            return_value={
                "vector_store_id": "vs_other_team",
                "team_id": "team-A",
                "litellm_params": {"api_key": "sk-team-A-secret"},
            }
        )

        mock_prisma_client = MagicMock()
        mock_prisma_client.db.litellm_managedvectorstorestable.find_unique = AsyncMock(
            return_value=existing_row
        )

        with (
            patch(
                "litellm.proxy.vector_store_endpoints.management_endpoints.check_feature_access_for_user",
                new_callable=AsyncMock,
            ),
            patch(
                "litellm.proxy.vector_store_endpoints.management_endpoints._check_vector_store_access",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await update_vector_store(
                    data=VectorStoreUpdateRequest(
                        vector_store_id="vs_other_team",
                        vector_store_description="hijacked",
                    ),
                    user_api_key_dict=UserAPIKeyAuth(
                        user_id="attacker", team_id="team-B"
                    ),
                )
        assert exc_info.value.status_code == 403
        # The attacker must NOT see the existing credential in the
        # error message either.
        assert "sk-team-A-secret" not in str(exc_info.value.detail)
        # And the DB update must not have been called.
        mock_prisma_client.db.litellm_managedvectorstorestable.update.assert_not_called()

    @pytest.mark.asyncio
    async def test_update_response_redacts_litellm_params(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        from litellm.constants import REDACTED_BY_LITELM_STRING
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.vector_store_endpoints.management_endpoints import (
            update_vector_store,
        )
        from litellm.types.vector_stores import VectorStoreUpdateRequest

        existing_row = MagicMock()
        existing_row.model_dump = MagicMock(
            return_value={
                "vector_store_id": "vs_owned",
                "team_id": "team-A",
                "litellm_params": {
                    "api_key": "sk-real-openai-key-123",
                    "api_base": "https://api.openai.com/v1",
                },
            }
        )
        updated_row = MagicMock()
        updated_row.model_dump = MagicMock(
            return_value={
                "vector_store_id": "vs_owned",
                "team_id": "team-A",
                "vector_store_description": "new desc",
                "litellm_params": {
                    "api_key": "sk-real-openai-key-123",
                    "api_base": "https://api.openai.com/v1",
                },
            }
        )

        mock_prisma_client = MagicMock()
        mock_prisma_client.db.litellm_managedvectorstorestable.find_unique = AsyncMock(
            return_value=existing_row
        )
        mock_prisma_client.db.litellm_managedvectorstorestable.update = AsyncMock(
            return_value=updated_row
        )

        with (
            patch(
                "litellm.proxy.vector_store_endpoints.management_endpoints.check_feature_access_for_user",
                new_callable=AsyncMock,
            ),
            patch(
                "litellm.proxy.vector_store_endpoints.management_endpoints._check_vector_store_access",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
            patch("litellm.vector_store_registry", None),
        ):
            response = await update_vector_store(
                data=VectorStoreUpdateRequest(
                    vector_store_id="vs_owned",
                    vector_store_description="new desc",
                ),
                user_api_key_dict=UserAPIKeyAuth(user_id="owner", team_id="team-A"),
            )

        params = response["vector_store"]["litellm_params"]
        assert params["api_key"] == REDACTED_BY_LITELM_STRING
        assert params["api_base"] == "https://api.openai.com/v1"

    @pytest.mark.asyncio
    async def test_update_row_deleted_mid_update_returns_404(self):
        """A concurrent delete between the authorization read and the write makes Prisma's
        ``update`` return None. That must reuse the not-found 404 contract instead of
        turning an AttributeError into an opaque 500."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.proxy.vector_store_endpoints.management_endpoints import (
            update_vector_store,
        )
        from litellm.types.vector_stores import VectorStoreUpdateRequest

        existing_row = MagicMock()
        existing_row.model_dump = MagicMock(
            return_value={"vector_store_id": "vs_owned", "team_id": "team-A"}
        )

        mock_prisma_client = MagicMock()
        mock_prisma_client.db.litellm_managedvectorstorestable.find_unique = AsyncMock(
            return_value=existing_row
        )
        mock_prisma_client.db.litellm_managedvectorstorestable.update = AsyncMock(
            return_value=None
        )

        with (
            patch(  # test-quality-ok: stubs the auth gate so the test exercises the not-found branch under test
                "litellm.proxy.vector_store_endpoints.management_endpoints.check_feature_access_for_user",
                new_callable=AsyncMock,
            ),
            patch(  # test-quality-ok: stubs the auth gate so the test exercises the not-found branch under test
                "litellm.proxy.vector_store_endpoints.management_endpoints._check_vector_store_access",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),  # test-quality-ok: proxy_server module global is the endpoint's only injection point
            patch("litellm.vector_store_registry", None),  # test-quality-ok: litellm module global is the only injection point for the registry
        ):
            with pytest.raises(HTTPException) as exc_info:
                await update_vector_store(
                    data=VectorStoreUpdateRequest(
                        vector_store_id="vs_owned",
                        vector_store_description="new desc",
                    ),
                    user_api_key_dict=UserAPIKeyAuth(user_id="owner", team_id="team-A"),
                )

        assert exc_info.value.status_code == 404
        assert exc_info.value.detail == "Vector store with ID vs_owned not found"


class TestAzureAIDocumentWritePassthroughPermission:
    """Regression tests for the Azure AI Search passthrough write mapping.

    Azure's batch document write/merge/delete endpoint is
    ``POST /indexes/{name}/docs/index``. A non-admin team holding a ``write``
    grant on the index must be allowed to call it, while index lifecycle
    (create / update / delete the index itself) stays proxy-admin only.

    These exercise the real ``AzureAIVectorStoreConfig`` endpoint map on
    purpose (no mocked provider config), so reverting the map to the old
    ``("PUT", "/docs")`` entry makes ``test_team_with_write_grant_can_upload``
    fail.
    """

    INDEX = "my-index"

    READ_ROUTES = [
        ("GET", f"/azure_ai/indexes/{INDEX}/stats"),
        ("GET", f"/azure_ai/indexes/{INDEX}/docs"),
        ("GET", f"/azure_ai/indexes/{INDEX}/docs/$count"),
        ("GET", f"/azure_ai/indexes/{INDEX}/docs/seed-doc-1"),
        ("GET", f"/azure_ai/indexes/{INDEX}/docs/suggest"),
        ("GET", f"/azure_ai/indexes/{INDEX}/docs/autocomplete"),
        ("POST", f"/azure_ai/indexes/{INDEX}/docs/suggest"),
        ("POST", f"/azure_ai/indexes/{INDEX}/docs/autocomplete"),
        ("POST", f"/azure_ai/indexes/{INDEX}/analyze"),
    ]

    def _request(self, method: str, path: str) -> MagicMock:
        request = MagicMock(spec=Request)
        request.method = method
        request.url.path = path
        return request

    def _team_member(self, permissions: list) -> MagicMock:
        user = MagicMock(spec=UserAPIKeyAuth)
        user.user_role = None
        user.metadata = {"allowed_vector_store_indexes": [{"index_name": self.INDEX, "index_permissions": permissions}]}
        user.team_metadata = None
        return user

    def test_team_with_write_grant_can_upload(self):
        result = is_allowed_to_call_vector_store_endpoint(
            provider=LlmProviders.AZURE_AI,
            index_name=self.INDEX,
            request=self._request("POST", f"/azure_ai/indexes/{self.INDEX}/docs/index"),
            user_api_key_dict=self._team_member(["read", "write"]),
        )
        assert result is True

    def test_team_without_write_grant_cannot_upload(self):
        with pytest.raises(HTTPException) as exc_info:
            is_allowed_to_call_vector_store_endpoint(
                provider=LlmProviders.AZURE_AI,
                index_name=self.INDEX,
                request=self._request("POST", f"/azure_ai/indexes/{self.INDEX}/docs/index"),
                user_api_key_dict=self._team_member(["read"]),
            )
        assert exc_info.value.status_code == 403

    def test_team_with_read_grant_can_search(self):
        result = is_allowed_to_call_vector_store_endpoint(
            provider=LlmProviders.AZURE_AI,
            index_name=self.INDEX,
            request=self._request("POST", f"/azure_ai/indexes/{self.INDEX}/docs/search"),
            user_api_key_dict=self._team_member(["read"]),
        )
        assert result is True

    def test_team_with_read_grant_can_get_index_details(self):
        result = is_allowed_to_call_vector_store_endpoint(
            provider=LlmProviders.AZURE_AI,
            index_name=self.INDEX,
            request=self._request("GET", f"/azure_ai/indexes/{self.INDEX}"),
            user_api_key_dict=self._team_member(["read"]),
        )
        assert result is True

    def test_team_without_read_grant_cannot_get_index_details(self):
        with pytest.raises(HTTPException) as exc_info:
            is_allowed_to_call_vector_store_endpoint(
                provider=LlmProviders.AZURE_AI,
                index_name=self.INDEX,
                request=self._request("GET", f"/azure_ai/indexes/{self.INDEX}"),
                user_api_key_dict=self._team_member(["write"]),
            )
        assert exc_info.value.status_code == 403

    @pytest.mark.parametrize("method, path", READ_ROUTES)
    def test_team_with_read_grant_can_call_every_read_route(self, method, path):
        result = is_allowed_to_call_vector_store_endpoint(
            provider=LlmProviders.AZURE_AI,
            index_name=self.INDEX,
            request=self._request(method, path),
            user_api_key_dict=self._team_member(["read"]),
        )
        assert result is True

    @pytest.mark.parametrize("method, path", READ_ROUTES)
    def test_team_without_read_grant_cannot_call_read_routes(self, method, path):
        with pytest.raises(HTTPException) as exc_info:
            is_allowed_to_call_vector_store_endpoint(
                provider=LlmProviders.AZURE_AI,
                index_name=self.INDEX,
                request=self._request(method, path),
                user_api_key_dict=self._team_member(["write"]),
            )
        assert exc_info.value.status_code == 403

    @pytest.mark.parametrize(
        "method, operation, path",
        [
            ("PUT", "update", f"/azure_ai/indexes/{INDEX}?api-version=2024-07-01"),
            ("DELETE", "delete", f"/azure_ai/indexes/{INDEX}?api-version=2024-07-01"),
            ("POST", "create", "/azure_ai/indexes?api-version=2024-07-01"),
        ],
    )
    def test_team_cannot_manage_index_lifecycle_even_with_write_grant(self, method, operation, path):
        with pytest.raises(HTTPException) as exc_info:
            is_allowed_to_call_vector_store_endpoint(
                provider=LlmProviders.AZURE_AI,
                index_name=self.INDEX,
                request=self._request(method, path),
                user_api_key_dict=self._team_member(["read", "write"]),
            )
        assert exc_info.value.status_code == 403
        assert f"Only proxy admins can {operation}" in exc_info.value.detail


class TestAzureAIAnalyzeNamedIndexClassification:
    """Regression tests for write-before-read endpoint classification.

    The endpoint matcher is substring-based, so the batch-write path of an
    index named ``analyze*`` contains the ``("POST", "/analyze")`` read
    fragment. Reads-first classification labeled that write a read, letting a
    read-only grant upload, merge, and delete documents (and refusing
    legitimate write-only grants). Writes are classified first now, so an
    ambiguous path demands the stronger grant.
    """

    def _request(self, method: str, path: str) -> MagicMock:
        request = MagicMock(spec=Request)
        request.method = method
        request.url.path = path
        return request

    def _team_member(self, index: str, permissions: list) -> MagicMock:
        user = MagicMock(spec=UserAPIKeyAuth)
        user.user_role = None
        user.metadata = {"allowed_vector_store_indexes": [{"index_name": index, "index_permissions": permissions}]}
        user.team_metadata = None
        return user

    @pytest.mark.parametrize("index", ["analyze", "analyzer-reports"])
    def test_read_only_grant_cannot_upload_to_analyze_named_index(self, index):
        with pytest.raises(HTTPException) as exc_info:
            is_allowed_to_call_vector_store_endpoint(
                provider=LlmProviders.AZURE_AI,
                index_name=index,
                request=self._request("POST", f"/azure_ai/indexes/{index}/docs/index"),
                user_api_key_dict=self._team_member(index, ["read"]),
            )
        assert exc_info.value.status_code == 403

    @pytest.mark.parametrize("index", ["analyze", "analyzer-reports"])
    def test_write_grant_can_upload_to_analyze_named_index(self, index):
        result = is_allowed_to_call_vector_store_endpoint(
            provider=LlmProviders.AZURE_AI,
            index_name=index,
            request=self._request("POST", f"/azure_ai/indexes/{index}/docs/index"),
            user_api_key_dict=self._team_member(index, ["write"]),
        )
        assert result is True

    def test_read_only_grant_can_still_analyze_on_analyze_named_index(self):
        result = is_allowed_to_call_vector_store_endpoint(
            provider=LlmProviders.AZURE_AI,
            index_name="analyze",
            request=self._request("POST", "/azure_ai/indexes/analyze/analyze"),
            user_api_key_dict=self._team_member("analyze", ["read"]),
        )
        assert result is True


@pytest.mark.parametrize(
    "blocked_key",
    ["embedding_model", "litellm_embedding_model", "litellm_embedding_config", "litellm_credential_name"],
)
def test_vector_store_search_rejects_caller_embedding_selection_params(blocked_key):
    """
    Regression: the search request body must not pick the embedding model or
    credential used to embed the query. Those resolve through the Router with
    the proxy's credentials, bypassing the key's model permissions, so they may
    only come from the managed store's server-side registration.
    """
    from fastapi.testclient import TestClient

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import app

    mock_auth = UserAPIKeyAuth(user_id="test_internal_user", user_role=LitellmUserRoles.INTERNAL_USER.value)
    original_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[user_api_key_auth] = lambda: mock_auth
    try:
        client = TestClient(app)
        response = client.post(
            "/v1/vector_stores/s3-store/search",
            json={"query": "hello", blocked_key: "attacker-choice"},
        )
    finally:
        app.dependency_overrides = original_overrides

    assert response.status_code == 400, response.json()
    assert blocked_key in str(response.json())


@pytest.mark.parametrize(
    ("store_key", "provider", "expected_status", "expected_searches"),
    [
        ("opensearch_index_name", "opensearch", 400, 0),
        ("opensearch_index_name", "opensearch/x", 400, 0),
        ("opensearch_index_name", "openai", 200, 1),
        ("opensearch_search_pipeline", "opensearch", 400, 0),
        ("opensearch_hybrid_search", "opensearch/x", 400, 0),
        ("opensearch_search_pipeline", "openai", 200, 1),
        ("opensearch_text_field", "opensearch", 200, 1),
        ("opensearch_embedding_field", "opensearch/x", 200, 1),
    ],
)
def test_vector_store_search_rejects_caller_opensearch_store_params_only_on_opensearch_stores(
    store_key, provider, expected_status, expected_searches
):
    """
    Regression: a caller must not change which index, pipeline, or hybrid mode an OpenSearch store
    searches with, while the field keys and other providers' requests pass through as before.
    """
    from fastapi.testclient import TestClient

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import app
    from litellm.types.vector_stores import VectorStoreSearchResponse

    store = {
        "vector_store_id": "kb",
        "custom_llm_provider": provider,
        "litellm_params": {"vector_store_id": "kb", "custom_llm_provider": provider},
    }
    registry = MagicMock()
    registry.get_litellm_managed_vector_store_from_registry.return_value = store
    fake_search = AsyncMock(
        return_value=VectorStoreSearchResponse(object="vector_store.search_results.page", search_query="q", data=[])
    )
    mock_auth = UserAPIKeyAuth(user_id="test_internal_user", user_role=LitellmUserRoles.INTERNAL_USER.value)
    original_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[user_api_key_auth] = lambda: mock_auth
    try:
        with (
            patch("litellm.vector_stores.main.asearch", new=fake_search),  # test-quality-ok: the search boundary under test
            patch.object(litellm, "vector_store_registry", registry),  # test-quality-ok: seeds the store under test
            patch(  # test-quality-ok: store access is not under test, so the request reaches the search boundary
                "litellm.proxy.vector_store_endpoints.utils.can_user_access_vector_store",
                new=AsyncMock(return_value=True),
            ),
        ):
            router = litellm.Router(model_list=[])
            with patch("litellm.proxy.proxy_server.llm_router", router):  # test-quality-ok: router built over the fake search
                response = TestClient(app).post(
                    "/v1/vector_stores/kb/search",
                    json={"query": "q", store_key: "_none"},
                )
    finally:
        app.dependency_overrides = original_overrides

    assert response.status_code == expected_status, response.json()
    assert [call.kwargs.get(store_key) for call in fake_search.await_args_list] == ["_none"] * expected_searches
    assert expected_status == 200 or store_key in str(response.json())


def test_vector_store_search_accepts_a_query_image_without_a_query():
    from fastapi.testclient import TestClient

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import app
    from litellm.types.vector_stores import VectorStoreSearchResponse

    query_image: Final = {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}
    store: Final = {
        "vector_store_id": "kb",
        "custom_llm_provider": "bedrock",
        "litellm_params": {"vector_store_id": "kb", "custom_llm_provider": "bedrock"},
    }
    registry: Final = MagicMock()
    registry.get_litellm_managed_vector_store_from_registry.return_value = store
    fake_search: Final = AsyncMock(
        return_value=VectorStoreSearchResponse(object="vector_store.search_results.page", search_query="", data=[])
    )
    mock_auth: Final = UserAPIKeyAuth(user_id="test_internal_user", user_role=LitellmUserRoles.INTERNAL_USER.value)
    original_overrides: Final = app.dependency_overrides.copy()
    app.dependency_overrides[user_api_key_auth] = lambda: mock_auth
    try:
        with (
            patch("litellm.vector_stores.main.asearch", new=fake_search),  # test-quality-ok: the search boundary under test
            patch.object(litellm, "vector_store_registry", registry),  # test-quality-ok: seeds the store under test
            patch(  # test-quality-ok: store access is not under test, so the request reaches the search boundary
                "litellm.proxy.vector_store_endpoints.utils.can_user_access_vector_store",
                new=AsyncMock(return_value=True),
            ),
        ):
            router: Final = litellm.Router(model_list=[])
            with patch("litellm.proxy.proxy_server.llm_router", router):  # test-quality-ok: router built over the fake search
                response: Final = TestClient(app).post("/v1/vector_stores/kb/search", json={"query_image": query_image})
    finally:
        app.dependency_overrides = original_overrides

    assert response.status_code == 200, response.json()
    assert fake_search.await_args.kwargs["query_image"] == query_image


@pytest.mark.parametrize("retrieval_query_param", ["retrievalQuery", "retrieval_query"])
def test_a_stored_raw_retrieval_query_never_reaches_the_search_request(retrieval_query_param: str):
    request_data: Final = build_request_data_from_managed_vector_store(
        {
            "vector_store_id": "kb",
            "custom_llm_provider": "bedrock",
            "litellm_params": {"aws_region_name": "us-west-2", retrieval_query_param: {"text": "from the store"}},
        }
    )

    assert request_data == {"custom_llm_provider": "bedrock", "aws_region_name": "us-west-2"}


@pytest.mark.parametrize("retrieval_query_param", ["retrievalQuery", "retrieval_query"])
def test_a_raw_retrieval_query_in_a_stores_extra_body_never_reaches_the_search_request(retrieval_query_param: str):
    request_data: Final = build_request_data_from_managed_vector_store(
        {
            "vector_store_id": "kb",
            "custom_llm_provider": "bedrock",
            "litellm_params": {"extra_body": {retrieval_query_param: {"text": "from the store"}, "kept": "value"}},
        }
    )

    assert request_data == {"custom_llm_provider": "bedrock", "extra_body": {"kept": "value"}}


@pytest.mark.parametrize("caller_param", ["query_image", "retrievalQuery", "retrieval_query"])
def test_a_callers_query_survives_a_stores_own_extra_body(caller_param: str):
    caller_value: Final = {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}
    request_data: Final = with_caller_query_params(
        {"custom_llm_provider": "bedrock", "extra_body": {"retrievalConfiguration": "from the store"}},
        {caller_param: caller_value, "retrievalConfiguration": "from the caller", "other": "from the caller"},
    )

    assert request_data["extra_body"] == {"retrievalConfiguration": "from the store", caller_param: caller_value}


class TestConfigOwnedVectorStores:
    """Stores declared under ``vector_store_registry`` in config.yaml are owned by the config file"""

    CONFIG_ID = "vs_from_config"
    DB_ID = "vs_from_db"

    def _registry(self):
        from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

        registry = VectorStoreRegistry(vector_stores=[])
        registry.load_vector_stores_from_config(
            [
                {
                    "vector_store_name": "config-store",
                    "litellm_params": {"vector_store_id": self.CONFIG_ID, "custom_llm_provider": "openai"},
                }
            ]
        )
        registry.add_vector_store_to_registry(self._db_row(self.DB_ID, "db-store"))
        registry.add_vector_store_to_registry(self._db_row("vs_stale", "deleted-elsewhere"))
        return registry

    @staticmethod
    def _db_row(vector_store_id: str, vector_store_name: str) -> dict:
        return {
            "vector_store_id": vector_store_id,
            "custom_llm_provider": "openai",
            "vector_store_name": vector_store_name,
            "litellm_params": {},
            "created_at": datetime.now(timezone.utc),
            "updated_at": datetime.now(timezone.utc),
        }

    @staticmethod
    def _admin() -> UserAPIKeyAuth:
        return UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN, user_id="admin")

    @pytest.mark.asyncio
    async def test_list_keeps_config_store_that_has_no_db_row(self):
        from litellm.proxy.vector_store_endpoints.management_endpoints import list_vector_stores

        registry = self._registry()
        prisma = MagicMock()
        prisma.db.litellm_managedvectorstorestable.find_many = AsyncMock(return_value=[self._db_row(self.DB_ID, "db-store")])

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma),  # test-quality-ok: proxy_server global, no seam
            patch.object(litellm, "vector_store_registry", registry),
        ):
            first = await list_vector_stores(user_api_key_dict=self._admin())
            second = await list_vector_stores(user_api_key_dict=self._admin())

        assert [(vs["vector_store_id"], vs["is_config"]) for vs in first["data"]] == [(self.DB_ID, False), (self.CONFIG_ID, True)]
        assert second["data"] == first["data"]
        assert [vs["vector_store_id"] for vs in registry.vector_stores] == [self.CONFIG_ID, self.DB_ID]

    @pytest.mark.asyncio
    async def test_list_keeps_config_store_and_db_row_with_same_id_does_not_overwrite_it(self):
        from litellm.proxy.vector_store_endpoints.management_endpoints import list_vector_stores

        registry = self._registry()
        prisma = MagicMock()
        prisma.db.litellm_managedvectorstorestable.find_many = AsyncMock(
            return_value=[self._db_row(self.DB_ID, "db-store"), self._db_row(self.CONFIG_ID, "renamed-in-db")]
        )

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma),  # test-quality-ok: proxy_server global, no seam
            patch.object(litellm, "vector_store_registry", registry),
        ):
            response = await list_vector_stores(user_api_key_dict=self._admin())

        by_id = {vs["vector_store_id"]: vs for vs in response["data"]}
        assert set(by_id) == {self.CONFIG_ID, self.DB_ID}, response
        assert (by_id[self.CONFIG_ID]["vector_store_name"], by_id[self.CONFIG_ID]["is_config"]) == ("config-store", True)
        assert (by_id[self.DB_ID]["vector_store_name"], by_id[self.DB_ID]["is_config"]) == ("db-store", False)
        assert [vs["vector_store_id"] for vs in registry.vector_stores] == [self.CONFIG_ID, self.DB_ID]
        assert registry.get_litellm_managed_vector_store_from_registry(self.CONFIG_ID)["vector_store_name"] == "config-store"

    @pytest.mark.asyncio
    async def test_info_reports_config_ownership(self):
        from litellm.proxy.vector_store_endpoints.management_endpoints import get_vector_store_info
        from litellm.types.vector_stores import VectorStoreInfoRequest

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),  # test-quality-ok: proxy_server global, no seam
            patch.object(litellm, "vector_store_registry", self._registry()),
        ):
            config_info = await get_vector_store_info(
                data=VectorStoreInfoRequest(vector_store_id=self.CONFIG_ID), user_api_key_dict=self._admin()
            )
            db_info = await get_vector_store_info(
                data=VectorStoreInfoRequest(vector_store_id=self.DB_ID), user_api_key_dict=self._admin()
            )

        assert config_info["vector_store"].is_config is True
        assert db_info["vector_store"].is_config is False

    @pytest.mark.asyncio
    async def test_new_with_config_store_id_is_rejected_before_db_write(self):
        prisma = MagicMock()
        prisma.db.litellm_managedvectorstorestable.find_unique = AsyncMock(return_value=None)
        prisma.db.litellm_managedvectorstorestable.create = AsyncMock()

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma),  # test-quality-ok: proxy_server global, no seam
            patch.object(litellm, "vector_store_registry", self._registry()),
            pytest.raises(HTTPException) as exc_info,
        ):
            await new_vector_store(
                vector_store={"vector_store_id": self.CONFIG_ID, "custom_llm_provider": "openai"},
                user_api_key_dict=self._admin(),
            )

        assert exc_info.value.status_code == 400, exc_info.value.detail
        assert exc_info.value.detail["vector_store_id"] == self.CONFIG_ID
        assert "config file" in exc_info.value.detail["error"]
        prisma.db.litellm_managedvectorstorestable.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_update_of_config_store_is_rejected_before_db_write(self):
        from litellm.proxy.vector_store_endpoints.management_endpoints import update_vector_store
        from litellm.types.vector_stores import VectorStoreUpdateRequest

        prisma = MagicMock()
        prisma.db.litellm_managedvectorstorestable.find_unique = AsyncMock(return_value=None)
        prisma.db.litellm_managedvectorstorestable.update = AsyncMock()
        registry = self._registry()

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma),  # test-quality-ok: proxy_server global, no seam
            patch.object(litellm, "vector_store_registry", registry),
            pytest.raises(HTTPException) as exc_info,
        ):
            await update_vector_store(
                data=VectorStoreUpdateRequest(vector_store_id=self.CONFIG_ID, vector_store_name="renamed"),
                user_api_key_dict=self._admin(),
            )

        assert exc_info.value.status_code == 400, exc_info.value.detail
        assert exc_info.value.detail["vector_store_id"] == self.CONFIG_ID
        prisma.db.litellm_managedvectorstorestable.update.assert_not_called()
        assert registry.get_litellm_managed_vector_store_from_registry(self.CONFIG_ID)["vector_store_name"] == "config-store"

    @pytest.mark.asyncio
    async def test_delete_of_config_store_is_rejected_and_store_stays_registered(self):
        from litellm.proxy.vector_store_endpoints.management_endpoints import delete_vector_store
        from litellm.types.vector_stores import VectorStoreDeleteRequest

        prisma = MagicMock()
        prisma.db.litellm_managedvectorstorestable.find_unique = AsyncMock(return_value=None)
        prisma.db.litellm_managedvectorstorestable.delete = AsyncMock()
        registry = self._registry()

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma),  # test-quality-ok: proxy_server global, no seam
            patch.object(litellm, "vector_store_registry", registry),
            pytest.raises(HTTPException) as exc_info,
        ):
            await delete_vector_store(
                data=VectorStoreDeleteRequest(vector_store_id=self.CONFIG_ID), user_api_key_dict=self._admin()
            )

        assert exc_info.value.status_code == 400, exc_info.value.detail
        assert exc_info.value.detail["vector_store_id"] == self.CONFIG_ID
        prisma.db.litellm_managedvectorstorestable.delete.assert_not_called()
        assert registry.is_config_vector_store(self.CONFIG_ID) is True

    @pytest.mark.asyncio
    async def test_delete_of_db_store_still_works(self):
        from litellm.proxy.vector_store_endpoints.management_endpoints import delete_vector_store
        from litellm.types.vector_stores import VectorStoreDeleteRequest

        row = MagicMock()
        row.model_dump = MagicMock(return_value=self._db_row(self.DB_ID, "db-store"))
        prisma = MagicMock()
        prisma.db.litellm_managedvectorstorestable.find_unique = AsyncMock(return_value=row)
        prisma.db.litellm_managedvectorstorestable.delete = AsyncMock()
        registry = self._registry()

        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma),  # test-quality-ok: proxy_server global, no seam
            patch.object(litellm, "vector_store_registry", registry),
        ):
            response = await delete_vector_store(
                data=VectorStoreDeleteRequest(vector_store_id=self.DB_ID), user_api_key_dict=self._admin()
            )

        assert response["status"] == "success", response
        prisma.db.litellm_managedvectorstorestable.delete.assert_awaited_once_with(where={"vector_store_id": self.DB_ID})
        assert registry.get_litellm_managed_vector_store_from_registry(self.DB_ID) is None


CALLERS_METADATA = {"team": "llmproxy", "endpoint": "ingest", "trace_id": "callers-trace"}


class _PreCallBodies(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged_bodies = []

    def log_pre_api_call(self, model, messages, kwargs):
        self.logged_bodies.append(kwargs["litellm_params"]["proxy_server_request"]["body"])


@pytest.mark.parametrize("operation", ["create", "update"])
@pytest.mark.parametrize("model", [None, "gpt-5"])
@pytest.mark.parametrize(
    ("metadata_field", "expected_metadata"),
    [
        ({"metadata": CALLERS_METADATA}, CALLERS_METADATA),
        ({"metadata": {}}, {}),
        ({"metadata": json.dumps(CALLERS_METADATA)}, CALLERS_METADATA),
        ({"metadata": None}, None),
        ({}, None),
    ],
)
def test_proxy_vector_store_writes_send_the_provider_exactly_the_callers_metadata(
    monkeypatch, operation, model, metadata_field, expected_metadata
):
    import httpx
    import respx
    from fastapi.testclient import TestClient

    from litellm.constants import VECTOR_STORE_CALLER_METADATA_KWARG
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import app

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setattr(proxy_server, "master_key", "sk-master-test")
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[{"model_name": "gpt-5", "litellm_params": {"model": "openai/gpt-5", "api_key": "sk-test"}}]
        ),
    )
    pre_call_bodies = _PreCallBodies()
    monkeypatch.setattr(litellm, "callbacks", [pre_call_bodies])
    sent_bodies = []

    def echo(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "id": "vs_1",
                "object": "vector_store",
                "created_at": 0,
                "name": "x",
                "usage_bytes": 0,
                "file_counts": {"in_progress": 0, "completed": 0, "failed": 0, "cancelled": 0, "total": 0},
                "status": "completed",
                "metadata": body.get("metadata"),
            },
        )

    path = "/v1/vector_stores" if operation == "create" else "/v1/vector_stores/vs_1"
    routing = {} if model is None else {"model": model}
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__regex=r"https://api\.openai\.com/v1/vector_stores.*").mock(side_effect=echo)
        response = TestClient(app).post(
            path,
            json={"name": "x", **routing, **metadata_field},
            headers={
                "Authorization": "Bearer sk-master-test",
                "x-litellm-tags": "header-tag",
                "x-litellm-trace-id": "header-trace",
                "x-litellm-session-id": "header-session",
            },
        )

    assert response.status_code == 200, response.text
    assert len(sent_bodies) == 1
    assert sent_bodies[0].get("metadata") == expected_metadata
    assert len(pre_call_bodies.logged_bodies) == 1
    assert "name" in pre_call_bodies.logged_bodies[0]
    assert VECTOR_STORE_CALLER_METADATA_KWARG not in pre_call_bodies.logged_bodies[0]


@pytest.mark.parametrize("operation", ["create", "update"])
@pytest.mark.parametrize(
    "request_body",
    [
        {"data": {"name": "x", "metadata": json.dumps(CALLERS_METADATA)}},
        {
            "content": json.dumps({"name": "x", "metadata": CALLERS_METADATA})[:-1]
            + ', "nested": '
            + "[" * 300
            + "]" * 300
            + "}",
            "headers": {"Content-Type": "application/json"},
        },
    ],
    ids=["form", "json-too-deep-to-reparse"],
)
def test_proxy_vector_store_writes_send_only_the_callers_metadata_when_the_raw_body_cannot_be_reparsed(
    monkeypatch, operation, request_body
):
    import httpx
    import respx
    from fastapi.testclient import TestClient

    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import app

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setattr(proxy_server, "master_key", "sk-master-test")
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=[]))
    sent_bodies = []

    def echo(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent_bodies.append(body)
        return httpx.Response(
            200,
            json={
                "id": "vs_1",
                "object": "vector_store",
                "created_at": 0,
                "name": "x",
                "usage_bytes": 0,
                "file_counts": {"in_progress": 0, "completed": 0, "failed": 0, "cancelled": 0, "total": 0},
                "status": "completed",
                "metadata": body.get("metadata"),
            },
        )

    path = "/v1/vector_stores" if operation == "create" else "/v1/vector_stores/vs_1"
    headers = {
        "Authorization": "Bearer sk-master-test",
        "x-litellm-trace-id": "header-trace",
        **request_body.get("headers", {}),
    }
    body_kwargs = {key: value for key, value in request_body.items() if key != "headers"}
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__regex=r"https://api\.openai\.com/v1/vector_stores.*").mock(side_effect=echo)
        response = TestClient(app).post(path, headers=headers, **body_kwargs)

    assert response.status_code == 200, response.text
    assert len(sent_bodies) == 1
    assert sent_bodies[0].get("metadata") == CALLERS_METADATA


class _RecordingManagedVectorStores:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def acreate_vector_store(self, **kwargs: object) -> dict[str, object]:
        self.calls.append(kwargs)
        return {"id": "vs_managed", "object": "vector_store"}


def _vector_store_create_request(body: dict[str, object]) -> Request:
    encoded = json.dumps(body).encode()

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": encoded, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/vector_stores",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )


def _install_managed_vector_stores(
    monkeypatch: pytest.MonkeyPatch, managed: _RecordingManagedVectorStores
) -> MagicMock:
    from litellm.proxy import proxy_server

    llm_router = MagicMock()
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.get_proxy_hook.side_effect = lambda name: managed if name == "managed_vector_stores" else None
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging_obj)
    monkeypatch.setattr(proxy_server, "llm_router", llm_router)
    return llm_router


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target_model_names", "expected_targets"),
    [("embed-a, embed-b", ["embed-a", "embed-b"]), (["embed-a"], ["embed-a"])],
    ids=["comma_separated_string", "list"],
)
async def test_vector_store_create_with_target_model_names_creates_a_managed_store(
    monkeypatch: pytest.MonkeyPatch, target_model_names: object, expected_targets: list[str]
) -> None:
    from fastapi import Response

    from litellm.proxy.vector_store_endpoints.endpoints import vector_store_create

    managed = _RecordingManagedVectorStores()
    llm_router = _install_managed_vector_stores(monkeypatch, managed)

    response = await vector_store_create(
        request=_vector_store_create_request({"name": "docs", "target_model_names": target_model_names}),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )

    assert response == {"id": "vs_managed", "object": "vector_store"}
    (call,) = managed.calls
    assert call["target_model_names_list"] == expected_targets
    assert call["llm_router"] is llm_router
    assert call["create_request"]["name"] == "docs"
    assert "target_model_names" not in call["create_request"]


@pytest.mark.asyncio
async def test_managed_vector_store_create_drops_proxy_owned_fields_the_client_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Response

    from litellm.proxy.vector_store_endpoints.endpoints import vector_store_create

    managed: Final = _RecordingManagedVectorStores()
    _install_managed_vector_stores(monkeypatch, managed)
    body_identity: Final = {"user_api_key_end_user_id": "body-end-user", "user_api_key_team_id": "body-team"}

    await vector_store_create(
        request=_vector_store_create_request(
            {
                "name": "docs",
                "target_model_names": "embed-a",
                **body_identity,
                "metadata": {"project": "search", **body_identity},
                "litellm_metadata": body_identity,
            }
        ),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", team_id="real-team"),
    )

    (call,) = managed.calls
    create_request: Final = call["create_request"]
    assert create_request["name"] == "docs"
    assert [key for key in create_request if key.startswith("user_api_key_")] == []
    assert create_request["metadata"] == {"project": "search"}
    assert create_request.get("litellm_metadata", {}) == {}


@pytest.mark.asyncio
async def test_vector_store_create_rejects_target_model_names_that_are_not_a_string_or_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Response

    from litellm.proxy.vector_store_endpoints.endpoints import vector_store_create

    managed = _RecordingManagedVectorStores()
    _install_managed_vector_stores(monkeypatch, managed)

    with pytest.raises(HTTPException) as raised:
        await vector_store_create(
            request=_vector_store_create_request({"name": "docs", "target_model_names": 5}),
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        )

    assert raised.value.status_code == 400
    assert managed.calls == []


@pytest.mark.asyncio
async def test_update_vector_store_persists_submitted_metadata_as_json() -> None:
    from litellm.proxy.vector_store_endpoints.management_endpoints import update_vector_store
    from litellm.types.vector_stores import VectorStoreUpdateRequest

    stored_row = MagicMock()
    stored_row.model_dump = MagicMock(return_value={"vector_store_id": "vs_owned", "team_id": "team-A"})
    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_managedvectorstorestable.find_unique = AsyncMock(return_value=stored_row)
    mock_prisma_client.db.litellm_managedvectorstorestable.update = AsyncMock(return_value=stored_row)

    with (
        patch(
            "litellm.proxy.vector_store_endpoints.management_endpoints.check_feature_access_for_user",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.vector_store_endpoints.management_endpoints._check_vector_store_access",
            new_callable=AsyncMock,
            return_value=True,
        ),
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
        patch("litellm.vector_store_registry", None),
    ):
        await update_vector_store(
            data=VectorStoreUpdateRequest(
                vector_store_id="vs_owned",
                vector_store_metadata={"owner": "search-team", "tier": 2},
            ),
            user_api_key_dict=UserAPIKeyAuth(user_id="owner", team_id="team-A"),
        )

    written = mock_prisma_client.db.litellm_managedvectorstorestable.update.await_args.kwargs["data"]
    assert json.loads(written["vector_store_metadata"]) == {"owner": "search-team", "tier": 2}


@pytest.mark.asyncio
async def test_search_resolution_preserves_registered_physical_ids(monkeypatch: pytest.MonkeyPatch):
    from dataclasses import replace

    import httpx
    import respx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.vector_store_endpoints.utils import (
        get_litellm_managed_vector_store,
        resolve_vector_store_fallback_plan,
    )
    from litellm.vector_stores.fallbacks import vector_store_fallback_context
    from litellm.vector_stores.main import asearch
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

    stores: Final = [
        LiteLLM_ManagedVectorStore(
            is_config=True,
            vector_store_id=f"connection-{host}",
            custom_llm_provider="openai",
            vector_store_name=host,
            litellm_params={
                "vector_store_id": f"native-{host}",
                "api_base": f"https://{host}.native-resource.example/v1",
                "api_key": host,
                **({"fallbacks": ["connection-backup"]} if host == "primary" else {}),
            },
        )
        for host in ("primary", "backup")
    ]
    monkeypatch.setattr(litellm, "vector_store_registry", VectorStoreRegistry(stores))
    caller: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    resolved: Final = await get_litellm_managed_vector_store("connection-primary")
    assert resolved is not None
    plan: Final = await resolve_vector_store_fallback_plan(resolved, caller)
    assert plan is not None
    primary_id: Final = "native-primary"
    backup_id: Final = "native-backup"
    request_data: Final = build_request_data_from_managed_vector_store(resolved)
    with respx.mock(assert_all_called=True) as upstream:
        upstream.post(f"https://primary.native-resource.example/v1/vector_stores/{primary_id}/search").respond(503)
        backup: Final = upstream.post(
            f"https://backup.native-resource.example/v1/vector_stores/{backup_id}/search"
        ).respond(200, json={"object": "vector_store.search_results.page", "search_query": "q", "data": []})
        with vector_store_fallback_context(replace(plan, cooldown_time=0)):
            response: Final = await asearch(
                **request_data, query="q", client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport())
            )
        assert backup.calls[0].request.headers["authorization"] == "Bearer backup"
        assert response["data"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("primary_status", [200, 503])
async def test_fallback_search_uses_effective_pre_call_hook_filters(
    monkeypatch: pytest.MonkeyPatch, primary_status: int
) -> None:
    from collections.abc import Mapping

    import httpx
    import respx
    from fastapi import FastAPI

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.utils import ProxyLogging
    from litellm.proxy.vector_store_endpoints.endpoints import router
    from litellm.types.utils import CallTypesLiteral
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

    hook_filter: Final = {"type": "eq", "key": "tenant", "value": "hook-tenant"}
    seen: Final[list[Mapping[str, object]]] = []

    class TenantHook(CustomLogger):
        async def async_pre_call_hook(
            self,
            user_api_key_dict: UserAPIKeyAuth,
            cache: DualCache,
            data: dict[str, object],
            call_type: CallTypesLiteral,
        ) -> dict[str, object]:
            seen.append({key: data[key] for key in ("filters", "max_num_results") if key in data})
            return {**data, "filters": hook_filter, "max_num_results": 1}

    async def authorized() -> UserAPIKeyAuth:
        return UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)

    stores: Final = [
        LiteLLM_ManagedVectorStore(
            is_config=True,
            vector_store_id=f"hook-{host}-{primary_status}",
            custom_llm_provider="openai",
            litellm_params={
                "api_base": f"https://hook-{host}.example/v1",
                "api_key": "test",
                "filters": {"type": "eq", "key": "region", "value": host},
                "max_num_results": 9,
                **({"fallbacks": [f"hook-backup-{primary_status}"]} if host == "primary" else {}),
            },
        )
        for host in ("primary", "backup")
    ]
    monkeypatch.setattr(litellm, "vector_store_registry", VectorStoreRegistry(stores))
    monkeypatch.setattr(litellm, "callbacks", [TenantHook()])
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=[]))
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(proxy_server.user_api_key_cache))
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = authorized
    with respx.mock(assert_all_called=False) as upstream:
        first: Final = upstream.route(host="hook-primary.example").respond(
            primary_status, json={"object": "vector_store.search_results.page", "search_query": "q", "data": []}
        )
        second: Final = upstream.route(host="hook-backup.example").respond(
            200, json={"object": "vector_store.search_results.page", "search_query": "q", "data": []}
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response: Final = await client.post(
                f"/v1/vector_stores/hook-primary-{primary_status}/search", json={"query": "q"}
            )
        assert response.status_code == 200, response.text
        assert seen == [{}]
        assert first.call_count == 1
        assert second.call_count == int(primary_status == 503)
        assert [json.loads(call.request.content) for call in upstream.calls] == [
            {
                "query": "q",
                "filters": {"type": "and", "filters": [{"type": "eq", "key": "region", "value": host}, hook_filter]},
                "max_num_results": 1,
                "ranking_options": None,
                "rewrite_query": None,
            }
            for host in (("primary",) if primary_status == 200 else ("primary", "backup"))
        ]


_PROCESS_OPENAI_KEY: Final = "process-openai-key"
_GRANTED_OPENAI_DEPLOYMENT_KEY: Final = "granted-openai-deployment-key"
_PROVIDER_NATIVE_STORE: Final = "vs_provider_native"
_OPENAI_STORE: Final = {
    "id": _PROVIDER_NATIVE_STORE,
    "object": "vector_store",
    "created_at": 1767052800,
    "name": "docs",
    "usage_bytes": 0,
    "file_counts": {"in_progress": 0, "completed": 0, "failed": 0, "cancelled": 0, "total": 0},
    "status": "completed",
    "last_active_at": 1767052800,
    "metadata": {},
}
_OPENAI_REPLIES: Final = {
    ("GET", "/v1/vector_stores"): {
        "object": "list",
        "data": [_OPENAI_STORE],
        "first_id": _PROVIDER_NATIVE_STORE,
        "last_id": _PROVIDER_NATIVE_STORE,
        "has_more": False,
    },
    ("GET", f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}"): _OPENAI_STORE,
    ("POST", f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}"): _OPENAI_STORE,
    ("DELETE", f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}"): {
        "id": _PROVIDER_NATIVE_STORE,
        "object": "vector_store.deleted",
        "deleted": True,
    },
    ("POST", f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}/search"): {
        "object": "vector_store.search_results.page",
        "search_query": "q",
        "data": [],
        "has_more": False,
        "next_page": None,
    },
    ("POST", "/v1/vector_stores"): _OPENAI_STORE,
}
_QA_MODEL_LIST: Final[tuple[DeploymentTypedDict, ...]] = (
    {
        "model_name": "gpt-qa",
        "litellm_params": {"model": "openai/gpt-5.5", "api_key": _GRANTED_OPENAI_DEPLOYMENT_KEY},
    },
    {
        "model_name": "claude-qa",
        "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "anthropic-deployment-key"},
    },
    {
        "model_name": "azure-qa",
        "litellm_params": {
            "model": "azure/gpt-5.5",
            "api_base": "https://qa-azure.example",
            "api_key": "azure-deployment-key",
            "api_version": "2025-04-01-preview",
        },
    },
)
_MODEL_LESS_VECTOR_STORE_CALLS: Final = (
    pytest.param("GET", "/v1/vector_stores", None, id="list"),
    pytest.param("GET", f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}", None, id="retrieve"),
    pytest.param("DELETE", f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}", None, id="delete"),
    pytest.param("POST", f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}", {"metadata": {"team": "docs"}}, id="update"),
    pytest.param("POST", f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}/search", {"query": "q"}, id="search"),
    pytest.param("POST", "/v1/vector_stores", {"name": "docs"}, id="create"),
)


def _openai_upstream_reply(request: "httpx.Request") -> "httpx.Response":
    import httpx

    other_store_reply: Final = (
        _OPENAI_REPLIES[("POST", f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}/search")]
        if request.url.path.endswith("/search")
        else _OPENAI_STORE
    )
    return httpx.Response(200, json=_OPENAI_REPLIES.get((request.method, request.url.path), other_store_reply))


async def _call_vector_store_route(
    monkeypatch: pytest.MonkeyPatch,
    caller: UserAPIKeyAuth,
    method: str,
    path: str,
    body: Mapping[str, object] | None,
    registered_stores: Sequence[LiteLLM_ManagedVectorStore] = (),
    model_list: Sequence[DeploymentTypedDict] = _QA_MODEL_LIST,
    users: Sequence["LiteLLM_UserTable"] = (),
    model_group_alias: Mapping[str, str] | None = None,
    cached_objects: Sequence[tuple[object, object]] = (),
) -> tuple["httpx.Response", tuple["httpx.Request", ...]]:
    import httpx
    import respx
    from fastapi import FastAPI

    from litellm.proxy import proxy_server
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.proxy.utils import ProxyLogging
    from litellm.proxy.vector_store_endpoints.endpoints import router
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

    async def authorized() -> UserAPIKeyAuth:
        return caller

    monkeypatch.setenv("OPENAI_API_KEY", _PROCESS_OPENAI_KEY)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(litellm, "vector_store_registry", VectorStoreRegistry(list(registered_stores)))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(model_list=list(model_list), model_group_alias=dict(model_group_alias or {})),
    )
    user_cache: Final = UserApiKeyCache()
    for user in users:
        await user_cache.async_set_cache(key=AuthObject.user(user.user_id), value=user)
    for cache_key, cached_value in cached_objects:
        await user_cache.async_set_cache(key=cache_key, value=cached_value)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", user_cache)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_cache))
    app: Final = FastAPI()
    app.include_router(router)
    app.add_exception_handler(ProxyException, proxy_server.openai_exception_handler)
    app.dependency_overrides[user_api_key_auth] = authorized
    with respx.mock(assert_all_called=False) as upstream:
        upstream.route(host="api.openai.com").mock(side_effect=_openai_upstream_reply)
        upstream.route(host="qa-azure.example").mock(side_effect=_openai_upstream_reply)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response: Final = await client.request(method, path, json=body)
        return response, tuple(call.request for call in upstream.calls)


def _bearer_tokens(upstream_requests: Sequence["httpx.Request"]) -> list[str]:
    return [request.headers["authorization"].removeprefix("Bearer ") for request in upstream_requests]


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "path", "body"), _MODEL_LESS_VECTOR_STORE_CALLS)
async def test_a_key_limited_to_other_models_cannot_reach_the_proxys_openai_vector_stores(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str, body: Mapping[str, object] | None
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch, UserAPIKeyAuth(api_key="hashed-claude-key", models=["claude-qa"]), method, path, body
    )

    assert response.status_code == 403, response.text
    assert "openai" in response.json()["error"]["message"]
    assert upstream_requests == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "path", "body"), _MODEL_LESS_VECTOR_STORE_CALLS)
async def test_a_key_granted_an_openai_deployment_reaches_vector_stores_with_that_deployments_key(
    monkeypatch: pytest.MonkeyPatch, method: str, path: str, body: Mapping[str, object] | None
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch, UserAPIKeyAuth(api_key="hashed-gpt-key", models=["gpt-qa"]), method, path, body
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == [_GRANTED_OPENAI_DEPLOYMENT_KEY]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "expected_status", "expected_tokens"),
    [
        pytest.param(UserAPIKeyAuth(api_key="hashed"), 200, [_PROCESS_OPENAI_KEY], id="no_model_list"),
        pytest.param(
            UserAPIKeyAuth(api_key="hashed", models=["all-proxy-models"]), 200, [_PROCESS_OPENAI_KEY], id="all_proxy"
        ),
        pytest.param(
            UserAPIKeyAuth(api_key="hashed", models=["all-team-models"]), 200, [_PROCESS_OPENAI_KEY], id="all_team"
        ),
        pytest.param(UserAPIKeyAuth(api_key="hashed", models=["*"]), 200, [_PROCESS_OPENAI_KEY], id="star"),
        pytest.param(
            UserAPIKeyAuth(api_key="hashed", team_id="team-1", team_models=["*"]),
            200,
            [_PROCESS_OPENAI_KEY],
            id="team_star",
        ),
        pytest.param(
            UserAPIKeyAuth(api_key="hashed", team_id="team-1", team_models=["all-proxy-models"]),
            200,
            [_PROCESS_OPENAI_KEY],
            id="team_allows_all",
        ),
        pytest.param(
            UserAPIKeyAuth(api_key="hashed", team_id="team-1", team_models=["claude-qa"]),
            403,
            [],
            id="team_limited_to_claude",
        ),
        pytest.param(
            UserAPIKeyAuth(api_key="hashed", models=["all-team-models"], team_id="team-1", team_models=["claude-qa"]),
            403,
            [],
            id="all_team_models_of_a_claude_team",
        ),
    ],
)
async def test_only_a_caller_allowed_every_model_lists_vector_stores_on_the_proxys_own_key(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, expected_status: int, expected_tokens: list[str]
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch, caller, "GET", "/v1/vector_stores", None
    )

    assert response.status_code == expected_status, response.text
    assert _bearer_tokens(upstream_requests) == expected_tokens


@pytest.mark.asyncio
async def test_a_model_less_call_for_another_provider_needs_a_deployment_of_that_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-gpt-key", models=["gpt-qa"]),
        "POST",
        "/v1/vector_stores",
        {"name": "docs", "custom_llm_provider": "azure"},
    )

    assert response.status_code == 403, response.text
    assert "azure" in response.json()["error"]["message"]
    assert upstream_requests == ()


@pytest.mark.asyncio
async def test_a_granted_deployments_key_never_goes_to_an_api_base_the_caller_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-gpt-key", models=["gpt-qa"]),
        "POST",
        "/v1/vector_stores",
        {"name": "docs", "api_base": "https://caller-chosen.example/v1"},
    )

    assert response.status_code == 200, response.text
    assert [request.url.host for request in upstream_requests] == ["api.openai.com"]
    assert _bearer_tokens(upstream_requests) == [_GRANTED_OPENAI_DEPLOYMENT_KEY]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(UserAPIKeyAuth(api_key="hashed-gpt-key", models=["gpt-qa"]), id="granted_an_openai_deployment"),
        pytest.param(UserAPIKeyAuth(api_key="hashed-open-key"), id="allowed_every_model"),
    ],
)
async def test_a_caller_allowed_the_provider_sending_its_own_key_uses_that_key(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch, caller, "POST", "/v1/vector_stores", {"name": "docs", "api_key": "callers-own-openai-key"}
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == ["callers-own-openai-key"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"name": "docs", "api_key": "callers-own-openai-key"}, id="openai"),
        pytest.param(
            {"name": "docs", "api_key": "callers-own-key", "custom_llm_provider": "vertex_ai"},
            id="provider_that_signs_in_with_the_proxys_own_credentials",
        ),
    ],
)
async def test_a_model_limited_key_sending_its_own_key_still_needs_a_deployment_of_that_provider(
    monkeypatch: pytest.MonkeyPatch, body: Mapping[str, object]
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch, UserAPIKeyAuth(api_key="hashed-claude-key", models=["claude-qa"]), "POST", "/v1/vector_stores", body
    )

    assert response.status_code == 403, response.text
    assert upstream_requests == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path", "body", "expected_param"),
    [
        pytest.param("GET", "/v1/vector_stores", None, None, id="list_names_no_field"),
        pytest.param(
            "POST",
            "/v1/vector_stores",
            {"name": "docs", "custom_llm_provider": "azure"},
            "custom_llm_provider",
            id="create_names_the_provider_it_sent",
        ),
    ],
)
async def test_a_refusal_names_custom_llm_provider_only_when_the_request_sent_it(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    body: Mapping[str, object] | None,
    expected_param: str | None,
) -> None:
    response, _ = await _call_vector_store_route(
        monkeypatch, UserAPIKeyAuth(api_key="hashed-claude-key", models=["claude-qa"]), method, path, body
    )

    assert response.status_code == 403, response.text
    assert response.json()["error"]["param"] == expected_param


@pytest.mark.asyncio
async def test_a_registered_store_a_model_limited_key_may_access_keeps_working(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered: Final = LiteLLM_ManagedVectorStore(
        is_config=True,
        vector_store_id=_PROVIDER_NATIVE_STORE,
        custom_llm_provider="openai",
        litellm_params={},
    )

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-admin-claude-key", user_role=LitellmUserRoles.PROXY_ADMIN, models=["claude-qa"]),
        "GET",
        f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}",
        None,
        registered_stores=(registered,),
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == [_PROCESS_OPENAI_KEY]


@pytest.mark.asyncio
async def test_only_search_leaves_a_managed_vector_store_id_to_the_managed_store_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.base_llm.managed_resources.utils import encode_unified_id, generate_unified_id_string

    managed_id: Final = encode_unified_id(
        generate_unified_id_string(
            resource_type="vector_store",
            unified_uuid="managed-uuid",
            target_model_names=["claude-qa"],
            provider_resource_id=_PROVIDER_NATIVE_STORE,
            model_id="claude-qa",
        )
    )
    claude_only: Final = UserAPIKeyAuth(api_key="hashed-claude-key", models=["claude-qa"])

    search, search_upstream = await _call_vector_store_route(
        monkeypatch, claude_only, "POST", f"/v1/vector_stores/{managed_id}/search", {"query": "q"}
    )
    retrieve, retrieve_upstream = await _call_vector_store_route(
        monkeypatch, claude_only, "GET", f"/v1/vector_stores/{managed_id}", None
    )
    update, update_upstream = await _call_vector_store_route(
        monkeypatch,
        claude_only,
        "POST",
        f"/v1/vector_stores/{managed_id}",
        {"vector_store_id": _PROVIDER_NATIVE_STORE, "metadata": {"team": "docs"}},
    )

    assert search.status_code == 200, search.text
    assert [request.url.path for request in search_upstream] == [f"/v1/vector_stores/{managed_id}/search"]
    assert (retrieve.status_code, retrieve_upstream) == (403, ())
    assert (update.status_code, update_upstream) == (403, ())


@pytest.mark.asyncio
async def test_an_update_goes_to_the_store_in_its_path_whatever_its_body_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-gpt-key", models=["gpt-qa"]),
        "POST",
        f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}",
        {"vector_store_id": "vs_named_in_the_body", "metadata": {"team": "docs"}},
    )

    assert response.status_code == 200, response.text
    assert [request.url.path for request in upstream_requests] == [f"/v1/vector_stores/{_PROVIDER_NATIVE_STORE}"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_fields",
    [
        pytest.param({"api_key": "   "}, id="blank_api_key"),
        pytest.param({"litellm_credential_name": "a-credential-nobody-stored"}, id="credential_name"),
    ],
)
async def test_a_blank_key_or_a_credential_name_does_not_let_a_model_limited_key_past_the_check(
    monkeypatch: pytest.MonkeyPatch, caller_fields: Mapping[str, object]
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-claude-key", models=["claude-qa"]),
        "POST",
        "/v1/vector_stores",
        {"name": "docs", **caller_fields},
    )

    assert response.status_code == 403, response.text
    assert upstream_requests == ()


@pytest.mark.asyncio
async def test_a_model_limited_key_naming_a_model_it_may_use_runs_on_that_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-azure-key", models=["azure-qa"]),
        "POST",
        "/v1/vector_stores",
        {"name": "docs", "model": "azure-qa"},
    )

    assert response.status_code == 200, response.text
    assert [(request.url.host, request.headers.get("api-key")) for request in upstream_requests] == [
        ("qa-azure.example", "azure-deployment-key")
    ]


@pytest.mark.asyncio
async def test_a_granted_call_does_not_keep_a_stored_credential_the_caller_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="proxy-openai-credential",
                credential_values={"api_key": "stored-credential-key"},
                credential_info={},
            )
        ],
    )

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-gpt-key", models=["gpt-on-the-proxy-key"]),
        "POST",
        "/v1/vector_stores",
        {"name": "docs", "litellm_credential_name": "proxy-openai-credential"},
        model_list=(
            *_QA_MODEL_LIST,
            {"model_name": "gpt-on-the-proxy-key", "litellm_params": {"model": "openai/gpt-5.5"}},
        ),
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == [_PROCESS_OPENAI_KEY]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_pattern", "deployment_name", "deployment_model", "expected_status", "expected_tokens"),
    [
        pytest.param(
            "openai/*", "gpt-5.5", "openai/gpt-5.5", 200, ["wildcard-granted-openai-key"], id="chat_allows_by_name"
        ),
        pytest.param(
            "openai/*",
            "house-gpt",
            "openai/gpt-5.5",
            200,
            ["wildcard-granted-openai-key"],
            id="chat_allows_by_upstream_model",
        ),
        pytest.param("gpt-*", "house-gpt", "openai/llama-3", 403, [], id="chat_refuses_every_name"),
    ],
)
async def test_a_wildcard_key_reaches_vector_stores_through_a_deployment_its_chat_check_allows(
    monkeypatch: pytest.MonkeyPatch,
    key_pattern: str,
    deployment_name: str,
    deployment_model: str,
    expected_status: int,
    expected_tokens: list[str],
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-wildcard-key", models=[key_pattern]),
        "GET",
        "/v1/vector_stores",
        None,
        model_list=(
            *(deployment for deployment in _QA_MODEL_LIST if deployment["model_name"] != "gpt-qa"),
            {
                "model_name": deployment_name,
                "litellm_params": {"model": deployment_model, "api_key": "wildcard-granted-openai-key"},
            },
        ),
    )

    assert response.status_code == expected_status, response.text
    assert _bearer_tokens(upstream_requests) == expected_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_models", "expected_status", "expected_tokens"),
    [
        pytest.param(["claude-qa"], 403, [], id="user_limited_to_claude"),
        pytest.param(["gpt-qa"], 200, [_GRANTED_OPENAI_DEPLOYMENT_KEY], id="user_allowed_the_openai_deployment"),
        pytest.param([], 200, [_PROCESS_OPENAI_KEY], id="user_allowed_every_model"),
    ],
)
async def test_a_personal_keys_user_model_list_limits_its_vector_store_calls_like_chat(
    monkeypatch: pytest.MonkeyPatch, user_models: list[str], expected_status: int, expected_tokens: list[str]
) -> None:
    from litellm.proxy._types import LiteLLM_UserTable

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-personal-key", user_id="personal-key-owner"),
        "GET",
        "/v1/vector_stores",
        None,
        users=(LiteLLM_UserTable(user_id="personal-key-owner", models=user_models),),
    )

    assert response.status_code == expected_status, response.text
    assert _bearer_tokens(upstream_requests) == expected_tokens


@pytest.mark.asyncio
async def test_a_dashboard_session_follows_the_model_check_its_chat_requests_get(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LiteLLM_UserTable

    session: Final = UserAPIKeyAuth(api_key="hashed-dashboard-session", user_id="personal-key-owner")
    session.bind_dashboard_session(
        UserAPIKeyAuth(api_key="hashed-ui-login", user_id="personal-key-owner", team_id="litellm-dashboard")
    )

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        session,
        "GET",
        "/v1/vector_stores",
        None,
        users=(LiteLLM_UserTable(user_id="personal-key-owner", models=["claude-qa"]),),
    )

    assert response.status_code == 403, response.text
    assert upstream_requests == ()


@pytest.mark.asyncio
async def test_a_personal_key_limited_to_its_teams_models_is_limited_on_vector_store_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LiteLLM_UserTable

    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-personal-key", user_id="teamless-owner"),
        "GET",
        "/v1/vector_stores",
        None,
        users=(LiteLLM_UserTable(user_id="teamless-owner", models=[], teams=[]),),
    )

    assert response.status_code == 403, response.text
    assert upstream_requests == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("key_models", [["self-hosted-llama", "gpt-qa"], ["gpt-qa", "self-hosted-llama"]])
async def test_a_key_allowed_a_self_hosted_openai_compatible_model_still_reaches_openai_vector_stores(
    monkeypatch: pytest.MonkeyPatch, key_models: list[str]
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-mixed-key", models=key_models),
        "GET",
        "/v1/vector_stores",
        None,
        model_list=(
            {
                "model_name": "self-hosted-llama",
                "litellm_params": {
                    "model": "openai/llama-3",
                    "api_base": "https://self-hosted.example/v1",
                    "api_key": "self-hosted-key",
                },
            },
            *_QA_MODEL_LIST,
        ),
    )

    assert response.status_code == 200, response.text
    assert [(request.url.host, request.headers["authorization"]) for request in upstream_requests] == [
        ("api.openai.com", f"Bearer {_GRANTED_OPENAI_DEPLOYMENT_KEY}")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_models", "expected_status", "expected_tokens"),
    [
        pytest.param(["gpt-5.5"], 200, ["wildcard-deployment-key"], id="key_names_a_model_under_the_wildcard"),
        pytest.param(["claude-qa"], 403, [], id="key_names_no_openai_model"),
    ],
)
async def test_a_wildcard_openai_deployment_serves_a_key_allowed_a_model_under_it(
    monkeypatch: pytest.MonkeyPatch, key_models: list[str], expected_status: int, expected_tokens: list[str]
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-wildcard-deployment-key", models=key_models),
        "GET",
        "/v1/vector_stores",
        None,
        model_list=(
            *(deployment for deployment in _QA_MODEL_LIST if deployment["model_name"] != "gpt-qa"),
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*", "api_key": "wildcard-deployment-key"}},
        ),
    )

    assert response.status_code == expected_status, response.text
    assert _bearer_tokens(upstream_requests) == expected_tokens


@pytest.mark.asyncio
async def test_a_team_key_runs_on_its_teams_own_openai_deployment_before_the_proxys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-team-key", team_id="team-byok", team_models=["gpt-qa", "team-gpt"]),
        "GET",
        "/v1/vector_stores",
        None,
        model_list=(
            *_QA_MODEL_LIST,
            {
                "model_name": "team-byok-gpt-internal",
                "litellm_params": {"model": "openai/gpt-5.5", "api_key": "team-byok-openai-key"},
                "model_info": {"id": "team-byok-gpt", "team_id": "team-byok", "team_public_model_name": "team-gpt"},
            },
        ),
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == ["team-byok-openai-key"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "model_group_alias"),
    [
        pytest.param(UserAPIKeyAuth(api_key="hashed-alias-key", models=["my-gpt"]), {"my-gpt": "gpt-qa"}, id="router"),
        pytest.param(
            UserAPIKeyAuth(
                api_key="hashed-team-alias-key",
                team_id="team-alias",
                team_models=["my-gpt"],
                team_model_aliases={"my-gpt": "gpt-qa"},
            ),
            None,
            id="team",
        ),
    ],
)
async def test_a_key_allowed_openai_through_a_model_alias_reaches_its_vector_stores(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, model_group_alias: Mapping[str, str] | None
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch, caller, "GET", "/v1/vector_stores", None, model_group_alias=model_group_alias
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == [_GRANTED_OPENAI_DEPLOYMENT_KEY]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "expected"),
    [
        pytest.param(UserAPIKeyAuth(api_key="hashed-claude-key", models=["claude-qa"]), "NoGrantedDeployment", id="limited"),
        pytest.param(UserAPIKeyAuth(api_key="hashed-open-key"), "ProxyProviderCredentials", id="unlimited"),
    ],
)
async def test_with_no_models_configured_only_an_unlimited_key_keeps_the_proxys_provider_key(
    caller: UserAPIKeyAuth, expected: str
) -> None:
    from litellm.proxy.vector_store_endpoints.utils import model_less_vector_store_credentials

    decision: Final = await model_less_vector_store_credentials(None, caller, "openai")

    assert type(decision).__name__ == expected


@pytest.mark.asyncio
async def test_a_teams_only_personal_key_whose_owner_cannot_be_read_is_refused_like_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-personal-key", user_id="owner-nobody-stored"),
        "GET",
        "/v1/vector_stores",
        None,
    )

    assert response.status_code == 403, response.text
    assert upstream_requests == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_models", "expected_status", "expected_tokens"),
    [
        pytest.param(["gpt-qa"], 200, [_GRANTED_OPENAI_DEPLOYMENT_KEY], id="allowed_openai"),
        pytest.param(["claude-qa"], 403, [], id="limited_to_claude"),
    ],
)
async def test_an_agent_key_with_no_access_group_ceiling_follows_its_key_list(
    monkeypatch: pytest.MonkeyPatch, key_models: list[str], expected_status: int, expected_tokens: list[str]
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-agent-key", agent_id="unmanaged-qa-agent", models=key_models),
        "GET",
        "/v1/vector_stores",
        None,
    )

    assert response.status_code == expected_status, response.text
    assert _bearer_tokens(upstream_requests) == expected_tokens


@pytest.mark.asyncio
async def test_an_admins_dashboard_session_limited_to_other_models_is_refused_like_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session: Final = UserAPIKeyAuth(
        api_key="hashed-admin-session",
        user_id="admin-owner",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        models=["claude-qa"],
    )
    session.bind_dashboard_session(
        UserAPIKeyAuth(api_key="hashed-admin-ui-login", user_id="admin-owner", team_id="litellm-dashboard")
    )

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch, session, "GET", "/v1/vector_stores", None
    )

    assert response.status_code == 403, response.text
    assert upstream_requests == ()


@pytest.mark.asyncio
async def test_an_agent_whose_access_group_cannot_be_read_is_capped_to_nothing_like_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
    from litellm.types.agents import AgentResponse

    monkeypatch.setattr(global_agent_registry, "agent_list", [])  # test-quality-ok: seeds the agent under test
    global_agent_registry.register_agent(
        AgentResponse(
            agent_id="grouped-qa-agent",
            agent_name="grouped-qa-agent",
            agent_card_params={},
            access_group_ids=["unreadable-group"],
        )
    )

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-grouped-agent-key", agent_id="grouped-qa-agent"),
        "GET",
        "/v1/vector_stores",
        None,
    )

    assert response.status_code == 403, response.text
    assert upstream_requests == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_models", "expected_status", "expected_tokens"),
    [
        pytest.param(["openai/gpt-5.5"], 200, [_GRANTED_OPENAI_DEPLOYMENT_KEY], id="upstream_model_name"),
        pytest.param(["gpt-qa-deployment-id"], 200, [_GRANTED_OPENAI_DEPLOYMENT_KEY], id="deployment_id"),
        pytest.param(["litellm-*"], 403, [], id="pattern_matching_no_openai_deployment"),
    ],
)
async def test_a_key_list_naming_a_deployment_another_way_matches_what_chat_allows(
    monkeypatch: pytest.MonkeyPatch, key_models: list[str], expected_status: int, expected_tokens: list[str]
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-other-name-key", models=key_models),
        "GET",
        "/v1/vector_stores",
        None,
        model_list=(
            {
                "model_name": "gpt-qa",
                "litellm_params": {"model": "openai/gpt-5.5", "api_key": _GRANTED_OPENAI_DEPLOYMENT_KEY},
                "model_info": {"id": "gpt-qa-deployment-id"},
            },
            *(deployment for deployment in _QA_MODEL_LIST if deployment["model_name"] != "gpt-qa"),
        ),
    )

    assert response.status_code == expected_status, response.text
    assert _bearer_tokens(upstream_requests) == expected_tokens


@pytest.mark.asyncio
async def test_a_deployment_added_after_a_refusal_serves_the_next_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.vector_store_endpoints.utils import model_less_vector_store_credentials

    router: Final = litellm.Router(model_list=list(_QA_MODEL_LIST))
    monkeypatch.setattr(proxy_server, "llm_router", router)
    late_key: Final = UserAPIKeyAuth(api_key="hashed-late-key", models=["gpt-added-later"])

    before_the_deployment: Final = await model_less_vector_store_credentials(router, late_key, "openai")
    router.set_model_list(
        [
            *_QA_MODEL_LIST,
            {"model_name": "gpt-added-later", "litellm_params": {"model": "openai/gpt-5.5", "api_key": "added-later-key"}},
        ]
    )
    after_the_deployment: Final = await model_less_vector_store_credentials(router, late_key, "openai")
    on_the_next_call: Final = await model_less_vector_store_credentials(router, late_key, "openai")

    assert type(before_the_deployment).__name__ == "NoGrantedDeployment"
    assert getattr(after_the_deployment, "credentials", {}).get("api_key") == "added-later-key"
    assert getattr(on_the_next_call, "credentials", {}).get("api_key") == "added-later-key"


@pytest.mark.asyncio
async def test_a_deployment_moved_onto_the_proxys_own_key_serves_the_next_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.vector_store_endpoints.utils import model_less_vector_store_credentials

    monkeypatch.setenv("OPENAI_API_KEY", _PROCESS_OPENAI_KEY)
    first_project: Final = _openai_deployment("gpt-first-project", "gpt-first-project", api_key="first-project-key")
    router: Final = litellm.Router(
        model_list=[
            *_QA_MODEL_LIST,
            first_project,
            _openai_deployment("gpt-second-project", "gpt-second-project", api_key="second-project-key"),
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    caller: Final = UserAPIKeyAuth(api_key="hashed-two-project-key", models=["gpt-first-project", "gpt-second-project"])

    before_the_move: Final = await model_less_vector_store_credentials(router, caller, "openai")
    router.set_model_list(
        [
            *_QA_MODEL_LIST,
            first_project,
            _openai_deployment("gpt-second-project", "gpt-second-project", api_key="os.environ/OPENAI_API_KEY"),
        ]
    )
    after_the_move: Final = await model_less_vector_store_credentials(router, caller, "openai")

    assert getattr(before_the_move, "credentials", {}).get("api_key") == "first-project-key"
    assert getattr(after_the_move, "credentials", {}).get("api_key") == _PROCESS_OPENAI_KEY


@pytest.mark.asyncio
async def test_a_deployment_on_a_stored_credential_follows_that_credential_when_it_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.vector_store_endpoints.utils import model_less_vector_store_credentials
    from litellm.types.utils import CredentialItem

    def stored_credential(api_key: str) -> list[CredentialItem]:
        return [
            CredentialItem(
                credential_name="rotating-openai-credential", credential_values={"api_key": api_key}, credential_info={}
            )
        ]

    monkeypatch.setenv("OPENAI_API_KEY", _PROCESS_OPENAI_KEY)
    monkeypatch.setattr(litellm, "credential_list", stored_credential("other-project-key"))
    router: Final = litellm.Router(
        model_list=[
            *_QA_MODEL_LIST,
            _openai_deployment("gpt-own-key", "gpt-own-key", api_key="own-deployment-key"),
            {
                "model_name": "gpt-stored-credential",
                "litellm_params": {"model": "openai/gpt-5.5", "litellm_credential_name": "rotating-openai-credential"},
                "model_info": {"id": "gpt-stored-credential"},
            },
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    caller: Final = UserAPIKeyAuth(api_key="hashed-credential-key", models=["gpt-own-key", "gpt-stored-credential"])

    before_the_change: Final = await model_less_vector_store_credentials(router, caller, "openai")
    monkeypatch.setattr(litellm, "credential_list", stored_credential(_PROCESS_OPENAI_KEY))
    after_the_change: Final = await model_less_vector_store_credentials(router, caller, "openai")

    assert getattr(before_the_change, "credentials", {}).get("api_key") == "own-deployment-key"
    assert getattr(after_the_change, "credentials", {}).get("api_key") == _PROCESS_OPENAI_KEY


@pytest.mark.asyncio
async def test_a_team_key_with_no_team_access_groups_keeps_its_own_list(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj
    from litellm.redis.stores.auth_cache import AuthObject

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-team-list-key", team_id="team-plain", models=["claude-qa"]),
        "GET",
        "/v1/vector_stores",
        None,
        cached_objects=((AuthObject.team("team-plain"), LiteLLM_TeamTableCachedObj(team_id="team-plain", models=[])),),
    )

    assert response.status_code == 403, response.text
    assert upstream_requests == ()


_ONLY_A_WILDCARD_OPENAI_DEPLOYMENT: Final[tuple[DeploymentTypedDict, ...]] = (
    *(deployment for deployment in _QA_MODEL_LIST if deployment["model_name"] != "gpt-qa"),
    {"model_name": "openai/*", "litellm_params": {"model": "openai/*", "api_key": "wildcard-deployment-key"}},
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_models", "expected_status", "expected_tokens"),
    [
        pytest.param(["openai/gpt-5.5"], 200, ["wildcard-deployment-key"], id="team_names_a_model_under_it"),
        pytest.param(["openai/gpt-5*"], 200, ["wildcard-deployment-key"], id="team_pattern_under_it"),
        pytest.param(["claude-qa"], 403, [], id="team_names_no_openai_model"),
    ],
)
async def test_a_team_list_reaches_vector_stores_through_a_wildcard_deployment_like_chat(
    monkeypatch: pytest.MonkeyPatch, team_models: list[str], expected_status: int, expected_tokens: list[str]
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-team-key", team_id="team-wildcard", team_models=team_models),
        "GET",
        "/v1/vector_stores",
        None,
        model_list=_ONLY_A_WILDCARD_OPENAI_DEPLOYMENT,
    )

    assert response.status_code == expected_status, response.text
    assert _bearer_tokens(upstream_requests) == expected_tokens


@pytest.mark.asyncio
async def test_a_personal_keys_user_list_reaches_vector_stores_through_a_wildcard_deployment_like_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import LiteLLM_UserTable

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-personal-key", user_id="wildcard-user"),
        "GET",
        "/v1/vector_stores",
        None,
        model_list=_ONLY_A_WILDCARD_OPENAI_DEPLOYMENT,
        users=(LiteLLM_UserTable(user_id="wildcard-user", models=["openai/gpt-5.5"]),),
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == ["wildcard-deployment-key"]


_DEPLOYMENT_ON_THE_PROXYS_OWN_KEY: Final[DeploymentTypedDict] = {
    "model_name": "gpt-proxy-key",
    "litellm_params": {"model": "openai/gpt-5.5", "api_key": "os.environ/OPENAI_API_KEY"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(UserAPIKeyAuth(api_key="hashed-two-deployment-key", models=["gpt-qa", "gpt-proxy-key"]), id="key"),
        pytest.param(
            UserAPIKeyAuth(api_key="hashed-team-key", team_id="team-byok", team_models=["team-gpt", "gpt-proxy-key"]),
            id="team_with_its_own_deployment",
        ),
    ],
)
async def test_a_key_allowed_a_deployment_on_the_proxys_own_key_keeps_the_proxys_account(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        caller,
        "GET",
        "/v1/vector_stores",
        None,
        model_list=(
            *_QA_MODEL_LIST,
            {
                "model_name": "team-byok-gpt-internal",
                "litellm_params": {"model": "openai/gpt-5.5", "api_key": "team-byok-openai-key"},
                "model_info": {"id": "team-byok-gpt", "team_id": "team-byok", "team_public_model_name": "team-gpt"},
            },
            _DEPLOYMENT_ON_THE_PROXYS_OWN_KEY,
        ),
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == [_PROCESS_OPENAI_KEY]


def _openai_deployment(model_name: str, deployment_id: str, **litellm_params: str) -> DeploymentTypedDict:
    return {
        "model_name": model_name,
        "litellm_params": {"model": "openai/gpt-5.5", **litellm_params},
        "model_info": {"id": deployment_id},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed_models", "deployments"),
    [
        pytest.param(
            ["gpt-mixed"],
            (
                _openai_deployment("gpt-mixed", "gpt-mixed-wrong-key", api_key="wrong-openai-key"),
                _openai_deployment("gpt-mixed", "gpt-mixed-proxy-key", api_key="os.environ/OPENAI_API_KEY"),
            ),
            id="group_lists_a_wrong_key_first",
        ),
        pytest.param(
            ["gpt-mixed"],
            (
                _openai_deployment("gpt-mixed", "gpt-mixed-other-project", api_key="other-project-openai-key"),
                _openai_deployment("gpt-mixed", "gpt-mixed-proxy-key", api_key="os.environ/OPENAI_API_KEY"),
            ),
            id="group_lists_another_project_first",
        ),
        pytest.param(
            ["gpt-other-project", "gpt-proxy-key-openai-endpoint"],
            (
                _openai_deployment("gpt-other-project", "gpt-other-project", api_key="other-project-openai-key"),
                _openai_deployment(
                    "gpt-proxy-key-openai-endpoint",
                    "gpt-proxy-key-openai-endpoint",
                    api_key="os.environ/OPENAI_API_KEY",
                    api_base="https://api.openai.com/v1/",
                ),
            ),
            id="proxy_key_deployment_names_the_openai_endpoint",
        ),
    ],
)
async def test_a_key_allowed_a_deployment_on_the_proxys_own_key_keeps_it_whichever_deployment_is_listed_first(
    monkeypatch: pytest.MonkeyPatch, allowed_models: list[str], deployments: tuple[DeploymentTypedDict, ...]
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-mixed-key", models=allowed_models),
        "GET",
        "/v1/vector_stores",
        None,
        model_list=(*_QA_MODEL_LIST, *deployments),
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == [_PROCESS_OPENAI_KEY]


@pytest.mark.asyncio
async def test_a_key_allowed_one_deployment_of_a_group_by_its_id_uses_that_deployments_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-deployment-id-key", models=["gpt-mixed-second"]),
        "GET",
        "/v1/vector_stores",
        None,
        model_list=(
            *_QA_MODEL_LIST,
            _openai_deployment("gpt-mixed", "gpt-mixed-first", api_key="first-deployment-key"),
            _openai_deployment("gpt-mixed", "gpt-mixed-second", api_key="second-deployment-key"),
        ),
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == ["second-deployment-key"]


@pytest.mark.asyncio
async def test_a_provider_wildcard_key_reaches_a_deployment_whose_model_names_no_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-provider-wildcard-key", models=["openai/*"]),
        "GET",
        "/v1/vector_stores",
        None,
        model_list=(
            {"model_name": "house-gpt", "litellm_params": {"model": "gpt-5.5", "api_key": "house-gpt-key"}},
            {
                "model_name": "claude-qa",
                "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "anthropic-deployment-key"},
            },
        ),
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == ["house-gpt-key"]


_TEAM_MEMBER: Final = "qa-team-member"


def _connect_a_database_only_the_cache_answers_for(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", object())


def _cached_team(team_id: str, models: list[str], access_group_ids: list[str] | None = None) -> tuple[object, object]:
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj
    from litellm.redis.stores.auth_cache import AuthObject

    return AuthObject.team(team_id), LiteLLM_TeamTableCachedObj(
        team_id=team_id, models=models, access_group_ids=access_group_ids
    )


def _cached_team_membership(user_id: str, team_id: str, allowed_models: list[str]) -> tuple[object, object]:
    from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TeamMembership
    from litellm.redis.stores.auth_cache import AuthObject

    return AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id), LiteLLM_TeamMembership(
        user_id=user_id, team_id=team_id, litellm_budget_table=LiteLLM_BudgetTable(allowed_models=allowed_models)
    )


def _cached_access_group(access_group_id: str, models: list[str]) -> tuple[object, object]:
    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.redis.stores.auth_cache import AuthObject

    return AuthObject.access_group(access_group_id), LiteLLM_AccessGroupTable(
        access_group_id=access_group_id, access_group_name=access_group_id, access_model_names=models
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("member_models", "model_list", "expected_status", "expected_tokens"),
    [
        pytest.param(
            ["gpt-qa"], _QA_MODEL_LIST, 200, [_GRANTED_OPENAI_DEPLOYMENT_KEY], id="member_allowed_the_openai_deployment"
        ),
        pytest.param(["claude-qa"], _QA_MODEL_LIST, 403, [], id="member_limited_to_claude"),
        pytest.param(
            ["openai/gpt-5.5"],
            _ONLY_A_WILDCARD_OPENAI_DEPLOYMENT,
            200,
            ["wildcard-deployment-key"],
            id="member_allowed_a_model_a_wildcard_deployment_serves",
        ),
    ],
)
async def test_a_team_members_allowed_models_not_their_personal_list_limit_their_team_keys_vector_store_calls_like_chat(
    monkeypatch: pytest.MonkeyPatch,
    member_models: list[str],
    model_list: tuple[DeploymentTypedDict, ...],
    expected_status: int,
    expected_tokens: list[str],
) -> None:
    from litellm.proxy._types import LiteLLM_UserTable

    _connect_a_database_only_the_cache_answers_for(monkeypatch)

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-member-key", user_id=_TEAM_MEMBER, team_id="team-open", team_models=[]),
        "GET",
        "/v1/vector_stores",
        None,
        model_list=model_list,
        users=(LiteLLM_UserTable(user_id=_TEAM_MEMBER, models=["claude-qa"]),),
        cached_objects=(
            _cached_team("team-open", models=[]),
            _cached_team_membership(_TEAM_MEMBER, "team-open", member_models),
        ),
    )

    assert response.status_code == expected_status, response.text
    assert _bearer_tokens(upstream_requests) == expected_tokens


@pytest.mark.asyncio
async def test_a_customer_limited_team_member_whose_membership_cannot_be_read_gets_the_deployment_chat_allows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(
            api_key="hashed-member-key", user_id=_TEAM_MEMBER, team_id="team-open", team_models=[]
        ).with_customer_model_scopes((("gpt-qa",),)),
        "GET",
        "/v1/vector_stores",
        None,
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == [_GRANTED_OPENAI_DEPLOYMENT_KEY]


@pytest.mark.asyncio
async def test_a_team_key_reaches_vector_stores_through_a_model_its_teams_access_group_grants_like_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connect_a_database_only_the_cache_answers_for(monkeypatch)

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-grouped-team-key", team_id="team-grouped", team_models=["claude-qa"]),
        "GET",
        "/v1/vector_stores",
        None,
        cached_objects=(
            _cached_team("team-grouped", models=["claude-qa"], access_group_ids=["gpt-access-group"]),
            _cached_access_group("gpt-access-group", ["gpt-qa"]),
        ),
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == [_GRANTED_OPENAI_DEPLOYMENT_KEY]


class _UnreadableAgentTable:
    def __iter__(self) -> Iterator[object]:
        raise ConnectionError("the agent table cannot be read")


@pytest.mark.asyncio
async def test_an_agent_key_whose_agent_cannot_be_read_gets_the_refusal_its_key_list_gives_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

    monkeypatch.setattr(global_agent_registry, "agent_list", _UnreadableAgentTable())

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(api_key="hashed-unreadable-agent-key", agent_id="unreadable-qa-agent", models=["claude-qa"]),
        "GET",
        "/v1/vector_stores",
        None,
    )

    assert response.status_code == 403, response.text
    assert upstream_requests == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("every_model", ["all-proxy-models", "*"])
async def test_a_key_access_group_granting_every_model_lifts_the_keys_own_list_on_vector_store_calls_like_chat(
    monkeypatch: pytest.MonkeyPatch, every_model: str
) -> None:
    from litellm.proxy._types import LiteLLM_UserTable

    _connect_a_database_only_the_cache_answers_for(monkeypatch)

    response, upstream_requests = await _call_vector_store_route(
        monkeypatch,
        UserAPIKeyAuth(
            api_key="hashed-grouped-personal-key",
            user_id="gpt-only-owner",
            models=["claude-qa"],
            access_group_ids=["every-model-group"],
        ),
        "GET",
        "/v1/vector_stores",
        None,
        users=(LiteLLM_UserTable(user_id="gpt-only-owner", models=["gpt-qa"]),),
        cached_objects=(_cached_access_group("every-model-group", [every_model]),),
    )

    assert response.status_code == 200, response.text
    assert _bearer_tokens(upstream_requests) == [_GRANTED_OPENAI_DEPLOYMENT_KEY]
