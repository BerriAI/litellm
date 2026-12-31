import base64
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Request, Response

import litellm
from litellm.proxy._types import (
    LiteLLM_ManagedVectorStoresTable,
    LiteLLM_ObjectPermissionTable,
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.proxy_server import ProxyConfig
from litellm.proxy.utils import ProxyLogging
from litellm.router import Router
from litellm.types.utils import SpecialEnums
from litellm.types.vector_store_files import (
    VectorStoreFileListResponse,
    VectorStoreFileObject,
    VectorStoreFileStatus,
)
from litellm.vector_stores.vector_store_registry import VectorStoreRegistry
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs


def _mock_request() -> MagicMock:
    request = MagicMock(spec=Request)
    request.headers = {}
    request.method = "POST"
    request.query_params = {}
    request.url.path = "/v1/vector_stores/vs_path/search"
    return request


@pytest.mark.asyncio
async def test_vector_store_search_forces_path_id_over_body_id():
    from litellm.proxy.vector_store_endpoints.endpoints import vector_store_search

    captured_data = {}

    async def fake_base_process(self, **kwargs):
        captured_data.update(self.data)
        return {"ok": True}

    request = _mock_request()
    with (
        patch(
            "litellm.proxy.proxy_server.read_request_body",
            new=AsyncMock(
                return_value={
                    "vector_store_id": "vs_body_victim",
                    "query": "test",
                }
            ),
        ),
        patch.object(litellm, "vector_store_registry", None),
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch(
            "litellm.proxy.vector_store_endpoints.endpoints.ProxyBaseLLMRequestProcessing.base_process_llm_request",
            new=fake_base_process,
        ),
    ):
        response = await vector_store_search(
            request=request,
            vector_store_id="vs_path_allowed",
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
        )

    assert response == {"ok": True}
    assert captured_data["vector_store_id"] == "vs_path_allowed"


@pytest.mark.asyncio
async def test_vector_store_file_create_forces_path_id_over_body_id():
    from litellm.proxy.vector_store_files_endpoints.endpoints import (
        vector_store_file_create,
    )

    captured_data = {}

    async def fake_base_process(self, **kwargs):
        captured_data.update(self.data)
        return {"ok": True}

    mock_registry = MagicMock()
    mock_registry.get_litellm_managed_vector_store_from_registry.return_value = {
        "vector_store_id": "vs_path_allowed",
        "custom_llm_provider": "openai",
        "team_id": "team-a",
    }

    request = _mock_request()
    with (
        patch(
            "litellm.proxy.proxy_server.read_request_body",
            new=AsyncMock(
                return_value={
                    "vector_store_id": "vs_body_victim",
                    "file_id": "file_123",
                }
            ),
        ),
        patch.object(litellm, "vector_store_registry", mock_registry),
        patch(
            "litellm.proxy.vector_store_files_endpoints.endpoints.ProxyBaseLLMRequestProcessing.base_process_llm_request",
            new=fake_base_process,
        ),
    ):
        response = await vector_store_file_create(
            vector_store_id="vs_path_allowed",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
        )

    assert response == {"ok": True}
    assert captured_data["vector_store_id"] == "vs_path_allowed"
    assert captured_data["custom_llm_provider"] == "openai"
    mock_registry.get_litellm_managed_vector_store_from_registry.assert_called_once_with(
        vector_store_id="vs_path_allowed"
    )


@pytest.mark.asyncio
async def test_vector_store_file_list_resolves_managed_ids_and_cursors():
    from litellm.proxy.vector_store_files_endpoints.endpoints import (
        vector_store_file_list,
    )

    captured_data = {}
    provider_file_id: Final = "file-list-owned"
    managed_file_data: Final = SpecialEnums.LITELLM_MANAGED_FILE_COMPLETE_STR.value.format(
        "application/json",
        "unified-file",
        "managed-deployment",
        provider_file_id,
        "managed-deployment-id",
    )
    managed_file_id: Final = base64.urlsafe_b64encode(managed_file_data.encode()).decode().rstrip("=")
    user_api_key_dict: Final = UserAPIKeyAuth(team_models=["team-openai"])
    managed_file: Final[VectorStoreFileObject] = {
        "id": provider_file_id,
        "object": "vector_store.file",
        "created_at": 1700000000,
        "usage_bytes": 100,
        "vector_store_id": "vs_provider_native",
        "status": VectorStoreFileStatus.COMPLETED,
        "last_error": None,
        "chunking_strategy": {"type": "auto"},
        "attributes": {"source": "test"},
    }
    provider_response: Final[VectorStoreFileListResponse] = {
        "object": "list",
        "data": [managed_file],
        "first_id": provider_file_id,
        "last_id": provider_file_id,
        "has_more": False,
    }
    expected_response: Final[VectorStoreFileListResponse] = {
        **provider_response,
        "data": [{**managed_file, "id": managed_file_id}],
        "first_id": managed_file_id,
        "last_id": managed_file_id,
    }

    async def fake_base_process(self, **kwargs):
        captured_data.update(self.data)
        return provider_response

    raw_vector_store_id = (
        "litellm_proxy:vector_store;"
        "unified_id,managed-vs;"
        "target_model_names,managed-deployment;"
        "provider_resource_id,vs_provider_native;"
        "model_id,managed-deployment"
    )
    vector_store_id = base64.urlsafe_b64encode(raw_vector_store_id.encode()).decode().rstrip("=")

    request = _mock_request()
    request.method = "GET"
    request.query_params = {"after": managed_file_id, "limit": "10"}
    request.url.path = f"/v1/vector_stores/{vector_store_id}/files"

    llm_router = route_entry_points_to_stubs(MagicMock())

    def get_credentials(model_id):
        return {
            "api_key": f"sk-{model_id}",
            "api_base": "https://api.openai.com/v1",
            "custom_llm_provider": "openai",
            "model": f"openai/{model_id}",
        }

    llm_router.get_deployment_credentials_with_provider.side_effect = get_credentials
    managed_files_obj = MagicMock()
    resolver = AsyncMock(return_value={provider_file_id: managed_file_id})
    managed_files_obj.get_unified_file_ids_for_provider_file_ids = resolver
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.get_proxy_hook.return_value = managed_files_obj

    with (
        patch(
            "litellm.proxy.vector_store_files_endpoints.endpoints.assert_user_can_access_vector_store_id",
            new=AsyncMock(return_value=None),
        ),
        patch("litellm.proxy.proxy_server.llm_router", llm_router),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
        patch(
            "litellm.proxy.vector_store_files_endpoints.endpoints.ProxyBaseLLMRequestProcessing.base_process_llm_request",
            new=fake_base_process,
        ),
    ):
        response = await vector_store_file_list(
            vector_store_id=vector_store_id,
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=user_api_key_dict,
        )

    assert response == expected_response
    assert captured_data["after"] == provider_file_id
    assert captured_data["vector_store_id"] == "vs_provider_native"
    assert captured_data["api_key"] == "sk-managed-deployment"
    assert captured_data["model"] == "openai/managed-deployment"
    llm_router.get_deployment_credentials_with_provider.assert_called_once_with(model_id="managed-deployment")
    proxy_logging_obj.get_proxy_hook.assert_called_once_with("managed_files")
    resolver.assert_awaited_once_with(
        provider_file_ids=(provider_file_id,),
        user_api_key_dict=user_api_key_dict,
    )


@pytest.mark.asyncio
async def test_vector_store_file_create_denies_other_team_path_store():
    from litellm.proxy.vector_store_files_endpoints.endpoints import (
        vector_store_file_create,
    )

    mock_registry = MagicMock()
    mock_registry.get_litellm_managed_vector_store_from_registry.return_value = {
        "vector_store_id": "vs_other_team",
        "custom_llm_provider": "openai",
        "team_id": "team-b",
    }

    request = _mock_request()
    with (
        patch(
            "litellm.proxy.proxy_server.read_request_body",
            new=AsyncMock(return_value={"file_id": "file_123"}),
        ),
        patch.object(litellm, "vector_store_registry", mock_registry),
        patch(
            "litellm.proxy.vector_store_files_endpoints.endpoints.ProxyBaseLLMRequestProcessing.base_process_llm_request",
            new=AsyncMock(),
        ) as mock_base_process,
    ):
        with pytest.raises(HTTPException) as exc_info:
            await vector_store_file_create(
                vector_store_id="vs_other_team",
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            )

    assert exc_info.value.status_code == 403
    mock_base_process.assert_not_called()


@pytest.mark.asyncio
async def test_rag_query_denies_nested_other_team_vector_store():
    from litellm.proxy.rag_endpoints.endpoints import rag_query

    mock_registry = MagicMock()
    mock_registry.get_litellm_managed_vector_store_from_registry.return_value = {
        "vector_store_id": "vs_other_team",
        "custom_llm_provider": "openai",
        "team_id": "team-b",
    }

    request = _mock_request()
    with (
        patch(
            "litellm.proxy.rag_endpoints.endpoints.read_request_body",
            new=AsyncMock(
                return_value={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hello"}],
                    "retrieval_config": {"vector_store_id": "vs_other_team"},
                }
            ),
        ),
        patch.object(litellm, "vector_store_registry", mock_registry),
        patch(
            "litellm.proxy.rag_endpoints.endpoints.litellm.aquery",
            new=AsyncMock(),
        ) as mock_aquery,
    ):
        with pytest.raises(HTTPException) as exc_info:
            await rag_query(
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            )

    assert exc_info.value.status_code == 403
    mock_aquery.assert_not_called()


@pytest.mark.asyncio
async def test_rag_ingest_denies_nested_other_team_vector_store():
    from litellm.proxy.rag_endpoints.endpoints import rag_ingest

    mock_registry = MagicMock()
    mock_registry.get_litellm_managed_vector_store_from_registry.return_value = {
        "vector_store_id": "vs_other_team",
        "custom_llm_provider": "openai",
        "team_id": "team-b",
    }

    request = _mock_request()
    with (
        patch(
            "litellm.proxy.rag_endpoints.endpoints.parse_rag_ingest_request",
            new=AsyncMock(
                return_value=(
                    {
                        "vector_store": {
                            "custom_llm_provider": "openai",
                            "vector_store_id": "vs_other_team",
                        }
                    },
                    None,
                    "https://example.com/file.txt",
                    None,
                )
            ),
        ),
        patch.object(litellm, "vector_store_registry", mock_registry),
        patch(
            "litellm.proxy.rag_endpoints.endpoints.litellm.aingest",
            new=AsyncMock(),
        ) as mock_aingest,
    ):
        with pytest.raises(HTTPException) as exc_info:
            await rag_ingest(
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            )

    assert exc_info.value.status_code == 403
    mock_aingest.assert_not_called()


def test_rag_payload_scan_rejects_excessive_nesting():
    from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
    from litellm.proxy.rag_endpoints.endpoints import (
        _collect_vector_store_ids_from_payload,
    )

    payload = {}
    current = payload
    for _ in range(DEFAULT_MAX_RECURSE_DEPTH + 1):
        current["nested"] = {}
        current = current["nested"]
    current["vector_store_id"] = "vs_too_deep"

    with pytest.raises(HTTPException) as exc_info:
        _collect_vector_store_ids_from_payload(payload)

    assert exc_info.value.status_code == 400


def test_rag_payload_scan_accepts_vector_store_id_at_depth_limit():
    from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
    from litellm.proxy.rag_endpoints.endpoints import (
        _collect_vector_store_ids_from_payload,
    )

    payload = {}
    current = payload
    for _ in range(DEFAULT_MAX_RECURSE_DEPTH):
        current["nested"] = {}
        current = current["nested"]
    current["vector_store_id"] = "vs_at_limit"

    assert _collect_vector_store_ids_from_payload(payload) == {"vs_at_limit"}


def test_rag_payload_scan_ignores_primitive_list_beyond_depth_limit():
    from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
    from litellm.proxy.rag_endpoints.endpoints import (
        _collect_vector_store_ids_from_payload,
    )

    payload = {}
    current = payload
    for _ in range(DEFAULT_MAX_RECURSE_DEPTH):
        current["nested"] = {}
        current = current["nested"]
    current["labels"] = ["alpha", "beta"]

    assert _collect_vector_store_ids_from_payload(payload) == set()


_OTHER_TEAMS_STORE: Final = "vs_other_team"
_OTHER_TEAM_FILE_SEARCH = {"type": "file_search", "vector_store_ids": [_OTHER_TEAMS_STORE]}
_HELLO: Final = [{"role": "user", "content": "what is in the handbook?"}]


def _registry_holding_another_teams_store() -> VectorStoreRegistry:
    return VectorStoreRegistry(
        vector_stores=[{"vector_store_id": _OTHER_TEAMS_STORE, "custom_llm_provider": "openai", "team_id": "team-b"}]
    )


async def _send_through_the_proxy(
    route_type: str,
    path: str,
    body: dict[str, object],
    caller: UserAPIKeyAuth = UserAPIKeyAuth(api_key="team-a-key", team_id="team-a"),
) -> object:
    router: Final = Router(
        model_list=[
            {"model_name": "gpt-test", "litellm_params": {"model": "openai/gpt-test", "mock_response": "hi"}}
        ]
    )
    return await ProxyBaseLLMRequestProcessing(data={"model": "gpt-test", **body}).base_process_llm_request(
        request=Request(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            }
        ),
        fastapi_response=Response(),
        user_api_key_dict=caller,
        route_type=route_type,
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        general_settings={},
        proxy_config=ProxyConfig(),
        llm_router=router,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_type", "path", "body"),
    [
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            {"messages": _HELLO, "vector_store_ids": [_OTHER_TEAMS_STORE]},
            id="chat-vector-store-ids",
        ),
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            {"messages": _HELLO, "vector_store_ids": [_OTHER_TEAMS_STORE], "stream": True},
            id="chat-streaming",
        ),
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            {"messages": _HELLO, "tools": [_OTHER_TEAM_FILE_SEARCH]},
            id="chat-file-search-tool",
        ),
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            {
                "messages": _HELLO,
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "lookup", "parameters": {"type": "object"}},
                        "vector_store_ids": [_OTHER_TEAMS_STORE],
                    }
                ],
            },
            id="chat-function-tool-carrying-a-store",
        ),
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            {"messages": _HELLO, "tools": [{"type": "function", "vector_store_ids": _OTHER_TEAMS_STORE}]},
            id="chat-tool-carrying-a-store-id-string",
        ),
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            {"messages": _HELLO, "tools": [{"type": "file_search", "vector_store_ids": _OTHER_TEAMS_STORE}]},
            id="chat-file-search-tool-with-a-store-id-string",
        ),
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            {"messages": _HELLO, "fallbacks": [{"model": "gpt-test", "vector_store_ids": [_OTHER_TEAMS_STORE]}]},
            id="chat-fallback-target",
        ),
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            {"messages": _HELLO, "context_window_fallbacks": [{"gpt-test": [{"vector_store_ids": [_OTHER_TEAMS_STORE]}]}]},
            id="chat-fallback-target-with-no-model-under-a-group",
        ),
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            {
                "messages": _HELLO,
                "fallbacks": [
                    "gpt-test",
                    {"gpt-test": [{"model": "gpt-test", "vector_store_ids": [_OTHER_TEAMS_STORE]}], "model": "gpt-test"},
                ],
            },
            id="chat-fallback-dict-with-a-model-and-a-group",
        ),
        pytest.param(
            "acompletion",
            "/v1/chat/completions",
            {
                "messages": _HELLO,
                "router_settings_override": {
                    "context_window_fallbacks": [{"model": "gpt-test", "tools": [_OTHER_TEAM_FILE_SEARCH]}]
                },
            },
            id="chat-router-settings-override-fallback-target",
        ),
        pytest.param(
            "atext_completion",
            "/v1/completions",
            {"prompt": "what is in the handbook?", "vector_store_ids": [_OTHER_TEAMS_STORE]},
            id="text-completion",
        ),
        pytest.param(
            "anthropic_messages",
            "/v1/messages",
            {"messages": _HELLO, "max_tokens": 16, "vector_store_ids": [_OTHER_TEAMS_STORE]},
            id="anthropic-messages",
        ),
        pytest.param(
            "aresponses",
            "/v1/responses",
            {"input": "what is in the handbook?", "vector_store_ids": [_OTHER_TEAMS_STORE]},
            id="responses-vector-store-ids",
        ),
    ],
)
async def test_a_request_naming_another_teams_registered_vector_store_is_refused_on_every_route_of_the_pre_call_step(
    route_type: str, path: str, body: dict[str, object]
):
    with (
        patch.object(litellm, "vector_store_registry", _registry_holding_another_teams_store()),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _send_through_the_proxy(route_type, path, body)

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "request_body"),
    [
        pytest.param(
            UserAPIKeyAuth(team_id="team-b"), {"vector_store_ids": [_OTHER_TEAMS_STORE]}, id="the-owning-team"
        ),
        pytest.param(
            UserAPIKeyAuth(team_id="team-a", user_role=LitellmUserRoles.PROXY_ADMIN),
            {"vector_store_ids": [_OTHER_TEAMS_STORE]},
            id="a-proxy-admin",
        ),
        pytest.param(
            UserAPIKeyAuth(
                team_id="team-a",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="key-grant", vector_stores=[_OTHER_TEAMS_STORE]
                ),
            ),
            {"tools": [{"type": "function", "vector_store_ids": [_OTHER_TEAMS_STORE]}]},
            id="a-key-granted-the-store",
        ),
        pytest.param(
            UserAPIKeyAuth(team_id="team-a"),
            {"vector_store_ids": ["vs_provider_native"]},
            id="a-store-the-proxy-does-not-register",
        ),
        pytest.param(UserAPIKeyAuth(team_id="team-a"), {"vector_store_ids": [""]}, id="an-empty-store-id"),
        pytest.param(
            UserAPIKeyAuth(team_id="team-a"),
            {"tools": [{"type": "file_search", "vector_store_ids": 5}]},
            id="a-store-list-of-the-wrong-type",
        ),
        pytest.param(
            UserAPIKeyAuth(team_id="team-a"),
            {"tools": [{"type": "file_search", "vector_store_ids": [7, {"id": _OTHER_TEAMS_STORE}]}]},
            id="store-entries-that-are-not-strings",
        ),
    ],
)
async def test_callers_allowed_to_read_a_vector_store_are_let_through(
    caller: UserAPIKeyAuth, request_body: dict[str, object]
):
    from litellm.proxy.common_request_processing import _authorize_requested_vector_stores

    with patch.object(litellm, "vector_store_registry", _registry_holding_another_teams_store()):
        assert await _authorize_requested_vector_stores(data=request_body, user_api_key_dict=caller) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_body",
    [
        {"tools": [_OTHER_TEAM_FILE_SEARCH]},
        {"input": [{"type": "configuration_update", "tools": {"add": [{"definition": _OTHER_TEAM_FILE_SEARCH}]}}]},
        {"input": [{"type": "configuration_update", "tools": {"replace": [{"definition": _OTHER_TEAM_FILE_SEARCH}]}}]},
    ],
    ids=["top-level-tools", "configuration-update-add", "configuration-update-replace"],
)
async def test_responses_file_search_denies_other_team_vector_store(request_body):
    from litellm.proxy.common_request_processing import _authorize_requested_vector_stores

    mock_registry = MagicMock()
    mock_registry.get_litellm_managed_vector_store_from_registry.return_value = {
        "vector_store_id": "vs_other_team",
        "custom_llm_provider": "openai",
        "team_id": "team-b",
    }

    with patch.object(litellm, "vector_store_registry", mock_registry):
        with pytest.raises(HTTPException) as exc_info:
            await _authorize_requested_vector_stores(
                data=request_body,
                user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            )

    assert exc_info.value.status_code == 403


def _configuration_update_adding(vector_store_ids: list[str]) -> dict[str, object]:
    file_search = {"type": "file_search", "vector_store_ids": vector_store_ids}
    return {"input": [{"type": "configuration_update", "tools": {"add": [{"definition": file_search}]}}]}


@pytest.mark.asyncio
async def test_a_hundred_configuration_update_vector_store_ids_are_authorized_in_one_store_round_trip():
    from litellm.proxy.common_request_processing import _authorize_requested_vector_stores

    vector_store_ids = [f"vs_native_{index:03d}" for index in range(100)]
    other_teams_store = LiteLLM_ManagedVectorStoresTable(
        vector_store_id=vector_store_ids[-1],
        custom_llm_provider="openai",
        vector_store_name=None,
        vector_store_description=None,
        vector_store_metadata=None,
        created_at=None,
        updated_at=None,
        litellm_credential_name=None,
        litellm_params={},
        team_id="team-b",
        user_id=None,
    )
    round_trips: list[list[str]] = []

    async def read_stores(*, uuids: list[str], **_: object) -> list[LiteLLM_ManagedVectorStoresTable]:
        round_trips.append(list(uuids))
        return [other_teams_store]

    with (
        patch.object(litellm, "vector_store_registry", None),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids", read_stores),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _authorize_requested_vector_stores(
            data=_configuration_update_adding(vector_store_ids),
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
        )

    assert (exc_info.value.status_code, round_trips) == (403, [vector_store_ids])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_body",
    [
        {"tools": [{"type": "file_search", "vector_store_ids": ["vs_\x00abc"]}]},
        _configuration_update_adding(["vs_\x00abc"]),
        {"vector_store_ids": ["vs_\x00abc"]},
        {"tools": [{"type": "function", "vector_store_ids": "vs_\x00abc"}]},
        {"fallbacks": [{"model": "gpt-test", "vector_store_ids": ["vs_\x00abc"]}]},
    ],
    ids=["file-search-tool", "configuration-update-add", "top-level", "other-tool-string", "fallback-target"],
)
async def test_a_nul_byte_vector_store_id_is_a_400_and_never_reaches_the_store_lookup(request_body):
    from litellm.proxy.common_request_processing import _authorize_requested_vector_stores

    lookup = AsyncMock(return_value=[])

    with (
        patch.object(litellm, "vector_store_registry", None),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids", lookup),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await _authorize_requested_vector_stores(
                data=request_body,
                user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            )

    assert (exc_info.value.status_code, exc_info.value.detail, lookup.await_count) == (
        400,
        "a vector store id must not contain a NUL character",
        0,
    )


def _store_lookup_down() -> AsyncMock:
    return AsyncMock(side_effect=ConnectionError("database refused the connection"))


@pytest.mark.asyncio
@pytest.mark.parametrize("vector_store_id", ["vs_native", "vs_\x00abc"], ids=["plain-id", "id-with-a-nul-byte"])
async def test_a_proxy_admin_naming_a_store_needs_no_store_lookup(vector_store_id: str):
    from litellm.proxy.common_request_processing import _authorize_requested_vector_stores

    lookup = _store_lookup_down()
    with (
        patch.object(litellm, "vector_store_registry", None),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids", lookup),
    ):
        admin: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
        assert await _authorize_requested_vector_stores({"vector_store_ids": [vector_store_id]}, admin) is None

    assert lookup.await_count == 0


@pytest.mark.asyncio
async def test_a_team_key_naming_a_store_is_refused_when_the_store_lookup_fails():
    from litellm.proxy.common_request_processing import _authorize_requested_vector_stores

    with (
        patch.object(litellm, "vector_store_registry", None),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids", _store_lookup_down()),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _authorize_requested_vector_stores({"vector_store_ids": ["vs_native"]}, UserAPIKeyAuth(team_id="team-a"))

    assert exc_info.value.status_code == 500


@pytest.mark.asyncio
async def test_a_chat_naming_another_teams_store_that_only_the_database_holds_is_refused():
    other_teams_row = LiteLLM_ManagedVectorStoresTable(
        vector_store_id=_OTHER_TEAMS_STORE,
        custom_llm_provider="openai",
        vector_store_name=None,
        vector_store_description=None,
        vector_store_metadata=None,
        created_at=None,
        updated_at=None,
        litellm_credential_name=None,
        litellm_params={},
        team_id="team-b",
        user_id=None,
    )
    with (
        patch.object(litellm, "vector_store_registry", VectorStoreRegistry(vector_stores=[])),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch(
            "litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids",
            AsyncMock(return_value=[other_teams_row]),
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _send_through_the_proxy(
            "acompletion", "/v1/chat/completions", {"messages": _HELLO, "vector_store_ids": [_OTHER_TEAMS_STORE]}
        )

    assert exc_info.value.status_code == 403


class _ProxyLoggingRateLimiting(ProxyLogging):
    def __init__(self, limited_model: str) -> None:
        super().__init__(user_api_key_cache=UserApiKeyCache())
        self._limited_model: Final = limited_model

    async def pre_call_hook(self, user_api_key_dict, data, call_type, **kwargs):
        from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError

        if data.get("model") == self._limited_model:
            raise ProxyRateLimitError(detail="rpm limit exceeded", headers={"retry-after": "30"})
        return data


_FALLBACK_NAMING_ANOTHER_TEAMS_STORE: Final = [
    {"gpt-limited": [{"model": "gpt-fallback", "vector_store_ids": [_OTHER_TEAMS_STORE]}]}
]


def _router_with_a_limited_and_a_fallback_model(fallbacks: list[dict[str, object]] | None = None) -> Router:
    return Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/gpt-test", "mock_response": "hi"}}
            for name in ("gpt-limited", "gpt-fallback")
        ],
        fallbacks=fallbacks or [],
    )


async def _walk_past_a_rate_limit(
    router: Router, caller: UserAPIKeyAuth, route_type: str, path: str, body: dict[str, object]
) -> dict:
    served, _ = await ProxyBaseLLMRequestProcessing(data={"model": "gpt-limited", **body})._pre_call_with_fallbacks(
        request=Request(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            }
        ),
        general_settings={},
        proxy_logging_obj=_ProxyLoggingRateLimiting(limited_model="gpt-limited"),
        user_api_key_dict=caller,
        version=None,
        proxy_config=ProxyConfig(),
        user_model=None,
        user_temperature=None,
        user_request_timeout=None,
        user_max_tokens=None,
        user_api_base=None,
        model="gpt-limited",
        route_type=route_type,
        llm_router=router,
    )
    return served


def _team_a_key_whose_saved_fallback_names_another_teams_store() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="team-a-key", team_id="team-a", router_settings={"fallbacks": _FALLBACK_NAMING_ANOTHER_TEAMS_STORE}
    )


@pytest.mark.asyncio
async def test_a_key_whose_saved_fallback_names_another_teams_store_still_reaches_its_primary():
    with patch.object(litellm, "vector_store_registry", _registry_holding_another_teams_store()):
        response = await ProxyBaseLLMRequestProcessing(
            data={"model": "gpt-limited", "messages": _HELLO}
        ).base_process_llm_request(
            request=Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/v1/chat/completions",
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                }
            ),
            fastapi_response=Response(),
            user_api_key_dict=_team_a_key_whose_saved_fallback_names_another_teams_store(),
            route_type="acompletion",
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            general_settings={},
            proxy_config=ProxyConfig(),
            llm_router=_router_with_a_limited_and_a_fallback_model(),
        )

    assert response.choices[0].message.content == "hi"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_type", "path", "body"),
    [
        pytest.param("acompletion", "/v1/chat/completions", {"messages": _HELLO}, id="chat"),
        pytest.param("aresponses", "/v1/responses", {"input": "what is in the handbook?"}, id="responses"),
    ],
)
async def test_a_rate_limited_request_is_refused_a_saved_fallback_that_names_another_teams_store(
    route_type: str, path: str, body: dict[str, object]
):
    with (
        patch.object(litellm, "vector_store_registry", _registry_holding_another_teams_store()),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _walk_past_a_rate_limit(
            _router_with_a_limited_and_a_fallback_model(),
            _team_a_key_whose_saved_fallback_names_another_teams_store(),
            route_type,
            path,
            body,
        )

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_a_rate_limited_chat_is_served_by_a_proxy_wide_fallback_that_names_another_teams_store():
    with patch.object(litellm, "vector_store_registry", _registry_holding_another_teams_store()):
        served = await _walk_past_a_rate_limit(
            _router_with_a_limited_and_a_fallback_model(_FALLBACK_NAMING_ANOTHER_TEAMS_STORE),
            UserAPIKeyAuth(api_key="team-a-key", team_id="team-a"),
            "acompletion",
            "/v1/chat/completions",
            {"messages": _HELLO},
        )

    assert (served["model"], served["vector_store_ids"]) == ("gpt-fallback", [_OTHER_TEAMS_STORE])


@pytest.mark.asyncio
async def test_vertex_discovery_denies_other_team_vector_store_credentials():
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _base_vertex_proxy_route,
    )

    request = _mock_request()
    request.method = "GET"
    vector_store_credentials = {
        "vector_store_id": "vs_other_team",
        "custom_llm_provider": "vertex_ai",
        "team_id": "team-b",
    }

    with pytest.raises(HTTPException) as exc_info:
        await _base_vertex_proxy_route(
            endpoint="projects/p/locations/us-central1/dataStores/vs_other_team",
            request=request,
            fastapi_response=Response(),
            get_vertex_pass_through_handler=MagicMock(),
            general_settings={},
            user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            router_credentials=vector_store_credentials,
        )

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_get_managed_vector_store_uses_shared_cache_helper_for_db_fallback():
    from litellm.proxy.vector_store_endpoints.utils import (
        get_litellm_managed_vector_store,
    )

    mock_registry = MagicMock()
    mock_registry.get_litellm_managed_vector_store_from_registry.return_value = None
    cache_helper = AsyncMock(
        return_value=[
            LiteLLM_ManagedVectorStoresTable(
                vector_store_id="vs_cached",
                custom_llm_provider="openai",
                vector_store_name=None,
                vector_store_description=None,
                vector_store_metadata=None,
                created_at=None,
                updated_at=None,
                litellm_credential_name=None,
                litellm_params={"api_base": "https://example.com"},
                team_id="team-a",
                user_id=None,
            )
        ]
    )

    with (
        patch.object(litellm, "vector_store_registry", mock_registry),
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", MagicMock()),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", MagicMock()),
        patch(
            "litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids",
            new=cache_helper,
        ),
    ):
        vector_store = await get_litellm_managed_vector_store(vector_store_id="vs_cached")

    assert vector_store is not None
    assert vector_store["vector_store_id"] == "vs_cached"
    assert vector_store["team_id"] == "team-a"
    cache_helper.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_managed_vector_store_fails_closed_on_lookup_error():
    from litellm.proxy.vector_store_endpoints.utils import (
        get_litellm_managed_vector_store,
    )

    mock_registry = MagicMock()
    mock_registry.get_litellm_managed_vector_store_from_registry.side_effect = RuntimeError("registry unavailable")

    with patch.object(litellm, "vector_store_registry", mock_registry):
        with pytest.raises(HTTPException) as exc_info:
            await get_litellm_managed_vector_store(vector_store_id="vs_registry_only")

    assert exc_info.value.status_code == 500


@pytest.mark.asyncio
async def test_vertex_discovery_allows_unregistered_provider_native_datastore_id():
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        vertex_discovery_proxy_route,
    )

    request = _mock_request()
    request.method = "GET"

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_litellm_managed_vector_store",
            new=AsyncMock(return_value=None),
        ) as mock_lookup,
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._base_vertex_proxy_route",
            new=AsyncMock(return_value={"ok": True}),
        ) as mock_base_route,
    ):
        response = await vertex_discovery_proxy_route(
            endpoint="projects/p/locations/us-central1/dataStores/vs_unknown",
            request=request,
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(),
        )

    assert response == {"ok": True}
    mock_lookup.assert_awaited_once_with(vector_store_id="vs_unknown")
    assert mock_base_route.call_args.kwargs["router_credentials"] is None


@pytest.mark.asyncio
async def test_milvus_passthrough_denies_other_team_vector_store_index():
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        milvus_proxy_route,
    )

    request = _mock_request()
    request.url.path = "/milvus/v2/vectordb/entities/search"

    index_object = MagicMock()
    index_object.litellm_params.vector_store_name = "tenant-b-store"
    index_object.litellm_params.vector_store_index = "tenant_b_collection"

    mock_index_registry = MagicMock()
    mock_index_registry.is_vector_store_index.return_value = True
    mock_index_registry.get_vector_store_index_by_name.return_value = index_object

    mock_vector_registry = MagicMock()
    mock_vector_registry.get_litellm_managed_vector_store_from_registry_by_name.return_value = {
        "vector_store_id": "vs_other_team",
        "custom_llm_provider": "milvus",
        "team_id": "team-b",
        "litellm_params": {"api_base": "https://milvus.example.com"},
    }

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=MagicMock(),
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
            new=AsyncMock(return_value={"collectionName": "managed_index"}),
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_allowed_to_call_vector_store_endpoint",
            return_value=True,
        ),
        patch.object(litellm, "vector_store_index_registry", mock_index_registry),
        patch.object(litellm, "vector_store_registry", mock_vector_registry),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await milvus_proxy_route(
                endpoint="v2/vectordb/entities/search",
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            )

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_azure_passthrough_denies_other_team_vector_store_index():
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        azure_proxy_route,
    )

    request = _mock_request()
    request.url.path = "/azure/indexes/managed_index/docs/search"

    index_object = MagicMock()
    index_object.litellm_params.vector_store_name = "tenant-b-store"

    mock_index_registry = MagicMock()
    mock_index_registry.is_vector_store_index.side_effect = lambda vector_store_index_name: (
        vector_store_index_name == "managed_index"
    )
    mock_index_registry.get_vector_store_index_by_name.return_value = index_object

    mock_vector_registry = MagicMock()
    mock_vector_registry.get_litellm_managed_vector_store_from_registry_by_name.return_value = {
        "vector_store_id": "vs_other_team",
        "custom_llm_provider": "azure_ai",
        "team_id": "team-b",
        "litellm_params": {"api_base": "https://azure.example.com"},
    }

    with (
        patch("litellm.proxy.proxy_server.llm_router", MagicMock()),
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_passthrough_request_using_router_model",
            return_value=False,
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.ProviderConfigManager.get_provider_vector_stores_config",
            return_value=MagicMock(),
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.is_allowed_to_call_vector_store_endpoint",
            return_value=True,
        ),
        patch.object(litellm, "vector_store_index_registry", mock_index_registry),
        patch.object(litellm, "vector_store_registry", mock_vector_registry),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await azure_proxy_route(
                endpoint="indexes/managed_index/docs/search",
                request=request,
                fastapi_response=Response(),
                user_api_key_dict=UserAPIKeyAuth(team_id="team-a"),
            )

    assert exc_info.value.status_code == 403
