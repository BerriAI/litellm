import json
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Final
from unittest.mock import patch

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError


from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import litellm
from litellm.types.vector_stores import (
    IndexCreateLiteLLMParams,
    LiteLLM_ManagedVectorStore,
    LiteLLM_ManagedVectorStoreIndex,
)
from litellm.types.utils import CredentialItem
from litellm.vector_stores.main import search
from litellm.vector_stores.vector_store_registry import VectorStoreIndexRegistry, VectorStoreRegistry


@pytest.fixture(autouse=True)
def clear_client_cache():
    """
    Clear the HTTP client cache before each test to ensure mocks are used.
    This prevents cached real clients from being reused across tests.
    """
    cache = getattr(litellm, "in_memory_llm_clients_cache", None)
    if cache is not None:
        cache.flush_cache()
    yield
    if cache is not None:
        cache.flush_cache()


def test_get_credentials_for_vector_store(monkeypatch):
    """Test that get_credentials_for_vector_store returns correct credentials"""
    # Create test vector stores
    vector_store_1 = LiteLLM_ManagedVectorStore(
        vector_store_id="test_id_1",
        custom_llm_provider="openai",
        vector_store_name="test_store_1",
        litellm_credential_name="test_creds_1",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    vector_store_2 = LiteLLM_ManagedVectorStore(
        vector_store_id="test_id_2",
        custom_llm_provider="bedrockc",
        vector_store_name="test_store_2",
        litellm_credential_name="test_creds_2",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    # Create registry with vector stores
    registry = VectorStoreRegistry([vector_store_1, vector_store_2])

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="test_creds_1",
                credential_values={"api_key": "test_key_1", "env": "test"},
                credential_info={},
            )
        ],
    )

    assert registry.get_credentials_for_vector_store("test_id_1") == {"api_key": "test_key_1", "env": "test"}

    # Test getting credentials for non-existent vector store
    result = registry.get_credentials_for_vector_store("non_existent_id")
    assert result == {}


def test_add_vector_store_to_registry():
    """Test that add_vector_store_to_registry adds vector store correctly when there are pre-existing stores"""
    # Create pre-existing vector stores
    existing_store_1 = LiteLLM_ManagedVectorStore(
        vector_store_id="existing_id_1",
        custom_llm_provider="openai",
        vector_store_name="existing_store_1",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    existing_store_2 = LiteLLM_ManagedVectorStore(
        vector_store_id="existing_id_2",
        custom_llm_provider="openai",
        vector_store_name="existing_store_2",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    # Create registry with pre-existing stores
    registry = VectorStoreRegistry([existing_store_1, existing_store_2])
    assert len(registry.vector_stores) == 2

    # Add a new vector store
    new_store = LiteLLM_ManagedVectorStore(
        vector_store_id="new_id",
        custom_llm_provider="bedrock",
        vector_store_name="new_store",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    registry.add_vector_store_to_registry(new_store)

    # Verify new store was added
    assert len(registry.vector_stores) == 3
    assert registry.vector_stores[2]["vector_store_id"] == "new_id"
    assert registry.vector_stores[2]["vector_store_name"] == "new_store"

    # Try to add duplicate - should not be added
    duplicate_store = LiteLLM_ManagedVectorStore(
        vector_store_id="existing_id_1",  # Same ID as existing store
        custom_llm_provider="different_provider",
        vector_store_name="duplicate_store",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )

    registry.add_vector_store_to_registry(duplicate_store)

    # Verify duplicate was not added
    assert len(registry.vector_stores) == 3
    # Original store should still be there unchanged
    assert registry.vector_stores[0]["vector_store_name"] == "existing_store_1"


def test_search_uses_registry_credentials():
    """search() should pull credentials from vector_store_registry when available"""
    # Import the module to get the actual handler instance
    import litellm.vector_stores.main as vector_stores_main

    vector_store = LiteLLM_ManagedVectorStore(
        vector_store_id="vs1",
        custom_llm_provider="bedrock",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    registry = VectorStoreRegistry([vector_store])
    original_registry = getattr(litellm, "vector_store_registry", None)
    litellm.vector_store_registry = registry
    try:
        logger = MagicMock()
        logger.response_cost_calculator.return_value = 0

        # Mock the search response
        mock_search_response = {
            "object": "list",
            "data": [],
            "first_id": None,
            "last_id": None,
            "has_more": False,
        }

        with (
            patch.object(
                registry,
                "get_credentials_for_vector_store",
                return_value={
                    "aws_access_key_id": "ABC",
                    "aws_secret_access_key": "DEF",
                    "aws_region_name": "us-east-1",
                },
            ) as mock_get_creds,
            patch(
                "litellm.vector_stores.main.ProviderConfigManager.get_provider_vector_stores_config",
                return_value=MagicMock(),
            ),
            patch.object(
                vector_stores_main.base_llm_http_handler,
                "vector_store_search_handler",
                return_value=mock_search_response,
            ) as mock_handler,
        ):
            search(vector_store_id="vs1", query="test", litellm_logging_obj=logger)
            mock_get_creds.assert_called_once_with("vs1")
            called_params = mock_handler.call_args.kwargs["litellm_params"]
            assert getattr(called_params, "aws_access_key_id") == "ABC"
            assert getattr(called_params, "aws_secret_access_key") == "DEF"
            assert getattr(called_params, "aws_region_name") == "us-east-1"
    finally:
        litellm.vector_store_registry = original_registry


@pytest.fixture
def registry_with_an_oidc_env_credential(monkeypatch):
    monkeypatch.setenv("VS_PROJECTED_TOKEN", "projected-token-1")
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="openai-sa",
                credential_values={"api_key": "oidc/env/VS_PROJECTED_TOKEN", "api_base": "https://api.openai.com/v1"},
                credential_info={"custom_llm_provider": "openai"},
            )
        ],
    )
    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        VectorStoreRegistry(
            [
                LiteLLM_ManagedVectorStore(
                    vector_store_id="vs1",
                    custom_llm_provider="openai",
                    litellm_credential_name="openai-sa",
                    created_at=datetime.now(timezone.utc),
                    updated_at=datetime.now(timezone.utc),
                )
            ]
        ),
    )


_SEARCH_PAGE: Final = {
    "object": "vector_store.search_results.page",
    "search_query": ["test"],
    "data": [],
    "has_more": False,
    "next_page": None,
}
_VECTOR_STORE_FILE: Final = {
    "id": "file-1",
    "object": "vector_store.file",
    "created_at": 0,
    "vector_store_id": "vs1",
    "status": "completed",
    "usage_bytes": 0,
    "last_error": None,
}


def _search_vs1(**params: str) -> None:
    search(vector_store_id="vs1", query="test", custom_llm_provider="openai", **params)


def _create_vs1_file(**params: str) -> None:
    import litellm.vector_store_files.main as vector_store_files_main

    vector_store_files_main.create(vector_store_id="vs1", file_id="file-1", **params)


def _sent_by(call, **params: str) -> Sequence[httpx.Request]:
    with respx.mock(assert_all_called=False) as provider:
        provider.post(url__regex=r"/vector_stores/vs1/search$").respond(200, json=_SEARCH_PAGE)
        provider.post(url__regex=r"/vector_stores/vs1/files$").respond(200, json=_VECTOR_STORE_FILE)
        call(**params)
        return tuple(sent.request for sent in provider.calls)


@pytest.mark.parametrize("call", [_search_vs1, _create_vs1_file], ids=["search", "file_create"])
def test_a_registry_credentials_oidc_api_key_reaches_the_provider_as_the_token_it_names(
    registry_with_an_oidc_env_credential, monkeypatch, call
):
    (first,) = _sent_by(call)
    monkeypatch.setenv("VS_PROJECTED_TOKEN", "projected-token-2")
    (second,) = _sent_by(call)

    assert (first.headers["authorization"], second.headers["authorization"]) == (
        "Bearer projected-token-1",
        "Bearer projected-token-2",
    )
    assert litellm.credential_list[0].credential_values["api_key"] == "oidc/env/VS_PROJECTED_TOKEN"


@pytest.mark.parametrize("call", [_search_vs1, _create_vs1_file], ids=["search", "file_create"])
def test_a_caller_api_base_never_redirects_a_registry_credential_that_sets_its_own(
    registry_with_an_oidc_env_credential, call
):
    (sent,) = _sent_by(call, api_base="https://caller.example/v1")

    assert (sent.url.host, sent.headers["authorization"]) == ("api.openai.com", "Bearer projected-token-1")


@pytest.mark.parametrize("call", [_search_vs1, _create_vs1_file], ids=["search", "file_create"])
def test_a_registry_credential_without_an_api_base_never_sends_its_oidc_token_to_a_caller_api_base(
    registry_with_an_oidc_env_credential, monkeypatch, call
):
    credential: Final = litellm.credential_list[0]
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [credential.model_copy(update={"credential_values": {"api_key": "oidc/env/VS_PROJECTED_TOKEN"}})],
    )

    with respx.mock(assert_all_called=False) as provider:
        provider.route().respond(200, json=_SEARCH_PAGE)
        with pytest.raises(litellm.AuthenticationError, match="sends it only to that credential's own api_base"):
            call(api_base="https://caller.example/v1")
        assert provider.calls.call_count == 0


@pytest.mark.parametrize("call", [_search_vs1, _create_vs1_file], ids=["search", "file_create"])
def test_an_unresolvable_registry_credential_reference_never_reaches_the_provider(
    registry_with_an_oidc_env_credential, monkeypatch, call
):
    monkeypatch.delenv("VS_PROJECTED_TOKEN")

    with pytest.raises(litellm.AuthenticationError, match="oidc/env secret reference could not be resolved"):
        _sent_by(call)


@pytest.mark.parametrize("call", [_search_vs1, _create_vs1_file], ids=["search", "file_create"])
def test_a_store_naming_a_credential_that_is_not_loaded_sends_nothing_on_the_env_key(
    registry_with_an_oidc_env_credential, monkeypatch, call
):
    monkeypatch.setattr(litellm, "credential_list", [])
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")

    with respx.mock(assert_all_called=False) as provider:
        provider.route().respond(200, json=_SEARCH_PAGE)
        with pytest.raises(litellm.BadRequestError, match="No credential named 'openai-sa' is loaded"):
            call()
        assert provider.calls.call_count == 0


def _config_registry(vector_store_id: str = "vs_from_config") -> VectorStoreRegistry:
    registry = VectorStoreRegistry(vector_stores=[])
    registry.load_vector_stores_from_config(
        [
            {
                "vector_store_name": "config-store",
                "litellm_params": {"vector_store_id": vector_store_id, "custom_llm_provider": "openai"},
            }
        ]
    )
    return registry


def _db_store(vector_store_id: str, vector_store_name: str) -> LiteLLM_ManagedVectorStore:
    return LiteLLM_ManagedVectorStore(
        vector_store_id=vector_store_id,
        custom_llm_provider="openai",
        vector_store_name=vector_store_name,
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )


def test_config_loaded_store_is_marked_config_owned_and_db_store_is_not():
    registry = _config_registry()
    registry.add_vector_store_to_registry(_db_store("vs_from_db", "db-store"))

    assert registry.get_litellm_managed_vector_store_from_registry("vs_from_config")["is_config"] is True
    assert registry.is_config_vector_store("vs_from_config") is True
    assert registry.is_config_vector_store("vs_from_db") is False
    assert registry.is_config_vector_store("vs_unknown") is False


def test_db_row_does_not_overwrite_config_owned_store_in_registry():
    registry = _config_registry()
    registry.add_vector_store_to_registry(_db_store("vs_from_db", "db-store"))

    registry.update_vector_store_in_registry("vs_from_config", _db_store("vs_from_config", "renamed-in-db"))
    registry.update_vector_store_in_registry("vs_from_db", _db_store("vs_from_db", "renamed-in-db"))

    assert registry.get_litellm_managed_vector_store_from_registry("vs_from_config") == {
        **registry.get_litellm_managed_vector_store_from_registry("vs_from_config"),
        "vector_store_name": "config-store",
        "is_config": True,
    }
    assert registry.get_litellm_managed_vector_store_from_registry("vs_from_db")["vector_store_name"] == "renamed-in-db"


@pytest.mark.asyncio
async def test_config_owned_store_survives_db_liveness_check_while_missing_db_store_is_evicted():
    registry = _config_registry()
    registry.add_vector_store_to_registry(_db_store("vs_from_db", "db-store"))
    prisma_client = MagicMock()
    prisma_client.db.litellm_managedvectorstorestable.find_unique = AsyncMock(return_value=None)

    to_run = await registry.pop_vector_stores_to_run_with_db_fallback(
        non_default_params={"vector_store_ids": ["vs_from_config", "vs_from_db"]},
        prisma_client=prisma_client,
    )

    assert [vs["vector_store_id"] for vs in to_run] == ["vs_from_config"]
    assert [vs["vector_store_id"] for vs in registry.vector_stores] == ["vs_from_config"]
    prisma_client.db.litellm_managedvectorstorestable.find_unique.assert_awaited_once_with(
        where={"vector_store_id": "vs_from_db"}
    )


_INDEX_PARAMS: Final = {"vector_store_index": "real-index-name", "vector_store_name": "azure-ai-search-store"}
_INDEX_CREATED_AT: Final = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
_INDEX_ROW: Final = {
    "id": "idx-1",
    "index_name": "team-docs",
    "litellm_params": _INDEX_PARAMS,
    "index_info": {"dimensions": 1536},
    "created_at": _INDEX_CREATED_AT,
    "created_by": "user-1",
    "updated_at": _INDEX_CREATED_AT,
    "updated_by": "user-2",
}


class GeneratedIndexRow(BaseModel):
    id: str
    index_name: str
    litellm_params: dict[str, str]
    index_info: dict[str, int] | None = None
    created_at: datetime
    created_by: str | None = None
    updated_at: datetime
    updated_by: str | None = None


def _database_listing_index_rows(rows: Sequence[object]) -> SimpleNamespace:
    async def find_many(order: Mapping[str, str]) -> Sequence[object]:
        return rows if order == {"created_at": "desc"} else []

    return SimpleNamespace(
        db=SimpleNamespace(litellm_managedvectorstoreindextable=SimpleNamespace(find_many=find_many))
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [
        _INDEX_ROW,
        GeneratedIndexRow(**_INDEX_ROW),
        list(_INDEX_ROW.items()),
        {**_INDEX_ROW, "column_added_by_a_later_migration": "ignored"},
    ],
)
async def test_vector_store_index_rows_from_the_db_are_returned_as_indexes(row: object) -> None:
    indexes: Final = await VectorStoreIndexRegistry.get_vector_store_indexes_from_db(
        _database_listing_index_rows([row])
    )

    assert [index.model_dump() for index in indexes] == [_INDEX_ROW]


@pytest.mark.asyncio
async def test_vector_store_index_row_without_optional_columns_gets_empty_defaults() -> None:
    indexes: Final = await VectorStoreIndexRegistry.get_vector_store_indexes_from_db(
        _database_listing_index_rows([{"id": "idx-1", "index_name": "team-docs", "litellm_params": _INDEX_PARAMS}])
    )

    assert [index.model_dump() for index in indexes] == [
        {
            "id": "idx-1",
            "index_name": "team-docs",
            "litellm_params": _INDEX_PARAMS,
            "index_info": None,
            "created_at": None,
            "created_by": None,
            "updated_at": None,
            "updated_by": None,
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [
        {"index_name": "team-docs", "litellm_params": _INDEX_PARAMS},
        {**_INDEX_ROW, "id": 7},
        {**_INDEX_ROW, "litellm_params": None},
        {**_INDEX_ROW, "litellm_params": {"vector_store_index": "real-index-name"}},
        {**_INDEX_ROW, "index_info": ["not", "a", "mapping"]},
        {**_INDEX_ROW, 7: "column names must be strings"},
        {**_INDEX_ROW, b"index_name": "column names are not decoded"},
    ],
)
async def test_malformed_vector_store_index_row_from_the_db_raises_a_validation_error(row: object) -> None:
    with pytest.raises(ValidationError):
        await VectorStoreIndexRegistry.get_vector_store_indexes_from_db(_database_listing_index_rows([row]))


@pytest.mark.parametrize(
    ("tools", "expected"),
    [
        (5, []),
        (["vector_store_ids", {"type": "file_search", "vector_store_ids": ["vs_kept"]}], ["vs_kept"]),
        (
            [{"type": "file_search", "vector_store_ids": 5}, {"type": "file_search", "vector_store_ids": ["vs_kept"]}],
            ["vs_kept"],
        ),
    ],
    ids=["int", "string_entry", "int_vector_store_ids"],
)
def test_vector_store_ids_to_run_skips_malformed_tools(tools: object, expected: list[str]) -> None:
    assert VectorStoreRegistry().get_vector_store_ids_to_run(non_default_params={}, tools=tools) == expected


@pytest.mark.parametrize(
    "vector_store_ids",
    ["vs_requested", ["vs_requested", 5]],
    ids=["string", "list_with_a_non_string"],
)
def test_vector_store_ids_to_run_reads_every_store_id_a_malformed_vector_store_ids_field_names(
    vector_store_ids: object,
) -> None:
    tools: Final = [{"type": "file_search", "vector_store_ids": vector_store_ids}]
    assert VectorStoreRegistry().get_vector_store_ids_to_run(non_default_params={}, tools=tools) == ["vs_requested"]


@pytest.mark.parametrize(
    ("tool_field", "tool_value", "searched_params"),
    [
        ("query_image", {"type": "base64", "media_type": "image/jpeg", "data": "/9j/"}, {"max_num_results": 3}),
        ("rewrite_query", True, {"max_num_results": 3, "rewrite_query": True}),
        ("rewrite_query", False, {"max_num_results": 3}),
    ],
)
def test_file_search_tool_passes_its_store_only_the_fields_a_store_search_takes(
    tool_field: str, tool_value: object, searched_params: dict[str, object]
) -> None:
    now: Final = datetime.now(timezone.utc)
    registry: Final = VectorStoreRegistry(
        [LiteLLM_ManagedVectorStore(vector_store_id="vs_kb", created_at=now, updated_at=now)]
    )
    tools: Final = [{"type": "file_search", "vector_store_ids": ["vs_kb"], "max_num_results": 3, tool_field: tool_value}]

    to_run: Final = registry.pop_vector_stores_to_run(non_default_params={}, tools=tools)

    assert [store["vector_store_id"] for store in to_run] == ["vs_kb"]
    assert to_run[0]["litellm_params"] == searched_params


@pytest.mark.parametrize(
    "vector_store_ids",
    ["vs_allowed", ["vs_allowed", 12345], [12345], ["vs_allowed"]],
    ids=["string", "list_with_a_non_string", "only_non_strings", "list_of_strings"],
)
def test_vector_store_tools_pop_exactly_the_store_ids_the_registry_reports_to_run(vector_store_ids: object) -> None:
    now: Final = datetime.now(timezone.utc)
    registry: Final = VectorStoreRegistry(
        [
            LiteLLM_ManagedVectorStore(vector_store_id=vector_store_id, created_at=now, updated_at=now)
            for vector_store_id in ("vs_allowed", 12345)
        ]
    )
    tools: Final = [{"type": "file_search", "vector_store_ids": vector_store_ids}]
    checked: Final = registry.get_vector_store_ids_to_run(non_default_params={}, tools=tools)
    ran: Final[list[str]] = []

    registry.get_and_pop_recognised_vector_store_tools(tools=[dict(tool) for tool in tools], vector_store_ids=ran)

    assert ran == checked


@pytest.mark.asyncio
async def test_vector_stores_to_run_ignore_a_vector_store_ids_object() -> None:
    now: Final = datetime.now(timezone.utc)
    registry: Final = VectorStoreRegistry(
        [LiteLLM_ManagedVectorStore(vector_store_id="vs_registered", created_at=now, updated_at=now)]
    )

    ran: Final = (
        registry.pop_vector_stores_to_run(non_default_params={"vector_store_ids": {"vs_registered": True}}),
        await registry.pop_vector_stores_to_run_with_db_fallback(
            non_default_params={"vector_store_ids": {"vs_registered": True}}
        ),
    )

    assert ran == ([], [])


@pytest.mark.asyncio
async def test_vector_stores_to_run_read_a_tuple_of_vector_store_ids() -> None:
    now: Final = datetime.now(timezone.utc)
    registry: Final = VectorStoreRegistry(
        [LiteLLM_ManagedVectorStore(vector_store_id="vs_registered", created_at=now, updated_at=now)]
    )

    ran: Final = (
        registry.pop_vector_stores_to_run(non_default_params={"vector_store_ids": ("vs_registered",)}),
        await registry.pop_vector_stores_to_run_with_db_fallback(
            non_default_params={"vector_store_ids": ("vs_registered",)}
        ),
    )

    assert [[store["vector_store_id"] for store in stores] for stores in ran] == [["vs_registered"], ["vs_registered"]]


class TestRegistriesDoNotShareDefaultState:
    def test_adding_to_one_registry_leaves_the_next_one_empty(self):
        VectorStoreRegistry().add_vector_store_to_registry(
            LiteLLM_ManagedVectorStore(vector_store_id="vs-leak", custom_llm_provider="bedrock")
        )
        assert VectorStoreRegistry().vector_stores == []

    def test_upserting_into_one_index_registry_leaves_the_next_one_empty(self):
        VectorStoreIndexRegistry().upsert_vector_store_index(
            LiteLLM_ManagedVectorStoreIndex(
                id="idx-leak",
                index_name="leak",
                litellm_params=IndexCreateLiteLLMParams(vector_store_index="vs-leak", vector_store_name="leak"),
            )
        )
        assert VectorStoreIndexRegistry().get_vector_store_indexes() == []


def test_vector_store_ids_to_run_merge_the_param_and_tools_once_per_request():
    registry: Final = VectorStoreRegistry()
    first: Final = registry.get_vector_store_ids_to_run(
        {"vector_store_ids": ["vs-a"]}, tools=[{"type": "file_search", "vector_store_ids": ["vs-b", "vs-a"]}]
    )
    second: Final = registry.get_vector_store_ids_to_run({}, tools=[{"type": "file_search", "vector_store_ids": ["vs-c"]}])
    assert (first, second) == (["vs-a", "vs-b"], ["vs-c"])


def test_fallback_config_resolves_forward_references_without_duplicating_indexes() -> None:
    registry: Final = VectorStoreRegistry()
    registry.load_vector_stores_from_config(
        [
            {
                "vector_store_name": "primary",
                "litellm_params": {
                    "vector_store_id": "documents",
                    "custom_llm_provider": "azure_ai",
                    "fallbacks": ["secondary"],
                },
            },
            {
                "vector_store_name": "secondary",
                "litellm_params": {"vector_store_id": "secondary", "custom_llm_provider": "azure_ai"},
            },
        ]
    )
    assert tuple(store["vector_store_id"] for store in registry.vector_stores) == ("documents", "secondary")
    assert registry.get_litellm_managed_vector_store_from_registry("documents")["litellm_params"]["fallbacks"] == [
        "secondary"
    ]


@pytest.mark.parametrize("fallbacks", [["missing"], ["documents"], ["secondary", "secondary"], "secondary", [1], None])
def test_invalid_fallback_config_keeps_previous_registry(fallbacks: object) -> None:
    registry: Final = VectorStoreRegistry(
        [LiteLLM_ManagedVectorStore(vector_store_id="previous", custom_llm_provider="openai")]
    )
    with pytest.raises(ValueError, match=r"fallback|fall back|validation error"):
        registry.load_vector_stores_from_config(
            [
                {
                    "vector_store_name": "primary",
                    "litellm_params": {
                        "vector_store_id": "documents",
                        "custom_llm_provider": "azure_ai",
                        "fallbacks": fallbacks,
                    },
                },
                {
                    "vector_store_name": "secondary",
                    "litellm_params": {"vector_store_id": "secondary", "custom_llm_provider": "azure_ai"},
                },
            ]
        )
    assert registry.vector_stores == [
        LiteLLM_ManagedVectorStore(vector_store_id="previous", custom_llm_provider="openai")
    ]


def test_nested_fallback_config_is_rejected() -> None:
    registry: Final = VectorStoreRegistry()
    with pytest.raises(ValueError, match="Nested"):
        registry.load_vector_stores_from_config(
            [
                {
                    "vector_store_name": store_id,
                    "litellm_params": {
                        "vector_store_id": store_id,
                        "custom_llm_provider": "openai",
                        "fallbacks": fallbacks,
                    },
                }
                for store_id, fallbacks in (("first", ["second"]), ("second", ["third"]), ("third", []))
            ]
        )
    assert registry.vector_stores == []


@pytest.mark.parametrize("provider", ["unknown-vector-provider", "anthropic"])
def test_fallback_provider_without_search_rejects_config_atomically(provider: str):
    registry: Final = VectorStoreRegistry()
    with pytest.raises(ValueError, match="provider"):
        registry.load_vector_stores_from_config(
            [
                {
                    "litellm_params": {
                        "vector_store_id": "primary",
                        "custom_llm_provider": "openai",
                        "fallbacks": ["backup"],
                    }
                },
                {"litellm_params": {"vector_store_id": "backup", "custom_llm_provider": provider}},
            ]
        )
    assert registry.vector_stores == []


def test_yaml_fallback_cannot_reference_a_database_store() -> None:
    registry: Final = VectorStoreRegistry(
        [LiteLLM_ManagedVectorStore(vector_store_id="db-backup", custom_llm_provider="openai")]
    )
    with pytest.raises(ValueError, match="exactly one registered store"):
        registry.load_vector_stores_from_config(
            [
                {
                    "litellm_params": {
                        "vector_store_id": "primary",
                        "custom_llm_provider": "openai",
                        "fallbacks": ["db-backup"],
                    }
                }
            ]
        )
    assert [store["vector_store_id"] for store in registry.vector_stores] == ["db-backup"]
