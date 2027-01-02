from types import MappingProxyType
from typing import Final
from unittest.mock import Mock

import httpx2 as httpx
import pytest

import litellm
from litellm.llms.azure.vector_stores.transformation import AzureOpenAIVectorStoreConfig
from litellm.llms.base_llm.vector_store.transformation import BaseVectorStoreConfig
from litellm.vector_stores.main import adelete, aretrieve


def test_transform_search_vector_store_request_preserves_azure_query_string():
    config = AzureOpenAIVectorStoreConfig()
    api_base = config.get_complete_url(
        api_base="https://x.openai.azure.com",
        litellm_params={"api_version": "2024-10-21"},
    )

    url, _ = config.transform_search_vector_store_request(
        vector_store_id="vs_1",
        query="hello",
        vector_store_search_optional_params={},
        api_base=api_base,
        litellm_logging_obj=None,
        litellm_params={"api_version": "2024-10-21"},
    )

    assert url == "https://x.openai.azure.com/openai/vector_stores/vs_1/search?api-version=2024-10-21"


def test_get_vector_store_url_puts_id_before_api_version_query():
    config = AzureOpenAIVectorStoreConfig()
    api_base = config.get_complete_url(
        api_base="https://x.openai.azure.com",
        litellm_params={"api_version": "2025-04-01-preview"},
    )

    url = config.get_vector_store_url(api_base, "vs_abc")

    assert url == "https://x.openai.azure.com/openai/vector_stores/vs_abc?api-version=2025-04-01-preview"


def test_get_vector_store_url_without_query_is_plain_path():
    url = AzureOpenAIVectorStoreConfig().get_vector_store_url(
        "https://x.openai.azure.com/openai/vector_stores", "vs_abc"
    )

    assert url == "https://x.openai.azure.com/openai/vector_stores/vs_abc"


def test_base_get_vector_store_url_appends_id_for_providers_without_query_string():
    url = BaseVectorStoreConfig.get_vector_store_url(Mock(), "https://api.example.test/v1/vector_stores", "vs_abc")

    assert url == "https://api.example.test/v1/vector_stores/vs_abc"


_PROJECT_V1: Final = "https://r.services.ai.azure.com/api/projects/p/openai/v1"


@pytest.mark.parametrize(
    ("api_base", "api_version", "expected_url"),
    [
        pytest.param(_PROJECT_V1, "2025-04-01-preview", f"{_PROJECT_V1}/vector_stores", id="project-v1-dated"),
        pytest.param(f"{_PROJECT_V1}/", None, f"{_PROJECT_V1}/vector_stores", id="project-v1-trailing-slash"),
        pytest.param(
            f"{_PROJECT_V1}?tenant=example&api-version=preview",
            "preview",
            f"{_PROJECT_V1}/vector_stores?tenant=example",
            id="project-v1-query-kept-api-version-dropped",
        ),
        pytest.param(
            "https://apim.example.com/my-foundry",
            "none",
            "https://apim.example.com/my-foundry/openai/v1/vector_stores",
            id="gateway-opt-out",
        ),
        pytest.param(
            "https://apim.example.com/my-foundry/openai",
            "None",
            "https://apim.example.com/my-foundry/openai/v1/vector_stores",
            id="gateway-openai-opt-out",
        ),
        pytest.param(
            "https://r.openai.azure.com/openai/v1",
            "preview",
            "https://r.openai.azure.com/openai/v1/vector_stores?api-version=preview",
            id="resource-v1-preview",
        ),
        pytest.param(
            "https://r.openai.azure.com/openai/v1",
            None,
            "https://r.openai.azure.com/openai/v1/vector_stores",
            id="resource-v1-default",
        ),
        pytest.param(
            "https://r.openai.azure.com",
            "2025-04-01-preview",
            "https://r.openai.azure.com/openai/vector_stores?api-version=2025-04-01-preview",
            id="resource-root-dated",
        ),
        pytest.param(
            "https://r.services.ai.azure.com/api/projects/p",
            "v1",
            f"{_PROJECT_V1}/vector_stores",
            id="project-root-v1",
        ),
        pytest.param(
            "https://r.services.ai.azure.com/api/projects/p",
            "preview",
            f"{_PROJECT_V1}/vector_stores",
            id="project-root-preview",
        ),
        pytest.param(
            "https://r.openai.azure.com/openai/v1",
            "2025-04-01-preview",
            "https://r.openai.azure.com/openai/v1/vector_stores",
            id="resource-v1-dated-dropped",
        ),
        pytest.param(
            "https://r.openai.azure.com",
            "latest",
            "https://r.openai.azure.com/openai/v1/vector_stores?api-version=latest",
            id="resource-root-latest",
        ),
    ],
)
def test_vector_store_url_uses_the_v1_route_on_v1_bases_and_drops_api_version_where_azure_rejects_it(
    api_base: str, api_version: str | None, expected_url: str
) -> None:
    url: Final = AzureOpenAIVectorStoreConfig().get_complete_url(
        api_base=api_base, litellm_params={"api_version": api_version}
    )

    assert httpx.URL(url) == httpx.URL(expected_url)


_VECTOR_STORE_JSON: Final = MappingProxyType(
    {
        "id": "vs_abc",
        "object": "vector_store",
        "created_at": 1,
        "name": "notes",
        "usage_bytes": 0,
        "file_counts": {"in_progress": 0, "completed": 0, "failed": 0, "cancelled": 0, "total": 0},
        "status": "completed",
        "expires_after": None,
        "expires_at": None,
        "last_active_at": 1,
        "metadata": {},
    }
)


def _vector_store_reply(request: httpx.Request) -> httpx.Response:
    if request.method == "DELETE":
        return httpx.Response(200, json={"id": "vs_abc", "object": "vector_store.deleted", "deleted": True})
    return httpx.Response(200, json=dict(_VECTOR_STORE_JSON))


@pytest.mark.parametrize(
    ("api_base", "api_version", "stores_url"),
    [
        pytest.param(_PROJECT_V1, "2025-04-01-preview", f"{_PROJECT_V1}/vector_stores", id="project-v1-dated"),
        pytest.param(
            "https://apim.example.com/my-foundry/openai/v1",
            "none",
            "https://apim.example.com/my-foundry/openai/v1/vector_stores",
            id="gateway-opt-out",
        ),
    ],
)
async def test_vector_store_calls_on_a_project_v1_base_reach_the_v1_route_with_no_api_version(
    respx_mock, monkeypatch, api_base: str, api_version: str, stores_url: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.route().mock(side_effect=_vector_store_reply)
    call: Final = MappingProxyType(
        {"custom_llm_provider": "azure", "api_base": api_base, "api_key": "store-key", "api_version": api_version}
    )

    created: Final = await litellm.vector_stores.acreate(name="notes", **call)
    retrieved: Final = await aretrieve(vector_store_id="vs_abc", **call)
    await adelete(vector_store_id="vs_abc", **call)

    stores: Final = httpx.URL(stores_url)
    store: Final = stores.copy_with(path=f"{stores.path}/vs_abc")
    assert [(sent.request.method, sent.request.url) for sent in route.calls] == [
        ("POST", stores),
        ("GET", store),
        ("DELETE", store),
    ]
    assert (created["id"], retrieved["status"]) == ("vs_abc", "completed")
