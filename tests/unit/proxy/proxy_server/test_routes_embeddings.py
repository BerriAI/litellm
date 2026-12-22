"""Behavior pins for ``proxy_server.py`` embeddings routes.

Pins (PR2):
    - POST /v1/embeddings
    - POST /embeddings
    - POST /engines/{model:path}/embeddings
    - POST /openai/deployments/{model:path}/embeddings
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from litellm import Router
from litellm.proxy import common_request_processing, proxy_server
from litellm.proxy._types import UserAPIKeyAuth

from .conftest import normalize  # type: ignore[import-not-found]

HAPPY_RESPONSE = {
    "object": "list",
    "model": "text-embedding-ada-002",
    "data": [{"embedding": [0.0, 0.1, 0.2], "index": 0, "object": "embedding"}],
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}


@pytest.fixture
def patched_embedding(monkeypatch):
    router = MagicMock()
    router.model_names = ["text-embedding-ada-002"]
    router.get_deployment_by_model_group_name = MagicMock(return_value=None)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock()))

    async def _fake_process(self, *args, **kwargs):
        return dict(HAPPY_RESPONSE)

    monkeypatch.setattr(
        common_request_processing.ProxyBaseLLMRequestProcessing,
        "base_process_llm_request",
        _fake_process,
    )
    yield


@pytest.fixture
def embedding_pipeline_raises(monkeypatch):
    router = MagicMock()
    router.model_names = []
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock()))

    from litellm.proxy._types import ProxyException

    async def _raise(self, *args, **kwargs):
        raise ValueError("boom")

    async def _handler(self, *, e, user_api_key_dict, proxy_logging_obj, version=None):
        return ProxyException(message="boom", type="bad_request_error", param="model", code=400)

    monkeypatch.setattr(
        common_request_processing.ProxyBaseLLMRequestProcessing,
        "base_process_llm_request",
        _raise,
    )
    monkeypatch.setattr(
        common_request_processing.ProxyBaseLLMRequestProcessing,
        "handle_llm_api_exception",
        _handler,
    )
    yield


_EMBED_PATHS = [
    "/v1/embeddings",
    "/embeddings",
    "/engines/text-embedding-ada-002/embeddings",
    "/openai/deployments/text-embedding-ada-002/embeddings",
]


@pytest.mark.parametrize("path", _EMBED_PATHS)
def test_embeddings_happy_path(client, auth_as, patched_embedding, path):
    """Pins all four ``POST .../embeddings`` aliases (happy path).

    Covers ``POST /v1/embeddings``, ``POST /embeddings``,
    ``POST /engines/{model:path}/embeddings``, and
    ``POST /openai/deployments/{model:path}/embeddings``.
    """
    payload = {"model": "text-embedding-ada-002", "input": "hello"}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "object": "list",
        "model": "text-embedding-ada-002",
        "data": [{"embedding": [0.0, 0.1, 0.2], "index": 0, "object": "embedding"}],
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }


@pytest.mark.parametrize("path", _EMBED_PATHS)
def test_embeddings_pipeline_error(client, auth_as, embedding_pipeline_raises, path):
    """Pins all four ``POST .../embeddings`` aliases (error path).

    Covers ``POST /v1/embeddings``, ``POST /embeddings``,
    ``POST /engines/{model:path}/embeddings``, and
    ``POST /openai/deployments/{model:path}/embeddings``.
    """
    payload = {"model": "text-embedding-ada-002", "input": "boom"}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 400
    assert response.content  # non-empty error body


INVALID_METADATA: Final = ("not json", "[1, 2]", "null", 42, [1], '{"tags": ["\\ud800"]}')


@pytest.fixture
def tag_routed_embedding(monkeypatch: pytest.MonkeyPatch) -> None:
    deployments: Final = [
        {
            "model_name": "text-embedding-3-small",
            "litellm_params": {"model": "openai/text-embedding-3-small", "mock_response": [0.1], "tags": [tag]},
            "model_info": {"id": tag},
        }
        for tag in ("caller-tag", "default")
    ]
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=deployments, enable_tag_filtering=True))


@pytest.mark.usefixtures("tag_routed_embedding")
def test_a_json_string_metadata_routes_an_embedding_by_its_tags(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[UserAPIKeyAuth]]
) -> None:
    with auth_as():
        response: Final = client.post(
            "/embeddings",
            json={"model": "text-embedding-3-small", "input": "hi", "metadata": json.dumps({"tags": ["caller-tag"]})},
        )
    assert response.status_code == 200, response.text
    assert response.headers["x-litellm-model-id"] == "caller-tag"


@pytest.mark.usefixtures("tag_routed_embedding")
@pytest.mark.parametrize("user_id", ["test-user-id", None], ids=["key-with-user", "key-without-identity"])
@pytest.mark.parametrize("metadata", INVALID_METADATA, ids=repr)
def test_an_invalid_metadata_on_an_embedding_is_a_400_naming_the_field(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[UserAPIKeyAuth]],
    user_id: str | None,
    metadata: object,
) -> None:
    with auth_as(user_id=user_id):
        response: Final = client.post(
            "/embeddings", json={"model": "text-embedding-3-small", "input": "hi", "metadata": metadata}
        )
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "metadata"


@pytest.mark.usefixtures("tag_routed_embedding")
@pytest.mark.parametrize("user_id", ["test-user-id", None], ids=["key-with-user", "key-without-identity"])
def test_an_embedding_refused_before_request_setup_keeps_its_400_with_a_json_string_metadata(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[UserAPIKeyAuth]], user_id: str | None
) -> None:
    with auth_as(user_id=user_id):
        response: Final = client.post(
            "/embeddings",
            json={
                "model": "text-embedding-3-small",
                "input": "hi",
                "metadata": json.dumps({"tags": ["caller-tag"]}),
                "file_id": "https://example.com/file",
            },
        )
    assert response.status_code == 400, response.text
    assert "URL-valued 'file_id'" in response.json()["error"]["message"]
