"""Behavior pins for ``proxy_server.py`` chat-completions routes.

Pins (PR2):
    - POST /v1/chat/completions
    - POST /chat/completions
    - POST /engines/{model:path}/chat/completions
    - POST /openai/deployments/{model:path}/chat/completions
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
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Hello from mock"},
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture
def patched_chat(monkeypatch):
    """Stub chat-completions pipeline at ProxyBaseLLMRequestProcessing."""
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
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
def patched_chat_error(monkeypatch):
    """Variant that makes the pipeline raise -> 400 via _handle_llm_api_exception."""
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock()))

    from litellm.proxy._types import ProxyException

    async def _raise(self, *args, **kwargs):
        raise ValueError("boom")

    async def _handler(self, *, e, user_api_key_dict, proxy_logging_obj):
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


_CHAT_PATHS = [
    "/v1/chat/completions",
    "/chat/completions",
    "/engines/gpt-4/chat/completions",
    "/openai/deployments/gpt-4/chat/completions",
]


@pytest.mark.parametrize("path", _CHAT_PATHS)
def test_chat_completion_happy_path(client, auth_as, patched_chat, path):
    """Pins all four ``POST .../chat/completions`` aliases (happy path).

    Covers ``POST /v1/chat/completions``, ``POST /chat/completions``,
    ``POST /engines/{model:path}/chat/completions``, and
    ``POST /openai/deployments/{model:path}/chat/completions``.
    """
    payload = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "object": "chat.completion",
        "created": "<VOLATILE>",
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello from mock"},
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def test_an_azure_chat_stream_cut_answers_the_client_with_the_error_line_alone(client, auth_as, azure_stream_cut):
    payload = {"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "hi"}], "stream": True}
    with auth_as():
        response = client.post("/v1/chat/completions", json=payload)
    _, error_frame, done = response.text.removesuffix("\n\n").split("\n\n")
    assert response.status_code == 200
    assert json.loads(error_frame.removeprefix("data: "))["error"]["message"] == (
        "litellm.APIConnectionError: AzureException APIConnectionError - Response payload is not completed"
    )
    assert done == "data: [DONE]"


@pytest.mark.parametrize("path", _CHAT_PATHS)
def test_chat_completion_pipeline_error(client, auth_as, patched_chat_error, path):
    """Pins all four ``POST .../chat/completions`` aliases (error: 400).

    Covers ``POST /v1/chat/completions``, ``POST /chat/completions``,
    ``POST /engines/{model:path}/chat/completions``, and
    ``POST /openai/deployments/{model:path}/chat/completions``.
    """
    payload = {"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 400
    assert "error" in response.json() or response.text != ""


INVALID_METADATA: Final = ("not json", "[1, 2]", "null", 42, [1], '{"tags": ["\\ud800"]}')


@pytest.fixture
def tag_routed_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    deployments: Final = [
        {
            "model_name": "gpt-5.6",
            "litellm_params": {"model": "openai/gpt-5.6", "mock_response": "hi", "tags": [tag]},
            "model_info": {"id": tag},
        }
        for tag in ("caller-tag", "default")
    ]
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=deployments, enable_tag_filtering=True))


@pytest.mark.usefixtures("tag_routed_chat")
def test_a_json_string_metadata_routes_a_chat_call_by_its_tags(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[UserAPIKeyAuth]]
) -> None:
    with auth_as():
        response: Final = client.post(
            "/chat/completions",
            json={
                "model": "gpt-5.6",
                "messages": [{"role": "user", "content": "hi"}],
                "metadata": json.dumps({"tags": ["caller-tag"]}),
            },
        )
    assert response.status_code == 200, response.text
    assert response.headers["x-litellm-model-id"] == "caller-tag"


@pytest.mark.usefixtures("tag_routed_chat")
@pytest.mark.parametrize("user_id", ["test-user-id", None], ids=["key-with-user", "key-without-identity"])
@pytest.mark.parametrize("metadata", INVALID_METADATA, ids=repr)
def test_an_invalid_metadata_on_a_chat_call_is_a_400_naming_the_field(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[UserAPIKeyAuth]],
    user_id: str | None,
    metadata: object,
) -> None:
    with auth_as(user_id=user_id):
        response: Final = client.post(
            "/chat/completions",
            json={"model": "gpt-5.6", "messages": [{"role": "user", "content": "hi"}], "metadata": metadata},
        )
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "metadata"


@pytest.mark.usefixtures("tag_routed_chat")
@pytest.mark.parametrize("user_id", ["test-user-id", None], ids=["key-with-user", "key-without-identity"])
def test_a_chat_call_refused_before_request_setup_keeps_its_400_with_a_json_string_metadata(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[UserAPIKeyAuth]], user_id: str | None
) -> None:
    with auth_as(user_id=user_id):
        response: Final = client.post(
            "/chat/completions",
            json={
                "model": "gpt-5.6",
                "messages": [{"role": "user", "content": "hi"}],
                "metadata": json.dumps({"tags": ["caller-tag"]}),
                "file_id": "https://example.com/file",
            },
        )
    assert response.status_code == 400, response.text
    assert "URL-valued 'file_id'" in response.json()["error"]["message"]
