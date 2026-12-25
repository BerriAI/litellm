"""Behavior pins for ``proxy_server.py`` chat-completions routes.

Pins (PR2):
    - POST /v1/chat/completions
    - POST /chat/completions
    - POST /engines/{model:path}/chat/completions
    - POST /openai/deployments/{model:path}/chat/completions
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.proxy import common_request_processing, proxy_server

from .conftest import MISTRAL_STREAM_USAGE, normalize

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


def _streamed_chunks(client, auth_as, model: str, user_agent: str, **request: object) -> list[dict[str, object]]:
    payload = {"model": model, "messages": [{"role": "user", "content": "ping"}], "stream": True, **request}
    with auth_as():
        response = client.post("/v1/chat/completions", json=payload, headers={"user-agent": user_agent})
    *chunks, done = response.text.removesuffix("\n\n").split("\n\n")
    assert response.status_code == 200
    assert done == "data: [DONE]"
    return [json.loads(chunk.removeprefix("data: ")) for chunk in chunks]


def _usage_by_finish_reason(chunks: list[dict[str, object]]) -> list[tuple[object, dict[str, object]]]:
    return [
        (
            chunk["choices"][0]["finish_reason"] if chunk["choices"] else None,
            {key: usage[key] for key in MISTRAL_STREAM_USAGE},
        )
        for chunk in chunks
        if (usage := chunk.get("usage"))
    ]


@pytest.mark.parametrize(
    ("model", "user_agent", "general_settings", "usage"),
    [
        ("mistral-large-4-0", "mistral-client-python/Mistral-Vibe/3.2.9", {}, [("stop", MISTRAL_STREAM_USAGE)]),
        ("mistral-large-4-0", "mistral-client-python/3.5.0", {}, [("stop", MISTRAL_STREAM_USAGE)]),
        ("mistral-large-4-0", "mistral-client-typescript/4.3.0", {}, [("stop", MISTRAL_STREAM_USAGE)]),
        ("gpt-5.4-mini", "mistral-client-python/Mistral-Vibe/3.2.9", {}, [("stop", MISTRAL_STREAM_USAGE)]),
        ("mistral-large-4-0", "mistral-client-python/Mistral-Vibe/3.2.9", {"always_include_stream_usage": False}, []),
        ("gpt-5.4-mini", "mistral-client-python/Mistral-Vibe/3.2.9", {"always_include_stream_usage": False}, []),
        ("mistral-large-4-0", "OpenAI/Python 2.8.1", {}, []),
        ("gpt-5.4-mini", "OpenAI/Python 2.8.1", {}, []),
    ],
    ids=[
        "vibe-mistral",
        "python-sdk-mistral",
        "typescript-sdk-mistral",
        "vibe-azure",
        "vibe-mistral-admin-turned-usage-off",
        "vibe-azure-admin-turned-usage-off",
        "openai-sdk-mistral",
        "openai-sdk-azure",
    ],
)
def test_a_mistral_sdk_client_gets_usage_on_the_finish_chunk_without_asking_for_it(
    client, auth_as, mistral_and_azure_streams, monkeypatch, model, user_agent, general_settings, usage
):
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)

    chunks = _streamed_chunks(client, auth_as, model, user_agent)

    assert _usage_by_finish_reason(chunks) == usage
    assert all(chunk["choices"] for chunk in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert ("prompt_filter_results" in chunks[0]) == (model == "gpt-5.4-mini")


def _without_ids(chunks: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{key: value for key, value in chunk.items() if key not in ("id", "created")} for chunk in chunks]


@pytest.mark.parametrize("model", ["mistral-large-4-0", "gpt-5.4-mini"])
@pytest.mark.parametrize(
    ("general_settings", "request_fields", "streams_usage"),
    [
        ({"always_include_stream_usage": True}, {}, True),
        ({}, {"stream_options": {"include_usage": True}}, True),
        ({}, {"stream_options": {"include_usage": False}}, False),
        ({}, {"stream_options": {}}, False),
    ],
    ids=["admin-turned-usage-on", "client-asked-for-usage", "client-turned-usage-off", "client-sent-empty-options"],
)
def test_a_mistral_sdk_client_that_set_stream_usage_gets_the_stream_any_client_gets(
    client, auth_as, mistral_and_azure_streams, monkeypatch, model, general_settings, request_fields, streams_usage
):
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)

    openai_chunks = _streamed_chunks(client, auth_as, model, "OpenAI/Python 2.8.1", **request_fields)
    mistral_chunks = _streamed_chunks(client, auth_as, model, "mistral-client-python/3.5.0", **request_fields)

    assert _without_ids(mistral_chunks) == _without_ids(openai_chunks)
    assert any(chunk.get("usage") for chunk in mistral_chunks) == streams_usage


@pytest.mark.parametrize(
    "stream_options",
    [None, {"include_usage": False}, {"include_usage": True}],
    ids=["no-stream-options", "usage-off", "usage-on"],
)
def test_a_mistral_sdk_user_agent_sends_the_provider_the_request_any_client_sends(
    client, auth_as, mistral_and_azure_streams, stream_options
):
    request = {} if stream_options is None else {"stream_options": stream_options}
    for user_agent in ("OpenAI/Python 2.8.1", "mistral-client-python/3.5.0"):
        _streamed_chunks(client, auth_as, "gpt-5.4-mini", user_agent, **request)

    openai_request, mistral_request = mistral_and_azure_streams
    assert mistral_request == openai_request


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
