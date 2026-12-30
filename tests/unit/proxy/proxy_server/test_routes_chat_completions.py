"""Behavior pins for ``proxy_server.py`` chat-completions routes.

Pins (PR2):
    - POST /v1/chat/completions
    - POST /chat/completions
    - POST /engines/{model:path}/chat/completions
    - POST /openai/deployments/{model:path}/chat/completions
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx

import litellm
from litellm.proxy import common_request_processing, proxy_server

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



_STREAM_BODY: Final = (
    'data: {"id":"c1","object":"chat.completion.chunk","created":0,"model":"m",'
    '"choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],'
    '"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}\n\n'
    "data: [DONE]\n\n"
)
_MISTRAL: Final = "mistral/mistral-small-latest"
_OPENAI: Final = "openai/gpt-5.4-mini"
_PROVIDER_URLS: Final = {
    _MISTRAL: "https://api.mistral.ai/v1/chat/completions",
    _OPENAI: "https://api.openai.com/v1/chat/completions",
}
_MALFORMED_STREAM_OPTIONS: Final = [5, "yes", [], True]


@pytest.fixture
def streaming_providers(monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter) -> Mapping[str, respx.Route]:
    routes: Final = {
        model: respx_mock.post(url).mock(
            return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_STREAM_BODY)
        )
        for model, url in _PROVIDER_URLS.items()
    }
    router: Final = litellm.Router(
        model_list=[
            *(
                {"model_name": model, "litellm_params": {"model": model, "api_key": "fake-provider-key"}}
                for model in _PROVIDER_URLS
            ),
            {
                "model_name": "openai-dropping",
                "litellm_params": {"model": _OPENAI, "api_key": "fake-provider-key", "drop_params": True},
            },
        ],
        num_retries=2,
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    for name, value in (
        ("llm_router", router),
        ("llm_model_list", router.registry().all()),
        ("prisma_client", None),
        ("general_settings", {}),
        ("user_model", None),
    ):
        monkeypatch.setattr(proxy_server, name, value)
    return routes


def _stream(client, auth_as, model: str, **fields: object) -> httpx.Response:
    payload: Final = {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": True, **fields}
    with auth_as():
        return client.post("/v1/chat/completions", json=payload)


def _frames_without_timestamps(text: str) -> list[object]:
    return [
        {key: value for key, value in json.loads(line).items() if key != "created"} if line != "[DONE]" else line
        for line in (frame.removeprefix("data: ") for frame in text.split("\n\n") if frame)
    ]


def _sent_stream_options(route: respx.Route) -> object:
    return json.loads(route.calls.last.request.content).get("stream_options", "<absent>")


@pytest.mark.parametrize("model", list(_PROVIDER_URLS))
@pytest.mark.parametrize("stream_options", _MALFORMED_STREAM_OPTIONS)
def test_a_stream_with_a_non_object_stream_options_is_a_400_that_never_calls_the_provider(
    client, auth_as, streaming_providers, model, stream_options
):
    response: Final = _stream(client, auth_as, model, stream_options=stream_options)

    assert response.status_code == 400
    assert "stream_options: Input should be a valid dictionary" in response.json()["error"]["message"]
    assert streaming_providers[model].call_count == 0


@pytest.mark.parametrize(
    ("model", "drop_fields"),
    [
        (_MISTRAL, {"drop_params": True}),
        (_OPENAI, {"drop_params": True}),
        (_OPENAI, {"additional_drop_params": ["stream_options"]}),
        ("openai-dropping", {}),
    ],
)
@pytest.mark.parametrize("stream_options", _MALFORMED_STREAM_OPTIONS)
@pytest.mark.parametrize("general_settings", [{}, {"always_include_stream_usage": True}], ids=["default", "always"])
def test_a_dropped_non_object_stream_options_is_sent_and_answered_like_an_absent_one(
    client, auth_as, streaming_providers, monkeypatch, model, drop_fields, stream_options, general_settings
):
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    provider: Final = streaming_providers[_OPENAI if model == "openai-dropping" else model]

    dropped: Final = _stream(client, auth_as, model, stream_options=stream_options, **drop_fields)
    sent_when_dropped: Final = _sent_stream_options(provider)
    absent: Final = _stream(client, auth_as, model, **drop_fields)

    assert dropped.status_code == absent.status_code == 200
    assert _frames_without_timestamps(dropped.text) == _frames_without_timestamps(absent.text)
    assert provider.call_count == 2
    assert sent_when_dropped == _sent_stream_options(provider)


@pytest.mark.parametrize("model", list(_PROVIDER_URLS))
@pytest.mark.parametrize("stream_options", [{"include_usage": True}, None])
def test_a_stream_with_an_object_or_null_stream_options_reaches_the_provider_once(
    client, auth_as, streaming_providers, model, stream_options
):
    response: Final = _stream(client, auth_as, model, stream_options=stream_options)

    assert response.status_code == 200
    assert response.text.endswith("data: [DONE]\n\n")
    assert streaming_providers[model].call_count == 1
