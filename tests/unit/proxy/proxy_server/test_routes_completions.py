"""Behavior pins for ``proxy_server.py`` text-completions routes.

Pins (PR2):
    - POST /v1/completions
    - POST /completions
    - POST /engines/{model:path}/completions
    - POST /openai/deployments/{model:path}/completions
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from contextlib import AbstractContextManager
from http.client import HTTPMessage
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import litellm
from litellm.caching.dual_cache import DualCache
from litellm.exceptions import ServiceUnavailableError
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy import common_request_processing, proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.utils import ProxyLogging
from litellm.types.router import RouterErrors
from litellm.types.utils import CallTypesLiteral

from .conftest import normalize  # type: ignore[import-not-found]

HAPPY_RESPONSE = {
    "id": "cmpl-test",
    "object": "text_completion",
    "created": 0,
    "model": "gpt-3.5-turbo-instruct",
    "choices": [
        {
            "index": 0,
            "text": "Hello from mock",
            "finish_reason": "stop",
            "logprobs": None,
        }
    ],
    "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
}


@pytest.fixture
def patched_completion(monkeypatch):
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
def completion_pipeline_raises(monkeypatch):
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock()))

    async def _raise(self, *args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(
        common_request_processing.ProxyBaseLLMRequestProcessing,
        "base_process_llm_request",
        _raise,
    )
    yield


_COMPLETION_PATHS = [
    "/v1/completions",
    "/completions",
    "/engines/gpt-3.5-turbo-instruct/completions",
    "/openai/deployments/gpt-3.5-turbo-instruct/completions",
]


@pytest.mark.parametrize("path", _COMPLETION_PATHS)
def test_completion_happy_path(client, auth_as, patched_completion, path):
    """Pins all four ``POST .../completions`` aliases (happy path).

    Covers ``POST /v1/completions``, ``POST /completions``,
    ``POST /engines/{model:path}/completions``, and
    ``POST /openai/deployments/{model:path}/completions``.
    """
    payload = {
        "model": "gpt-3.5-turbo-instruct",
        "prompt": "Once upon",
        "max_tokens": 5,
    }
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 200
    assert normalize(response.json()) == {
        "id": "<VOLATILE>",
        "object": "text_completion",
        "created": "<VOLATILE>",
        "model": "gpt-3.5-turbo-instruct",
        "choices": [
            {
                "index": 0,
                "text": "Hello from mock",
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
    }


@pytest.mark.parametrize("path", _COMPLETION_PATHS)
def test_completion_pipeline_error(client, auth_as, completion_pipeline_raises, path):
    """Pins all four ``POST .../completions`` aliases (error path).

    Covers ``POST /v1/completions``, ``POST /completions``,
    ``POST /engines/{model:path}/completions``, and
    ``POST /openai/deployments/{model:path}/completions``.
    """
    payload = {"model": "gpt-3.5-turbo-instruct", "prompt": "boom"}
    with auth_as():
        response = client.post(path, json=payload)
    assert response.status_code == 500
    assert response.headers.get("content-type", "").startswith("application/json")


class _RejectsWithHeaders(CustomLogger):
    def __init__(self, headers: object) -> None:
        super().__init__()
        self._headers: Final = headers

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        rejection: Final = ServiceUnavailableError(message="budget reached", llm_provider="", model="")
        rejection.headers = self._headers
        raise rejection


@pytest.mark.parametrize(
    ("headers", "retry_after"),
    [
        ([("Retry-After", "17")], None),
        ("Retry-After: 17", None),
        (17, None),
        ({1: "x", ("a", "b"): "y", "Retry-After": "17"}, "17"),
    ],
)
def test_completion_answers_a_callbacks_litellm_error_with_its_own_status_whatever_its_headers_hold(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    headers: object,
    retry_after: str | None,
) -> None:
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=MagicMock()))
    monkeypatch.setattr(litellm, "callbacks", [_RejectsWithHeaders(headers)])
    with auth_as():
        response: Final = client.post("/v1/completions", json={"model": "gpt-3.5-turbo-instruct", "prompt": "hi"})
    assert response.status_code == 503, response.text
    assert response.headers.get("retry-after") == retry_after, response.headers


class _RejectsWithAnHttpMessage(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        headers: Final = HTTPMessage()
        headers["Retry-After"] = "17"
        raise HTTPException(status_code=503, detail="budget reached", headers=headers)


def test_completion_keeps_the_retry_after_of_an_http_exception_whose_headers_are_an_http_message(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=MagicMock()))
    monkeypatch.setattr(litellm, "callbacks", [_RejectsWithAnHttpMessage()])
    with auth_as():
        response: Final = client.post("/v1/completions", json={"model": "gpt-3.5-turbo-instruct", "prompt": "hi"})
    assert (response.status_code, response.headers.get("retry-after")) == (503, "17"), response.text


class _RejectsBeforeTheCall(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        rejection: Final = ServiceUnavailableError(message="budget reached", llm_provider="", model="")
        rejection.headers = {"Retry-After": "17", "X-Check": "kept", "Set-Cookie": "session=1", "Content-Length": "1"}
        raise rejection


@pytest.mark.parametrize("stream", [True, False])
def test_completion_keeps_the_safe_headers_of_a_litellm_error_a_callback_raised(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=MagicMock()))
    monkeypatch.setattr(litellm, "callbacks", [_RejectsBeforeTheCall()])
    with auth_as():
        response: Final = client.post(
            "/v1/completions", json={"model": "gpt-3.5-turbo-instruct", "prompt": "hi", "stream": stream}
        )
    assert response.status_code == 503, response.text
    relayed: Final = {name: response.headers.get(name) for name in ("retry-after", "x-check", "set-cookie")}
    assert relayed == {"retry-after": "17", "x-check": "kept", "set-cookie": None}, response.headers
    assert response.headers["content-length"] == str(len(response.content))


def test_an_azure_text_stream_cut_answers_the_client_with_the_error_line_alone(client, auth_as, azure_stream_cut):
    payload = {"model": "gpt-3.5-turbo-instruct", "prompt": "hi", "stream": True}
    with auth_as():
        response = client.post("/v1/completions", json=payload)
    _, error_frame, done = response.text.removesuffix("\n\n").split("\n\n")
    assert response.status_code == 200
    assert json.loads(error_frame.removeprefix("data: "))["error"]["message"].endswith(
        "litellm.APIConnectionError: Azure_textException APIConnectionError - Response payload is not completed"
    )
    assert done == "data: [DONE]"


@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_type"),
    [
        pytest.param(ValueError("boom"), 500, "internal_server_error", id="unexpected_failure"),
        pytest.param(
            HTTPException(status_code=403, detail="Blocked by the content policy"),
            403,
            "permission_error",
            id="hook_policy_block",
        ),
        pytest.param(HTTPException(status_code=401, detail="key expired"), 401, "authentication_error", id="hook_401"),
        pytest.param(
            ValueError(f"{RouterErrors.no_deployments_with_tag_routing.value}. Passed model=gpt-4o and tags=['x']"),
            401,
            "auth_error",
            id="tag_routing_denial",
        ),
    ],
)
def test_completion_failure_body_types_the_status_it_answers_with(
    client, auth_as, monkeypatch, failure, expected_status, expected_type
):
    monkeypatch.setattr(proxy_server, "llm_router", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock()))

    async def _raise(self, *args, **kwargs):
        raise failure

    monkeypatch.setattr(common_request_processing.ProxyBaseLLMRequestProcessing, "base_process_llm_request", _raise)
    with auth_as():
        response = client.post("/v1/completions", json={"model": "gpt-4o", "prompt": "hi"})
    assert response.status_code == expected_status
    error = response.json()["error"]
    assert (error["type"], error["param"], error["code"]) == (expected_type, None, str(expected_status))


class _CopyingPreCallHook(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> dict[str, object]:
        return {**data, "metadata": copy.copy(data["metadata"])}


@pytest.mark.parametrize("pre_call_hooks", [(), (_CopyingPreCallHook(),)], ids=["no-hook", "hook-copies-request"])
def test_a_provider_failure_names_the_completion_deployment_that_failed(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[None]],
    provider_rejecting_router: None,
    monkeypatch: pytest.MonkeyPatch,
    pre_call_hooks: tuple[CustomLogger, ...],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", list(pre_call_hooks))
    with auth_as():
        response: Final = client.post("/v1/completions", json={"model": "gpt-3.5-turbo-instruct", "prompt": "hi"})

    assert response.status_code == 401, response.text
    assert response.headers["x-litellm-call-id"]
    assert response.headers["x-litellm-model-id"] == "gpt-3.5-turbo-instruct-deployment"
