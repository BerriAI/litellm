"""Behavior pins for ``proxy_server.py`` text-completions routes.

Pins (PR2):
    - POST /v1/completions
    - POST /completions
    - POST /engines/{model:path}/completions
    - POST /openai/deployments/{model:path}/completions
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from litellm import Router
from litellm.proxy import common_request_processing, proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.router import RouterErrors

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
    monkeypatch.setattr(
        proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock())
    )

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
    monkeypatch.setattr(
        proxy_server, "proxy_logging_obj", MagicMock(post_call_failure_hook=AsyncMock())
    )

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


INVALID_METADATA: Final = ("not json", "[1, 2]", "null", 42, [1], '{"tags": ["\\ud800"]}')


@pytest.fixture
def tag_routed_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    deployments: Final = [
        {
            "model_name": "gpt-5.6",
            "litellm_params": {"model": "openai/gpt-5.6", "mock_response": "hi", "tags": [tag]},
            "model_info": {"id": tag},
        }
        for tag in ("caller-tag", "default")
    ]
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=deployments, enable_tag_filtering=True))


@pytest.mark.usefixtures("tag_routed_completion")
def test_a_json_string_metadata_routes_a_text_completion_by_its_tags(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[UserAPIKeyAuth]]
) -> None:
    with auth_as():
        response: Final = client.post(
            "/completions",
            json={"model": "gpt-5.6", "prompt": "hi", "metadata": json.dumps({"tags": ["caller-tag"]})},
        )
    assert response.status_code == 200, response.text
    assert response.headers["x-litellm-model-id"] == "caller-tag"


@pytest.mark.usefixtures("tag_routed_completion")
@pytest.mark.parametrize("user_id", ["test-user-id", None], ids=["key-with-user", "key-without-identity"])
@pytest.mark.parametrize("metadata", INVALID_METADATA, ids=repr)
def test_an_invalid_metadata_on_a_text_completion_is_a_400_naming_the_field(
    client: TestClient,
    auth_as: Callable[..., AbstractContextManager[UserAPIKeyAuth]],
    user_id: str | None,
    metadata: object,
) -> None:
    with auth_as(user_id=user_id):
        response: Final = client.post("/completions", json={"model": "gpt-5.6", "prompt": "hi", "metadata": metadata})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "metadata"


@pytest.mark.usefixtures("tag_routed_completion")
@pytest.mark.parametrize("user_id", ["test-user-id", None], ids=["key-with-user", "key-without-identity"])
def test_a_text_completion_refused_before_request_setup_keeps_its_400_with_a_json_string_metadata(
    client: TestClient, auth_as: Callable[..., AbstractContextManager[UserAPIKeyAuth]], user_id: str | None
) -> None:
    with auth_as(user_id=user_id):
        response: Final = client.post(
            "/completions",
            json={
                "model": "gpt-5.6",
                "prompt": "hi",
                "metadata": json.dumps({"tags": ["caller-tag"]}),
                "file_id": "https://example.com/file",
            },
        )
    assert response.status_code == 400, response.text
    assert "URL-valued 'file_id'" in response.json()["error"]["message"]
