"""
Regression tests for the proxy token_counter custom_tokenizer bug.

Bug: model_info was never populated from the matched deployment, so
custom_tokenizer was always None and token counting silently fell back to the
OpenAI tokenizer instead of the configured HuggingFace tokenizer.

The HuggingFace download boundary (Tokenizer.from_pretrained) is mocked so these
stay hermetic unit tests; the proxy's extraction-and-selection path runs for real.
"""

import traceback
from collections.abc import Mapping
from typing import Final
from unittest.mock import MagicMock, patch

import pytest
from fastapi import Request, Response

import litellm
import litellm.proxy.proxy_server
import litellm.utils
from litellm import Router
from litellm.proxy._types import ProxyException, TokenCountRequest, UserAPIKeyAuth
from litellm.proxy.proxy_server import count_request_tokens, token_counter
from litellm.types.utils import TokenCountResponse


def _fake_hf_tokenizer(num_tokens: int) -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.encode_batch_fast.return_value = [[0] * num_tokens]
    return tokenizer


@pytest.mark.asyncio
async def test_custom_tokenizer_from_model_info_is_used(monkeypatch):
    """
    A deployment carrying model_info.custom_tokenizer must load and use that
    tokenizer. The model name deliberately matches no built-in HuggingFace
    tokenizer, so without the fix the response would fall back to
    "openai_tokenizer" and from_pretrained would never see the configured id.
    """
    llm_router = Router(
        model_list=[
            {
                "model_name": "my-embedding-model",
                "litellm_params": {
                    "model": "openai/self-hosted-embedder",
                    "api_base": "http://localhost:8080/v1",
                },
                "model_info": {
                    "mode": "embedding",
                    "custom_tokenizer": {
                        "identifier": "my-org/custom-tokenizer",
                        "revision": "v2",
                        "auth_token": None,
                    },
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    with patch.object(litellm.utils, "tokenizer_dispatch") as mock_tokenizer_cls:
        mock_tokenizer_cls.from_pretrained.return_value = _fake_hf_tokenizer(7)

        response = await count_request_tokens(
            request=TokenCountRequest(
                model="my-embedding-model",
                messages=[{"role": "user", "content": "Bonjour le monde"}],
            )
        )

    mock_tokenizer_cls.from_pretrained.assert_called_once_with("my-org/custom-tokenizer", revision="v2", token=None)
    assert response.tokenizer_type == "huggingface_tokenizer"
    assert response.request_model == "my-embedding-model"
    assert response.model_used == "self-hosted-embedder"
    assert response.total_tokens >= 7


@pytest.mark.asyncio
async def test_model_without_custom_tokenizer_uses_default(monkeypatch):
    """
    Control: a deployment with no custom_tokenizer must not touch HuggingFace and
    must report the default OpenAI tokenizer.
    """
    llm_router = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4"},
                "model_info": {},
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    with patch.object(litellm.utils, "tokenizer_dispatch") as mock_tokenizer_cls:
        response = await count_request_tokens(
            request=TokenCountRequest(
                model="gpt-4",
                messages=[{"role": "user", "content": "hello"}],
            )
        )

    mock_tokenizer_cls.from_pretrained.assert_not_called()
    assert response.tokenizer_type == "openai_tokenizer"
    assert response.model_used == "gpt-4"
    assert response.total_tokens > 0


def _self_hosted_chat_router(custom_tokenizer: object) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "my-chat-model",
                "litellm_params": {"model": "openai/self-hosted-chat", "api_base": "http://localhost:8080/v1"},
                "model_info": {"custom_tokenizer": custom_tokenizer},
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("custom_tokenizer", "loaded_with"),
    [
        pytest.param("lit-tests/repo-id-string", ("lit-tests/repo-id-string", "main", None), id="repo id string"),
        pytest.param(
            {"identifier": "lit-tests/identifier-only"}, ("lit-tests/identifier-only", "main", None), id="identifier"
        ),
        pytest.param(
            {"identifier": "lit-tests/no-auth-token", "revision": "v2"},
            ("lit-tests/no-auth-token", "v2", None),
            id="identifier and revision",
        ),
        pytest.param(
            {"identifier": "lit-tests/null-revision", "revision": None},
            ("lit-tests/null-revision", "main", None),
            id="revision null",
        ),
        pytest.param(
            {"identifier": "lit-tests/private", "auth_token": "hf_test_token"},
            ("lit-tests/private", "main", "hf_test_token"),
            id="identifier and auth_token",
        ),
        pytest.param(
            {"identifier": "lit-tests/extra-key", "revision": "v3", "auth_token": None, "notes": "kept from main"},
            ("lit-tests/extra-key", "v3", None),
            id="mapping with an extra key",
        ),
    ],
)
async def test_custom_tokenizer_written_in_any_documented_shape_counts_with_that_tokenizer(
    monkeypatch: pytest.MonkeyPatch, custom_tokenizer: object, loaded_with: tuple[str, str, str | None]
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _self_hosted_chat_router(custom_tokenizer))
    identifier, revision, token = loaded_with

    with patch.object(litellm.utils, "tokenizer_dispatch") as mock_tokenizer_cls:
        mock_tokenizer_cls.from_pretrained.return_value = _fake_hf_tokenizer(7)

        response: Final = await count_request_tokens(
            request=TokenCountRequest(model="my-chat-model", messages=[{"role": "user", "content": "Bonjour"}])
        )

    mock_tokenizer_cls.from_pretrained.assert_called_once_with(identifier, revision=revision, token=token)
    assert response.tokenizer_type == "huggingface_tokenizer"
    assert response.total_tokens >= 7


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "custom_tokenizer",
    [
        pytest.param(42, id="number"),
        pytest.param("", id="empty string"),
        pytest.param(["lit-tests/listed"], id="list"),
        pytest.param({"revision": "main", "auth_token": "hf_secret_token"}, id="mapping without identifier"),
        pytest.param({"identifier": "", "auth_token": "hf_secret_token"}, id="empty identifier"),
        pytest.param({"identifier": "lit-tests/bad-token", "auth_token": 123}, id="non-string auth_token"),
        pytest.param(
            '{"identifier": "lit-tests/json-string", "auth_token": "hf_secret_token"}', id="mapping as a JSON string"
        ),
        pytest.param("https://huggingface.co/lit-tests/repo-url", id="repo url"),
    ],
)
async def test_invalid_custom_tokenizer_answers_an_error_naming_the_setting_without_leaking_the_token(
    monkeypatch: pytest.MonkeyPatch, custom_tokenizer: object
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _self_hosted_chat_router(custom_tokenizer))

    with (
        patch.object(litellm.utils, "tokenizer_dispatch") as mock_tokenizer_cls,
        pytest.raises(ProxyException) as raised,
    ):
        await count_request_tokens(
            request=TokenCountRequest(model="my-chat-model", messages=[{"role": "user", "content": "Bonjour"}])
        )

    logged: Final = "".join(traceback.format_exception(raised.value))
    mock_tokenizer_cls.from_pretrained.assert_not_called()
    assert raised.value.code == "500"
    assert "model_info.custom_tokenizer" in raised.value.message
    assert "my-chat-model" in raised.value.message
    assert "hf_secret_token" not in logged


def _vertex_glm_router(model_info: Mapping[str, object]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "vertex-glm",
                "litellm_params": {
                    "model": "vertex_ai/zai-org/glm-5.2-maas",
                    "vertex_project": "test-project",
                    "vertex_location": "global",
                },
                "model_info": dict(model_info),
            }
        ]
    )


async def _vertex_glm_count(body: Mapping[str, object]) -> TokenCountResponse:
    return await token_counter(
        request=TokenCountRequest.model_validate({"model": "vertex-glm", **body}),
        http_request=Request(
            {"type": "http", "method": "POST", "path": "/utils/token_counter", "query_string": b"", "headers": []}
        ),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(),
        call_endpoint=True,
    )


_GLM_TOKENIZER: Final = {"custom_tokenizer": {"identifier": "zai-org/GLM-5.2", "revision": "main", "auth_token": None}}

_RETURN_OK_MESSAGES: Final = {"messages": [{"role": "user", "content": "Return exactly OK."}]}
_RETURN_OK_CONTENTS: Final = {"contents": [{"role": "user", "parts": [{"text": "Return exactly OK."}]}]}


@pytest.mark.asyncio
async def test_custom_tokenizer_counts_a_vertex_partner_model_without_a_count_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _vertex_glm_router(_GLM_TOKENIZER))

    with patch.object(litellm.utils, "tokenizer_dispatch") as mock_tokenizer_cls:
        mock_tokenizer_cls.from_pretrained.return_value = _fake_hf_tokenizer(9)

        from_messages: Final = await _vertex_glm_count(_RETURN_OK_MESSAGES)
        from_contents: Final = await _vertex_glm_count(_RETURN_OK_CONTENTS)

    mock_tokenizer_cls.from_pretrained.assert_called_once_with("zai-org/GLM-5.2", revision="main", token=None)
    assert (from_messages.error, from_contents.error) == (False, False)
    assert from_messages.tokenizer_type == from_contents.tokenizer_type == "huggingface_tokenizer"
    assert from_contents.total_tokens == from_messages.total_tokens >= 9


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body", [pytest.param(_RETURN_OK_MESSAGES, id="messages"), pytest.param(_RETURN_OK_CONTENTS, id="contents")]
)
async def test_count_of_a_vertex_partner_model_without_a_count_route_or_tokenizer_answers_400(
    monkeypatch: pytest.MonkeyPatch, body: Mapping[str, object]
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _vertex_glm_router({}))

    with pytest.raises(ProxyException) as raised:
        await _vertex_glm_count(body)

    assert raised.value.code == "400"
    assert raised.value.message == "LiteLLM does not support counting tokens for Vertex AI model zai-org/glm-5.2-maas."
