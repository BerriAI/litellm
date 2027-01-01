from typing import Final

import httpx
import pytest
import respx

import litellm


def test_openai_401_maps_to_authentication_error(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            401,
            json={
                "error": {
                    "message": "Incorrect API key provided",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "invalid_api_key",
                }
            },
        )
    )

    with pytest.raises(litellm.AuthenticationError) as error:
        litellm.completion(
            model="openai/migration-auth-error-model",
            messages=[{"role": "user", "content": "hello"}],
            api_key="invalid-test-key",
            max_retries=0,
        )

    assert error.value.status_code == 401
    assert str(error.value).startswith("litellm.AuthenticationError: AuthenticationError: OpenAIException - ")
    assert "Incorrect API key provided" in str(error.value)
    assert route.calls.last.request.headers["Authorization"] == "Bearer invalid-test-key"


async def _complete(sync_mode: bool, request: dict[str, object]) -> object:
    if sync_mode:
        return litellm.completion(**request)
    return await litellm.acompletion(**request)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_openai_invalid_role_error_preserves_provider_fields(
    sync_mode: bool, stream: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            400,
            json={
                "error": {
                    "message": "Invalid value: 'usera'. Supported values are: 'system', 'assistant', 'user'.",
                    "type": "invalid_request_error",
                    "param": "messages[0].role",
                    "code": "invalid_value",
                }
            },
        )
    )
    request: Final = {
        "model": "openai/migration-invalid-role-model",
        "messages": [{"role": "usera", "content": "hi"}],
        "api_key": "test-key",
        "max_retries": 0,
        "stream": stream,
    }

    with pytest.raises(litellm.BadRequestError) as error:
        await _complete(sync_mode, request)

    assert str(error.value).startswith("litellm.BadRequestError: OpenAIException - Invalid value")
    assert error.value.code == "invalid_value"
    assert error.value.param == "messages[0].role"
    assert error.value.type == "invalid_request_error"
    assert error.value.response.status_code == 400


@pytest.mark.parametrize("sync_mode", [True, False])
async def test_openai_non_ascii_api_key_maps_to_authentication_error(
    sync_mode: bool, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={})
    )
    api_key: Final = "pasted-text-with-\u00f6-in-it"

    with pytest.raises(litellm.AuthenticationError) as error:
        await _complete(
            sync_mode,
            {
                "model": "openai/non-ascii-key-model",
                "messages": [{"role": "user", "content": "hello"}],
                "api_key": api_key,
                "max_retries": 0,
            },
        )

    assert error.value.status_code == 401
    assert "api_key contains a non-ASCII character at position 17 (counting from 0)" in str(error.value)
    assert api_key not in str(error.value)
    assert not route.called


@pytest.mark.parametrize("sync_mode", [True, False])
async def test_openai_non_ascii_api_key_is_unused_when_authorization_header_is_overridden(
    sync_mode: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-override",
                "object": "chat.completion",
                "created": 1,
                "model": "non-ascii-key-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    authorization: Final = " ".join(("Bearer", "override-value"))

    await _complete(
        sync_mode,
        {
            "model": "openai/non-ascii-key-model",
            "messages": [{"role": "user", "content": "hello"}],
            "api_key": "pasted-text-with-\u00f6-in-it",
            "extra_headers": {"Authorization": authorization},
            "max_retries": 0,
        },
    )

    assert route.calls.last.request.headers["authorization"] == authorization


async def _embed(sync_mode: bool, request: dict[str, object]) -> object:
    if sync_mode:
        return litellm.embedding(**request)
    return await litellm.aembedding(**request)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    "encoding_format",
    [{}, {"encoding_format": "float"}],
    ids=["posted-as-given", "through-the-openai-sdk"],
)
async def test_openai_embedding_with_a_non_ascii_api_key_maps_to_authentication_error(
    sync_mode: bool, encoding_format: dict[str, str], respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post("https://api.openai.com/v1/embeddings").mock(
        return_value=httpx.Response(200, json={})
    )
    api_key: Final = "pasted-text-with-\u00f6-in-it"
    request: Final = {
        "model": "openai/non-ascii-key-embedding-model",
        "input": ["hello"],
        "api_key": api_key,
        "max_retries": 0,
        **encoding_format,
    }

    with pytest.raises(litellm.AuthenticationError) as error:
        await _embed(sync_mode, request)

    assert error.value.status_code == 401
    assert "api_key contains a non-ASCII character at position 17 (counting from 0)" in str(error.value)
    assert api_key not in str(error.value)
    assert not route.called


@pytest.mark.parametrize(
    "provider",
    ["together_ai", "nvidia_nim", "litellm_proxy", "mistral", "fireworks_ai", "nebius", "wandb", "xinference"],
)
def test_embedding_on_a_provider_sharing_the_openai_handler_maps_a_non_ascii_api_key_to_authentication_error(
    provider: str, respx_mock: respx.MockRouter
) -> None:
    api_key: Final = "pasted-text-with-ö-in-it"

    with pytest.raises(litellm.AuthenticationError) as error:
        litellm.embedding(
            model=f"{provider}/non-ascii-key-embedding-model",
            input=["hello"],
            api_key=api_key,
            api_base="https://non-ascii-key-test.invalid/v1",
            max_retries=0,
        )

    assert error.value.status_code == 401
    assert "api_key contains a non-ASCII character at position 17 (counting from 0)" in str(error.value)
    assert api_key not in str(error.value)
    assert not respx_mock.calls


@pytest.mark.parametrize("sync_mode", [True, False])
async def test_openai_embedding_does_not_blame_the_api_key_for_another_headers_non_ascii_value(
    sync_mode: bool, respx_mock: respx.MockRouter
) -> None:
    api_key: Final = "pasted-text-with-ö-in-it"
    request: Final = {
        "model": "openai/non-ascii-key-embedding-model",
        "input": ["hello"],
        "api_key": api_key,
        "extra_headers": {"Authorization": "Bearer ascii-override", "x-note": "Müller"},
        "max_retries": 0,
    }

    with pytest.raises(litellm.InternalServerError) as error:
        await _embed(sync_mode, request)

    assert "codec can't encode" in str(error.value)
    assert "api_key contains a non-ASCII character" not in str(error.value)
    assert not respx_mock.calls
