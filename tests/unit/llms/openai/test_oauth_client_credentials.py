import base64
import copy
import json
import pickle
from collections.abc import Iterator
from typing import Final

import httpx
import openai
import pytest
import respx

import litellm
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.utils import load_credentials_from_list
from tests.unit.proxy.conftest import httpx_transport

pytestmark: Final = pytest.mark.usefixtures(httpx_transport.__name__)

_API_BASE: Final = "https://provider.example.com/v1"
_TOKEN_URL: Final = "https://idp.example.com/oauth2/token"
_AMBIENT_KEY: Final = "ambient-openai-key"
_MINTED_TOKEN: Final = "minted-oauth-token"
_MINTED_BEARER: Final = f"Bearer {_MINTED_TOKEN}"
_OAUTH: Final = {
    "api_base": _API_BASE,
    "oauth_client_credentials": True,
    "oauth_token_url": _TOKEN_URL,
    "oauth_client_id": "test-client",
    "oauth_client_secret": "test-secret",
    "oauth_scope": "inference",
}
_RESPONSES_MODEL: Final = "openai/gpt-6.3-astra"
_PNG: Final = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
_RESPONSE_BODY: Final = {
    "id": "resp_oauth",
    "object": "response",
    "created_at": 1761600000,
    "status": "completed",
    "model": "gpt-6.3-astra",
    "output": [
        {
            "type": "message",
            "id": "msg_oauth",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "OK", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
}
_EMBEDDING_BODY: Final = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "model": "text-embedding-3-large",
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}
_IMAGE_BODY: Final = {"created": 1761600000, "data": [{"b64_json": base64.b64encode(_PNG).decode()}]}


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.MockRouter]:
    monkeypatch.setenv("OPENAI_API_KEY", _AMBIENT_KEY)
    with respx.mock(assert_all_called=False) as router:
        router.post(_TOKEN_URL, name="token").mock(
            return_value=httpx.Response(200, json={"access_token": _MINTED_TOKEN})
        )
        yield router


def _sent_authorization(route: respx.Route) -> tuple[str | None, ...]:
    return tuple(call.request.headers.get("authorization") for call in route.calls)


def _token_requests(router: respx.MockRouter) -> int:
    return router.routes["token"].call_count


def _sse(event: dict[str, object]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


@pytest.mark.asyncio
async def test_async_responses_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/responses").mock(return_value=httpx.Response(200, json=_RESPONSE_BODY))

    response: Final = await litellm.aresponses("Hello", _RESPONSES_MODEL, **_OAUTH)

    assert isinstance(response, ResponsesAPIResponse)
    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert _token_requests(upstream) == 1


@pytest.mark.asyncio
async def test_streamed_responses_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/responses").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse({"type": "response.completed", "sequence_number": 1, "response": _RESPONSE_BODY}),
        )
    )

    stream: Final = await litellm.aresponses(input="Hello", model=_RESPONSES_MODEL, stream=True, **_OAUTH)
    event_types: Final = tuple([event.type async for event in stream])

    assert event_types == ("response.completed",)
    assert _sent_authorization(route) == (_MINTED_BEARER,)


@pytest.mark.asyncio
async def test_responses_replaces_a_caller_authorization_header_with_the_minted_token(
    upstream: respx.MockRouter,
) -> None:
    route: Final = upstream.post(f"{_API_BASE}/responses").mock(return_value=httpx.Response(200, json=_RESPONSE_BODY))

    await litellm.aresponses(
        input="Hello",
        model=_RESPONSES_MODEL,
        extra_headers={"Authorization": "Bearer caller-value", "X-Trace": "kept"},
        **_OAUTH,
    )

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert route.calls.last.request.headers["x-trace"] == "kept"


@pytest.mark.asyncio
async def test_messages_on_an_openai_model_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/responses").mock(return_value=httpx.Response(200, json=_RESPONSE_BODY))

    await litellm.anthropic_messages(
        model=_RESPONSES_MODEL,
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=16,
        **_OAUTH,
    )

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert _token_requests(upstream) == 1


@pytest.mark.asyncio
async def test_async_embedding_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/embeddings").mock(return_value=httpx.Response(200, json=_EMBEDDING_BODY))

    await litellm.aembedding(model="openai/text-embedding-3-large", input=["Hello"], **_OAUTH)

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert _token_requests(upstream) == 1


def test_sync_embedding_with_a_positional_model_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/embeddings").mock(return_value=httpx.Response(200, json=_EMBEDDING_BODY))

    litellm.embedding("openai/text-embedding-3-large", input=["Hello"], **_OAUTH)

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert _token_requests(upstream) == 1


def test_embedding_through_a_supplied_sdk_client_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/embeddings").mock(return_value=httpx.Response(200, json=_EMBEDDING_BODY))
    client: Final = openai.OpenAI(
        api_key="client-key",
        base_url="https://previous.example.com/v1",
        default_headers={"X-API-Key": "client-key", "X-Connection-Marker": "kept"},
    )

    litellm.embedding(model="openai/text-embedding-3-large", input=["Hello"], client=client, **_OAUTH)

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert "x-api-key" not in route.calls.last.request.headers
    assert route.calls.last.request.headers["x-connection-marker"] == "kept"
    assert client.api_key == "client-key"


def test_a_supplied_sdk_client_with_workload_identity_is_refused(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/embeddings").mock(return_value=httpx.Response(200, json=_EMBEDDING_BODY))
    client: Final = openai.OpenAI(
        workload_identity={
            "client_id": "test-client",
            "identity_provider_id": "test-provider",
            "service_account_id": "test-account",
            "provider": {"token_type": "jwt", "get_token": lambda: "subject"},
        },
    )

    with pytest.raises(litellm.AuthenticationError, match="workload identity"):
        litellm.embedding(model="openai/text-embedding-3-large", input=["Hello"], client=client, **_OAUTH)

    assert not route.called


def test_image_generation_with_a_positional_prompt_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/images/generations").mock(
        return_value=httpx.Response(200, json=_IMAGE_BODY)
    )

    litellm.image_generation("A red square", model="openai/gpt-image-2.6-flare", **_OAUTH)

    assert _sent_authorization(route) == (_MINTED_BEARER,)


@pytest.mark.asyncio
async def test_transcription_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/audio/transcriptions").mock(
        return_value=httpx.Response(200, json={"text": "hello"})
    )

    await litellm.atranscription(
        model="openai/gpt-transcribe", file=("speech.wav", b"RIFF0000WAVE", "audio/wav"), **_OAUTH
    )

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert _token_requests(upstream) == 1


@pytest.mark.asyncio
async def test_speech_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/audio/speech").mock(
        return_value=httpx.Response(200, content=b"audio-bytes", headers={"content-type": "audio/mpeg"})
    )

    await litellm.aspeech(model="openai/gpt-4o-mini-tts", input="Hello", voice="alloy", **_OAUTH)

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert _token_requests(upstream) == 1


@pytest.mark.asyncio
async def test_moderation_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/moderations").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "modr-oauth",
                "model": "omni-moderation-latest",
                "results": [{"flagged": False, "categories": {}, "category_scores": {}}],
            },
        )
    )

    await litellm.amoderation(input="Hello", model="openai/omni-moderation-latest", **_OAUTH)

    assert _sent_authorization(route) == (_MINTED_BEARER,)


def test_text_completion_on_a_completions_model_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-oauth",
                "object": "text_completion",
                "created": 1761600000,
                "model": "gpt-3.5-turbo-instruct",
                "choices": [{"text": "OK", "index": 0, "logprobs": None, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    litellm.text_completion(prompt="Hello", model="openai/gpt-3.5-turbo-instruct", **_OAUTH)

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert _token_requests(upstream) == 1


@pytest.mark.asyncio
async def test_image_edit_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/images/edits").mock(return_value=httpx.Response(200, json=_IMAGE_BODY))

    await litellm.aimage_edit(
        image=("square.png", _PNG, "image/png"),
        prompt="Make it blue",
        model="openai/gpt-image-2.6-flare",
        **_OAUTH,
    )

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert _token_requests(upstream) == 1


@pytest.mark.asyncio
async def test_router_responses_on_an_oauth_deployment_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/responses").mock(return_value=httpx.Response(200, json=_RESPONSE_BODY))
    router: Final = litellm.Router(
        model_list=[{"model_name": "oauth-model", "litellm_params": {"model": _RESPONSES_MODEL, **_OAUTH}}],
        num_retries=0,
    )

    await router.aresponses(model="oauth-model", input="Hello")

    assert _sent_authorization(route) == (_MINTED_BEARER,)


@pytest.mark.asyncio
async def test_a_failed_token_exchange_raises_and_sends_nothing_upstream(upstream: respx.MockRouter) -> None:
    upstream.routes["token"].mock(return_value=httpx.Response(401, json={"error": "invalid_client"}))
    route: Final = upstream.post(f"{_API_BASE}/responses").mock(return_value=httpx.Response(200, json=_RESPONSE_BODY))

    with pytest.raises(litellm.AuthenticationError, match="HTTP 401"):
        await litellm.aresponses(input="Hello", model=_RESPONSES_MODEL, **_OAUTH)

    assert not route.called


@pytest.mark.parametrize(
    "target",
    (
        {"model": "azure/gpt-6.3-astra"},
        {"model": "anthropic/claude-sonnet-5"},
        {"model": "gpt-6.3-astra", "custom_llm_provider": "azure"},
        {"model": "unknown-model"},
    ),
    ids=("azure-model", "anthropic-model", "declared-azure", "unresolvable-model"),
)
def test_oauth_on_a_call_that_is_not_openai_is_left_unchanged(
    target: dict[str, object], upstream: respx.MockRouter
) -> None:
    kwargs: Final[dict[str, object]] = {**_OAUTH, **target, "api_key": "provider-key"}

    load_credentials_from_list(kwargs)

    assert kwargs == {**_OAUTH, **target, "api_key": "provider-key"}
    assert _token_requests(upstream) == 0


def test_a_declared_openai_call_without_a_model_gets_the_minted_token(upstream: respx.MockRouter) -> None:
    kwargs: Final[dict[str, object]] = {**_OAUTH, "custom_llm_provider": "openai"}

    load_credentials_from_list(kwargs)

    assert kwargs["api_key"] == _MINTED_TOKEN
    assert _token_requests(upstream) == 1


def test_call_kwargs_carrying_the_minted_token_survive_copy_and_pickle(upstream: respx.MockRouter) -> None:
    kwargs: Final[dict[str, object]] = {**_OAUTH, "model": "openai/text-embedding-3-large"}

    load_credentials_from_list(kwargs)

    assert copy.deepcopy(kwargs)["api_key"] == _MINTED_TOKEN
    assert pickle.loads(pickle.dumps(kwargs))["api_key"] == _MINTED_TOKEN
