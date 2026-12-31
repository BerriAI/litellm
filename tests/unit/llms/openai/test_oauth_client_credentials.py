import asyncio
import base64
import copy
import datetime
import json
import pickle
from collections.abc import Awaitable, Callable, Iterator, Mapping
from typing import Final

import httpx
import openai
import pytest
import respx

import litellm
from litellm.caching.caching import Cache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.base_llm.auth import provider_oauth
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.utils import load_credentials_from_list
from tests.unit.llms.base_llm.auth.test_token_exchange import FakeClock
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
_CHAT_BODY: Final = {
    "id": "chatcmpl-oauth",
    "object": "chat.completion",
    "created": 1761600000,
    "model": "gpt-6.3-astra",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
}
_FILE_BODY: Final = {
    "id": "file-oauth",
    "object": "file",
    "bytes": 12,
    "created_at": 1761600000,
    "filename": "batch.jsonl",
    "purpose": "batch",
    "status": "processed",
}
_BATCH_BODY: Final = {
    "id": "batch_oauth",
    "object": "batch",
    "endpoint": "/v1/chat/completions",
    "input_file_id": "file-oauth",
    "completion_window": "24h",
    "status": "validating",
    "created_at": 1761600000,
}
_DEPLOYMENT_ID: Final = "oauth-deployment"
_VIDEO_MODEL: Final = "openai/sora-2"
_VIDEO_BODY: Final = {
    "id": "video_oauth",
    "object": "video",
    "model": "sora-2",
    "status": "queued",
    "created_at": 1761600000,
}
_LIST_BODY: Final = {"object": "list", "data": [], "has_more": False}
_CONTAINER_BODY: Final = {
    "id": "cntr_oauth",
    "object": "container",
    "name": "oauth-container",
    "status": "running",
    "created_at": 1761600000,
}
_EVAL_BODY: Final = {
    "id": "eval_oauth",
    "object": "eval",
    "created_at": 1761600000,
    "name": "oauth-eval",
    "data_source_config": {"type": "custom", "item_schema": {"type": "object"}},
    "testing_criteria": [],
}
_VECTOR_STORE_BODY: Final = {
    "id": "vs_oauth",
    "object": "vector_store",
    "created_at": 1761600000,
    "name": "oauth-store",
}
_INPUT_ITEMS_BODY: Final = {"object": "list", "data": [], "first_id": None, "last_id": None, "has_more": False}
_FINE_TUNING_BODY: Final = {
    "id": "ftjob-oauth",
    "object": "fine_tuning.job",
    "created_at": 1761600000,
    "error": None,
    "fine_tuned_model": None,
    "finished_at": None,
    "hyperparameters": {"n_epochs": "auto"},
    "model": "gpt-4.1-mini",
    "organization_id": "org-oauth",
    "result_files": [],
    "seed": 7,
    "status": "queued",
    "trained_tokens": None,
    "training_file": "file-oauth",
    "validation_file": None,
}


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.MockRouter]:
    monkeypatch.setenv("OPENAI_API_KEY", _AMBIENT_KEY)
    monkeypatch.setattr(provider_oauth, "_TOKENS", InMemoryCache())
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
    ),
    ids=("azure-model", "anthropic-model", "declared-azure"),
)
def test_oauth_on_a_call_that_is_not_openai_is_left_unchanged(
    target: dict[str, object], upstream: respx.MockRouter
) -> None:
    kwargs: Final[dict[str, object]] = {**_OAUTH, **target, "api_key": "provider-key"}

    load_credentials_from_list(kwargs)

    assert kwargs == {**_OAUTH, **target, "api_key": "provider-key"}
    assert _token_requests(upstream) == 0


@pytest.mark.asyncio
async def test_an_azure_model_with_the_oauth_settings_keeps_its_own_key_and_asks_no_token(
    upstream: respx.MockRouter,
) -> None:
    route: Final = upstream.post(url__startswith=_API_BASE).mock(return_value=httpx.Response(200, json=_EMBEDDING_BODY))

    await litellm.aembedding(
        model="azure/text-embedding-3-large",
        input=["Hello"],
        api_key="provider-key",
        api_version="2025-04-01-preview",
        **_OAUTH,
    )

    assert route.calls.last.request.headers.get("api-key") == "provider-key"
    assert _token_requests(upstream) == 0


@pytest.mark.parametrize(
    "target",
    ({"custom_llm_provider": "openai"}, {}, {"model": "unknown-model"}),
    ids=("declared-openai", "no-provider-or-model", "unresolvable-model"),
)
def test_an_openai_or_unresolvable_call_without_a_known_model_gets_the_minted_token(
    target: dict[str, object], upstream: respx.MockRouter
) -> None:
    kwargs: Final[dict[str, object]] = {**_OAUTH, **target}

    load_credentials_from_list(kwargs)

    assert kwargs["api_key"] == _MINTED_TOKEN
    assert _token_requests(upstream) == 1


def test_call_kwargs_carrying_the_minted_token_survive_copy_and_pickle(upstream: respx.MockRouter) -> None:
    kwargs: Final[dict[str, object]] = {**_OAUTH, "model": "openai/text-embedding-3-large"}

    load_credentials_from_list(kwargs)

    assert copy.deepcopy(kwargs)["api_key"] == _MINTED_TOKEN
    assert pickle.loads(pickle.dumps(kwargs))["api_key"] == _MINTED_TOKEN


def _oauth_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "oauth-model",
                "litellm_params": {"model": _RESPONSES_MODEL, **_OAUTH},
                "model_info": {"id": _DEPLOYMENT_ID},
            }
        ],
        num_retries=0,
    )


_LIFECYCLE_CALLS: Final[tuple[tuple[str, str, Callable[[], Awaitable[object]], dict[str, object]], ...]] = (
    (
        "GET",
        "/responses/resp_oauth",
        lambda: litellm.aget_responses(response_id="resp_oauth", custom_llm_provider="openai", **_OAUTH),
        _RESPONSE_BODY,
    ),
    (
        "DELETE",
        "/responses/resp_oauth",
        lambda: litellm.adelete_responses(response_id="resp_oauth", custom_llm_provider="openai", **_OAUTH),
        {"id": "resp_oauth", "object": "response", "deleted": True},
    ),
    (
        "POST",
        "/responses/resp_oauth/cancel",
        lambda: litellm.acancel_responses(response_id="resp_oauth", custom_llm_provider="openai", **_OAUTH),
        _RESPONSE_BODY,
    ),
    (
        "GET",
        "/responses/resp_oauth/input_items",
        lambda: litellm.alist_input_items(response_id="resp_oauth", custom_llm_provider="openai", **_OAUTH),
        {"object": "list", "data": [], "first_id": None, "last_id": None, "has_more": False},
    ),
    (
        "POST",
        "/responses/compact",
        lambda: litellm.acompact_responses(input="Hello", model=_RESPONSES_MODEL, **_OAUTH),
        _RESPONSE_BODY,
    ),
)


@pytest.mark.parametrize(
    ("method", "path", "call", "body"),
    _LIFECYCLE_CALLS,
    ids=("retrieve", "delete", "cancel", "input-items", "compact"),
)
@pytest.mark.asyncio
async def test_responses_lifecycle_calls_send_the_minted_token(
    method: str,
    path: str,
    call: Callable[[], Awaitable[object]],
    body: dict[str, object],
    upstream: respx.MockRouter,
) -> None:
    route: Final = upstream.route(method=method, url=f"{_API_BASE}{path}").mock(
        return_value=httpx.Response(200, json=body)
    )

    await call()

    assert _sent_authorization(route) == (_MINTED_BEARER,)


@pytest.mark.asyncio
async def test_file_create_and_retrieve_with_the_deployment_credentials_send_the_minted_token(
    upstream: respx.MockRouter,
) -> None:
    created: Final = upstream.post(f"{_API_BASE}/files").mock(return_value=httpx.Response(200, json=_FILE_BODY))
    retrieved: Final = upstream.get(f"{_API_BASE}/files/file-oauth").mock(
        return_value=httpx.Response(200, json=_FILE_BODY)
    )
    credentials: Final = _oauth_router().registry().credentials(_DEPLOYMENT_ID, form="with_provider")
    assert credentials is not None

    await litellm.acreate_file(
        file=("batch.jsonl", b'{"custom_id": "1"}', "application/jsonl"), purpose="batch", **credentials
    )
    await litellm.afile_retrieve(file_id="file-oauth", **credentials)

    assert _sent_authorization(created) + _sent_authorization(retrieved) == (_MINTED_BEARER, _MINTED_BEARER)


@pytest.mark.asyncio
async def test_batch_create_and_retrieve_with_the_deployment_credentials_send_the_minted_token(
    upstream: respx.MockRouter,
) -> None:
    created: Final = upstream.post(f"{_API_BASE}/batches").mock(return_value=httpx.Response(200, json=_BATCH_BODY))
    retrieved: Final = upstream.get(f"{_API_BASE}/batches/batch_oauth").mock(
        return_value=httpx.Response(200, json=_BATCH_BODY)
    )
    credentials: Final = _oauth_router().registry().credentials(_DEPLOYMENT_ID, form="with_provider")
    assert credentials is not None

    await litellm.acreate_batch(
        completion_window="24h", endpoint="/v1/chat/completions", input_file_id="file-oauth", **credentials
    )
    await litellm.aretrieve_batch(batch_id="batch_oauth", **credentials)

    assert _sent_authorization(created) + _sent_authorization(retrieved) == (_MINTED_BEARER, _MINTED_BEARER)


@pytest.mark.asyncio
async def test_router_batch_cancel_by_deployment_id_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/batches/batch_oauth/cancel").mock(
        return_value=httpx.Response(200, json={**_BATCH_BODY, "status": "cancelling"})
    )

    await _oauth_router().acancel_batch(model=_DEPLOYMENT_ID, batch_id="batch_oauth")

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert _token_requests(upstream) == 1


@pytest.mark.asyncio
async def test_embedding_health_check_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/embeddings").mock(return_value=httpx.Response(200, json=_EMBEDDING_BODY))

    result: Final = await litellm.ahealth_check(
        model_params={"model": "openai/text-embedding-3-large", **_OAUTH}, mode="embedding"
    )

    assert "error" not in result
    assert _sent_authorization(route) == (_MINTED_BEARER,)


@pytest.mark.asyncio
async def test_realtime_health_check_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    import websockets

    authorizations: Final[list[str | None]] = []  # mutable-ok: collects what the loopback realtime peer receives

    async def realtime_peer(connection: websockets.ServerConnection) -> None:
        authorizations.append(None if connection.request is None else connection.request.headers.get("Authorization"))
        await connection.send(json.dumps({"type": "session.created", "session": {}}))
        await connection.wait_closed()

    async with websockets.serve(realtime_peer, "127.0.0.1", 0) as server:
        port: Final = next(iter(server.sockets)).getsockname()[1]
        result: Final = await litellm.ahealth_check(
            model_params={"model": "openai/gpt-realtime", **_OAUTH, "api_base": f"http://127.0.0.1:{port}/v1"},
            mode="realtime",
        )

    assert "error" not in result
    assert authorizations == [_MINTED_BEARER]


@pytest.mark.asyncio
async def test_responses_input_token_count_sends_the_minted_token(
    upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import TokenCountRequest

    route: Final = upstream.post(f"{_API_BASE}/responses/input_tokens").mock(
        return_value=httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 9})
    )
    monkeypatch.setattr(proxy_server, "llm_router", _oauth_router())

    result: Final = await proxy_server.count_request_tokens(
        request=TokenCountRequest(model="oauth-model", messages=[{"role": "user", "content": "Hello"}]),
        call_endpoint=True,
        responses_request={"model": "oauth-model", "input": "Hello"},
    )

    assert (result.error, result.total_tokens) == (False, 9)
    assert _sent_authorization(route) == (_MINTED_BEARER,)


@pytest.mark.asyncio
async def test_image_variation_sends_the_minted_token(upstream: respx.MockRouter) -> None:
    route: Final = upstream.post(f"{_API_BASE}/images/variations").mock(
        return_value=httpx.Response(200, json=_IMAGE_BODY)
    )

    await litellm.aimage_variation(image=("square.png", _PNG, "image/png"), model="openai/dall-e-2", **_OAUTH)

    assert _sent_authorization(route) == (_MINTED_BEARER,)


def _cached_answer(call: str) -> object:
    if call == "chat":
        return (
            litellm.completion(
                model=_RESPONSES_MODEL, messages=[{"role": "user", "content": "Hello"}], caching=True, **_OAUTH
            )
            .choices[0]
            .message.content
        )
    return litellm.embedding(model="openai/text-embedding-3-large", input=["Hello"], caching=True, **_OAUTH).data[0][
        "embedding"
    ]


@pytest.mark.parametrize(
    ("call", "path", "body"),
    (("chat", "/chat/completions", _CHAT_BODY), ("embedding", "/embeddings", _EMBEDDING_BODY)),
    ids=("chat", "embedding"),
)
def test_a_cached_answer_needs_no_token_while_the_token_endpoint_is_down(
    call: str, path: str, body: dict[str, object], upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache())
    route: Final = upstream.post(f"{_API_BASE}{path}").mock(return_value=httpx.Response(200, json=body))
    first: Final = _cached_answer(call)
    upstream.routes["token"].mock(return_value=httpx.Response(503))

    second: Final = _cached_answer(call)

    assert second == first
    assert route.call_count == 1
    assert _token_requests(upstream) == 1


_MOCKED_CALLS: Final[tuple[Callable[[], Awaitable[object]], ...]] = (
    lambda: litellm.acompletion(
        model=_RESPONSES_MODEL, messages=[{"role": "user", "content": "Hello"}], mock_response="OK", **_OAUTH
    ),
    lambda: litellm.aembedding(
        model="openai/text-embedding-3-large", input=["Hello"], mock_response=[0.1, 0.2], **_OAUTH
    ),
    lambda: litellm.aresponses(input="Hello", model=_RESPONSES_MODEL, mock_response="OK", **_OAUTH),
    lambda: litellm.anthropic_messages(
        model=_RESPONSES_MODEL,
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=16,
        mock_response="OK",
        **_OAUTH,
    ),
    lambda: litellm.avideo_generation(
        prompt="A red square", model=_VIDEO_MODEL, mock_response=json.dumps(_VIDEO_BODY), **_OAUTH
    ),
)


@pytest.mark.parametrize("call", _MOCKED_CALLS, ids=("chat", "embedding", "responses", "messages", "video"))
@pytest.mark.asyncio
async def test_a_mocked_call_asks_no_token_while_the_token_endpoint_is_down(
    call: Callable[[], Awaitable[object]], upstream: respx.MockRouter
) -> None:
    upstream.routes["token"].mock(return_value=httpx.Response(503))

    result: Final = await call()

    assert result is not None
    assert _token_requests(upstream) == 0


def test_a_mocked_sync_chat_asks_no_token_while_the_token_endpoint_is_down(upstream: respx.MockRouter) -> None:
    upstream.routes["token"].mock(return_value=httpx.Response(503))

    response: Final = litellm.completion(
        model=_RESPONSES_MODEL, messages=[{"role": "user", "content": "Hello"}], mock_response="OK", **_OAUTH
    )

    assert response.choices[0].message.content == "OK"
    assert _token_requests(upstream) == 0


@pytest.mark.asyncio
async def test_a_nested_call_mints_a_fresh_token_once_the_first_has_expired(
    upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = FakeClock(start=0.0)
    monkeypatch.setattr(provider_oauth, "monotonic", clock)
    monkeypatch.setattr(provider_oauth, "_TOKENS", InMemoryCache(clock=clock))
    issued: Final = iter(("first-token", "second-token"))

    def issue_a_token_that_expires_during_the_exchange(request: httpx.Request) -> httpx.Response:
        clock.advance(61)
        return httpx.Response(200, json={"access_token": next(issued), "expires_in": 60})

    upstream.routes["token"].mock(side_effect=issue_a_token_that_expires_during_the_exchange)
    route: Final = upstream.post(f"{_API_BASE}/responses").mock(return_value=httpx.Response(200, json=_RESPONSE_BODY))

    await litellm.anthropic_messages(
        model=_RESPONSES_MODEL, messages=[{"role": "user", "content": "Hello"}], max_tokens=16, **_OAUTH
    )

    assert _sent_authorization(route) == ("Bearer second-token",)
    assert _token_requests(upstream) == 2


class _FailedAttempts(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.errors: Final[list[type[Exception]]] = []  # mutable-ok: records what the failure hook receives

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: object,
        exception: Exception,
        call_type: object,
        fallback_depth: int | None = None,
    ) -> None:
        self.errors.append(type(exception))


@pytest.mark.asyncio
async def test_a_failed_token_exchange_reaches_the_deployment_failure_hook(
    upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed_attempts: Final = _FailedAttempts()
    monkeypatch.setattr(litellm, "callbacks", [failed_attempts])
    upstream.routes["token"].mock(return_value=httpx.Response(401, json={"error": "invalid_client"}))

    with pytest.raises(litellm.AuthenticationError):
        await litellm.acompletion(model=_RESPONSES_MODEL, messages=[{"role": "user", "content": "Hello"}], **_OAUTH)

    assert failed_attempts.errors == [litellm.AuthenticationError]


def test_a_failed_token_exchange_on_a_sync_attempt_is_reported_before_its_fallback_answers(
    upstream: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed_attempts: Final = _FailedAttempts()
    monkeypatch.setattr(litellm, "callbacks", [failed_attempts])
    upstream.routes["token"].mock(return_value=httpx.Response(401, json={"error": "invalid_client"}))

    response: Final = litellm.completion(
        model=_RESPONSES_MODEL,
        messages=[{"role": "user", "content": "Hello"}],
        fallbacks=[{"model": _RESPONSES_MODEL, "mock_response": "From the fallback"}],
        **_OAUTH,
    )

    assert response.choices[0].message.content == "From the fallback"
    assert failed_attempts.errors == [litellm.AuthenticationError]


_PROVIDERLESS_CALLS: Final[tuple[tuple[str, str, Callable[[], Awaitable[object]], dict[str, object]], ...]] = (
    (
        "POST",
        "/batches",
        lambda: litellm.acreate_batch(
            completion_window="24h", endpoint="/v1/chat/completions", input_file_id="file-oauth", **_OAUTH
        ),
        _BATCH_BODY,
    ),
    ("GET", "/batches/batch_oauth", lambda: litellm.aretrieve_batch(batch_id="batch_oauth", **_OAUTH), _BATCH_BODY),
    ("GET", "/batches", lambda: litellm.alist_batches(**_OAUTH), _LIST_BODY),
    ("GET", "/files/file-oauth", lambda: litellm.afile_retrieve(file_id="file-oauth", **_OAUTH), _FILE_BODY),
    (
        "GET",
        "/files/file-oauth/content",
        lambda: litellm.afile_content(file_id="file-oauth", **_OAUTH),
        {"custom_id": "1"},
    ),
    (
        "DELETE",
        "/files/file-oauth",
        lambda: litellm.afile_delete(file_id="file-oauth", **_OAUTH),
        {"id": "file-oauth", "object": "file", "deleted": True},
    ),
    ("POST", "/containers", lambda: litellm.acreate_container(name="oauth-container", **_OAUTH), _CONTAINER_BODY),
    ("GET", "/containers", lambda: litellm.alist_containers(**_OAUTH), _LIST_BODY),
    (
        "GET",
        "/containers/cntr_oauth",
        lambda: litellm.aretrieve_container(container_id="cntr_oauth", **_OAUTH),
        _CONTAINER_BODY,
    ),
    (
        "DELETE",
        "/containers/cntr_oauth",
        lambda: litellm.adelete_container(container_id="cntr_oauth", **_OAUTH),
        {"id": "cntr_oauth", "object": "container.deleted", "deleted": True},
    ),
    (
        "GET",
        "/containers/cntr_oauth/files",
        lambda: litellm.alist_container_files(container_id="cntr_oauth", **_OAUTH),
        _LIST_BODY,
    ),
    (
        "GET",
        "/fine_tuning/jobs/ftjob-oauth",
        lambda: litellm.aretrieve_fine_tuning_job(fine_tuning_job_id="ftjob-oauth", **_OAUTH),
        _FINE_TUNING_BODY,
    ),
    (
        "POST",
        "/fine_tuning/jobs/ftjob-oauth/cancel",
        lambda: litellm.acancel_fine_tuning_job(fine_tuning_job_id="ftjob-oauth", **_OAUTH),
        {**_FINE_TUNING_BODY, "status": "cancelled"},
    ),
)


@pytest.mark.parametrize(
    ("method", "path", "call", "body"),
    _PROVIDERLESS_CALLS,
    ids=(
        "batch-create",
        "batch-retrieve",
        "batch-list",
        "file-retrieve",
        "file-content",
        "file-delete",
        "container-create",
        "container-list",
        "container-retrieve",
        "container-delete",
        "container-file-list",
        "fine-tuning-retrieve",
        "fine-tuning-cancel",
    ),
)
@pytest.mark.asyncio
async def test_a_call_whose_provider_defaults_to_openai_sends_the_minted_token(
    method: str,
    path: str,
    call: Callable[[], Awaitable[object]],
    body: dict[str, object],
    upstream: respx.MockRouter,
) -> None:
    route: Final = upstream.route(method=method, url__startswith=f"{_API_BASE}{path}").mock(
        return_value=httpx.Response(200, json=body)
    )

    await call()

    assert _sent_authorization(route) == (_MINTED_BEARER,)


_NAMED_PROVIDER_CALLS: Final[tuple[tuple[str, str, Callable[[], Awaitable[object]], dict[str, object]], ...]] = (
    (
        "GET",
        "/fine_tuning/jobs",
        lambda: litellm.alist_fine_tuning_jobs(custom_llm_provider="openai", **_OAUTH),
        _LIST_BODY,
    ),
    (
        "POST",
        "/fine_tuning/jobs",
        lambda: litellm.acreate_fine_tuning_job(model="gpt-4.1-mini", training_file="file-oauth", **_OAUTH),
        _FINE_TUNING_BODY,
    ),
    (
        "POST",
        "/realtime/client_secrets",
        lambda: litellm.acreate_realtime_client_secret(model="openai/gpt-realtime", **_OAUTH),
        {"value": "realtime-client-secret", "expires_at": 1761603600},
    ),
    (
        "POST",
        "/videos",
        lambda: litellm.avideo_generation(prompt="A red square", model=_VIDEO_MODEL, **_OAUTH),
        _VIDEO_BODY,
    ),
    (
        "GET",
        "/videos/video_oauth",
        lambda: litellm.avideo_status(video_id="video_oauth", custom_llm_provider="openai", **_OAUTH),
        _VIDEO_BODY,
    ),
    (
        "POST",
        "/videos/video_oauth/remix",
        lambda: litellm.avideo_remix(
            video_id="video_oauth", prompt="A blue square", custom_llm_provider="openai", **_OAUTH
        ),
        _VIDEO_BODY,
    ),
    ("GET", "/videos", lambda: litellm.avideo_list(custom_llm_provider="openai", **_OAUTH), _LIST_BODY),
    (
        "GET",
        "/videos/video_oauth/content",
        lambda: litellm.avideo_content(video_id="video_oauth", custom_llm_provider="openai", **_OAUTH),
        {"bytes": "video"},
    ),
    (
        "POST",
        "/vector_stores",
        lambda: litellm.vector_stores.acreate(name="oauth-store", custom_llm_provider="openai", **_OAUTH),
        _VECTOR_STORE_BODY,
    ),
    (
        "POST",
        "/vector_stores/vs_oauth/search",
        lambda: litellm.vector_stores.asearch(
            vector_store_id="vs_oauth", query="Hello", custom_llm_provider="openai", **_OAUTH
        ),
        {"object": "vector_store.search_results.page", "search_query": ["Hello"], "data": []},
    ),
    (
        "POST",
        "/completions",
        lambda: litellm.atext_completion(
            model="text-completion-openai/gpt-3.5-turbo-instruct", prompt="Hello", **_OAUTH
        ),
        {
            "id": "cmpl-oauth",
            "object": "text_completion",
            "created": 1761600000,
            "model": "gpt-3.5-turbo-instruct",
            "choices": [{"text": "OK", "index": 0, "logprobs": None, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    ),
)


@pytest.mark.parametrize(
    ("method", "path", "call", "body"),
    _NAMED_PROVIDER_CALLS,
    ids=(
        "fine-tuning-list",
        "fine-tuning-create",
        "realtime-client-secret",
        "video-generation",
        "video-status",
        "video-remix",
        "video-list",
        "video-content",
        "vector-store-create",
        "vector-store-search",
        "text-completion-openai",
    ),
)
@pytest.mark.asyncio
async def test_more_openai_routes_send_the_minted_token(
    method: str,
    path: str,
    call: Callable[[], Awaitable[object]],
    body: dict[str, object],
    upstream: respx.MockRouter,
) -> None:
    route: Final = upstream.route(method=method, url__startswith=f"{_API_BASE}{path}").mock(
        return_value=httpx.Response(200, json=body)
    )

    await call()

    assert _sent_authorization(route) == (_MINTED_BEARER,)


_OPENAI_RESPONSE_ID: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
    "openai", _DEPLOYMENT_ID, "resp_oauth"
)
_UNRESOLVED_PROVIDER_CALLS: Final[tuple[tuple[str, str, Callable[[], Awaitable[object]], dict[str, object]], ...]] = (
    ("POST", "/vector_stores", lambda: litellm.vector_stores.acreate(name="oauth-store", **_OAUTH), _VECTOR_STORE_BODY),
    (
        "GET",
        "/vector_stores/vs_oauth/files",
        lambda: litellm.avector_store_file_list(vector_store_id="vs_oauth", **_OAUTH),
        _LIST_BODY,
    ),
    (
        "GET",
        "/responses/resp_oauth",
        lambda: litellm.aget_responses(response_id=_OPENAI_RESPONSE_ID, **_OAUTH),
        _RESPONSE_BODY,
    ),
    (
        "DELETE",
        "/responses/resp_oauth",
        lambda: litellm.adelete_responses(response_id=_OPENAI_RESPONSE_ID, **_OAUTH),
        {"id": "resp_oauth", "object": "response", "deleted": True},
    ),
    (
        "POST",
        "/responses/resp_oauth/cancel",
        lambda: litellm.acancel_responses(response_id=_OPENAI_RESPONSE_ID, **_OAUTH),
        _RESPONSE_BODY,
    ),
    (
        "GET",
        "/responses/resp_oauth/input_items",
        lambda: litellm.alist_input_items(response_id=_OPENAI_RESPONSE_ID, **_OAUTH),
        _INPUT_ITEMS_BODY,
    ),
    ("GET", "/videos/video_oauth", lambda: litellm.avideo_status(video_id="video_oauth", **_OAUTH), _VIDEO_BODY),
)


@pytest.mark.parametrize(
    ("method", "path", "call", "body"),
    _UNRESOLVED_PROVIDER_CALLS,
    ids=(
        "vector-store-create",
        "vector-store-file-list",
        "responses-retrieve",
        "responses-delete",
        "responses-cancel",
        "responses-input-items",
        "video-status",
    ),
)
@pytest.mark.asyncio
async def test_a_call_naming_no_provider_or_model_sends_the_minted_token(
    method: str,
    path: str,
    call: Callable[[], Awaitable[object]],
    body: dict[str, object],
    upstream: respx.MockRouter,
) -> None:
    route: Final = upstream.route(method=method, url__regex=rf"^{_API_BASE}{path}(\?.*)?$").mock(
        return_value=httpx.Response(200, json=body)
    )

    await call()

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert _token_requests(upstream) == 1


_EVALS_API_BASE: Final = "https://provider.example.com"
_EVAL_CALLS: Final[tuple[tuple[str, Callable[[Mapping[str, object]], Awaitable[object]], dict[str, object]], ...]] = (
    ("/v1/evals", lambda provider: litellm.alist_evals(**provider), _LIST_BODY),
    ("/v1/evals/eval_oauth", lambda provider: litellm.aget_eval(eval_id="eval_oauth", **provider), _EVAL_BODY),
)


@pytest.mark.parametrize(("path", "call", "body"), _EVAL_CALLS, ids=("list", "get"))
@pytest.mark.parametrize("provider", ({"custom_llm_provider": "openai"}, {}), ids=("declared-openai", "no-provider"))
@pytest.mark.asyncio
async def test_eval_calls_send_the_minted_token(
    path: str,
    call: Callable[[Mapping[str, object]], Awaitable[object]],
    body: dict[str, object],
    provider: dict[str, object],
    upstream: respx.MockRouter,
) -> None:
    route: Final = upstream.get(url__regex=rf"^{_EVALS_API_BASE}{path}(\?.*)?$").mock(
        return_value=httpx.Response(200, json=body)
    )

    await call({**_OAUTH, "api_base": _EVALS_API_BASE, **provider})

    assert _sent_authorization(route) == (_MINTED_BEARER,)


class _RealtimeClient:
    def __init__(self) -> None:
        self.scope: Final = {"type": "websocket", "headers": []}
        self.sent: tuple[str, ...] = ()

    async def receive_text(self) -> str:
        return await asyncio.get_running_loop().create_future()

    async def send_text(self, data: str) -> None:
        self.sent = (*self.sent, data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        return None


@pytest.mark.asyncio
async def test_a_realtime_session_sends_the_minted_token_in_its_handshake(upstream: respx.MockRouter) -> None:
    import websockets

    authorizations: Final[list[str | None]] = []  # mutable-ok: collects what the loopback realtime peer receives

    async def realtime_peer(connection: websockets.ServerConnection) -> None:
        authorizations.append(None if connection.request is None else connection.request.headers.get("Authorization"))
        await connection.send(json.dumps({"type": "session.created", "event_id": "event_1", "session": {}}))

    async with websockets.serve(realtime_peer, "127.0.0.1", 0) as server:
        port: Final = next(iter(server.sockets)).getsockname()[1]
        await litellm._arealtime(
            model="openai/gpt-realtime",
            websocket=_RealtimeClient(),
            **{**_OAUTH, "api_base": f"http://127.0.0.1:{port}/v1"},
        )

    assert authorizations == [_MINTED_BEARER]
    assert _token_requests(upstream) == 1


@pytest.fixture
def registered_oauth_store(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.types.utils import CredentialItem
    from litellm.types.vector_stores import LiteLLM_ManagedVectorStore
    from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

    registered_at: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="oauth-store-credential",
                credential_values={key: value for key, value in _OAUTH.items()},
                credential_info={"custom_llm_provider": "openai"},
            )
        ],
    )
    monkeypatch.setattr(
        litellm,
        "vector_store_registry",
        VectorStoreRegistry(
            [
                LiteLLM_ManagedVectorStore(
                    vector_store_id="vs_oauth",
                    custom_llm_provider="openai",
                    litellm_credential_name="oauth-store-credential",
                    created_at=registered_at,
                    updated_at=registered_at,
                )
            ]
        ),
    )


_VECTOR_STORE_FILE_BODY: Final = {
    "id": "file-oauth",
    "object": "vector_store.file",
    "created_at": 1761600000,
    "vector_store_id": "vs_oauth",
    "status": "completed",
    "usage_bytes": 0,
    "last_error": None,
}
_REGISTERED_STORE_CALLS: Final[tuple[tuple[str, str, Callable[[], Awaitable[object]], dict[str, object]], ...]] = (
    (
        "POST",
        "/vector_stores/vs_oauth/files",
        lambda: litellm.avector_store_file_create(
            vector_store_id="vs_oauth", file_id="file-oauth", custom_llm_provider="openai"
        ),
        _VECTOR_STORE_FILE_BODY,
    ),
    (
        "GET",
        "/vector_stores/vs_oauth/files",
        lambda: litellm.avector_store_file_list(vector_store_id="vs_oauth", custom_llm_provider="openai"),
        _LIST_BODY,
    ),
    (
        "GET",
        "/vector_stores/vs_oauth/files/file-oauth",
        lambda: litellm.avector_store_file_retrieve(
            vector_store_id="vs_oauth", file_id="file-oauth", custom_llm_provider="openai"
        ),
        _VECTOR_STORE_FILE_BODY,
    ),
    (
        "GET",
        "/vector_stores/vs_oauth/files/file-oauth/content",
        lambda: litellm.avector_store_file_content(
            vector_store_id="vs_oauth", file_id="file-oauth", custom_llm_provider="openai"
        ),
        {"file_id": "file-oauth", "filename": "notes.txt", "attributes": None, "content": []},
    ),
    (
        "POST",
        "/vector_stores/vs_oauth/files/file-oauth",
        lambda: litellm.avector_store_file_update(
            vector_store_id="vs_oauth", file_id="file-oauth", attributes={"team": "a"}, custom_llm_provider="openai"
        ),
        _VECTOR_STORE_FILE_BODY,
    ),
    (
        "DELETE",
        "/vector_stores/vs_oauth/files/file-oauth",
        lambda: litellm.avector_store_file_delete(
            vector_store_id="vs_oauth", file_id="file-oauth", custom_llm_provider="openai"
        ),
        {"id": "file-oauth", "object": "vector_store.file.deleted", "deleted": True},
    ),
    (
        "POST",
        "/vector_stores/vs_oauth/search",
        lambda: litellm.vector_stores.asearch(vector_store_id="vs_oauth", query="Hello", custom_llm_provider="openai"),
        {"object": "vector_store.search_results.page", "search_query": ["Hello"], "data": []},
    ),
)


@pytest.mark.parametrize(
    ("method", "path", "call", "body"),
    _REGISTERED_STORE_CALLS,
    ids=("file-create", "file-list", "file-retrieve", "file-content", "file-update", "file-delete", "search"),
)
@pytest.mark.usefixtures("registered_oauth_store")
@pytest.mark.asyncio
async def test_a_registered_vector_store_with_oauth_credentials_sends_the_minted_token(
    method: str,
    path: str,
    call: Callable[[], Awaitable[object]],
    body: dict[str, object],
    upstream: respx.MockRouter,
) -> None:
    route: Final = upstream.route(method=method, url__regex=rf"^{_API_BASE}{path}(\?.*)?$").mock(
        return_value=httpx.Response(200, json=body)
    )

    await call()

    assert _sent_authorization(route) == (_MINTED_BEARER,)


@pytest.mark.asyncio
async def test_vector_store_file_create_replaces_a_caller_authorization_header_with_the_minted_token(
    upstream: respx.MockRouter,
) -> None:
    route: Final = upstream.post(f"{_API_BASE}/vector_stores/vs_oauth/files").mock(
        return_value=httpx.Response(200, json=_VECTOR_STORE_FILE_BODY)
    )

    await litellm.avector_store_file_create(
        vector_store_id="vs_oauth",
        file_id="file-oauth",
        custom_llm_provider="openai",
        extra_headers={"Authorization": "Bearer caller-value", "X-Trace": "kept"},
        **_OAUTH,
    )

    assert _sent_authorization(route) == (_MINTED_BEARER,)
    assert route.calls.last.request.headers["x-trace"] == "kept"
