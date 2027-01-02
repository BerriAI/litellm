import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import datetime
from functools import partial
from types import MappingProxyType
from typing import Final

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.rules import Rules
from litellm.llms.claude_subscription import MESSAGES_URL
from litellm.llms.claude_subscription_preference import SubscriptionPauses, subscription_with_api_key
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_TOKEN_PREFIX
from litellm.types.utils import CredentialItem
from litellm.utils import function_setup

MODEL: Final = "claude-sonnet-5-5"
TOKEN: Final = ANTHROPIC_OAUTH_TOKEN_PREFIX + "subscription-test"
API_KEY: Final = "metered-api-credential"
MESSAGES: Final = [{"role": "user", "content": "ping"}]


def message_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [{"type": "text", "text": "pong"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 2},
        },
    )


def streaming_response() -> httpx.Response:
    message: Final = {
        "id": "msg_stream",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": [],
        "usage": {"input_tokens": 10, "output_tokens": 0},
    }
    events: Final = (
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "pong"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    )
    body: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


def limited_response(headers: Mapping[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        429, headers=headers, json={"type": "error", "error": {"type": "rate_limit_error", "message": "Quota"}}
    )


def used_credentials(upstream: respx.Route) -> list[str]:
    return [
        "subscription" if call.request.headers.get("authorization") == f"Bearer {TOKEN}" else "api_key"
        for call in upstream.calls
        if (call.request.headers.get("x-api-key") == API_KEY) != ("authorization" in call.request.headers)
    ]


@pytest.fixture
def subscription(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    name: Final = f"subscription-{request.node.name}"
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name=name,
                credential_values={"anthropic_auth_type": "claude_subscription", "api_key": TOKEN},
                credential_info={"custom_llm_provider": "anthropic"},
            )
        ],
    )
    return name


@pytest.fixture
async def transport() -> AsyncIterator[tuple[respx.MockRouter, AsyncHTTPHandler]]:
    with respx.mock as mocked:
        async with httpx.AsyncClient(transport=httpx.MockTransport(mocked.handler)) as network:
            yield mocked, AsyncHTTPHandler(client=network)


async def _call(entry: str, subscription: str, client: AsyncHTTPHandler) -> object:
    params: Final = {
        "model": f"anthropic/{MODEL}",
        "api_key": API_KEY,
        "litellm_credential_name": subscription,
        "max_tokens": 16,
    }
    if entry == "completion":
        return litellm.completion(messages=MESSAGES, **params)
    if entry == "acompletion":
        return await litellm.acompletion(messages=MESSAGES, client=client, **params)
    if entry == "messages":
        return await litellm.anthropic.messages.acreate(messages=MESSAGES, client=client, **params)
    if entry == "completion_stream":
        chat_stream: Final = await litellm.acompletion(messages=MESSAGES, client=client, stream=True, **params)
        return [chunk async for chunk in chat_stream]
    if entry == "messages_stream":
        stream: Final = await litellm.anthropic.messages.acreate(
            messages=MESSAGES, client=client, stream=True, **params
        )
        return [chunk async for chunk in stream]
    if entry == "wildcard":
        wildcard: Final = Router(
            model_list=[{"model_name": "anthropic/*", "litellm_params": {**params, "model": "anthropic/*"}}],
            num_retries=0,
        )
        return await wildcard.acompletion(model=f"anthropic/{MODEL}", messages=MESSAGES, client=client)
    router: Final = Router(model_list=[{"model_name": "claude", "litellm_params": params}], num_retries=0)
    return await router.acompletion(model="claude", messages=MESSAGES, client=client)


PRICED_ENTRIES: Final = ("completion", "acompletion", "router", "wildcard")
STREAMED_ENTRIES: Final = ("completion_stream", "messages_stream")
ENTRIES: Final = (*PRICED_ENTRIES, "messages", *STREAMED_ENTRIES)


def answer(entry: str) -> httpx.Response:
    return streaming_response() if entry in STREAMED_ENTRIES else message_response()


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ENTRIES)
async def test_subscription_is_spent_before_the_api_key(
    entry: str, subscription: str, transport: tuple[respx.MockRouter, AsyncHTTPHandler]
) -> None:
    mocked, client = transport
    upstream: Final = mocked.post(MESSAGES_URL).mock(return_value=answer(entry))
    response: Final = await _call(entry, subscription, client)
    assert used_credentials(upstream) == ["subscription"]
    if entry in PRICED_ENTRIES:
        assert litellm.completion_cost(completion_response=response) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ENTRIES)
async def test_rate_limited_subscription_falls_back_to_the_api_key_and_stays_paused(
    entry: str, subscription: str, transport: tuple[respx.MockRouter, AsyncHTTPHandler]
) -> None:
    mocked, client = transport
    upstream: Final = mocked.post(MESSAGES_URL).mock(
        side_effect=[limited_response({"retry-after": "3600"}), answer(entry), answer(entry)]
    )
    response: Final = await _call(entry, subscription, client)
    await _call(entry, subscription, client)
    assert used_credentials(upstream) == ["subscription", "api_key", "api_key"]
    if entry in PRICED_ENTRIES:
        assert litellm.completion_cost(completion_response=response) > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("status", [401, 500])
async def test_only_a_rate_limit_moves_a_request_to_the_api_key(
    entry: str, status: int, subscription: str, transport: tuple[respx.MockRouter, AsyncHTTPHandler]
) -> None:
    mocked, client = transport
    upstream: Final = mocked.post(MESSAGES_URL).mock(
        return_value=httpx.Response(status, json={"type": "error", "error": {"type": "api_error", "message": "No"}})
    )
    with pytest.raises((litellm.AuthenticationError, litellm.InternalServerError)):
        await _call(entry, subscription, client)
    assert set(used_credentials(upstream)) == {"subscription"}


def _limited(headers: Mapping[str, str], category: litellm.RateLimitErrorCategory) -> litellm.RateLimitError:
    return litellm.RateLimitError(
        message="Quota",
        llm_provider="anthropic",
        model=MODEL,
        response=httpx.Response(429, headers=headers, request=httpx.Request("POST", MESSAGES_URL)),
        category=category,
    )


class _Upstream:
    def __init__(self, limited: litellm.RateLimitError | None) -> None:
        self.limited = limited
        self.used: Final[list[str]] = []

    def __call__(self, request: Mapping[str, object]) -> str:
        credential: Final = "api_key" if request.get("api_key") == API_KEY else "subscription"
        self.used.append(credential)
        if credential == "subscription" and self.limited is not None:
            raise self.limited
        return credential


@pytest.mark.parametrize(
    ("headers", "paused_seconds"),
    [
        ({"retry-after": "120"}, 120),
        ({"anthropic-ratelimit-unified-reset": "1300"}, 300),
        ({"retry-after": "120", "anthropic-ratelimit-unified-reset": "1300"}, 120),
        ({"retry-after": "Thu, 01 Jan 1970 00:21:40 GMT"}, 300),
        ({}, 60),
        ({"retry-after": "soon"}, 60),
        ({"retry-after": "inf"}, 60),
        ({"retry-after": "Thu, 01 Jan 99999 00:00:00 GMT"}, 60),
        ({"retry-after": "Thu, 01 Jan 99999999999999 00:00:00 GMT"}, 60),
    ],
)
def test_subscription_resumes_when_its_limit_resets(
    headers: Mapping[str, str], paused_seconds: int, subscription: str
) -> None:
    now: Final = [1000.0]
    pauses: Final = SubscriptionPauses(clock=lambda: now[0])
    request: Final = {"api_key": API_KEY, "litellm_credential_name": subscription}
    upstream: Final = _Upstream(_limited(headers, litellm.RateLimitErrorCategory.VENDOR_RATE_LIMIT))

    def send() -> str:
        plan: Final = subscription_with_api_key(request, f"anthropic/{MODEL}", pauses)
        assert plan is not None
        return plan.run(upstream)

    assert send() == "api_key"
    now[0] = 1000.0 + paused_seconds - 1
    assert send() == "api_key"
    upstream.limited = None
    now[0] = 1000.0 + paused_seconds + 1
    assert send() == "subscription"
    assert upstream.used == ["subscription", "api_key", "api_key", "subscription"]


SENDS: Final[Mapping[str, Callable[..., object]]] = MappingProxyType(
    {
        "completion": litellm.completion,
        "acompletion": litellm.acompletion,
        "amessages": litellm.anthropic.messages.acreate,
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", SENDS)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("headers", "paused_seconds"),
    [({"retry-after": "10"}, 10), ({"retry-after": "3600"}, 3600), ({"anthropic-ratelimit-unified-reset": "1300"}, 300)],
)
async def test_a_429_from_the_provider_pauses_the_subscription_for_as_long_as_it_asks(
    entry: str,
    stream: bool,
    headers: Mapping[str, str],
    paused_seconds: int,
    subscription: str,
    transport: tuple[respx.MockRouter, AsyncHTTPHandler],
) -> None:
    mocked, client = transport
    ok: Final = streaming_response if stream else message_response
    upstream: Final = mocked.post(MESSAGES_URL).mock(side_effect=[limited_response(headers), ok(), ok(), ok()])
    now: Final = [1000.0]
    model: Final = f"anthropic/{MODEL}"
    plan: Final = subscription_with_api_key(
        {"api_key": API_KEY, "litellm_credential_name": subscription},
        model,
        SubscriptionPauses(clock=lambda: now[0]),
    )
    assert plan is not None

    async def send() -> None:
        call: Final = partial(SENDS[entry], model=model, messages=MESSAGES, max_tokens=16, stream=stream)
        if entry.startswith("a"):
            await plan.arun(lambda request: call(client=client, **request))
        else:
            plan.run(lambda request: call(**request))

    await send()
    now[0] = 1000.0 + paused_seconds - 1
    await send()
    now[0] = 1000.0 + paused_seconds + 1
    await send()
    assert used_credentials(upstream) == ["subscription", "api_key", "api_key", "subscription"]


def test_a_litellm_rate_limit_does_not_spend_the_api_key(subscription: str) -> None:
    pauses: Final = SubscriptionPauses(clock=lambda: 1000.0)
    upstream: Final = _Upstream(_limited({}, litellm.RateLimitErrorCategory.LITELLM_RATE_LIMIT))
    plan: Final = subscription_with_api_key(
        {"api_key": API_KEY, "litellm_credential_name": subscription}, f"anthropic/{MODEL}", pauses
    )
    assert plan is not None
    with pytest.raises(litellm.RateLimitError):
        plan.run(upstream)
    with pytest.raises(litellm.RateLimitError):
        plan.run(upstream)
    assert upstream.used == ["subscription", "subscription"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"litellm_credential_name": None},
        {"litellm_credential_name": "missing"},
        {"api_key": TOKEN},
        {"api_key": None},
        {"anthropic_auth_type": "claude_subscription"},
    ],
)
def test_requests_without_both_a_subscription_and_an_api_key_are_left_alone(
    overrides: dict[str, object], subscription: str
) -> None:
    request: Final = {"api_key": API_KEY, "litellm_credential_name": subscription, **overrides}
    assert subscription_with_api_key(request, f"anthropic/{MODEL}") is None


@pytest.mark.parametrize(
    ("model", "provider"), [("openai/gpt-6.2", None), (MODEL, "bedrock"), (f"vertex_ai/{MODEL}", None), (None, None)]
)
def test_other_providers_keep_their_own_api_key(model: str | None, provider: str | None, subscription: str) -> None:
    request: Final = {"api_key": API_KEY, "litellm_credential_name": subscription, "custom_llm_provider": provider}
    assert subscription_with_api_key(request, model) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["completion", "acompletion"])
@pytest.mark.parametrize("first_failure", [None, 500])
async def test_sdk_retries_do_not_resend_a_rate_limited_subscription(
    entry: str,
    first_failure: int | None,
    subscription: str,
    transport: tuple[respx.MockRouter, AsyncHTTPHandler],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "num_retries", 2)
    mocked, client = transport
    failures: Final = (
        () if first_failure is None else (httpx.Response(first_failure, json={"error": {"message": "No"}}),)
    )
    upstream: Final = mocked.post(MESSAGES_URL).mock(
        side_effect=[*failures, limited_response({"retry-after": "3600"}), message_response()]
    )
    await _call(entry, subscription, client)
    assert used_credentials(upstream) == [*("subscription" for _ in failures), "subscription", "api_key"]


@pytest.mark.asyncio
async def test_a_positional_model_spends_the_subscription(
    subscription: str, transport: tuple[respx.MockRouter, AsyncHTTPHandler]
) -> None:
    mocked, client = transport
    upstream: Final = mocked.post(MESSAGES_URL).mock(return_value=message_response())
    await litellm.acompletion(
        f"anthropic/{MODEL}", MESSAGES, api_key=API_KEY, litellm_credential_name=subscription, client=client
    )
    assert used_credentials(upstream) == ["subscription"]


@pytest.mark.asyncio
async def test_an_aliased_model_spends_the_subscription_then_the_api_key(
    subscription: str, transport: tuple[respx.MockRouter, AsyncHTTPHandler], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "model_alias_map", {"house-model": f"anthropic/{MODEL}"})
    mocked, _ = transport
    upstream: Final = mocked.post(MESSAGES_URL).mock(side_effect=[limited_response(), message_response()])
    litellm.completion(model="house-model", messages=MESSAGES, api_key=API_KEY, litellm_credential_name=subscription)
    assert used_credentials(upstream) == ["subscription", "api_key"]


class _BilledCosts(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.costs: Final[asyncio.Queue[object]] = asyncio.Queue()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.costs.put_nowait(kwargs["response_cost"])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("entry", ["acompletion", "messages"])
async def test_a_fallback_logged_through_the_proxys_logger_is_billed_at_the_api_key_price(
    entry: str,
    stream: bool,
    subscription: str,
    transport: tuple[respx.MockRouter, AsyncHTTPHandler],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    billed: Final = _BilledCosts()
    monkeypatch.setattr(litellm, "callbacks", [billed])
    mocked, client = transport
    upstream: Final = mocked.post(MESSAGES_URL).mock(
        side_effect=[limited_response(), streaming_response() if stream else message_response()]
    )
    call: Final = litellm.acompletion if entry == "acompletion" else litellm.anthropic.messages.acreate
    proxy_logger, _ = function_setup(
        "acompletion" if entry == "acompletion" else "anthropic_messages",
        Rules(),
        datetime.now(),
        model="claude",
        messages=MESSAGES,
        stream=stream,
        litellm_call_id=subscription,
    )
    response: Final = await call(
        model=f"anthropic/{MODEL}",
        messages=MESSAGES,
        max_tokens=16,
        stream=stream,
        api_key=API_KEY,
        litellm_credential_name=subscription,
        client=client,
        litellm_call_id=subscription,
        litellm_logging_obj=proxy_logger,
    )
    if stream:
        assert [chunk async for chunk in response]
    cost: Final = await asyncio.wait_for(billed.costs.get(), timeout=10)
    assert used_credentials(upstream) == ["subscription", "api_key"]
    assert isinstance(cost, float)
    assert cost > 0


def test_a_shorter_overlapping_limit_does_not_end_the_pause_early(subscription: str) -> None:
    now: Final = [1000.0]
    pauses: Final = SubscriptionPauses(clock=lambda: now[0])
    vendor: Final = litellm.RateLimitErrorCategory.VENDOR_RATE_LIMIT
    pauses.pause(subscription, _limited({"retry-after": "600"}, vendor))
    pauses.pause(subscription, _limited({"retry-after": "10"}, vendor))
    now[0] = 1500.0
    assert pauses.is_paused(subscription)
    now[0] = 1601.0
    assert not pauses.is_paused(subscription)


def test_an_api_key_credential_keeps_the_deployment_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="metered",
                credential_values={"api_key": "credential-api-key"},
                credential_info={"custom_llm_provider": "anthropic"},
            )
        ],
    )
    request: Final = {"api_key": API_KEY, "litellm_credential_name": "metered"}
    assert subscription_with_api_key(request, f"anthropic/{MODEL}") is None


@pytest.mark.asyncio
async def test_a_file_upload_keeps_the_deployment_api_key(
    subscription: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    uploaded: Final = {
        "id": "file_test",
        "type": "file",
        "filename": "note.txt",
        "mime_type": "text/plain",
        "size_bytes": 5,
        "created_at": "2026-01-01T00:00:00Z",
        "downloadable": False,
    }
    upstream: Final = respx_mock.post("https://api.anthropic.com/v1/files").mock(
        side_effect=lambda request: httpx.Response(
            404 if "authorization" in request.headers else 200,
            json={"type": "error", "error": {"type": "not_found_error", "message": "Not found"}}
            if "authorization" in request.headers
            else uploaded,
        )
    )
    file: Final = await litellm.acreate_file(
        file=("note.txt", b"hello", "text/plain"),
        purpose="user_data",
        custom_llm_provider="anthropic",
        api_key=API_KEY,
        litellm_credential_name=subscription,
    )
    assert (file.id, used_credentials(upstream)) == ("file_test", ["api_key"])
