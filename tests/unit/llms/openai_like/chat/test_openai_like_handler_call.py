import json
from collections.abc import Callable, Iterator
from typing import Final

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.openai_like.chat import handler_call

_KEY: Final = "<API_KEY>"
_MESSAGES: Final = [{"role": "user", "content": "hello"}]
_MODELS: Final = {"maritalk": "maritalk/sabia-3", "amazon_nova": "amazon_nova/nova-lite-v1"}
_BASES: Final = {"maritalk": "https://chat.maritaca.ai/api", "amazon_nova": "https://api.nova.amazon.com/v1"}


def _answer(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "upstream-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
        request=request,
    )


@pytest.fixture(autouse=True)
def _own_client_cache() -> Iterator[None]:
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def _answer_with(monkeypatch: pytest.MonkeyPatch, handle_request: "Callable[[httpx.Request], httpx.Response]") -> None:
    """Makes `handle_request` answer every call litellm sends with a client of its own."""
    own_client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handle_request)))
    litellm.in_memory_llm_clients_cache.set_cache(
        key="httpx_clientssl_verify_None", value=own_client, loop_bound=False
    )
    monkeypatch.setattr(litellm, "module_level_client", own_client)
    monkeypatch.setattr(handler_call, "new_sync_client", lambda timeout: own_client)


@pytest.mark.parametrize("provider", ["maritalk", "amazon_nova"])
def test_handler_call_sends_the_request_the_openai_like_handler_sent(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: Final[list[httpx.Request]] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _answer(request)

    _answer_with(monkeypatch, handle_request)

    response: Final = litellm.completion(model=_MODELS[provider], messages=_MESSAGES, max_tokens=5, api_key=_KEY)

    assert response.choices[0].message.content == "hi"
    assert len(requests) == 1
    assert str(requests[0].url) == f"{_BASES[provider]}/chat/completions"
    assert requests[0].headers["authorization"] == f"Bearer {_KEY}"
    assert json.loads(requests[0].content) == {
        "model": _MODELS[provider].split("/", 1)[1],
        "messages": _MESSAGES,
        "max_tokens": 5,
        "stream": False,
    }


@pytest.mark.parametrize("provider", ["maritalk", "amazon_nova"])
def test_handler_call_raises_a_refused_connection_as_an_internal_server_error(provider: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    _answer_with(monkeypatch, refuse)

    with pytest.raises(litellm.InternalServerError):
        litellm.completion(model=_MODELS[provider], messages=_MESSAGES, api_key=_KEY, num_retries=0)


@pytest.mark.parametrize("provider", ["maritalk", "amazon_nova"])
def test_handler_call_errors_carry_no_provider_response_headers(provider: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def reject(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "slow down"}, headers={"retry-after": "7"}, request=request)

    _answer_with(monkeypatch, reject)

    with pytest.raises(litellm.RateLimitError) as raised:
        litellm.completion(model=_MODELS[provider], messages=_MESSAGES, api_key=_KEY, num_retries=0)

    assert "retry-after" not in raised.value.response.headers


@pytest.mark.parametrize("provider", ["maritalk", "amazon_nova"])
async def test_handler_call_answers_acompletion_through_the_sync_client(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer_with(monkeypatch, _answer)

    response: Final = await litellm.acompletion(model=_MODELS[provider], messages=_MESSAGES, api_key=_KEY)

    assert response.choices[0].message.content == "hi"


@pytest.mark.parametrize("provider", ["maritalk", "amazon_nova"])
@pytest.mark.parametrize("stream", [False, True])
def test_handler_call_ignores_a_caller_client(provider: str, stream: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError("the caller's client sent the request")

    requests: Final[list[httpx.Request]] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _answer(request)

    _answer_with(monkeypatch, handle_request)

    response: Final = litellm.completion(
        model=_MODELS[provider],
        messages=_MESSAGES,
        api_key=_KEY,
        stream=stream,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(refuse))),
        num_retries=0,
    )
    if stream:
        list(response)

    assert len(requests) == 1


@pytest.mark.parametrize("provider", ["maritalk", "amazon_nova"])
def test_handler_call_sends_each_sync_call_with_a_new_client(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: Final[list[HTTPHandler]] = []

    def build(timeout: float | httpx.Timeout) -> HTTPHandler:
        built.append(HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_answer))))
        return built[-1]

    monkeypatch.setattr(handler_call, "new_sync_client", build)

    litellm.completion(model=_MODELS[provider], messages=_MESSAGES, api_key=_KEY)
    litellm.completion(model=_MODELS[provider], messages=_MESSAGES, api_key=_KEY, ssl_verify=False)

    assert len(built) == 2
    assert built[0] is not built[1]


@pytest.mark.parametrize("provider", ["maritalk", "amazon_nova"])
def test_handler_call_lets_extra_body_set_the_stream_field_of_a_sync_stream(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies: Final[list[dict[str, object]]] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _answer(request)

    _answer_with(monkeypatch, handle_request)

    list(
        litellm.completion(
            model=_MODELS[provider], messages=_MESSAGES, api_key=_KEY, stream=True, extra_body={"stream": False}
        )
    )

    assert [body["stream"] for body in bodies] == [False]


def test_maritalk_sends_a_key_that_is_not_a_string_as_its_text(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: Final[list[httpx.Request]] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _answer(request)

    _answer_with(monkeypatch, handle_request)
    monkeypatch.setattr(litellm, "maritalk_key", 12345)

    litellm.completion(model=_MODELS["maritalk"], messages=_MESSAGES)

    assert [request.headers["authorization"] for request in requests] == ["Bearer 12345"]
