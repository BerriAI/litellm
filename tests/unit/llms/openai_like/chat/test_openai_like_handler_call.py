import json
from typing import Final

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import HTTPHandler

_KEY: Final = "mock-key"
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


def _client(handle_request: "httpx.MockTransport | None" = None) -> HTTPHandler:
    return HTTPHandler(client=httpx.Client(transport=handle_request or httpx.MockTransport(_answer)))


@pytest.mark.parametrize("provider", ["maritalk", "amazon_nova"])
def test_handler_call_sends_the_request_the_openai_like_handler_sent(provider: str) -> None:
    requests: Final[list[httpx.Request]] = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _answer(request)

    response: Final = litellm.completion(
        model=_MODELS[provider],
        messages=_MESSAGES,
        max_tokens=5,
        api_key=_KEY,
        client=_client(httpx.MockTransport(handle_request)),
    )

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
def test_handler_call_raises_a_refused_connection_as_an_internal_server_error(provider: str) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(litellm.InternalServerError):
        litellm.completion(
            model=_MODELS[provider],
            messages=_MESSAGES,
            api_key=_KEY,
            client=_client(httpx.MockTransport(refuse)),
            num_retries=0,
        )


@pytest.mark.parametrize("provider", ["maritalk", "amazon_nova"])
def test_handler_call_errors_carry_no_provider_response_headers(provider: str) -> None:
    def reject(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "slow down"}, headers={"retry-after": "7"}, request=request)

    with pytest.raises(litellm.RateLimitError) as raised:
        litellm.completion(
            model=_MODELS[provider],
            messages=_MESSAGES,
            api_key=_KEY,
            client=_client(httpx.MockTransport(reject)),
            num_retries=0,
        )

    assert "retry-after" not in raised.value.response.headers


@pytest.mark.parametrize("provider", ["maritalk", "amazon_nova"])
async def test_handler_call_answers_acompletion_through_the_sync_client(provider: str) -> None:
    response: Final = await litellm.acompletion(
        model=_MODELS[provider], messages=_MESSAGES, api_key=_KEY, client=_client()
    )

    assert response.choices[0].message.content == "hi"
