import asyncio
import copy
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Final, cast

import httpx
import pytest
import respx

import litellm
from litellm.types.utils import ModelResponse

msg1 = [{"role": "user", "content": "hi 1"}]
msg2 = [{"role": "user", "content": "hi 2"}]


def test_batch_completion_return_exceptions_true(respx_mock: respx.MockRouter):
    """Test batch_completion's return_exceptions.

    With an invalid API key, we expect an error to be returned rather than raised.
    The error type may be AuthenticationError (from API) or InternalServerError
    (from connection issues), depending on network conditions.
    """
    respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            401,
            json={
                "error": {
                    "message": "Incorrect API key provided: sk_xxx.",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
        )
    )
    res = litellm.batch_completion(
        model="gpt-3.5-turbo",
        messages=[msg1, msg2],
        api_key="sk_xxx",
    )

    assert isinstance(
        res[0],
        (
            litellm.exceptions.AuthenticationError,
            litellm.exceptions.InternalServerError,
        ),
    ), f"Expected AuthenticationError or InternalServerError, got {type(res[0])}"


def test_batch_completion_returns_one_response_per_message(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-batch",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "batch answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )
    responses: Final[list[ModelResponse]] = cast(
        list[ModelResponse],
        litellm.batch_completion(
            model="openai/gpt-4o-mini",
            messages=[
                [{"role": "user", "content": "first prompt"}],
                [{"role": "user", "content": "second prompt"}],
            ],
            api_key="test-key",
            max_workers=1,
        ),
    )

    request_bodies: Final = tuple(json.loads(call.request.content) for call in route.calls)
    assert route.call_count == 2
    assert tuple(body["messages"][0]["content"] for body in request_bodies) == (
        "first prompt",
        "second prompt",
    )
    assert tuple(response.choices[0].message.content for response in responses) == (
        "batch answer",
        "batch answer",
    )


def _chat_reply(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-deployment",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def test_completion_with_model_list_returns_the_first_deployment_that_succeeds(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    failing: Final = respx_mock.post("https://failing.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "bad key", "type": "invalid_request_error"}})
    )
    healthy: Final = respx_mock.post("https://healthy.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the healthy deployment")
    )
    other_group: Final = respx_mock.post("https://other-group.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from another model group")
    )
    model_list: Final = [
        {
            "model_name": "mistral-7b-instruct",
            "litellm_params": {
                "model": "openai/failing-model",
                "api_base": "https://failing.deployment.test/v1",
                "api_key": "failing-key",
            },
        },
        {
            "model_name": "mistral-7b-instruct",
            "litellm_params": {
                "model": "openai/healthy-model",
                "api_base": "https://healthy.deployment.test/v1",
                "api_key": "healthy-key",
            },
        },
        {
            "model_name": "another-group",
            "litellm_params": {
                "model": "openai/other-model",
                "api_base": "https://other-group.deployment.test/v1",
                "api_key": "other-key",
            },
        },
    ]

    response: Final = cast(
        ModelResponse,
        litellm.completion(
            model="mistral-7b-instruct",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            model_list=model_list,
            max_retries=0,
        ),
    )

    assert response.choices[0].message.content == "from the healthy deployment"
    assert (failing.call_count, healthy.call_count, other_group.call_count) == (1, 1, 0)
    assert json.loads(healthy.calls[0].request.content)["model"] == "healthy-model"
    assert healthy.calls[0].request.headers["authorization"] == "Bearer healthy-key"


def test_deployments_of_the_same_model_each_count_toward_the_answer(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    region_a: Final = respx_mock.post("https://region-a.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from region a")
    )
    region_b: Final = respx_mock.post("https://region-b.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(503, json={"error": {"message": "overloaded"}})
    )
    model_list: Final = [
        {
            "model_name": "chat",
            "litellm_params": {
                "model": "openai/shared-model",
                "api_base": "https://region-a.deployment.test/v1",
                "api_key": "region-a-key",
            },
        },
        {
            "model_name": "chat",
            "litellm_params": {
                "model": "openai/shared-model",
                "api_base": "https://region-b.deployment.test/v1",
                "api_key": "region-b-key",
            },
        },
    ]

    response: Final = cast(
        ModelResponse,
        litellm.completion(
            model="chat",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            model_list=model_list,
            max_retries=0,
        ),
    )

    assert response.choices[0].message.content == "from region a"
    assert (region_a.call_count, region_b.call_count) == (1, 1)


def test_a_reused_model_list_sends_each_call_its_own_request(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    deployment: Final = respx_mock.post("https://healthy.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("ok")
    )
    model_list: Final = [
        {
            "model_name": "mistral-7b-instruct",
            "litellm_params": {
                "model": "openai/healthy-model",
                "api_base": "https://healthy.deployment.test/v1",
                "api_key": "healthy-key",
            },
        },
    ]
    unchanged_model_list: Final = copy.deepcopy(model_list)
    first_request: Final = {"messages": [{"role": "user", "content": "apple"}], "temperature": 0.2}
    second_request: Final = {"messages": [{"role": "user", "content": "banana"}], "temperature": 0.7}

    for request in (first_request, second_request):
        litellm.completion(model="mistral-7b-instruct", model_list=model_list, max_retries=0, **request)

    sent: Final = [json.loads(call.request.content) for call in deployment.calls]
    assert [(body["messages"], body["temperature"]) for body in sent] == [
        (first_request["messages"], 0.2),
        (second_request["messages"], 0.7),
    ]
    assert model_list == unchanged_model_list


def test_a_deployment_without_an_api_key_does_not_borrow_another_deployments_key(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    first: Final = respx_mock.post("https://first.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": {"message": "unavailable"}})
    )
    second: Final = respx_mock.post("https://second.deployment.test/v1/chat/completions").mock(
        return_value=_chat_reply("from the second deployment")
    )
    model_list: Final = [
        {
            "model_name": "mistral-7b-instruct",
            "litellm_params": {
                "model": "openai/first-model",
                "api_base": "https://first.deployment.test/v1",
                "api_key": "first-key",
            },
        },
        {
            "model_name": "mistral-7b-instruct",
            "litellm_params": {"model": "openai/second-model", "api_base": "https://second.deployment.test/v1"},
        },
    ]

    litellm.completion(
        model="mistral-7b-instruct",
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
        model_list=model_list,
        max_retries=0,
    )

    assert first.calls[0].request.headers["authorization"] == "Bearer first-key"
    assert second.calls[0].request.headers["authorization"] == "Bearer env-key"


def _deployment(name: str, host: str) -> dict[str, object]:
    return {
        "model_name": name,
        "litellm_params": {"model": "openai/shared-model", "api_base": f"https://{host}/v1", "api_key": f"{host}-key"},
    }


async def test_async_model_list_answers_from_a_same_model_deployment_after_another_fails(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    revoked: Final = respx_mock.post("https://revoked.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})
    )

    async def slow_reply(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        return _chat_reply("from the healthy deployment")

    healthy: Final = respx_mock.post("https://healthy.deployment.test/v1/chat/completions").mock(side_effect=slow_reply)

    response: Final = await litellm.acompletion(
        model="openai/chat",
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
        model_list=[
            _deployment("openai/chat", "revoked.deployment.test"),
            _deployment("openai/chat", "healthy.deployment.test"),
        ],
        max_retries=0,
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "from the healthy deployment"
    assert (revoked.call_count, healthy.call_count) == (1, 1)


async def test_async_model_list_accepts_a_model_name_without_a_provider(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://healthy.deployment.test/v1/chat/completions").mock(return_value=_chat_reply("ok"))

    response: Final = await litellm.acompletion(
        model="chat",
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
        model_list=[_deployment("chat", "healthy.deployment.test")],
        max_retries=0,
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "ok"


async def test_async_model_list_raises_the_last_deployments_error_when_every_deployment_fails(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://revoked.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})
    )
    respx_mock.post("https://limited.deployment.test/v1/chat/completions").mock(
        return_value=httpx.Response(429, json={"error": {"message": "Rate limit reached"}})
    )

    with pytest.raises(litellm.RateLimitError):
        await litellm.acompletion(
            model="chat",
            messages=[{"role": "user", "content": "Hey, how's it going?"}],
            model_list=[_deployment("chat", "revoked.deployment.test"), _deployment("chat", "limited.deployment.test")],
            max_retries=0,
        )


class _ClosableStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed: Final = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        chunk: Final = {
            "id": "chatcmpl-deployment",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"content": "streamed"}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()

    async def aclose(self) -> None:
        self.closed.set()


async def test_async_streaming_model_list_closes_every_stream_it_does_not_return(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    hosts: Final = ("first.deployment.test", "second.deployment.test")
    streams: Final = {host: _ClosableStream() for host in hosts}
    both_called: Final = asyncio.Barrier(len(hosts))

    def answer_with(stream: _ClosableStream) -> Callable[[httpx.Request], Awaitable[httpx.Response]]:
        async def reply(request: httpx.Request) -> httpx.Response:
            await both_called.wait()
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

        return reply

    for host in hosts:
        respx_mock.post(f"https://{host}/v1/chat/completions").mock(side_effect=answer_with(streams[host]))

    response: Final = await litellm.acompletion(
        model="chat",
        messages=[{"role": "user", "content": "Hey, how's it going?"}],
        model_list=[_deployment("chat", host) for host in hosts],
        stream=True,
        max_retries=0,
    )

    assert [stream.closed.is_set() for stream in streams.values()].count(False) == 1
    assert "".join([chunk.choices[0].delta.content or "" async for chunk in response]) == "streamed"


async def _complete(acompletion: bool, request: Mapping[str, object]) -> object:
    return await litellm.acompletion(**request) if acompletion else litellm.completion(**request)


@pytest.mark.parametrize("acompletion", [False, True])
@pytest.mark.parametrize(
    "model_list",
    [
        [{"model_name": "other", "litellm_params": {"model": "openai/shared-model"}}],
        [{"model_name": "chat", "litellm_params": {"modle": "openai/shared-model"}}],
    ],
    ids=["no deployment of the model", "deployment without a model"],
)
async def test_model_list_without_a_usable_deployment_is_a_bad_request(
    acompletion: bool, model_list: list[dict[str, object]]
) -> None:
    request: Final = {"model": "chat", "messages": [{"role": "user", "content": "hi"}], "model_list": model_list}

    with pytest.raises(litellm.BadRequestError):
        await _complete(acompletion, request)
