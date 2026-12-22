"""
Tests that client headers are forwarded to the provider on the OpenAI
text completion path.

Regression tests for https://github.com/BerriAI/litellm/issues/27410
"""


import json
import threading
from collections.abc import Iterator
from typing import Final

import httpx
import pytest
import respx
from httpx import Response


import litellm
from litellm import Router, atext_completion, text_completion


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")


@pytest.fixture
def mock_completions_endpoint():
    return respx.post("https://api.openai.com/v1/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "cmpl-test123",
                "object": "text_completion",
                "created": 1677652288,
                "model": "gpt-3.5-turbo-instruct",
                "choices": [
                    {
                        "text": "hi",
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )
    )


@respx.mock
def test_completion_forwards_client_headers_to_provider(mock_completions_endpoint):
    text_completion(
        model="gpt-3.5-turbo-instruct",
        prompt="hello",
        max_tokens=5,
        headers={"x-mycorp-llmcall-id": "abc-123"},
    )

    request_headers = mock_completions_endpoint.calls.last.request.headers
    assert request_headers["x-mycorp-llmcall-id"] == "abc-123"


@respx.mock
def test_completion_forwards_extra_headers_to_provider(mock_completions_endpoint):
    text_completion(
        model="gpt-3.5-turbo-instruct",
        prompt="hello",
        max_tokens=5,
        extra_headers={"x-mycorp-llmcall-id": "abc-123"},
    )

    request_headers = mock_completions_endpoint.calls.last.request.headers
    assert request_headers["x-mycorp-llmcall-id"] == "abc-123"


@respx.mock
async def test_acompletion_forwards_client_headers_to_provider(
    mock_completions_endpoint, monkeypatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    await atext_completion(
        model="gpt-3.5-turbo-instruct",
        prompt="hello",
        max_tokens=5,
        headers={"x-mycorp-llmcall-id": "abc-123"},
    )

    request_headers = mock_completions_endpoint.calls.last.request.headers
    assert request_headers["x-mycorp-llmcall-id"] == "abc-123"


_REJECTION_BODY: Final = '{"error":{"message":"bad prompt","type":"invalid_request_error"}}'


@pytest.fixture
def rejected_completions_endpoint():
    return respx.post("https://api.openai.com/v1/completions").mock(
        return_value=Response(
            400,
            content=_REJECTION_BODY,
            headers={"x-request-id": "req-1", "content-type": "application/json"},
        )
    )


def _assert_carries_the_upstream_rejection(rejected: litellm.BadRequestError) -> None:
    assert rejected.status_code == 400
    assert rejected.litellm_response_headers["x-request-id"] == "req-1"
    assert rejected.response.text == _REJECTION_BODY
    assert rejected.response.json() == json.loads(_REJECTION_BODY)
    assert rejected.response.headers["x-request-id"] == "req-1"


@respx.mock
def test_completion_surfaces_the_status_and_headers_of_a_rejected_request(rejected_completions_endpoint):
    with pytest.raises(litellm.BadRequestError) as rejected:
        text_completion(model="gpt-3.5-turbo-instruct", prompt="hello")

    _assert_carries_the_upstream_rejection(rejected.value)


@respx.mock
def test_streaming_completion_surfaces_the_status_and_headers_of_a_rejected_request(rejected_completions_endpoint):
    with pytest.raises(litellm.BadRequestError) as rejected:
        list(text_completion(model="gpt-3.5-turbo-instruct", prompt="hello", stream=True))

    _assert_carries_the_upstream_rejection(rejected.value)


@pytest.mark.parametrize("stream", (False, True))
@respx.mock
def test_completion_rejection_names_the_param_and_plain_message_the_provider_sent(stream: bool) -> None:
    respx.post("https://api.openai.com/v1/completions").mock(
        return_value=Response(
            400,
            json={
                "error": {
                    "message": "max_tokens must be at least 1",
                    "type": "invalid_request_error",
                    "param": "max_tokens",
                }
            },
        )
    )

    with pytest.raises(litellm.BadRequestError) as rejected:
        list(text_completion(model="gpt-3.5-turbo-instruct", prompt="hello", stream=stream))

    assert rejected.value.param == "max_tokens"
    assert rejected.value.message == "litellm.BadRequestError: Text-completion-openaiException - max_tokens must be at least 1"


@respx.mock
async def test_acompletion_surfaces_the_status_and_headers_of_a_rejected_request(
    rejected_completions_endpoint, monkeypatch
):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with pytest.raises(litellm.BadRequestError) as rejected:
        await atext_completion(model="gpt-3.5-turbo-instruct", prompt="hello")

    _assert_carries_the_upstream_rejection(rejected.value)


@respx.mock
async def test_async_streaming_completion_reports_an_error_event_sent_mid_stream(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx.post("https://api.openai.com/v1/completions").mock(
        return_value=Response(
            200,
            text='data: {"error": {"message": "upstream overloaded", "type": "server_error"}}\n\n',
            headers={"content-type": "text/event-stream"},
        )
    )
    with pytest.raises(litellm.InternalServerError) as failed:
        async for _ in await atext_completion(model="gpt-3.5-turbo-instruct", prompt="hello", stream=True):
            pass

    assert failed.value.status_code == 500
    assert "upstream overloaded" in str(failed.value)


@respx.mock
def test_completion_openai_prompt_array_sends_both_prompts() -> None:
    route: Final = respx.post("https://api.openai.com/v1/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "cmpl-test123",
                "object": "text_completion",
                "created": 1677652288,
                "model": "gpt-3.5-turbo-instruct",
                "choices": [
                    {"text": "first answer", "index": 0, "logprobs": None, "finish_reason": "stop"},
                    {"text": "second answer", "index": 1, "logprobs": None, "finish_reason": "stop"},
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
            },
        )
    )

    response: Final = text_completion(
        model="gpt-3.5-turbo-instruct",
        prompt=["first prompt", "second prompt"],
        max_tokens=5,
    )

    body: Final = json.loads(route.calls.last.request.read())
    assert body["prompt"] == ["first prompt", "second prompt"]
    assert [choice.text for choice in response.choices] == ["first answer", "second answer"]


@respx.mock
def test_completion_text_003_token_prompt_array_returns_one_choice_per_prompt() -> None:
    token_prompts: Final = [[2061, 338, 262, 6193, 287, 14362, 30], [2437, 318, 9502, 30]]
    route: Final = respx.post("https://api.fireworks.ai/inference/v1/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "cmpl-token-prompts",
                "object": "text_completion",
                "created": 1677652288,
                "model": "accounts/fireworks/models/glm-5p3-flash",
                "choices": [
                    {"text": "sunny", "index": 0, "logprobs": None, "finish_reason": "length"},
                    {"text": "rainy", "index": 1, "logprobs": None, "finish_reason": "length"},
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
            },
        )
    )

    response: Final = text_completion(
        model="text-completion-openai/accounts/fireworks/models/glm-5p3-flash",
        api_base="https://api.fireworks.ai/inference/v1",
        api_key="fireworks-test-key",
        prompt=token_prompts,
        max_tokens=5,
    )

    body: Final = json.loads(route.calls.last.request.read())
    assert body["prompt"] == token_prompts
    assert body["model"] == "accounts/fireworks/models/glm-5p3-flash"
    assert [(choice.index, choice.text) for choice in response.choices] == [(0, "sunny"), (1, "rainy")]


@respx.mock
def test_text_completion_with_echo_returns_prompt_and_token_logprobs() -> None:
    route: Final = respx.post("https://api.openai.com/v1/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "cmpl-test123",
                "object": "text_completion",
                "created": 1677652288,
                "model": "gpt-3.5-turbo-instruct",
                "choices": [
                    {
                        "text": "hello world",
                        "index": 0,
                        "logprobs": {"tokens": ["hello", " world"], "token_logprobs": [-0.1, -0.2]},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    response: Final = text_completion(
        model="gpt-3.5-turbo-instruct",
        prompt="hello",
        max_tokens=1,
        echo=True,
        logprobs=1,
    )

    body: Final = json.loads(route.calls.last.request.read())
    assert body["echo"] is True
    assert response.choices[0].text == "hello world"
    assert response.choices[0].logprobs.token_logprobs == [-0.1, -0.2]


@respx.mock
def test_completion_openai_engine_selects_the_engine_model(mock_completions_endpoint) -> None:
    response: Final = text_completion(engine="gpt-3.5-turbo-instruct", prompt="hello", max_tokens=5)

    request_body: Final = json.loads(mock_completions_endpoint.calls.last.request.read())
    assert request_body["model"] == "gpt-3.5-turbo-instruct"
    assert response.model == "gpt-3.5-turbo-instruct"


@respx.mock
def test_completion_openai_engine_and_model_uses_the_explicit_model(mock_completions_endpoint) -> None:
    response: Final = text_completion(
        model="gpt-3.5-turbo-instruct",
        engine="unused-engine",
        prompt="hello",
        max_tokens=5,
    )

    request_body: Final = json.loads(mock_completions_endpoint.calls.last.request.read())
    assert request_body["model"] == "gpt-3.5-turbo-instruct"
    assert response.model == "gpt-3.5-turbo-instruct"


@respx.mock
async def test_async_text_completion_stream_returns_text_and_one_finish_reason(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx.post("https://api.openai.com/v1/completions").mock(
        return_value=Response(
            200,
            text=(
                'data: {"id":"cmpl-stream","object":"text_completion","created":1,"model":"gpt-3.5-turbo-instruct","choices":[{"index":0,"text":"hello","finish_reason":null}]}\n\n'
                'data: {"id":"cmpl-stream","object":"text_completion","created":1,"model":"gpt-3.5-turbo-instruct","choices":[{"index":0,"text":"","finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ),
            headers={"content-type": "text/event-stream"},
        )
    )

    stream: Final = await atext_completion(
        model="gpt-3.5-turbo-instruct", prompt="say hello", stream=True, max_tokens=5
    )
    chunks: Final = [chunk async for chunk in stream]

    assert [chunk.choices[0].text for chunk in chunks if chunk.choices[0].text] == ["hello"]
    assert tuple(
        chunk.choices[0].finish_reason
        for chunk in chunks
        if chunk.choices[0].finish_reason is not None
    ) == ("stop",)
    assert len(route.calls) == 1


@respx.mock
async def test_async_text_completion_chat_model_stream_builds_chat_chunks(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(
            200,
            text=(
                'data: {"id":"chatcmpl-stream","object":"chat.completion.chunk","created":1,"model":"gpt-3.5-turbo","choices":[{"index":0,"delta":{"role":"assistant","content":"hello"},"finish_reason":null}]}\n\n'
                'data: {"id":"chatcmpl-stream","object":"chat.completion.chunk","created":1,"model":"gpt-3.5-turbo","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ),
            headers={"content-type": "text/event-stream"},
        )
    )

    stream: Final = await atext_completion(
        model="gpt-3.5-turbo", prompt="say hello", stream=True, max_tokens=5
    )
    chunks: Final = [chunk async for chunk in stream]
    response: Final = litellm.stream_chunk_builder(chunks=chunks)

    assert response.choices[0].text == "hello"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (0, 1)
    assert litellm.completion_cost(
        completion_response=response,
        custom_cost_per_token={"input_cost_per_token": 5e-07, "output_cost_per_token": 1.5e-06},
    ) == pytest.approx(1 * 1.5e-06)
    assert tuple(
        chunk.choices[0].finish_reason
        for chunk in chunks
        if chunk.choices[0].finish_reason is not None
    ) == ("stop",)
    assert len(route.calls) == 1


@respx.mock
def test_text_completion_stream_forwards_stream_options_and_usage(monkeypatch):
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx.post("https://api.openai.com/v1/completions").mock(
        return_value=Response(
            200,
            text=(
                'data: {"id":"cmpl-stream","object":"text_completion","created":1,"model":"gpt-3.5-turbo-instruct","choices":[{"index":0,"text":"hello","finish_reason":null}]}\n\n'
                'data: {"id":"cmpl-stream","object":"text_completion","created":1,"model":"gpt-3.5-turbo-instruct","choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}\n\n'
                "data: [DONE]\n\n"
            ),
            headers={"content-type": "text/event-stream"},
        )
    )

    chunks: Final = list(
        text_completion(
            model="gpt-3.5-turbo-instruct",
            prompt="say hello",
            stream=True,
            stream_options={"include_usage": True},
        )
    )

    assert tuple(chunk.choices[0].text for chunk in chunks[:-1]) == ("hello", None)
    assert chunks[-1].choices == []
    assert tuple(chunk.usage for chunk in chunks[:-1]) == (None, None)
    assert (chunks[-1].usage.prompt_tokens, chunks[-1].usage.completion_tokens, chunks[-1].usage.total_tokens) == (
        2,
        1,
        3,
    )
    assert json.loads(route.calls[0].request.content)["stream_options"] == {
        "include_usage": True
    }


class _ClosableBody(httpx.SyncByteStream):
    def __init__(self, events: tuple[bytes, ...]) -> None:
        self._events: Final = events
        self.closed: Final = threading.Event()

    def __iter__(self) -> Iterator[bytes]:
        yield from self._events

    def close(self) -> None:
        self.closed.set()


@respx.mock
def test_closing_a_text_completion_stream_after_its_first_chunk_closes_the_provider_response() -> None:
    body: Final = _ClosableBody(
        (
            b'data: {"id":"cmpl-1","object":"text_completion","created":1,"model":"served",'
            b'"choices":[{"index":0,"text":"Paris","finish_reason":null,"logprobs":null}]}\n\n',
            b'data: {"id":"cmpl-1","object":"text_completion","created":1,"model":"served",'
            b'"choices":[{"index":0,"text":" is","finish_reason":null,"logprobs":null}]}\n\n',
            b"data: [DONE]\n\n",
        )
    )
    respx.post("http://provider.test/v1/completions").mock(
        return_value=Response(200, headers={"content-type": "text/event-stream"}, stream=body)
    )
    stream: Final = litellm.completion(
        model="text-completion-openai/served",
        api_base="http://provider.test/v1",
        api_key="<API_KEY>",
        messages=[{"role": "user", "content": "The capital of France is"}],
        stream=True,
    )

    _ = next(stream)
    assert not body.closed.is_set()
    stream.close()

    assert body.closed.is_set()


_TOOLS: Final = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
_COMPLETION: Final = {
    "id": "cmpl-1",
    "object": "text_completion",
    "created": 1,
    "model": "served",
    "choices": [{"index": 0, "text": "Paris", "finish_reason": "stop", "logprobs": None}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
}


@pytest.mark.parametrize("model", ("hosted_vllm/served", "together_ai/served", "text-completion-openai/served"))
@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("response_format", {"type": "json_object"}),
        ("tools", _TOOLS),
        ("tool_choice", "auto"),
        ("functions", [{"name": "lookup", "parameters": {"type": "object"}}]),
        ("function_call", "auto"),
        ("top_logprobs", 2),
    ),
)
@respx.mock
def test_text_completion_sends_a_field_the_sdk_has_no_keyword_for_in_the_body(
    model: str, field: str, value: object
) -> None:
    route: Final = respx.post("http://provider.test/v1/completions").mock(return_value=Response(200, json=_COMPLETION))

    response: Final = text_completion(
        model=model,
        api_base="http://provider.test/v1",
        api_key="sk-test",
        prompt="The capital of France is",
        max_tokens=4,
        **{field: value},
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body[field] == value
    assert (body["prompt"], body["max_tokens"]) == ("The capital of France is", 4)
    assert response.choices[0].text == "Paris"


@respx.mock
async def test_async_text_completion_keeps_the_callers_extra_body_next_to_a_body_only_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx.post("http://provider.test/v1/completions").mock(return_value=Response(200, json=_COMPLETION))

    await atext_completion(
        model="hosted_vllm/served",
        api_base="http://provider.test/v1",
        api_key="sk-test",
        prompt="The capital of France is",
        response_format={"type": "json_object"},
        extra_body={"min_tokens": 1},
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert (body["response_format"], body["min_tokens"]) == ({"type": "json_object"}, 1)


@respx.mock
def test_text_completion_stream_sends_a_body_only_field_and_still_streams() -> None:
    route: Final = respx.post("http://provider.test/v1/completions").mock(
        return_value=Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                'data: {"id":"cmpl-1","object":"text_completion","created":1,"model":"served",'
                '"choices":[{"index":0,"text":"Paris","finish_reason":"stop","logprobs":null}]}\n\n'
                "data: [DONE]\n\n"
            ),
        )
    )

    stream: Final = text_completion(
        model="hosted_vllm/served",
        api_base="http://provider.test/v1",
        api_key="sk-test",
        prompt="The capital of France is",
        response_format={"type": "json_object"},
        stream=True,
    )

    assert "".join(chunk.choices[0].text or "" for chunk in stream) == "Paris"
    body: Final = json.loads(route.calls.last.request.content)
    assert (body["response_format"], body["stream"]) == ({"type": "json_object"}, True)


def _text_sse(*texts: str) -> Response:
    chunks: Final = tuple(
        {
            "id": "cmpl-stream",
            "object": "text_completion",
            "created": 1,
            "model": "backup",
            "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}],
        }
        for text, finish_reason in (*((text, None) for text in texts), ("", "stop"))
    )
    return Response(
        200,
        text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
    )


def _refusing_primary_with_backup(provider: str) -> Router:
    return Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": f"{provider}/{name}",
                    "api_key": "<API_KEY>",
                    "api_base": f"https://{name}.example.com/v1",
                },
            }
            for name in ("primary", "backup")
        ],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=1,
        retry_after=0,
    )


@pytest.mark.parametrize("asynchronous", (True, False), ids=("async", "sync"))
@pytest.mark.parametrize("provider", ("openai", "text-completion-openai", "hosted_vllm"))
@respx.mock
async def test_a_text_stream_the_provider_refuses_to_open_is_retried_and_falls_back(
    provider: str, asynchronous: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    refused: Final = respx.post("https://primary.example.com/v1/completions").mock(
        return_value=Response(503, json={"error": {"message": "overloaded", "type": "server_error"}})
    )
    served: Final = respx.post("https://backup.example.com/v1/completions").mock(return_value=_text_sse("hel", "lo"))
    router: Final = _refusing_primary_with_backup(provider)
    try:
        chunks: Final = (
            [chunk async for chunk in await router.atext_completion(model="primary", prompt="hi", stream=True)]
            if asynchronous
            else list(router.text_completion(model="primary", prompt="hi", stream=True))
        )
    finally:
        router.retire()

    assert "".join(chunk.choices[0].text or "" for chunk in chunks) == "hello"
    assert (refused.call_count, served.call_count) == (2, 1)


@respx.mock
async def test_a_text_stream_the_provider_refuses_to_open_raises_before_the_stream_is_handed_out(
    rejected_completions_endpoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with pytest.raises(litellm.BadRequestError) as rejected:
        await atext_completion(model="gpt-3.5-turbo-instruct", prompt="hello", stream=True)

    _assert_carries_the_upstream_rejection(rejected.value)
