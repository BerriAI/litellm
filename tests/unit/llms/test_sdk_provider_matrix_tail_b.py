import json
import os
import re
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.types.llms.openai import HttpxBinaryResponseContent, ResponsesAPIResponse
from litellm.types.rerank import RerankResponse
from litellm.types.utils import EmbeddingResponse, ImageResponse, ModelResponse, TranscriptionResponse
from tests._support.sdk_blackbox import (
    disable_aiohttp_transport,
    openai_chat_response,
    openai_embedding_response,
    openai_sse_response,
)

API_KEY: Final = "test-api-key"
BEARER: Final = f"Bearer {API_KEY}"
MESSAGES: Final = ({"role": "user", "content": "hi"},)
TOOLS: Final = (
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    },
)
TOOL_CALLS: Final = (
    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
)
ERROR_CASES: Final = (
    pytest.param(401, litellm.exceptions.AuthenticationError, id="401"),
    pytest.param(429, litellm.exceptions.RateLimitError, id="429"),
    pytest.param(500, litellm.exceptions.InternalServerError, id="500"),
)
OPENAI_EMBEDDINGS_URL: Final = "https://api.openai.com/v1/embeddings"
EMBEDDING_CONFIG: Final = {"api_key": API_KEY}


@pytest.fixture(autouse=True)
def isolated_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    for name in tuple(os.environ):
        if name.endswith(("_API_BASE", "_BASE_URL", "_API_KEY", "_TOKEN")):
            monkeypatch.delenv(name)
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "drop_params", False)


def _body(route: respx.Route, index: int = 0) -> object:
    return json.loads(route.calls[index].request.content)


def _upstream_error(status: int) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": f"upstream said {status}"}})


def _assert_mapped(error: BaseException, expected: type[Exception], status: int, provider: str) -> None:
    assert type(error) is expected, repr(error)
    assert getattr(error, "status_code", None) == status
    assert getattr(error, "llm_provider", None) == provider


def _messages() -> list[Mapping[str, str]]:
    return [dict(message) for message in MESSAGES]


OPENAI_COMPATIBLE_CHAT: Final = (
    ("hyperbolic", "https://api.hyperbolic.ai/inference/v1/chat/completions", True),
    ("inception", "https://api.inceptionlabs.ai/v1/chat/completions", True),
    ("inferenceapis", "https://api.inferenceapis.com/v1/chat/completions", False),
    ("kyma", "https://kymaapi.com/v1/chat/completions", True),
    ("lambda_ai", "https://api.lambda.ai/v1/chat/completions", True),
    ("lemonade", "http://localhost:8000/api/v1/chat/completions", True),
    ("libertai", "https://api.libertai.io/v1/chat/completions", False),
    ("lyceum", "https://api.lyceum.technology/openai/v1/chat/completions", True),
    ("maritalk", "https://chat.maritaca.ai/api/chat/completions", True),
    ("meta", "https://api.meta.ai/v1/chat/completions", False),
    ("meta_llama", "https://api.llama.com/compat/v1/chat/completions", True),
    ("minimax", "https://api.minimax.io/v1/chat/completions", True),
    ("modelscope", "https://api-inference.modelscope.cn/v1/chat/completions", True),
    ("moonshot", "https://api.moonshot.ai/v1/chat/completions", True),
    ("morph", "https://api.morphllm.com/v1/chat/completions", True),
    ("nadir", "https://api.getnadir.com/v1/chat/completions", False),
    ("nano-gpt", "https://nano-gpt.com/api/v1/chat/completions", False),
    ("nebius", "https://api.studio.nebius.ai/v1/chat/completions", True),
    ("neosantara", "https://api.neosantara.xyz/v1/chat/completions", False),
    ("novita", "https://api.novita.ai/v3/openai/chat/completions", True),
    ("nscale", "https://inference.api.nscale.com/v1/chat/completions", False),
    ("opencode_go", "https://opencode.ai/inference/go/openai/v1/chat/completions", True),
    ("openinfer", "https://api.openinfer.ai/v1/chat/completions", True),
    ("ovhcloud", "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/chat/completions", True),
    ("parasail", "https://api.parasail.io/v1/chat/completions", False),
)
CHAT_CASES: Final = tuple(pytest.param(provider, url, id=provider) for provider, url, _ in OPENAI_COMPATIBLE_CHAT)
TOOL_CASES: Final = tuple(
    pytest.param(provider, url, id=provider) for provider, url, supported in OPENAI_COMPATIBLE_CHAT if supported
)
NO_TOOL_CASES: Final = tuple(
    pytest.param(provider, url, id=provider) for provider, url, supported in OPENAI_COMPATIBLE_CHAT if not supported
)
ASYNC_STREAM_CASES: Final = tuple(
    pytest.param(
        provider,
        url,
        id=provider,
        marks=pytest.mark.skip(
            reason="main finding: maritalk acompletion(stream=True) raises MidStreamFallbackError "
            "('generator' object has no attribute '__aiter__')"
        ),
    )
    if provider == "maritalk"
    else pytest.param(provider, url, id=provider)
    for provider, url, _ in OPENAI_COMPATIBLE_CHAT
)


@pytest.mark.parametrize(("provider", "url"), CHAT_CASES)
def test_chat_completion_sends_openai_shaped_request_and_parses_response(
    provider: str, url: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(url).respond(
        json=openai_chat_response(content="matrix reply", prompt_tokens=11, completion_tokens=3)
    )

    response: Final = litellm.completion(
        model=f"{provider}/test-model", custom_llm_provider=provider, messages=_messages(), api_key=API_KEY
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "matrix reply"
    assert response.choices[0].finish_reason == "stop"
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (11, 3, 14)
    assert route.call_count == 1
    assert route.calls[0].request.headers["authorization"] == BEARER
    body: Final = _body(route)
    assert isinstance(body, dict)
    assert body["model"] == "test-model"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body.get("stream", False) is False


@pytest.mark.parametrize(("provider", "url"), CHAT_CASES)
async def test_async_chat_completion_uses_the_same_route(provider: str, url: str, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(url).respond(json=openai_chat_response(content="async reply"))

    response: Final = await litellm.acompletion(model=f"{provider}/test-model", messages=_messages(), api_key=API_KEY)

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "async reply"
    assert route.calls[0].request.headers["authorization"] == BEARER
    assert _body(route)["model"] == "test-model"


@pytest.mark.parametrize(("provider", "url"), CHAT_CASES)
def test_sync_stream_reassembles_sse_chunks(provider: str, url: str, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(url).mock(return_value=openai_sse_response(tokens=("hel", "lo", " world")))

    chunks: Final = list(
        litellm.completion(model=f"{provider}/test-model", messages=_messages(), api_key=API_KEY, stream=True)
    )

    text: Final = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    assert text == "hello world"
    assert [chunk.choices[0].finish_reason for chunk in chunks if chunk.choices][-1] == "stop"
    assert _body(route)["stream"] is True


@pytest.mark.parametrize(("provider", "url"), ASYNC_STREAM_CASES)
async def test_async_stream_reassembles_sse_chunks(provider: str, url: str, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(url).mock(return_value=openai_sse_response(tokens=("as", "ync")))

    stream: Final = await litellm.acompletion(
        model=f"{provider}/test-model", messages=_messages(), api_key=API_KEY, stream=True
    )
    texts: Final = [chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices]

    assert "".join(texts) == "async"
    assert _body(route)["stream"] is True


@pytest.mark.parametrize(("provider", "url"), TOOL_CASES)
def test_tool_definitions_are_forwarded_and_tool_calls_parsed(
    provider: str, url: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(url).respond(
        json=openai_chat_response(content=None, tool_calls=TOOL_CALLS, finish_reason="tool_calls")
    )

    response: Final = litellm.completion(
        model=f"{provider}/test-model", messages=_messages(), api_key=API_KEY, tools=[dict(tool) for tool in TOOLS]
    )

    choice: Final = response.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.tool_calls is not None
    assert [(call.id, call.function.name, call.function.arguments) for call in choice.message.tool_calls] == [
        ("call_1", "get_weather", '{"city": "Paris"}')
    ]
    assert _body(route)["tools"] == [dict(tool) for tool in TOOLS]


@pytest.mark.parametrize(("provider", "url"), NO_TOOL_CASES)
def test_tools_are_rejected_before_http_for_providers_without_tool_support(
    provider: str, url: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(url).respond(json=openai_chat_response())

    with pytest.raises(litellm.UnsupportedParamsError, match=f"{provider} does not support parameters: \\['tools'\\]"):
        litellm.completion(
            model=f"{provider}/test-model", messages=_messages(), api_key=API_KEY, tools=[dict(tool) for tool in TOOLS]
        )

    assert route.call_count == 0


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
@pytest.mark.parametrize(("provider", "url"), CHAT_CASES)
def test_chat_http_errors_map_to_litellm_exceptions(
    provider: str, url: str, status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(url).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.completion(model=f"{provider}/test-model", messages=_messages(), api_key=API_KEY, max_retries=0)

    _assert_mapped(raised.value, expected, status, provider)
    assert route.called


OOBABOOGA_BASE: Final = "http://oobabooga.test"
OOBABOOGA_CHAT_URL: Final = f"{OOBABOOGA_BASE}/v1/chat/completions"


def test_oobabooga_chat_targets_the_explicit_api_base(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(OOBABOOGA_CHAT_URL).respond(json=openai_chat_response(content="ooba reply"))

    response: Final = litellm.completion(
        model="oobabooga/test-model",
        custom_llm_provider="oobabooga",
        messages=_messages(),
        api_base=OOBABOOGA_BASE,
        api_key=API_KEY,
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "ooba reply"
    assert _body(route) == {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}
    assert "authorization" not in route.calls[0].request.headers


async def test_oobabooga_async_chat_targets_the_explicit_api_base(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(OOBABOOGA_CHAT_URL).respond(json=openai_chat_response(content="ooba async"))

    response: Final = await litellm.acompletion(
        model="oobabooga/test-model", messages=_messages(), api_base=OOBABOOGA_BASE
    )

    assert response.choices[0].message.content == "ooba async"
    assert route.call_count == 1


def test_oobabooga_without_api_base_is_rejected_before_http(respx_mock: respx.MockRouter) -> None:
    with pytest.raises(litellm.exceptions.NotFoundError, match="API Base not set"):
        litellm.completion(model="oobabooga/test-model", messages=_messages())

    assert len(respx_mock.calls) == 0


@pytest.mark.skip(reason="main finding: oobabooga chat drops api_key, main.py passes api_key=None to the handler")
def test_oobabooga_chat_sends_the_caller_api_key(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(OOBABOOGA_CHAT_URL).respond(json=openai_chat_response())

    litellm.completion(model="oobabooga/test-model", messages=_messages(), api_base=OOBABOOGA_BASE, api_key=API_KEY)

    assert route.calls[0].request.headers["authorization"] == f"Token {API_KEY}"


@pytest.mark.skip(reason="main finding: oobabooga completion(stream=True) raises MidStreamFallbackError ('str' object)")
def test_oobabooga_sync_stream_reassembles_sse_chunks(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(OOBABOOGA_CHAT_URL).mock(return_value=openai_sse_response(tokens=("oo", "ba")))

    chunks: Final = list(
        litellm.completion(model="oobabooga/test-model", messages=_messages(), api_base=OOBABOOGA_BASE, stream=True)
    )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "ooba"


@pytest.mark.skip(
    reason="main finding: oobabooga acompletion(stream=True) raises MidStreamFallbackError ('str' object)"
)
async def test_oobabooga_async_stream_reassembles_sse_chunks(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(OOBABOOGA_CHAT_URL).mock(return_value=openai_sse_response(tokens=("oo", "ba")))

    stream: Final = await litellm.acompletion(
        model="oobabooga/test-model", messages=_messages(), api_base=OOBABOOGA_BASE, stream=True
    )

    assert "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices]) == "ooba"


@pytest.mark.skip(reason="main finding: oobabooga forwards tools but drops tool_calls and finish_reason from the reply")
def test_oobabooga_parses_tool_calls(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(OOBABOOGA_CHAT_URL).respond(
        json=openai_chat_response(content=None, tool_calls=TOOL_CALLS, finish_reason="tool_calls")
    )

    response: Final = litellm.completion(
        model="oobabooga/test-model", messages=_messages(), api_base=OOBABOOGA_BASE, tools=[dict(t) for t in TOOLS]
    )

    assert response.choices[0].finish_reason == "tool_calls"
    assert response.choices[0].message.tool_calls is not None


def test_oobabooga_forwards_tools_but_returns_no_tool_calls(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(OOBABOOGA_CHAT_URL).respond(
        json=openai_chat_response(content=None, tool_calls=TOOL_CALLS, finish_reason="tool_calls")
    )

    response: Final = litellm.completion(
        model="oobabooga/test-model", messages=_messages(), api_base=OOBABOOGA_BASE, tools=[dict(t) for t in TOOLS]
    )

    assert _body(route)["tools"] == [dict(tool) for tool in TOOLS]
    assert (response.choices[0].finish_reason, response.choices[0].message.tool_calls) == ("stop", None)


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
def test_oobabooga_http_errors_map_to_litellm_exceptions(
    status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(OOBABOOGA_CHAT_URL).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.completion(model="oobabooga/test-model", messages=_messages(), api_base=OOBABOOGA_BASE)

    _assert_mapped(raised.value, expected, status, "oobabooga")


PETALS_URL: Final = "http://petals.test/api/v1/generate"


def _mock_petals(respx_mock: respx.MockRouter, response: httpx.Response) -> respx.Route:
    respx_mock.get(host="huggingface.co").respond(404)
    return respx_mock.post(PETALS_URL).mock(return_value=response)


def test_petals_posts_a_form_prompt_to_the_api_base(respx_mock: respx.MockRouter) -> None:
    route: Final = _mock_petals(respx_mock, httpx.Response(200, json={"outputs": "petal output"}))

    response: Final = litellm.completion(
        model="petals/test-model", custom_llm_provider="petals", messages=_messages(), api_base=PETALS_URL, max_tokens=7
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "petal output"
    request: Final = route.calls[0].request
    assert request.headers["content-type"] == "application/x-www-form-urlencoded"
    assert request.content == b"model=test-model&inputs=hi&max_new_tokens=7"


async def test_petals_async_completion(respx_mock: respx.MockRouter) -> None:
    route: Final = _mock_petals(respx_mock, httpx.Response(200, json={"outputs": "async petal"}))

    response: Final = await litellm.acompletion(model="petals/test-model", messages=_messages(), api_base=PETALS_URL)

    assert response.choices[0].message.content == "async petal"
    assert route.call_count == 1


def test_petals_stream_yields_the_full_output(respx_mock: respx.MockRouter) -> None:
    _mock_petals(respx_mock, httpx.Response(200, json={"outputs": "petal stream"}))

    chunks: Final = list(
        litellm.completion(model="petals/test-model", messages=_messages(), api_base=PETALS_URL, stream=True)
    )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "petal stream"


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
def test_petals_http_errors_map_to_litellm_exceptions(
    status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    _mock_petals(respx_mock, _upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.completion(model="petals/test-model", messages=_messages(), api_base=PETALS_URL)

    _assert_mapped(raised.value, expected, status, "petals")


LANGGRAPH_BASE: Final = "http://localhost:2024"
LANGGRAPH_BODY: Final = {"assistant_id": "agent", "input": {"messages": [{"role": "human", "content": "hi"}]}}
LANGGRAPH_REPLY: Final = {"messages": [{"type": "human", "content": "hi"}, {"type": "ai", "content": "graph reply"}]}


def test_langgraph_waits_for_the_run_and_returns_the_last_ai_message(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{LANGGRAPH_BASE}/runs/wait").respond(json=LANGGRAPH_REPLY)

    response: Final = litellm.completion(
        model="langgraph/agent", custom_llm_provider="langgraph", messages=_messages(), api_key=API_KEY
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "graph reply"
    assert route.calls[0].request.headers["authorization"] == BEARER
    assert _body(route) == LANGGRAPH_BODY


async def test_langgraph_async_completion(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{LANGGRAPH_BASE}/runs/wait").respond(json=LANGGRAPH_REPLY)

    response: Final = await litellm.acompletion(model="langgraph/agent", messages=_messages(), api_key=API_KEY)

    assert response.choices[0].message.content == "graph reply"
    assert _body(route) == LANGGRAPH_BODY


def test_langgraph_rejects_openai_params_it_does_not_map(respx_mock: respx.MockRouter) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="langgraph does not support parameters"):
        litellm.completion(model="langgraph/agent", messages=_messages(), api_key=API_KEY, max_tokens=5)

    assert len(respx_mock.calls) == 0


LANGGRAPH_SSE: Final = (
    b'data: ["messages", [[{"type": "AIMessageChunk", "content": "gra"}, {}]]]\n\n'
    b'data: ["messages", [[{"type": "AIMessageChunk", "content": "ph"}, {}]]]\n\n'
    b'data: ["metadata", {"run_id": "run-1"}]\n\n'
)


def test_langgraph_stream_posts_to_runs_stream_without_a_stream_mode(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{LANGGRAPH_BASE}/runs/stream").respond(
        content=LANGGRAPH_SSE, headers={"content-type": "text/event-stream"}
    )

    list(litellm.completion(model="langgraph/agent", messages=_messages(), api_key=API_KEY, stream=True))

    assert route.call_count == 1
    assert _body(route) == LANGGRAPH_BODY


@pytest.mark.skip(reason="main finding: langgraph completion(stream=True) drops every content event, only a stop chunk")
def test_langgraph_sync_stream_yields_message_chunks(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(f"{LANGGRAPH_BASE}/runs/stream").respond(
        content=LANGGRAPH_SSE, headers={"content-type": "text/event-stream"}
    )

    chunks: Final = list(litellm.completion(model="langgraph/agent", messages=_messages(), stream=True))

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "graph"


@pytest.mark.skip(
    reason="main finding: langgraph acompletion(stream=True) drops every content event, only a stop chunk"
)
async def test_langgraph_async_stream_yields_message_chunks(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(f"{LANGGRAPH_BASE}/runs/stream").respond(
        content=LANGGRAPH_SSE, headers={"content-type": "text/event-stream"}
    )

    stream: Final = await litellm.acompletion(model="langgraph/agent", messages=_messages(), stream=True)

    assert "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices]) == "graph"


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
def test_langgraph_http_errors_map_to_litellm_exceptions(
    status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(f"{LANGGRAPH_BASE}/runs/wait").mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.completion(model="langgraph/agent", messages=_messages(), api_key=API_KEY)

    _assert_mapped(raised.value, expected, status, "langgraph")


LANGFLOW_URL: Final = "http://localhost:7860/api/v1/run/flow-1"
LANGFLOW_BODY: Final = {"input_value": "hi", "input_type": "chat", "output_type": "chat"}
LANGFLOW_REPLY: Final = {"outputs": [{"outputs": [{"results": {"message": {"text": "flow reply"}}}]}]}


def test_langflow_runs_the_flow_and_extracts_the_chat_message(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(LANGFLOW_URL).respond(json=LANGFLOW_REPLY)

    response: Final = litellm.completion(
        model="langflow/flow-1", custom_llm_provider="langflow", messages=_messages(), api_key=API_KEY
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "flow reply"
    assert route.calls[0].request.headers["x-api-key"] == API_KEY
    assert _body(route) == LANGFLOW_BODY


def test_langflow_sync_stream_is_faked_from_one_run(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(LANGFLOW_URL).respond(json=LANGFLOW_REPLY)

    chunks: Final = list(
        litellm.completion(model="langflow/flow-1", messages=_messages(), api_key=API_KEY, stream=True)
    )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "flow reply"
    assert _body(route) == LANGFLOW_BODY


async def test_langflow_async_stream_is_faked_from_one_run(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(LANGFLOW_URL).respond(json=LANGFLOW_REPLY)

    stream: Final = await litellm.acompletion(
        model="langflow/flow-1", messages=_messages(), api_key=API_KEY, stream=True
    )

    assert "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices]) == "flow reply"
    assert route.call_count == 1


def test_langflow_rejects_openai_params_it_does_not_map(respx_mock: respx.MockRouter) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="langflow does not support parameters"):
        litellm.completion(model="langflow/flow-1", messages=_messages(), api_key=API_KEY, max_tokens=5)

    assert len(respx_mock.calls) == 0


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
def test_langflow_http_errors_map_to_litellm_exceptions(
    status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(LANGFLOW_URL).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.completion(model="langflow/flow-1", messages=_messages(), api_key=API_KEY)

    _assert_mapped(raised.value, expected, status, "langflow")


COPILOT_CONVERSATIONS_URL: Final = "https://graph.microsoft.com/beta/copilot/conversations"
COPILOT_CHAT_URL: Final = f"{COPILOT_CONVERSATIONS_URL}/conv-1/chat"
COPILOT_CHAT_BODY: Final = {"message": {"text": "hi"}, "locationHint": {"timeZone": "UTC"}}


def _mock_copilot(respx_mock: respx.MockRouter) -> tuple[respx.Route, respx.Route]:
    return (
        respx_mock.post(COPILOT_CONVERSATIONS_URL).respond(json={"id": "conv-1"}),
        respx_mock.post(COPILOT_CHAT_URL).respond(json={"messages": [{"text": "hi"}, {"text": "copilot reply"}]}),
    )


def test_microsoft_365_copilot_creates_a_conversation_then_chats(respx_mock: respx.MockRouter) -> None:
    conversation, chat = _mock_copilot(respx_mock)

    response: Final = litellm.completion(
        model="microsoft_365_copilot/copilot",
        custom_llm_provider="microsoft_365_copilot",
        messages=_messages(),
        api_key=API_KEY,
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "copilot reply"
    assert conversation.calls[0].request.headers["authorization"] == BEARER
    assert _body(conversation) == {}
    assert chat.calls[0].request.headers["authorization"] == BEARER
    assert _body(chat) == COPILOT_CHAT_BODY


def test_microsoft_365_copilot_sync_stream_is_faked(respx_mock: respx.MockRouter) -> None:
    _, chat = _mock_copilot(respx_mock)

    chunks: Final = list(
        litellm.completion(model="microsoft_365_copilot/copilot", messages=_messages(), api_key=API_KEY, stream=True)
    )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "copilot reply"
    assert _body(chat) == COPILOT_CHAT_BODY


async def test_microsoft_365_copilot_async_stream_is_faked(respx_mock: respx.MockRouter) -> None:
    _, chat = _mock_copilot(respx_mock)

    stream: Final = await litellm.acompletion(
        model="microsoft_365_copilot/copilot", messages=_messages(), api_key=API_KEY, stream=True
    )

    assert "".join([chunk.choices[0].delta.content or "" async for chunk in stream if chunk.choices]) == "copilot reply"
    assert chat.call_count == 1


def test_microsoft_365_copilot_reply_without_messages_is_a_bad_gateway(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(COPILOT_CONVERSATIONS_URL).respond(json={"id": "conv-1"})
    respx_mock.post(COPILOT_CHAT_URL).respond(json={"messages": []})

    with pytest.raises(litellm.exceptions.BadGatewayError, match="Copilot response without messages"):
        litellm.completion(model="microsoft_365_copilot/copilot", messages=_messages(), api_key=API_KEY)


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
def test_microsoft_365_copilot_http_errors_map_to_litellm_exceptions(
    status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(COPILOT_CONVERSATIONS_URL).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.completion(model="microsoft_365_copilot/copilot", messages=_messages(), api_key=API_KEY)

    _assert_mapped(raised.value, expected, status, "microsoft_365_copilot")


EMBEDDING_CASES: Final = (
    pytest.param(
        "lyceum",
        None,
        "https://api.lyceum.technology/openai/v1/embeddings",
        BEARER,
        {"model": "embed-model", "input": ["hello"]},
        id="lyceum",
    ),
    pytest.param(
        "nebius",
        None,
        "https://api.studio.nebius.ai/v1/embeddings",
        BEARER,
        {"model": "embed-model", "input": ["hello"]},
        id="nebius",
    ),
    pytest.param(
        "ovhcloud",
        None,
        "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/embeddings",
        BEARER,
        {"model": "embed-model", "input": ["hello"]},
        id="ovhcloud",
    ),
    pytest.param(
        "infinity",
        "http://infinity.test",
        "http://infinity.test/embeddings",
        BEARER,
        {"model": "embed-model", "input": ["hello"]},
        id="infinity",
    ),
    pytest.param(
        "oobabooga",
        OOBABOOGA_BASE,
        f"{OOBABOOGA_BASE}/v1/embeddings",
        f"Token {API_KEY}",
        {"input": ["hello"]},
        id="oobabooga",
    ),
)


@pytest.mark.parametrize(("provider", "api_base", "url", "authorization", "body"), EMBEDDING_CASES)
def test_embedding_request_and_response(
    provider: str,
    api_base: str | None,
    url: str,
    authorization: str,
    body: Mapping[str, object],
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url).respond(json=openai_embedding_response(embedding=(0.5, 0.25), prompt_tokens=2))

    response: Final = litellm.embedding(
        model=f"{provider}/embed-model",
        custom_llm_provider=provider,
        input=["hello"],
        api_key=API_KEY,
        api_base=api_base,
    )

    assert isinstance(response, EmbeddingResponse)
    assert [item["embedding"] for item in response.data] == [[0.5, 0.25]]
    assert response.usage.prompt_tokens == 2
    assert route.calls[0].request.headers["authorization"] == authorization
    assert _body(route) == body


@pytest.mark.parametrize(("provider", "api_base", "url", "authorization", "body"), EMBEDDING_CASES)
async def test_async_embedding_request_and_response(
    provider: str,
    api_base: str | None,
    url: str,
    authorization: str,
    body: Mapping[str, object],
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url).respond(json=openai_embedding_response(embedding=(0.75,)))

    response: Final = await litellm.aembedding(
        model=f"{provider}/embed-model", input=["hello"], api_key=API_KEY, api_base=api_base
    )

    assert [item["embedding"] for item in response.data] == [[0.75]]
    assert route.calls[0].request.headers["authorization"] == authorization
    assert _body(route) == body


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
@pytest.mark.parametrize(("provider", "api_base", "url", "authorization", "body"), EMBEDDING_CASES)
def test_embedding_http_errors_map_to_litellm_exceptions(
    provider: str,
    api_base: str | None,
    url: str,
    authorization: str,
    body: Mapping[str, object],
    status: int,
    expected: type[Exception],
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(url).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.embedding(
            model=f"{provider}/embed-model", input=["hello"], api_key=API_KEY, api_base=api_base, max_retries=0
        )

    assert type(raised.value) is expected
    assert getattr(raised.value, "status_code", None) == status
    assert route.calls[0].request.headers["authorization"] == authorization


@pytest.mark.parametrize(
    "provider",
    (
        pytest.param(
            "libertai",
            marks=pytest.mark.skip(
                reason="main finding: provider_endpoints_support.json lists libertai embeddings, "
                "but litellm.embedding raises LiteLLMUnknownProvider"
            ),
        ),
        pytest.param(
            "novita",
            marks=pytest.mark.skip(
                reason="main finding: provider_endpoints_support.json lists novita embeddings, "
                "but litellm.embedding raises LiteLLMUnknownProvider"
            ),
        ),
    ),
)
def test_embedding_for_providers_that_advertise_embeddings(provider: str, respx_mock: respx.MockRouter) -> None:
    respx_mock.route().respond(json=openai_embedding_response())

    response: Final = litellm.embedding(model=f"{provider}/embed-model", input=["hello"], api_key=API_KEY)

    assert isinstance(response, EmbeddingResponse)


def test_embedding_for_unmapped_advertised_providers_raises_unknown_provider(respx_mock: respx.MockRouter) -> None:
    for provider in ("libertai", "novita"):
        with pytest.raises(litellm.exceptions.LiteLLMUnknownProvider, match=f"custom_llm_provider={provider}"):
            litellm.embedding(model=f"{provider}/embed-model", input=["hello"], api_key=API_KEY)

    assert len(respx_mock.calls) == 0


INFINITY_RERANK_URL: Final = "http://infinity.test/rerank"
RERANK_REPLY: Final = {
    "id": "rerank-1",
    "results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}],
    "usage": {"total_tokens": 3},
}


def test_infinity_rerank_request_and_response(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(INFINITY_RERANK_URL).respond(json=RERANK_REPLY)

    response: Final = litellm.rerank(
        model="infinity/rerank-model",
        custom_llm_provider="infinity",
        query="which?",
        documents=["first", "second"],
        api_key=API_KEY,
        api_base="http://infinity.test",
    )

    assert isinstance(response, RerankResponse)
    assert [(result["index"], result["relevance_score"]) for result in response.results] == [(1, 0.9), (0, 0.1)]
    assert route.calls[0].request.headers["authorization"] == BEARER
    assert _body(route) == {
        "model": "rerank-model",
        "query": "which?",
        "documents": ["first", "second"],
        "return_documents": True,
    }


async def test_infinity_async_rerank(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(INFINITY_RERANK_URL).respond(json=RERANK_REPLY)

    response: Final = await litellm.arerank(
        model="infinity/rerank-model", query="q", documents=["a", "b"], api_key=API_KEY, api_base="http://infinity.test"
    )

    assert response.id == "rerank-1"
    assert route.call_count == 1


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
def test_infinity_rerank_http_errors_map_to_litellm_exceptions(
    status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(INFINITY_RERANK_URL).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.rerank(
            model="infinity/rerank-model", query="q", documents=["a"], api_key=API_KEY, api_base="http://infinity.test"
        )

    _assert_mapped(raised.value, expected, status, "infinity")


@pytest.mark.skip(
    reason="main finding: provider_endpoints_support.json lists novita rerank, but litellm.rerank raises "
    "APIConnectionError 'Unsupported provider: novita'"
)
def test_novita_rerank(respx_mock: respx.MockRouter) -> None:
    respx_mock.route().respond(json=RERANK_REPLY)

    response: Final = litellm.rerank(model="novita/rerank-model", query="q", documents=["a", "b"], api_key=API_KEY)

    assert isinstance(response, RerankResponse)


def test_novita_rerank_is_rejected_before_http(respx_mock: respx.MockRouter) -> None:
    with pytest.raises(litellm.exceptions.APIConnectionError, match="Unsupported provider: novita"):
        litellm.rerank(model="novita/rerank-model", query="q", documents=["a", "b"], api_key=API_KEY)

    assert len(respx_mock.calls) == 0


IMAGE_CASES: Final = (
    pytest.param("minimax", "https://api.minimax.io/v1/images/generations", id="minimax"),
    pytest.param("nscale", "https://inference.api.nscale.com/v1/images/generations", id="nscale"),
    pytest.param("modelscope", "https://api-inference.modelscope.cn/v1/images/generations", id="modelscope"),
)
IMAGE_REPLY: Final = {"created": 1700000000, "data": [{"url": "https://images.test/cat.png"}]}


@pytest.mark.parametrize(("provider", "url"), IMAGE_CASES)
def test_image_generation_request_and_response(provider: str, url: str, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(url).respond(json=IMAGE_REPLY)

    response: Final = litellm.image_generation(
        model=f"{provider}/image-model", custom_llm_provider=provider, prompt="a cat", api_key=API_KEY
    )

    assert isinstance(response, ImageResponse)
    assert [image.url for image in response.data] == ["https://images.test/cat.png"]
    assert response.created == 1700000000
    assert route.calls[0].request.headers["authorization"] == BEARER
    assert _body(route) == {"model": "image-model", "prompt": "a cat"}


@pytest.mark.parametrize(("provider", "url"), IMAGE_CASES)
async def test_async_image_generation(provider: str, url: str, respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(url).respond(json=IMAGE_REPLY)

    response: Final = await litellm.aimage_generation(model=f"{provider}/image-model", prompt="a dog", api_key=API_KEY)

    assert [image.url for image in response.data] == ["https://images.test/cat.png"]
    assert _body(route) == {"model": "image-model", "prompt": "a dog"}


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
@pytest.mark.parametrize(("provider", "url"), IMAGE_CASES)
def test_image_generation_http_errors_map_to_litellm_exceptions(
    provider: str, url: str, status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(url).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.image_generation(model=f"{provider}/image-model", prompt="a cat", api_key=API_KEY)

    _assert_mapped(raised.value, expected, status, provider)


MINIMAX_SPEECH_URL: Final = "https://api.minimax.io/v1/t2a_v2"


def test_minimax_speech_decodes_hex_audio(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(MINIMAX_SPEECH_URL).respond(
        json={"data": {"audio": b"ID3audio".hex()}, "base_resp": {"status_code": 0, "status_msg": "success"}}
    )

    response: Final = litellm.speech(
        model="minimax/speech-02-hd", custom_llm_provider="minimax", input="hello", voice="alloy", api_key=API_KEY
    )

    assert isinstance(response, HttpxBinaryResponseContent)
    assert response.content == b"ID3audio"
    assert route.calls[0].request.headers["authorization"] == BEARER
    body: Final = _body(route)
    assert isinstance(body, dict)
    assert (body["model"], body["text"], body["stream"], body["output_format"]) == (
        "speech-02-hd",
        "hello",
        False,
        "hex",
    )
    assert body["audio_setting"]["format"] == "mp3"


async def test_minimax_async_speech(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(MINIMAX_SPEECH_URL).respond(
        json={"data": {"audio": b"RIFF".hex()}, "base_resp": {"status_code": 0}}
    )

    response: Final = await litellm.aspeech(model="minimax/speech-02-hd", input="hi", voice="alloy", api_key=API_KEY)

    assert response.content == b"RIFF"


@pytest.mark.skip(reason="main finding: minimax speech HTTP errors raise raw MinimaxException, not litellm.exceptions")
@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
def test_minimax_speech_http_errors_map_to_litellm_exceptions(
    status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(MINIMAX_SPEECH_URL).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.speech(model="minimax/speech-02-hd", input="hi", voice="alloy", api_key=API_KEY)

    _assert_mapped(raised.value, expected, status, "minimax")


OVHCLOUD_TRANSCRIPTION_URL: Final = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/audio/transcriptions"
AUDIO_FILE: Final = ("clip.wav", b"RIFFfake", "audio/wav")


def test_ovhcloud_transcription_posts_multipart_audio(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(OVHCLOUD_TRANSCRIPTION_URL).respond(json={"text": "hello world"})

    response: Final = litellm.transcription(
        model="ovhcloud/whisper-large-v3", custom_llm_provider="ovhcloud", file=AUDIO_FILE, api_key=API_KEY
    )

    assert isinstance(response, TranscriptionResponse)
    assert response.text == "hello world"
    request: Final = route.calls[0].request
    assert request.headers["authorization"] == BEARER
    assert request.headers["content-type"].startswith("multipart/form-data; boundary=")
    assert b'name="model"\r\n\r\nwhisper-large-v3\r\n' in request.content
    assert b'filename="clip.wav"\r\nContent-Type: audio/wav\r\n\r\nRIFFfake\r\n' in request.content


async def test_ovhcloud_async_transcription(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(OVHCLOUD_TRANSCRIPTION_URL).respond(json={"text": "async words"})

    response: Final = await litellm.atranscription(model="ovhcloud/whisper-large-v3", file=AUDIO_FILE, api_key=API_KEY)

    assert response.text == "async words"


@pytest.mark.skip(reason="main finding: ovhcloud transcription HTTP errors raise raw OVHCloudException, unmapped")
@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
def test_ovhcloud_transcription_http_errors_map_to_litellm_exceptions(
    status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(OVHCLOUD_TRANSCRIPTION_URL).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.transcription(model="ovhcloud/whisper-large-v3", file=AUDIO_FILE, api_key=API_KEY)

    _assert_mapped(raised.value, expected, status, "ovhcloud")


MANUS_URL: Final = "https://api.manus.im/v1/responses"
MANUS_REPLY: Final = {
    "id": "task_1",
    "object": "response",
    "created_at": 1700000000,
    "status": "completed",
    "model": "manus-1.6",
    "output": [
        {
            "id": "msg_1",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "task done", "annotations": []}],
        }
    ],
}


def test_manus_responses_uses_api_key_header_and_agent_profile(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(MANUS_URL).respond(json=MANUS_REPLY)

    response: Final = litellm.responses(
        model="manus/manus-1.6", custom_llm_provider="manus", input="do it", api_key=API_KEY
    )

    assert isinstance(response, ResponsesAPIResponse)
    assert response.status == "completed"
    assert response.output[0].content[0].text == "task done"
    request: Final = route.calls[0].request
    assert request.headers["api_key"] == API_KEY
    assert "authorization" not in request.headers
    assert _body(route) == {"model": "manus-1.6", "input": "do it", "task_mode": "agent", "agent_profile": "manus-1.6"}


async def test_manus_async_responses(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(MANUS_URL).respond(json=MANUS_REPLY)

    response: Final = await litellm.aresponses(model="manus/manus-1.6-lite", input="go", api_key=API_KEY)

    assert response.output[0].content[0].text == "task done"
    assert _body(route) == {
        "model": "manus-1.6-lite",
        "input": "go",
        "task_mode": "agent",
        "agent_profile": "manus-1.6-lite",
    }


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
def test_manus_http_errors_map_to_litellm_exceptions(
    status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(MANUS_URL).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.responses(model="manus/manus-1.6", input="do it", api_key=API_KEY)

    _assert_mapped(raised.value, expected, status, "manus")


SYSTEMONE_QUESTIONS: Final = {"is_defect": {"type": "noul", "instructions": "Is this a defect?"}}
SYSTEMONE_REPLY: Final = {"model": "served-model", "answers": {"is_defect": {"type": "noul", "noul": 0.9}}}
LAYA_BASE: Final = "https://laya.test"
NACE_URL: Final = "https://console.nace.ai/v1/systemone"


def test_laya_systemone_posts_to_the_configured_server(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{LAYA_BASE}/v1/systemone").respond(json=SYSTEMONE_REPLY)

    response: Final = litellm.systemone(
        model="laya/english",
        custom_llm_provider="laya",
        state="review",
        questions=dict(SYSTEMONE_QUESTIONS),
        api_base=LAYA_BASE,
        api_key=API_KEY,
    )

    assert response.answers["is_defect"].noul == 0.9
    assert route.calls[0].request.headers["authorization"] == BEARER
    assert _body(route) == {"model": "english", "state": "review", "questions": dict(SYSTEMONE_QUESTIONS)}


async def test_laya_async_systemone_without_a_key_sends_no_authorization(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{LAYA_BASE}/v1/systemone").respond(json=SYSTEMONE_REPLY)

    response: Final = await litellm.asystemone(
        model="laya/multilingual", state="review", questions=dict(SYSTEMONE_QUESTIONS), api_base=LAYA_BASE
    )

    assert response.answers["is_defect"].noul == 0.9
    assert "authorization" not in route.calls[0].request.headers
    assert _body(route)["model"] == "multilingual"


def test_laya_rejects_unknown_models_before_http(respx_mock: respx.MockRouter) -> None:
    with pytest.raises(litellm.BadRequestError, match="laya model must be one of"):
        litellm.systemone(model="laya/unknown", state="review", questions=dict(SYSTEMONE_QUESTIONS), api_base=LAYA_BASE)

    assert len(respx_mock.calls) == 0


def test_nace_systemone_sends_bearer_and_client_headers(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(NACE_URL).respond(json=SYSTEMONE_REPLY)

    response: Final = litellm.systemone(
        model="nace/drex-v2.0",
        custom_llm_provider="nace",
        state="review",
        questions=dict(SYSTEMONE_QUESTIONS),
        api_key=API_KEY,
    )

    assert response.answers["is_defect"].noul == 0.9
    headers: Final = route.calls[0].request.headers
    assert headers["authorization"] == BEARER
    assert re.fullmatch(r"litellm/\d+\.\d+\.\d+\S*", headers["x-nace-client"]), headers["x-nace-client"]
    assert _body(route) == {"model": "drex-v2.0", "state": "review", "questions": dict(SYSTEMONE_QUESTIONS)}


async def test_nace_async_systemone(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(NACE_URL).respond(json=SYSTEMONE_REPLY)

    response: Final = await litellm.asystemone(
        model="nace/drex-v2.0", state="review", questions=dict(SYSTEMONE_QUESTIONS), api_key=API_KEY
    )

    assert response.answers["is_defect"].noul == 0.9
    assert route.call_count == 1


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
@pytest.mark.parametrize(
    ("provider", "model", "url", "api_base"),
    (
        pytest.param("laya", "laya/english", f"{LAYA_BASE}/v1/systemone", LAYA_BASE, id="laya"),
        pytest.param("nace", "nace/drex-v2.0", NACE_URL, None, id="nace"),
    ),
)
def test_systemone_http_errors_map_to_litellm_exceptions(
    provider: str,
    model: str,
    url: str,
    api_base: str | None,
    status: int,
    expected: type[Exception],
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(url).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.systemone(
            model=model, state="review", questions=dict(SYSTEMONE_QUESTIONS), api_base=api_base, api_key=API_KEY
        )

    _assert_mapped(raised.value, expected, status, provider)


PARALLEL_DECISIONS_URL: Final = "https://api.parallel.ai/v1/decisions"
PARALLEL_SEARCH_URL: Final = "https://api.parallel.ai/v1/search"
PARALLEL_QUESTIONS: Final = ({"type": "predicate", "name": "defect", "instructions": "Is this a defect?"},)
PARALLEL_DECISION_REPLY: Final = {
    "mode": "fast",
    "answers": {"defect": {"type": "noul", "noul": 0.64}},
    "usage": {"input_tokens": 3, "output_tokens": 0},
}
PARALLEL_SEARCH_REPLY: Final = {
    "search_id": "search-1",
    "results": [
        {"url": "https://example.com/1", "title": "First", "publish_date": "2026-01-15", "excerpts": ["one", "two"]}
    ],
}


def test_parallel_ai_decisions_translate_predicates_to_noul(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(PARALLEL_DECISIONS_URL).respond(json=PARALLEL_DECISION_REPLY)

    response: Final = litellm.decisions(
        model="parallel_ai/decision",
        custom_llm_provider="parallel_ai",
        input="Ticket: export hangs",
        questions=[dict(question) for question in PARALLEL_QUESTIONS],
        api_key=API_KEY,
    )

    assert [(answer.type, answer.name, answer.probability) for answer in response.answers] == [
        ("predicate", "defect", 0.64)
    ]
    assert (response.usage.input_tokens, response.usage.output_tokens) == (3, 0)
    assert route.calls[0].request.headers["x-api-key"] == API_KEY
    assert _body(route) == {
        "mode": "fast",
        "state": "Ticket: export hangs",
        "questions": {"defect": {"type": "noul", "instructions": "Is this a defect?"}},
    }


async def test_parallel_ai_async_decisions(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(PARALLEL_DECISIONS_URL).respond(json=PARALLEL_DECISION_REPLY)

    response: Final = await litellm.adecisions(
        model="parallel_ai/decision",
        input="Ticket",
        questions=[dict(question) for question in PARALLEL_QUESTIONS],
        api_key=API_KEY,
    )

    assert response.answers[0].probability == 0.64
    assert route.call_count == 1


def test_parallel_ai_search_request_and_response(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(PARALLEL_SEARCH_URL).respond(json=PARALLEL_SEARCH_REPLY)

    response: Final = litellm.search(query="ai news", search_provider="parallel_ai", api_key=API_KEY)

    assert [(result.title, result.url, result.snippet, result.date) for result in response.results] == [
        ("First", "https://example.com/1", "one ... two", "2026-01-15")
    ]
    assert route.calls[0].request.headers["x-api-key"] == API_KEY
    assert _body(route) == {"search_queries": ["ai news"], "objective": "ai news", "mode": "basic"}


async def test_parallel_ai_async_search(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(PARALLEL_SEARCH_URL).respond(json=PARALLEL_SEARCH_REPLY)

    response: Final = await litellm.asearch(query=["a", "b"], search_provider="parallel_ai", api_key=API_KEY)

    assert response.search_id == "search-1"
    assert _body(route)["search_queries"] == ["a", "b"]


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
def test_parallel_ai_decisions_http_errors_map_to_litellm_exceptions(
    status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(PARALLEL_DECISIONS_URL).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.decisions(
            model="parallel_ai/decision",
            input="Ticket",
            questions=[dict(question) for question in PARALLEL_QUESTIONS],
            api_key=API_KEY,
        )

    _assert_mapped(raised.value, expected, status, "parallel_ai")


@pytest.mark.parametrize(("status", "expected"), ERROR_CASES)
def test_parallel_ai_search_http_errors_map_to_litellm_exceptions(
    status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(PARALLEL_SEARCH_URL).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.search(query="q", search_provider="parallel_ai", api_key=API_KEY)

    _assert_mapped(raised.value, expected, status, "parallel_ai")


QUERY_VECTOR: Final = (0.1, 0.2, 0.3)
VECTOR_STORE_CASES: Final = (
    pytest.param(
        "milvus",
        "https://milvus.test/v2/vectordb/entities/search",
        {"api_base": "https://milvus.test", "api_key": API_KEY, "milvus_text_field": "text", "annsField": "vector"},
        {"collectionName": "store-1", "data": [list(QUERY_VECTOR)], "annsField": "vector"},
        {"code": 0, "data": [{"distance": 0.9, "id": 1, "text": "chunk one", "book_id": 7}]},
        id="milvus",
    ),
    pytest.param(
        "mongodb",
        "https://sidecar.test/v1/vector_stores/store-1/search",
        {"api_base": "https://sidecar.test", "api_key": API_KEY, "mongodb_database": "db", "mongodb_collection": "col"},
        {
            "query": "ml?",
            "query_vector": list(QUERY_VECTOR),
            "mongodb_database": "db",
            "mongodb_collection": "col",
            "mongodb_embedding_field": "embedding",
            "mongodb_text_field": "text",
            "mongodb_num_candidates": 100,
            "max_num_results": 10,
            "timeout_ms": 6000000,
        },
        {
            "object": "vector_store.search_results.page",
            "search_query": "ml?",
            "data": [
                {"score": 0.9, "file_id": "1", "filename": "1", "content": [{"type": "text", "text": "chunk one"}]}
            ],
        },
        id="mongodb",
    ),
    pytest.param(
        "opensearch",
        "https://abc123.us-east-1.aoss.amazonaws.com/store-1/_search",
        {
            "api_base": "https://abc123.us-east-1.aoss.amazonaws.com",
            "aws_access_key_id": "test-access-key-id",
            "aws_secret_access_key": "test-secret-value",
        },
        {
            "size": 10,
            "query": {"knn": {"embedding": {"vector": list(QUERY_VECTOR), "k": 10}}},
            "_source": {"excludes": ["embedding"]},
        },
        {"hits": {"hits": [{"_id": "d1", "_score": 0.9, "_source": {"text": "chunk one", "filename": "f.md"}}]}},
        id="opensearch",
    ),
)


def _mock_query_embedding(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(OPENAI_EMBEDDINGS_URL).respond(json=openai_embedding_response(embedding=QUERY_VECTOR))


@pytest.mark.parametrize(("provider", "url", "params", "body", "reply"), VECTOR_STORE_CASES)
def test_vector_store_search_embeds_the_query_and_parses_results(
    provider: str,
    url: str,
    params: Mapping[str, object],
    body: Mapping[str, object],
    reply: Mapping[str, object],
    respx_mock: respx.MockRouter,
) -> None:
    embedding_route: Final = _mock_query_embedding(respx_mock)
    search_route: Final = respx_mock.post(url).respond(json=dict(reply))

    response: Final = litellm.vector_stores.search(
        vector_store_id="store-1",
        query="ml?",
        custom_llm_provider=provider,
        litellm_embedding_model="openai/text-embedding-3-small",
        litellm_embedding_config=dict(EMBEDDING_CONFIG),
        **params,
    )

    assert response["object"] == "vector_store.search_results.page"
    assert [(item["score"], item["content"][0]["text"]) for item in response["data"]] == [(0.9, "chunk one")]
    assert _body(embedding_route) == {"model": "text-embedding-3-small", "input": ["ml?"]}
    assert _body(search_route) == body
    authorization: Final = search_route.calls[0].request.headers["authorization"]
    if provider == "opensearch":
        assert authorization.startswith("AWS4-HMAC-SHA256 Credential=test-access-key-id/")
        assert "/us-east-1/aoss/aws4_request" in authorization
    else:
        assert authorization == BEARER


@pytest.mark.parametrize(("provider", "url", "params", "body", "reply"), VECTOR_STORE_CASES)
async def test_vector_store_async_search(
    provider: str,
    url: str,
    params: Mapping[str, object],
    body: Mapping[str, object],
    reply: Mapping[str, object],
    respx_mock: respx.MockRouter,
) -> None:
    _mock_query_embedding(respx_mock)
    search_route: Final = respx_mock.post(url).respond(json=dict(reply))

    response: Final = await litellm.vector_stores.asearch(
        vector_store_id="store-1",
        query="ml?",
        custom_llm_provider=provider,
        litellm_embedding_model="openai/text-embedding-3-small",
        litellm_embedding_config=dict(EMBEDDING_CONFIG),
        **params,
    )

    assert [item["content"][0]["text"] for item in response["data"]] == ["chunk one"]
    assert _body(search_route) == body


def test_milvus_search_results_do_not_echo_the_query(respx_mock: respx.MockRouter) -> None:
    _mock_query_embedding(respx_mock)
    respx_mock.post("https://milvus.test/v2/vectordb/entities/search").respond(
        json={"code": 0, "data": [{"distance": 0.9, "id": 1, "text": "chunk one", "book_id": 7}]}
    )

    response: Final = litellm.vector_stores.search(
        vector_store_id="store-1",
        query="ml?",
        custom_llm_provider="milvus",
        api_base="https://milvus.test",
        api_key=API_KEY,
        litellm_embedding_model="openai/text-embedding-3-small",
        litellm_embedding_config=dict(EMBEDDING_CONFIG),
        milvus_text_field="text",
    )

    assert response["search_query"] == ""
    assert response["data"][0]["attributes"] == {"book_id": 7}


VECTOR_STORE_ERROR_CASES: Final = (
    pytest.param("milvus", 401, litellm.exceptions.AuthenticationError, id="milvus-401"),
    pytest.param("milvus", 429, litellm.exceptions.RateLimitError, id="milvus-429"),
    pytest.param("milvus", 500, litellm.exceptions.InternalServerError, id="milvus-500"),
    pytest.param("mongodb", 401, litellm.exceptions.AuthenticationError, id="mongodb-401"),
    pytest.param("mongodb", 429, litellm.exceptions.ServiceUnavailableError, id="mongodb-429"),
    pytest.param("mongodb", 500, litellm.exceptions.ServiceUnavailableError, id="mongodb-500"),
    pytest.param("opensearch", 401, litellm.exceptions.AuthenticationError, id="opensearch-401"),
    pytest.param("opensearch", 429, litellm.exceptions.RateLimitError, id="opensearch-429"),
    pytest.param("opensearch", 500, litellm.exceptions.InternalServerError, id="opensearch-500"),
)
VECTOR_STORE_ROUTES: Final = {case.values[0]: (case.values[1], case.values[2]) for case in VECTOR_STORE_CASES}


@pytest.mark.parametrize(("provider", "status", "expected"), VECTOR_STORE_ERROR_CASES)
def test_vector_store_http_errors_map_to_litellm_exceptions(
    provider: str, status: int, expected: type[Exception], respx_mock: respx.MockRouter
) -> None:
    url, params = VECTOR_STORE_ROUTES[provider]
    _mock_query_embedding(respx_mock)
    respx_mock.post(url).mock(return_value=_upstream_error(status))

    with pytest.raises(expected) as raised:
        litellm.vector_stores.search(
            vector_store_id="store-1",
            query="ml?",
            custom_llm_provider=provider,
            litellm_embedding_model="openai/text-embedding-3-small",
            litellm_embedding_config=dict(EMBEDDING_CONFIG),
            **params,
        )

    assert type(raised.value) is expected
    assert raised.value.status_code == (503 if expected is litellm.exceptions.ServiceUnavailableError else status)


@pytest.mark.parametrize("provider", ("milvus", "mongodb", "opensearch"))
def test_vector_store_providers_are_not_chat_providers(provider: str, respx_mock: respx.MockRouter) -> None:
    with pytest.raises(litellm.exceptions.LiteLLMUnknownProvider, match=f"custom_llm_provider={provider}"):
        litellm.completion(model=f"{provider}/test-model", messages=_messages(), api_key=API_KEY)

    assert len(respx_mock.calls) == 0


@pytest.mark.parametrize(
    "provider",
    (
        pytest.param(
            "langfuse",
            marks=pytest.mark.skip(
                reason="main finding: langfuse is an LlmProviders enum entry with no SDK route, "
                "completion raises LiteLLMUnknownProvider"
            ),
        ),
        pytest.param(
            "litellm_agent",
            marks=pytest.mark.skip(
                reason="main finding: litellm_agent is an LlmProviders enum entry resolved only by the proxy "
                "agent integration, completion raises LiteLLMUnknownProvider"
            ),
        ),
    ),
)
def test_enum_only_providers_complete_through_the_sdk(provider: str, respx_mock: respx.MockRouter) -> None:
    respx_mock.route().respond(json=openai_chat_response())

    response: Final = litellm.completion(
        model=f"{provider}/test-model", custom_llm_provider=provider, messages=_messages(), api_key=API_KEY
    )

    assert isinstance(response, ModelResponse)


@pytest.mark.parametrize("provider", ("langfuse", "litellm_agent"))
def test_enum_only_providers_are_rejected_before_http(provider: str, respx_mock: respx.MockRouter) -> None:
    assert provider in {member.value for member in litellm.LlmProviders}

    with pytest.raises(litellm.exceptions.LiteLLMUnknownProvider, match=f"custom_llm_provider={provider}"):
        litellm.completion(model=f"{provider}/test-model", messages=_messages(), api_key=API_KEY)

    assert len(respx_mock.calls) == 0
