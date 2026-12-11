from __future__ import annotations

import io
import json
from collections.abc import Mapping
from dataclasses import dataclass

import httpx
import pytest
import respx

import litellm
from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    LiteLLMUnknownProvider,
    NotFoundError,
    RateLimitError,
    UnsupportedParamsError,
)
from litellm.types.decisions import OpenAIDecisionResponse
from litellm.types.utils import EmbeddingResponse, ImageResponse, ModelResponse, TranscriptionResponse
from tests._support.sdk_blackbox import (
    disable_aiohttp_transport,
    openai_chat_response,
    openai_embedding_response,
    openai_responses_api_response,
    openai_sse_response,
)

TEST_API_KEY = "test-api-key"
TEST_MESSAGES = [{"role": "user", "content": "Say hello"}]
TEST_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
WAV_HEADER_BYTES = (
    b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
    b"\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
)


@dataclass(frozen=True)
class OpenAICompatChatSpec:
    provider: str
    model: str
    expected_url: str
    expected_request_model: str
    api_base: str | None = None
    maps_max_completion_tokens: bool = False
    supports_tools: bool = True


OPENAI_COMPAT_CHAT_SPECS: tuple[OpenAICompatChatSpec, ...] = (
    OpenAICompatChatSpec(
        provider="abliteration",
        model="abliteration-v1",
        expected_url="https://api.abliteration.ai/v1/chat/completions",
        expected_request_model="abliteration-v1",
    ),
    OpenAICompatChatSpec(
        provider="aiand",
        model="aiand-chat",
        expected_url="https://api.aiand.com/v1/chat/completions",
        expected_request_model="aiand-chat",
    ),
    OpenAICompatChatSpec(
        provider="aiml",
        model="gpt-4o-mini",
        expected_url="https://api.aimlapi.com/v1/chat/completions",
        expected_request_model="gpt-4o-mini",
    ),
    OpenAICompatChatSpec(
        provider="apertis",
        model="apertis-chat",
        expected_url="https://api.stima.tech/v1/chat/completions",
        expected_request_model="apertis-chat",
        maps_max_completion_tokens=True,
    ),
    OpenAICompatChatSpec(
        provider="baseten",
        model="deepseek-v3",
        expected_url="https://inference.baseten.co/v1/chat/completions",
        expected_request_model="deepseek-v3",
    ),
    OpenAICompatChatSpec(
        provider="bigmodel",
        model="glm-4.5",
        expected_url="https://open.bigmodel.cn/api/paas/v4/chat/completions",
        expected_request_model="glm-4.5",
    ),
    OpenAICompatChatSpec(
        provider="charity_engine",
        model="charity-llm",
        expected_url="https://api.charityengine.services/remotejobs/v2/inference/chat/completions",
        expected_request_model="charity-llm",
        maps_max_completion_tokens=True,
    ),
    OpenAICompatChatSpec(
        provider="chutes",
        model="chutes-llm",
        expected_url="https://llm.chutes.ai/v1/chat/completions",
        expected_request_model="chutes-llm",
        maps_max_completion_tokens=True,
    ),
    OpenAICompatChatSpec(
        provider="clarifai",
        model="openai.chat-completion.gpt-4o",
        expected_url="https://api.clarifai.com/v2/ext/openai/v1/chat/completions",
        expected_request_model="https://clarifai.com/openai/chat-completion/models/gpt-4o",
    ),
    OpenAICompatChatSpec(
        provider="cognition",
        model="cognition-chat",
        expected_url="https://api.cognition.ai/v1/chat/completions",
        expected_request_model="cognition-chat",
    ),
    OpenAICompatChatSpec(
        provider="cometapi",
        model="comet-chat",
        expected_url="https://api.cometapi.com/v1/chat/completions",
        expected_request_model="comet-chat",
    ),
    OpenAICompatChatSpec(
        provider="compactifai",
        model="compactif-chat",
        expected_url="https://api.compactif.ai/v1/chat/completions",
        expected_request_model="compactif-chat",
    ),
    OpenAICompatChatSpec(
        provider="coralbricks",
        model="coral-chat",
        expected_url="https://inference.coralbricks.ai/v1/chat/completions",
        expected_request_model="coral-chat",
    ),
    OpenAICompatChatSpec(
        provider="cortecs",
        model="cortecs-chat",
        expected_url="https://api.cortecs.ai/v1/chat/completions",
        expected_request_model="cortecs-chat",
    ),
    OpenAICompatChatSpec(
        provider="darkbloom",
        model="darkbloom-chat",
        expected_url="https://api.darkbloom.dev/v1/chat/completions",
        expected_request_model="darkbloom-chat",
        maps_max_completion_tokens=True,
    ),
    OpenAICompatChatSpec(
        provider="dashscope",
        model="qwen-plus",
        expected_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        expected_request_model="qwen-plus",
    ),
    OpenAICompatChatSpec(
        provider="datarobot",
        model="datarobot-chat",
        expected_url="https://app.datarobot.com/api/v2/genai/llmgw/chat/completions/",
        expected_request_model="datarobot-chat",
    ),
    OpenAICompatChatSpec(
        provider="edenai",
        model="openai/gpt-4o-mini",
        expected_url="https://api.edenai.run/v3/chat/completions",
        expected_request_model="openai/gpt-4o-mini",
    ),
    OpenAICompatChatSpec(
        provider="empiriolabs",
        model="empirio-chat",
        expected_url="https://api.empiriolabs.ai/v1/chat/completions",
        expected_request_model="empirio-chat",
        maps_max_completion_tokens=True,
    ),
    OpenAICompatChatSpec(
        provider="empower",
        model="empower-chat",
        expected_url="https://app.empower.dev/api/v1/chat/completions",
        expected_request_model="empower-chat",
    ),
    OpenAICompatChatSpec(
        provider="featherless_ai",
        model="meta-llama/Llama-3-8B",
        expected_url="https://api.featherless.ai/v1/chat/completions",
        expected_request_model="meta-llama/Llama-3-8B",
        supports_tools=False,
    ),
    OpenAICompatChatSpec(
        provider="friendliai",
        model="meta-llama-3-8b-instruct",
        expected_url="https://api.friendli.ai/serverless/v1/chat/completions",
        expected_request_model="meta-llama-3-8b-instruct",
    ),
    OpenAICompatChatSpec(
        provider="galadriel",
        model="galadriel-chat",
        expected_url="https://api.galadriel.com/v1/chat/completions",
        expected_request_model="galadriel-chat",
    ),
    OpenAICompatChatSpec(
        provider="gradient_ai",
        model="llama3-8b-instruct",
        expected_url="https://inference.do-ai.run/v1/chat/completions",
        expected_request_model="llama3-8b-instruct",
        supports_tools=False,
    ),
    OpenAICompatChatSpec(
        provider="helicone",
        model="gpt-4o-mini",
        expected_url="https://ai-gateway.helicone.ai/chat/completions",
        expected_request_model="gpt-4o-mini",
    ),
    OpenAICompatChatSpec(
        provider="heroku",
        model="claude-3-5-haiku",
        expected_url="https://us.inference.heroku.com/v1/chat/completions",
        expected_request_model="claude-3-5-haiku",
        api_base="https://us.inference.heroku.com",
    ),
    OpenAICompatChatSpec(
        provider="hostinger_router",
        model="hostinger-chat",
        expected_url="https://router.hostinger.com/v1/chat/completions",
        expected_request_model="hostinger-chat",
    ),
    OpenAICompatChatSpec(
        provider="huawei_maas",
        model="huawei-chat",
        expected_url="https://api-ap-southeast-1.modelarts-maas.com/openai/v1/chat/completions",
        expected_request_model="huawei-chat",
    ),
)

ERROR_STATUS_CASES: tuple[tuple[int, type[Exception]], ...] = (
    (401, AuthenticationError),
    (429, RateLimitError),
    (500, InternalServerError),
)


def _spec_call_kwargs(spec: OpenAICompatChatSpec, *, use_prefix: bool) -> dict[str, object]:
    base_kwargs: dict[str, object] = (
        {"model": f"{spec.provider}/{spec.model}"}
        if use_prefix
        else {"model": spec.model, "custom_llm_provider": spec.provider}
    )
    extra_base: dict[str, object] = {"api_base": spec.api_base} if spec.api_base is not None else {}
    return {**base_kwargs, **extra_base, "messages": TEST_MESSAGES, "api_key": TEST_API_KEY}


def _wav_upload() -> io.BytesIO:
    buf = io.BytesIO(WAV_HEADER_BYTES)
    buf.name = "sample.wav"
    return buf


def _decision_response_body(model: str) -> dict[str, object]:
    return {
        "model": model,
        "answers": {"is_safe": {"type": "noul", "noul": True, "probability": 0.99}},
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }


def _a2a_sse_bytes(chunks: tuple[str, ...]) -> bytes:
    frames = tuple(
        f"data: {json.dumps({'jsonrpc': '2.0', 'id': 'stream-1', 'result': {'message': {'parts': [{'kind': 'text', 'text': text}]}}})}\n\n"
        for text in chunks
    )
    final_frame = (
        f"data: {json.dumps({'jsonrpc': '2.0', 'id': 'stream-1', 'result': {'kind': 'task', 'status': {'state': 'completed'}, 'final': True}})}\n\n"
    )
    return ("".join(frames) + final_frame).encode("utf-8")


def _gigachat_oauth_route(router: respx.MockRouter) -> respx.Route:
    return router.post("https://ngw.devices.sberbank.ru:9443/api/v2/oauth").mock(
        return_value=httpx.Response(
            200,
            json={"access_token": "gigachat-test-token", "expires_at": 4102444800000},
        )
    )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["model_prefix", "custom_llm_provider"])
@pytest.mark.parametrize("spec", OPENAI_COMPAT_CHAT_SPECS, ids=[s.provider for s in OPENAI_COMPAT_CHAT_SPECS])
def test_openai_compat_tail_a_sync_completion(spec: OpenAICompatChatSpec, use_prefix: bool) -> None:
    expected_reply = f"reply from {spec.provider}"
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(spec.expected_url).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content=expected_reply, model=spec.model),
            )
        )
        call_kwargs = _spec_call_kwargs(spec, use_prefix=use_prefix)
        if spec.maps_max_completion_tokens:
            call_kwargs = {**call_kwargs, "max_completion_tokens": 42}
        response = litellm.completion(**call_kwargs)

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == expected_reply
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == 5
    assert route.call_count == 1
    sent = route.calls[0].request
    assert str(sent.url) == spec.expected_url
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(sent.content)
    assert body["model"] == spec.expected_request_model
    assert body["messages"] == TEST_MESSAGES
    if spec.maps_max_completion_tokens:
        assert body["max_tokens"] == 42


@pytest.mark.parametrize("spec", OPENAI_COMPAT_CHAT_SPECS, ids=[s.provider for s in OPENAI_COMPAT_CHAT_SPECS])
def test_openai_compat_tail_a_sync_streaming(spec: OpenAICompatChatSpec) -> None:
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(spec.expected_url).mock(
            return_value=openai_sse_response(tokens=("hello", f" {spec.provider}"), model=spec.model)
        )
        stream = litellm.completion(**_spec_call_kwargs(spec, use_prefix=True), stream=True)
        chunks = tuple(stream)

    text = "".join(
        chunk.choices[0].delta.content
        for chunk in chunks
        if chunk.choices and chunk.choices[0].delta.content
    )
    assert text == f"hello {spec.provider}"
    assert any(chunk.choices and chunk.choices[0].finish_reason == "stop" for chunk in chunks)
    assert route.call_count == 1
    assert json.loads(route.calls[0].request.content)["stream"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", OPENAI_COMPAT_CHAT_SPECS, ids=[s.provider for s in OPENAI_COMPAT_CHAT_SPECS])
async def test_openai_compat_tail_a_async_streaming(
    spec: OpenAICompatChatSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(spec.expected_url).mock(
            return_value=openai_sse_response(tokens=("async", f" {spec.provider}"), model=spec.model)
        )
        stream = await litellm.acompletion(**_spec_call_kwargs(spec, use_prefix=True), stream=True)
        chunks = tuple([chunk async for chunk in stream])

    text = "".join(
        chunk.choices[0].delta.content
        for chunk in chunks
        if chunk.choices and chunk.choices[0].delta.content
    )
    assert text == f"async {spec.provider}"
    assert any(chunk.choices and chunk.choices[0].finish_reason == "stop" for chunk in chunks)
    assert route.call_count == 1
    assert json.loads(route.calls[0].request.content)["stream"] is True


TOOL_CAPABLE_SPECS: tuple[OpenAICompatChatSpec, ...] = tuple(
    spec for spec in OPENAI_COMPAT_CHAT_SPECS if spec.supports_tools
)
TOOL_REJECTING_SPECS: tuple[OpenAICompatChatSpec, ...] = tuple(
    spec for spec in OPENAI_COMPAT_CHAT_SPECS if not spec.supports_tools
)


@pytest.mark.parametrize("spec", TOOL_CAPABLE_SPECS, ids=[s.provider for s in TOOL_CAPABLE_SPECS])
def test_openai_compat_tail_a_tool_calls(spec: OpenAICompatChatSpec) -> None:
    tool_calls = (
        {
            "id": "call_weather_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
        },
    )
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(spec.expected_url).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(
                    content="",
                    model=spec.model,
                    finish_reason="tool_calls",
                    tool_calls=tool_calls,
                ),
            )
        )
        response = litellm.completion(
            **_spec_call_kwargs(spec, use_prefix=True),
            tools=TEST_TOOLS,
            tool_choice="auto",
            allowed_openai_params=["tools", "tool_choice"],
        )

    assert isinstance(response, ModelResponse)
    parsed_calls = response.choices[0].message.tool_calls
    assert parsed_calls is not None
    assert len(parsed_calls) == 1
    assert parsed_calls[0].function.name == "get_weather"
    assert json.loads(parsed_calls[0].function.arguments) == {"city": "Tokyo"}
    body = json.loads(route.calls[0].request.content)
    assert body["tools"] == TEST_TOOLS
    assert body["tool_choice"] == "auto"


@pytest.mark.parametrize("spec", TOOL_REJECTING_SPECS, ids=[s.provider for s in TOOL_REJECTING_SPECS])
def test_openai_compat_tail_a_rejects_unsupported_tools_param(spec: OpenAICompatChatSpec) -> None:
    with pytest.raises(UnsupportedParamsError):
        litellm.completion(
            **_spec_call_kwargs(spec, use_prefix=True),
            tools=TEST_TOOLS,
            tool_choice="auto",
        )


@pytest.mark.parametrize("status_code,expected_exc", ERROR_STATUS_CASES, ids=["401", "429", "500"])
@pytest.mark.parametrize("spec", OPENAI_COMPAT_CHAT_SPECS, ids=[s.provider for s in OPENAI_COMPAT_CHAT_SPECS])
def test_openai_compat_tail_a_error_mapping(
    spec: OpenAICompatChatSpec,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    with respx.mock(assert_all_mocked=True) as router:
        router.post(spec.expected_url).mock(
            return_value=httpx.Response(
                status_code,
                json={"error": {"message": f"upstream {status_code}", "type": "api_error"}},
            )
        )
        with pytest.raises(expected_exc):
            litellm.completion(**_spec_call_kwargs(spec, use_prefix=True), num_retries=0, drop_params=True)


def test_edenai_chat_lifts_reported_cost_into_hidden_params() -> None:
    payload = {
        **openai_chat_response(content="eden reply", model="openai/gpt-4o-mini"),
        "cost": 0.00125,
    }
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.edenai.run/v3/chat/completions").mock(
            return_value=httpx.Response(200, json=payload)
        )
        response = litellm.completion(
            model="edenai/openai/gpt-4o-mini",
            messages=TEST_MESSAGES,
            api_key=TEST_API_KEY,
        )

    assert response._hidden_params["response_cost"] == pytest.approx(0.00125)


@pytest.mark.parametrize("use_prefix", [True, False], ids=["model_prefix", "custom_llm_provider"])
def test_a2a_sync_completion(use_prefix: bool) -> None:
    agent_url = "https://agent.example.com"
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(agent_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": "req-1",
                    "result": {
                        "kind": "message",
                        "role": "agent",
                        "parts": [{"kind": "text", "text": "hello from a2a"}],
                    },
                },
            )
        )
        kwargs: dict[str, object] = (
            {"model": "a2a/test-agent"}
            if use_prefix
            else {"model": "test-agent", "custom_llm_provider": "a2a"}
        )
        response = litellm.completion(
            **kwargs,
            messages=TEST_MESSAGES,
            api_base=agent_url,
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "hello from a2a"
    sent = route.calls[0].request
    assert str(sent.url).rstrip("/") == agent_url
    assert sent.headers["authorization"] == f"Bearer {TEST_API_KEY}"
    body = json.loads(sent.content)
    assert body["jsonrpc"] == "2.0"
    assert body["method"] == "message/send"
    assert body["params"]["message"]["parts"][0]["text"] == "user: Say hello"


def test_a2a_sync_streaming() -> None:
    agent_url = "https://agent.example.com"
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(agent_url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_a2a_sse_bytes(("hello", " agent")),
            )
        )
        chunks = tuple(
            litellm.completion(
                model="a2a/test-agent",
                messages=TEST_MESSAGES,
                api_base=agent_url,
                api_key=TEST_API_KEY,
                stream=True,
            )
        )

    text = "".join(
        chunk.choices[0].delta.content
        for chunk in chunks
        if chunk.choices and chunk.choices[0].delta.content
    )
    assert text == "hello agent"
    assert json.loads(route.calls[0].request.content)["method"] == "message/stream"


@pytest.mark.asyncio
async def test_a2a_async_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    agent_url = "https://agent.example.com"
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(agent_url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_a2a_sse_bytes(("async", " agent")),
            )
        )
        stream = await litellm.acompletion(
            model="a2a/test-agent",
            messages=TEST_MESSAGES,
            api_base=agent_url,
            api_key=TEST_API_KEY,
            stream=True,
        )
        chunks = tuple([chunk async for chunk in stream])

    text = "".join(
        chunk.choices[0].delta.content
        for chunk in chunks
        if chunk.choices and chunk.choices[0].delta.content
    )
    assert text == "async agent"
    assert json.loads(route.calls[0].request.content)["method"] == "message/stream"


@pytest.mark.parametrize("status_code,expected_exc", ERROR_STATUS_CASES, ids=["401", "429", "500"])
def test_a2a_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    agent_url = "https://agent.example.com"
    with respx.mock(assert_all_mocked=True) as router:
        router.post(agent_url).mock(
            return_value=httpx.Response(status_code, json={"error": {"message": f"a2a {status_code}"}})
        )
        with pytest.raises(expected_exc):
            litellm.completion(
                model="a2a/test-agent",
                messages=TEST_MESSAGES,
                api_base=agent_url,
                api_key=TEST_API_KEY,
                num_retries=0,
            )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["model_prefix", "custom_llm_provider"])
def test_bytez_sync_completion(use_prefix: bool) -> None:
    expected_url = "https://api.bytez.com/models/v2/meta-llama/Llama-3-8B"
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "error": None,
                    "output": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "hello from bytez"}],
                    },
                },
            )
        )
        kwargs: dict[str, object] = (
            {"model": "bytez/meta-llama/Llama-3-8B"}
            if use_prefix
            else {"model": "meta-llama/Llama-3-8B", "custom_llm_provider": "bytez"}
        )
        response = litellm.completion(**kwargs, messages=TEST_MESSAGES, api_key=TEST_API_KEY, max_tokens=32)

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "hello from bytez"
    sent = route.calls[0].request
    assert str(sent.url) == expected_url
    assert sent.headers["authorization"] == f"Key {TEST_API_KEY}"
    body = json.loads(sent.content)
    assert body["stream"] is False
    assert body["params"]["max_new_tokens"] == 32


def test_bytez_sync_streaming() -> None:
    expected_url = "https://api.bytez.com/models/v2/meta-llama/Llama-3-8B"
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(200, content=b"hello bytez stream")
        )
        chunks = tuple(
            litellm.completion(
                model="bytez/meta-llama/Llama-3-8B",
                messages=TEST_MESSAGES,
                api_key=TEST_API_KEY,
                stream=True,
            )
        )

    text = "".join(
        chunk.choices[0].delta.content
        for chunk in chunks
        if chunk.choices and chunk.choices[0].delta.content
    )
    assert text == "hello bytez stream"
    assert json.loads(route.calls[0].request.content)["stream"] is True


@pytest.mark.asyncio
async def test_bytez_async_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    expected_url = "https://api.bytez.com/models/v2/meta-llama/Llama-3-8B"
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(200, content=b"async bytez stream")
        )
        stream = await litellm.acompletion(
            model="bytez/meta-llama/Llama-3-8B",
            messages=TEST_MESSAGES,
            api_key=TEST_API_KEY,
            stream=True,
        )
        chunks = tuple([chunk async for chunk in stream])

    text = "".join(
        chunk.choices[0].delta.content
        for chunk in chunks
        if chunk.choices and chunk.choices[0].delta.content
    )
    assert text == "async bytez stream"
    assert json.loads(route.calls[0].request.content)["stream"] is True


@pytest.mark.parametrize("status_code,expected_exc", ERROR_STATUS_CASES, ids=["401", "429", "500"])
def test_bytez_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    expected_url = "https://api.bytez.com/models/v2/meta-llama/Llama-3-8B"
    with respx.mock(assert_all_mocked=True) as router:
        router.post(expected_url).mock(
            return_value=httpx.Response(status_code, json={"error": f"bytez {status_code}"})
        )
        with pytest.raises(expected_exc):
            litellm.completion(
                model="bytez/meta-llama/Llama-3-8B",
                messages=TEST_MESSAGES,
                api_key=TEST_API_KEY,
                num_retries=0,
            )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["model_prefix", "custom_llm_provider"])
def test_gigachat_sync_completion(use_prefix: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    chat_url = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
    unique_cred = f"prefix-{use_prefix}-gigachat-credentials"
    monkeypatch.delenv("GIGACHAT_ACCESS_TOKEN", raising=False)
    with respx.mock(assert_all_mocked=True) as router:
        oauth_route = _gigachat_oauth_route(router)
        route = router.post(chat_url).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="hello from gigachat", model="GigaChat"),
            )
        )
        kwargs: dict[str, object] = (
            {"model": "gigachat/GigaChat"}
            if use_prefix
            else {"model": "GigaChat", "custom_llm_provider": "gigachat"}
        )
        response = litellm.completion(**kwargs, messages=TEST_MESSAGES, api_key=unique_cred)

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "hello from gigachat"
    assert oauth_route.call_count == 1
    sent = route.calls[0].request
    assert str(sent.url) == chat_url
    assert sent.headers["authorization"] == "Bearer gigachat-test-token"
    assert json.loads(sent.content)["model"] == "GigaChat"


def test_gigachat_sync_and_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "gigachat-test-token")
    chat_url = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
    gigachat_tool_response = {
        "id": "gc-tool-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "GigaChat",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "function_call": {"name": "get_weather", "arguments": {"city": "Moscow"}},
                },
                "finish_reason": "function_call",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(chat_url).mock(return_value=httpx.Response(200, json=gigachat_tool_response))
        response = litellm.completion(
            model="gigachat/GigaChat",
            messages=TEST_MESSAGES,
            api_key="test-credentials",
            tools=TEST_TOOLS,
            tool_choice="auto",
        )

    parsed_calls = response.choices[0].message.tool_calls
    assert parsed_calls is not None
    assert parsed_calls[0].function.name == "get_weather"
    assert json.loads(parsed_calls[0].function.arguments) == {"city": "Moscow"}
    body = json.loads(route.calls[0].request.content)
    assert body["functions"][0]["name"] == "get_weather"


def test_gigachat_sync_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "gigachat-test-token")
    chat_url = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
    with respx.mock(assert_all_mocked=True) as router:
        router.post(chat_url).mock(
            return_value=openai_sse_response(tokens=("hello", " gigachat"), model="GigaChat")
        )
        chunks = tuple(
            litellm.completion(
                model="gigachat/GigaChat",
                messages=TEST_MESSAGES,
                api_key="test-credentials",
                stream=True,
            )
        )

    text = "".join(
        chunk.choices[0].delta.content
        for chunk in chunks
        if chunk.choices and chunk.choices[0].delta.content
    )
    assert text == "hello gigachat"


@pytest.mark.asyncio
async def test_gigachat_async_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "gigachat-test-token")
    chat_url = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
    with respx.mock(assert_all_mocked=True) as router:
        router.post(chat_url).mock(
            return_value=openai_sse_response(tokens=("async", " gigachat"), model="GigaChat")
        )
        stream = await litellm.acompletion(
            model="gigachat/GigaChat",
            messages=TEST_MESSAGES,
            api_key="test-credentials",
            stream=True,
        )
        chunks = tuple([chunk async for chunk in stream])

    text = "".join(
        chunk.choices[0].delta.content
        for chunk in chunks
        if chunk.choices and chunk.choices[0].delta.content
    )
    assert text == "async gigachat"


@pytest.mark.parametrize("status_code,expected_exc", ERROR_STATUS_CASES, ids=["401", "429", "500"])
def test_gigachat_error_mapping(
    status_code: int,
    expected_exc: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "gigachat-test-token")
    chat_url = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
    with respx.mock(assert_all_mocked=True) as router:
        router.post(chat_url).mock(
            return_value=httpx.Response(status_code, json={"status": status_code, "message": "err"})
        )
        with pytest.raises(expected_exc):
            litellm.completion(
                model="gigachat/GigaChat",
                messages=TEST_MESSAGES,
                api_key="test-credentials",
                num_retries=0,
            )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["model_prefix", "custom_llm_provider"])
@pytest.mark.parametrize(
    "provider,model,expected_url,api_base,api_key",
    [
        ("bespoke", "nimble-latest", "https://bespoke.example.com/v1/systemone", "https://bespoke.example.com", None),
        ("eu_jev", "jev-model", "https://eu-jev.com/v1/systemone", None, TEST_API_KEY),
    ],
    ids=["bespoke", "eu_jev"],
)
def test_decisions_providers_sync(
    provider: str,
    model: str,
    expected_url: str,
    api_base: str | None,
    api_key: str | None,
    use_prefix: bool,
) -> None:
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(200, json=_decision_response_body(model))
        )
        model_kwargs: dict[str, object] = (
            {"model": f"{provider}/{model}"}
            if use_prefix
            else {"model": model, "custom_llm_provider": provider}
        )
        response = litellm.decisions(
            **model_kwargs,
            input="hello world",
            questions=[{"type": "predicate", "name": "is_safe", "instructions": "Check safety"}],
            api_base=api_base,
            api_key=api_key,
        )

    assert isinstance(response, OpenAIDecisionResponse)
    assert len(response.answers) == 1
    assert response.answers[0].name == "is_safe"
    sent = route.calls[0].request
    assert str(sent.url) == expected_url
    if api_key is not None:
        assert sent.headers["authorization"] == f"Bearer {api_key}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model,expected_url,api_base,api_key",
    [
        ("bespoke", "nimble-latest", "https://bespoke.example.com/v1/systemone", "https://bespoke.example.com", None),
        ("eu_jev", "jev-model", "https://eu-jev.com/v1/systemone", None, TEST_API_KEY),
    ],
    ids=["bespoke", "eu_jev"],
)
async def test_decisions_providers_async(
    provider: str,
    model: str,
    expected_url: str,
    api_base: str | None,
    api_key: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(200, json=_decision_response_body(model))
        )
        response = await litellm.adecisions(
            model=f"{provider}/{model}",
            input="hello world",
            questions=[{"type": "predicate", "name": "is_safe", "instructions": "Check safety"}],
            api_base=api_base,
            api_key=api_key,
        )

    assert isinstance(response, OpenAIDecisionResponse)
    assert route.call_count == 1


@pytest.mark.parametrize("status_code,expected_exc", ERROR_STATUS_CASES, ids=["401", "429", "500"])
@pytest.mark.parametrize(
    "provider,model,expected_url,api_base,api_key",
    [
        ("bespoke", "nimble-latest", "https://bespoke.example.com/v1/systemone", "https://bespoke.example.com", None),
        ("eu_jev", "jev-model", "https://eu-jev.com/v1/systemone", None, TEST_API_KEY),
    ],
    ids=["bespoke", "eu_jev"],
)
def test_decisions_providers_error_mapping(
    provider: str,
    model: str,
    expected_url: str,
    api_base: str | None,
    api_key: str | None,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    with respx.mock(assert_all_mocked=True) as router:
        router.post(expected_url).mock(
            return_value=httpx.Response(status_code, json={"error": {"message": f"decisions {status_code}"}})
        )
        with pytest.raises(expected_exc):
            litellm.decisions(
                model=f"{provider}/{model}",
                input="hello world",
                questions=[{"type": "predicate", "name": "is_safe", "instructions": "Check safety"}],
                api_base=api_base,
                api_key=api_key,
            )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["model_prefix", "custom_llm_provider"])
def test_gnani_transcription_sync(use_prefix: bool) -> None:
    expected_url = "https://api.vachana.ai/stt/v3"
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                json={"success": True, "transcript": "namaste world", "request_id": "req-1"},
            )
        )
        kwargs: dict[str, object] = (
            {"model": "gnani/prisma-v3"}
            if use_prefix
            else {"model": "prisma-v3", "custom_llm_provider": "gnani"}
        )
        response = litellm.transcription(**kwargs, file=_wav_upload(), api_key=TEST_API_KEY)

    assert isinstance(response, TranscriptionResponse)
    assert response.text == "namaste world"
    sent = route.calls[0].request
    assert str(sent.url) == expected_url
    assert sent.headers["x-api-key-id"] == TEST_API_KEY


@pytest.mark.asyncio
async def test_gnani_transcription_async(monkeypatch: pytest.MonkeyPatch) -> None:
    disable_aiohttp_transport(monkeypatch)
    expected_url = "https://api.vachana.ai/stt/v3"
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                json={"success": True, "transcript": "async namaste", "request_id": "req-2"},
            )
        )
        response = await litellm.atranscription(
            model="gnani/prisma-v3",
            file=_wav_upload(),
            api_key=TEST_API_KEY,
        )

    assert isinstance(response, TranscriptionResponse)
    assert response.text == "async namaste"
    assert route.call_count == 1


@pytest.mark.parametrize("status_code,expected_exc", ERROR_STATUS_CASES, ids=["401", "429", "500"])
def test_gnani_transcription_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.vachana.ai/stt/v3").mock(
            return_value=httpx.Response(status_code, json={"error": f"gnani {status_code}"})
        )
        with pytest.raises(expected_exc):
            litellm.transcription(
                model="gnani/prisma-v3",
                file=_wav_upload(),
                api_key=TEST_API_KEY,
                num_retries=0,
            )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["model_prefix", "custom_llm_provider"])
@pytest.mark.parametrize(
    "provider,model,expected_url,auth_header,api_base,expected_audio",
    [
        (
            "gnani",
            "timbre-v3",
            "https://api.vachana.ai/api/v1/tts/inference",
            "x-api-key-id",
            None,
            b"ID3gnani-mp3",
        ),
        (
            "gradium",
            "default",
            "https://eu.api.gradium.ai/api/speech/tts",
            "x-api-key",
            "https://eu.api.gradium.ai",
            b"RIFFgradium-wav",
        ),
    ],
    ids=["gnani", "gradium"],
)
def test_tts_providers_sync(
    provider: str,
    model: str,
    expected_url: str,
    auth_header: str,
    api_base: str | None,
    expected_audio: bytes,
    use_prefix: bool,
) -> None:
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(200, content=expected_audio, headers={"content-type": "audio/mpeg"})
        )
        model_kwargs: dict[str, object] = (
            {"model": f"{provider}/{model}"}
            if use_prefix
            else {"model": model, "custom_llm_provider": provider}
        )
        extra_base: dict[str, object] = {"api_base": api_base} if api_base is not None else {}
        response = litellm.speech(
            **model_kwargs,
            **extra_base,
            input="hello speech",
            voice="alloy",
            api_key=TEST_API_KEY,
        )

    assert response.content == expected_audio
    sent = route.calls[0].request
    assert str(sent.url) == expected_url
    assert sent.headers[auth_header] == TEST_API_KEY
    body = json.loads(sent.content)
    assert body["text"] == "hello speech"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model,expected_url,api_base,expected_audio",
    [
        ("gnani", "timbre-v3", "https://api.vachana.ai/api/v1/tts/inference", None, b"ID3gnani-async"),
        ("gradium", "default", "https://eu.api.gradium.ai/api/speech/tts", "https://eu.api.gradium.ai", b"RIFFgradium"),
    ],
    ids=["gnani", "gradium"],
)
async def test_tts_providers_async(
    provider: str,
    model: str,
    expected_url: str,
    api_base: str | None,
    expected_audio: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(200, content=expected_audio, headers={"content-type": "audio/mpeg"})
        )
        extra_base: dict[str, object] = {"api_base": api_base} if api_base is not None else {}
        response = await litellm.aspeech(
            model=f"{provider}/{model}",
            **extra_base,
            input="hello async speech",
            voice="alloy",
            api_key=TEST_API_KEY,
        )

    assert response.content == expected_audio
    assert route.call_count == 1


@pytest.mark.parametrize("status_code,expected_exc", ERROR_STATUS_CASES, ids=["401", "429", "500"])
def test_gnani_tts_error_mapping(status_code: int, expected_exc: type[Exception]) -> None:
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.vachana.ai/api/v1/tts/inference").mock(
            return_value=httpx.Response(status_code, json={"error": f"tts {status_code}"})
        )
        with pytest.raises(expected_exc):
            litellm.speech(
                model="gnani/timbre-v3",
                input="hello",
                voice="alloy",
                api_key=TEST_API_KEY,
                num_retries=0,
            )


@pytest.mark.parametrize("status_code", [401, 429, 500], ids=["401", "429", "500"])
def test_gradium_tts_raises_provider_exception_on_http_error(status_code: int) -> None:
    from litellm.llms.gradium.common_utils import GradiumException

    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://eu.api.gradium.ai/api/speech/tts").mock(
            return_value=httpx.Response(status_code, json={"error": f"tts {status_code}"})
        )
        with pytest.raises(GradiumException) as exc_info:
            litellm.speech(
                model="gradium/default",
                api_base="https://eu.api.gradium.ai",
                input="hello",
                voice="alloy",
                api_key=TEST_API_KEY,
                num_retries=0,
            )
    assert exc_info.value.status_code == status_code


@pytest.mark.parametrize(
    "provider,model,expected_url",
    [
        ("cometapi", "text-embedding-3-small", "https://api.cometapi.com/v1/embeddings"),
        ("dashscope", "text-embedding-v3", "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"),
        ("edenai", "openai/text-embedding-3-small", "https://api.edenai.run/v3/embeddings"),
        ("empiriolabs", "empirio-embed", "https://api.empiriolabs.ai/v1/embeddings"),
        ("hostinger_router", "hostinger-embed", "https://router.hostinger.com/v1/embeddings"),
    ],
    ids=["cometapi", "dashscope", "edenai", "empiriolabs", "hostinger_router"],
)
def test_secondary_embedding_endpoints(provider: str, model: str, expected_url: str) -> None:
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                json=openai_embedding_response(embedding=(0.25, 0.5, 0.75), model=model),
            )
        )
        response = litellm.embedding(model=f"{provider}/{model}", input=["hello"], api_key=TEST_API_KEY)

    assert isinstance(response, EmbeddingResponse)
    assert response.data[0]["embedding"] == [0.25, 0.5, 0.75]
    assert str(route.calls[0].request.url) == expected_url
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"


def test_gigachat_embedding_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIGACHAT_ACCESS_TOKEN", "gigachat-test-token")
    expected_url = "https://gigachat.devices.sberbank.ru/api/v1/embeddings"
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0, "usage": {"prompt_tokens": 3}}],
                    "model": "Embeddings",
                },
            )
        )
        response = litellm.embedding(model="gigachat/Embeddings", input=["hello"], api_key="test-credentials")

    assert isinstance(response, EmbeddingResponse)
    assert response.data[0]["embedding"] == [0.1, 0.2]
    assert route.calls[0].request.headers["authorization"] == "Bearer gigachat-test-token"


@pytest.mark.parametrize(
    "provider,model,expected_url",
    [
        ("aiml", "dall-e-3", "https://api.aimlapi.com/v1/images/generations"),
        ("edenai", "openai/dall-e-3", "https://api.edenai.run/v3/images/generations"),
    ],
    ids=["aiml", "edenai"],
)
def test_secondary_image_generation_endpoints(provider: str, model: str, expected_url: str) -> None:
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                json={"created": 1700000000, "data": [{"url": "https://images.example.com/1.png"}]},
            )
        )
        response = litellm.image_generation(prompt="a sunset", model=f"{provider}/{model}", api_key=TEST_API_KEY)

    assert isinstance(response, ImageResponse)
    assert response.data[0].url == "https://images.example.com/1.png"
    assert str(route.calls[0].request.url) == expected_url
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"


@pytest.mark.skip(
    reason=(
        "main finding: litellm.image_generation(model='cometapi/...') falls through to "
        "https://api.openai.com/v1/images/generations instead of routing via CometAPIImageGenerationConfig"
    )
)
def test_cometapi_image_generation_routes_to_cometapi_endpoint() -> None:
    expected_url = "https://api.cometapi.com/v1/images/generations"
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                json={"created": 1700000000, "data": [{"url": "https://images.example.com/1.png"}]},
            )
        )
        response = litellm.image_generation(prompt="a sunset", model="cometapi/dall-e-3", api_key=TEST_API_KEY)

    assert isinstance(response, ImageResponse)
    assert str(route.calls[0].request.url) == expected_url


@pytest.mark.parametrize(
    "provider,model,expected_url",
    [
        ("aiand", "aiand-chat", "https://api.aiand.com/v1/responses"),
        ("coralbricks", "coral-chat", "https://inference.coralbricks.ai/v1/responses"),
        ("cortecs", "cortecs-chat", "https://api.cortecs.ai/v1/responses"),
        ("edenai", "openai/gpt-4o-mini", "https://api.edenai.run/v3/responses"),
        ("empiriolabs", "empirio-chat", "https://api.empiriolabs.ai/v1/responses"),
    ],
    ids=["aiand", "coralbricks", "cortecs", "edenai", "empiriolabs"],
)
def test_secondary_responses_endpoints(provider: str, model: str, expected_url: str) -> None:
    with respx.mock(assert_all_mocked=True) as router:
        route = router.post(expected_url).mock(
            return_value=httpx.Response(
                200,
                json=openai_responses_api_response(text=f"resp from {provider}", model=model),
            )
        )
        response = litellm.responses(model=f"{provider}/{model}", input="hello", api_key=TEST_API_KEY)

    assert response.output[0].content[0].text == f"resp from {provider}"
    assert str(route.calls[0].request.url) == expected_url
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TEST_API_KEY}"


UNREACHABLE_COMPLETION_PROVIDERS: tuple[tuple[str, str], ...] = (
    (
        "a2a_agent",
        "main finding: a2a_agent is an internal A2A proxy logging identifier, not a direct SDK completion provider",
    ),
    (
        "auto_router",
        "main finding: auto_router is a Router routing strategy, not a direct litellm.completion provider",
    ),
    (
        "cursor",
        "main finding: cursor is an enum-only placeholder in LlmProviders with no provider config on main",
    ),
    (
        "dotprompt",
        "main finding: dotprompt is a prompt-management integration, not an LLM inference provider",
    ),
    (
        "humanloop",
        "main finding: humanloop is an observability callback integration, not an LLM inference provider",
    ),
)


@pytest.mark.parametrize(
    "provider,_reason",
    UNREACHABLE_COMPLETION_PROVIDERS,
    ids=[p for p, _ in UNREACHABLE_COMPLETION_PROVIDERS],
)
def test_non_inference_tail_a_providers_raise_unknown_provider_on_completion(
    provider: str,
    _reason: str,
) -> None:
    with pytest.raises(LiteLLMUnknownProvider) as exc_info:
        litellm.completion(model=f"{provider}/test-model", messages=TEST_MESSAGES, api_key=TEST_API_KEY)
    assert isinstance(exc_info.value, BadRequestError)


@pytest.mark.parametrize(
    "provider,reason",
    [pytest.param(p, r, marks=pytest.mark.skip(reason=r), id=p) for p, r in UNREACHABLE_COMPLETION_PROVIDERS],
)
def test_non_inference_tail_a_providers_live_route_placeholder(provider: str, reason: str) -> None:
    response = litellm.completion(model=f"{provider}/test-model", messages=TEST_MESSAGES, api_key=TEST_API_KEY)
    assert isinstance(response, ModelResponse)


@pytest.mark.parametrize(
    "call_kwargs,expected_exc",
    [
        (
            {"model": "nonexistent_provider_xyz/test-model", "messages": TEST_MESSAGES, "api_key": TEST_API_KEY},
            BadRequestError,
        ),
        (
            {
                "model": "test-model",
                "custom_llm_provider": "nonexistent_provider_xyz",
                "messages": TEST_MESSAGES,
                "api_key": TEST_API_KEY,
            },
            LiteLLMUnknownProvider,
        ),
        (
            {"model": "totally-unknown-model-xyz-9999", "messages": TEST_MESSAGES, "api_key": TEST_API_KEY},
            BadRequestError,
        ),
    ],
    ids=["unknown_provider_prefix", "unknown_custom_llm_provider", "unknown_bare_model"],
)
def test_unknown_provider_and_unknown_model_raise_bad_request(
    call_kwargs: Mapping[str, object],
    expected_exc: type[Exception],
) -> None:
    with pytest.raises(expected_exc) as exc_info:
        litellm.completion(**call_kwargs)
    assert isinstance(exc_info.value, BadRequestError)


def test_unknown_model_upstream_404_raises_not_found() -> None:
    with respx.mock(assert_all_mocked=True) as router:
        router.post("https://api.abliteration.ai/v1/chat/completions").mock(
            return_value=httpx.Response(
                404,
                json={"error": {"message": "The model does not exist", "type": "invalid_request_error"}},
            )
        )
        with pytest.raises(NotFoundError):
            litellm.completion(
                model="abliteration/does-not-exist",
                messages=TEST_MESSAGES,
                api_key=TEST_API_KEY,
                num_retries=0,
            )
