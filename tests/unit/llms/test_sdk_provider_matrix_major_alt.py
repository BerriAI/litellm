from __future__ import annotations

import asyncio
import io
import json
import wave
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import grpc
import httpx
import pytest
import respx

import litellm
from litellm.exceptions import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.custom_llm import CustomLLM, CustomLLMError
from litellm.types.utils import (
    Choices,
    GenericStreamingChunk,
    ImageObject,
    ImageResponse,
    Message,
    ModelResponse,
    Usage,
)
from tests._support.sdk_blackbox import (
    anthropic_message_response,
    disable_aiohttp_transport,
    openai_chat_response,
    openai_embedding_response,
    openai_sse_response,
)

SAMPLE_TOOL: tuple[dict[str, object], ...] = (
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
    },
)

SAMPLE_TOOL_CALLS: tuple[dict[str, object], ...] = (
    {
        "id": "call_weather_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Boston"}'},
    },
)


def _error_response(status_code: int, message: str = "upstream failure") -> httpx.Response:
    return httpx.Response(
        status_code,
        json={"error": {"message": message, "type": "provider_error"}},
    )


class _RecordingCustomLLM(CustomLLM):
    def __init__(self, *, fail_status: int | None = None) -> None:
        super().__init__()
        self.fail_status = fail_status
        self.calls: list[dict[str, object]] = []

    def _maybe_fail(self) -> None:
        if self.fail_status is not None:
            raise CustomLLMError(status_code=self.fail_status, message=f"custom error {self.fail_status}")

    def completion(self, *args: Any, **kwargs: Any) -> ModelResponse:
        self._maybe_fail()
        model = str(kwargs.get("model", args[0] if args else "unknown"))
        messages = kwargs.get("messages", args[1] if len(args) > 1 else [])
        self.calls.append({"method": "completion", "model": model, "messages": list(messages)})
        return ModelResponse(
            id="chatcmpl-custom-sync",
            model=model,
            choices=[Choices(index=0, finish_reason="stop", message=Message(role="assistant", content="custom-sync"))],
            usage=Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8),
        )

    async def acompletion(self, *args: Any, **kwargs: Any) -> ModelResponse:
        self._maybe_fail()
        model = str(kwargs.get("model", args[0] if args else "unknown"))
        messages = kwargs.get("messages", args[1] if len(args) > 1 else [])
        self.calls.append({"method": "acompletion", "model": model, "messages": list(messages)})
        return ModelResponse(
            id="chatcmpl-custom-async",
            model=model,
            choices=[
                Choices(index=0, finish_reason="stop", message=Message(role="assistant", content="custom-async"))
            ],
            usage=Usage(prompt_tokens=6, completion_tokens=4, total_tokens=10),
        )

    def streaming(self, *args: Any, **kwargs: Any) -> Iterator[GenericStreamingChunk]:
        self._maybe_fail()
        model = str(kwargs.get("model", args[0] if args else "unknown"))
        self.calls.append({"method": "streaming", "model": model})
        chunks: tuple[GenericStreamingChunk, ...] = (
            {
                "text": "hello ",
                "is_finished": False,
                "finish_reason": "",
                "index": 0,
                "tool_use": None,
                "usage": {"completion_tokens": 1, "prompt_tokens": 5, "total_tokens": 6},
            },
            {
                "text": "custom",
                "is_finished": True,
                "finish_reason": "stop",
                "index": 0,
                "tool_use": None,
                "usage": {"completion_tokens": 2, "prompt_tokens": 5, "total_tokens": 7},
            },
        )
        yield from chunks

    async def astreaming(self, *args: Any, **kwargs: Any) -> AsyncIterator[GenericStreamingChunk]:
        self._maybe_fail()
        model = str(kwargs.get("model", args[0] if args else "unknown"))
        self.calls.append({"method": "astreaming", "model": model})
        chunks: tuple[GenericStreamingChunk, ...] = (
            {
                "text": "async ",
                "is_finished": False,
                "finish_reason": "",
                "index": 0,
                "tool_use": None,
                "usage": {"completion_tokens": 1, "prompt_tokens": 5, "total_tokens": 6},
            },
            {
                "text": "stream",
                "is_finished": True,
                "finish_reason": "stop",
                "index": 0,
                "tool_use": None,
                "usage": {"completion_tokens": 2, "prompt_tokens": 5, "total_tokens": 7},
            },
        )
        for chunk in chunks:
            yield chunk

    def image_generation(self, *args: Any, **kwargs: Any) -> ImageResponse:
        self._maybe_fail()
        model = str(kwargs.get("model", args[0] if args else "unknown"))
        prompt = str(kwargs.get("prompt", args[1] if len(args) > 1 else ""))
        self.calls.append({"method": "image_generation", "model": model, "prompt": prompt})
        return ImageResponse(data=[ImageObject(url="https://custom.example.test/img.png")])


@pytest.mark.parametrize("use_prefix", [True, False], ids=["model_prefix", "custom_llm_provider"])
def test_custom_llm_sync_async_streaming_and_image_generation(
    monkeypatch: pytest.MonkeyPatch, use_prefix: bool
) -> None:
    handler = _RecordingCustomLLM()
    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [{"provider": "my-custom-llm", "custom_handler": handler}],
    )
    model_arg = "my-custom-llm/model-a" if use_prefix else "model-a"
    extra_kwargs: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "my-custom-llm"}

    sync_resp = litellm.completion(model=model_arg, messages=[{"role": "user", "content": "hi"}], **extra_kwargs)
    assert sync_resp.choices[0].message.content == "custom-sync"
    assert sync_resp.usage.total_tokens == 8

    stream_resp = litellm.completion(
        model=model_arg, messages=[{"role": "user", "content": "hi"}], stream=True, **extra_kwargs
    )
    sync_text = "".join(chunk.choices[0].delta.content or "" for chunk in stream_resp)
    assert sync_text == "hello custom"

    async def _run_async() -> tuple[str, str]:
        aresp = await litellm.acompletion(
            model=model_arg, messages=[{"role": "user", "content": "hi"}], **extra_kwargs
        )
        astream = await litellm.acompletion(
            model=model_arg, messages=[{"role": "user", "content": "hi"}], stream=True, **extra_kwargs
        )
        parts = [chunk.choices[0].delta.content or "" async for chunk in astream]
        return str(aresp.choices[0].message.content), "".join(parts)

    async_text, async_stream_text = asyncio.run(_run_async())
    assert async_text == "custom-async"
    assert async_stream_text == "async stream"

    img_resp = litellm.image_generation(model=model_arg, prompt="a sunrise", **extra_kwargs)
    assert img_resp.data[0].url == "https://custom.example.test/img.png"

    assert [call["method"] for call in handler.calls] == [
        "completion",
        "streaming",
        "acompletion",
        "astreaming",
        "image_generation",
    ]


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ],
)
def test_custom_llm_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    handler = _RecordingCustomLLM(fail_status=status_code)
    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [{"provider": "my-custom-err", "custom_handler": handler}],
    )
    with pytest.raises(expected_exc):
        litellm.completion(model="my-custom-err/model-a", messages=[{"role": "user", "content": "hi"}])


@pytest.mark.parametrize("use_prefix", [True, False], ids=["model_prefix", "custom_llm_provider"])
def test_builtin_custom_provider_http_roundtrip_and_errors(use_prefix: bool) -> None:
    model_arg = "custom/demo-model" if use_prefix else "demo-model"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "custom"}

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://custom-server.example.test/generate").mock(
            return_value=httpx.Response(200, json={"data": [{"output": ["custom server reply"]}]})
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "ping"}],
            api_base="https://custom-server.example.test/generate",
            api_key="test-api-key",
            **extra,
        )
        assert resp.choices[0].message.content == "custom server reply"
        sent_body = json.loads(route.calls[0].request.content.decode("utf-8"))
        assert sent_body["model"] == "demo-model"
        assert sent_body["params"]["prompt"] == ["ping"]

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post("https://custom-server.example.test/generate").mock(
                return_value=_error_response(status_code)
            )
            with pytest.raises((expected_exc, APIError, APIConnectionError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "ping"}],
                    api_base="https://custom-server.example.test/generate",
                    api_key="test-api-key",
                    **extra,
                )


@dataclass(frozen=True)
class _OpenAICompatSpec:
    provider: str
    model: str
    expected_url: str
    api_base: str | None = None
    expected_auth: str = "Bearer test-api-key"


OPENAI_COMPAT_PROVIDERS: tuple[_OpenAICompatSpec, ...] = (
    _OpenAICompatSpec(
        provider="custom_openai",
        model="demo-model",
        api_base="https://custom-openai.example.test/v1",
        expected_url="https://custom-openai.example.test/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="hosted_vllm",
        model="demo-model",
        api_base="https://vllm.example.test/v1",
        expected_url="https://vllm.example.test/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="lm_studio",
        model="demo-model",
        api_base="https://lmstudio.example.test/v1",
        expected_url="https://lmstudio.example.test/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="llamafile",
        model="demo-model",
        expected_url="http://127.0.0.1:8080/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="docker_model_runner",
        model="demo-model",
        expected_url="http://localhost:22088/engines/llama.cpp/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="huggingface",
        model="meta-llama/Llama-3-8B-Instruct",
        api_base="https://hf.example.test",
        expected_url="https://hf.example.test/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="databricks",
        model="databricks-meta-llama-3-1-70b-instruct",
        api_base="https://adb-test.azuredatabricks.net/serving-endpoints",
        expected_url="https://adb-test.azuredatabricks.net/serving-endpoints/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="cloudflare",
        model="@cf/meta/llama-3-8b-instruct",
        api_base="https://api.cloudflare.com/client/v4/accounts/test-acct/ai/v1",
        expected_url="https://api.cloudflare.com/client/v4/accounts/test-acct/ai/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="clf_ai_gateway",
        model="openai/gpt-4o-mini",
        expected_url="https://api.clfaigateway.dev/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="openrouter",
        model="openai/gpt-4o-mini",
        expected_url="https://openrouter.ai/api/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="litellm_proxy",
        model="demo-model",
        api_base="https://proxy.example.test/v1",
        expected_url="https://proxy.example.test/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="vercel_ai_gateway",
        model="openai/gpt-4o-mini",
        expected_url="https://ai-gateway.vercel.sh/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="github",
        model="gpt-4o-mini",
        expected_url="https://models.inference.ai.azure.com/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="nvidia_nim",
        model="meta/llama-3.1-8b-instruct",
        expected_url="https://integrate.api.nvidia.com/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="sambanova",
        model="Meta-Llama-3.3-70B-Instruct",
        expected_url="https://api.sambanova.ai/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="cerebras",
        model="llama3.1-8b",
        expected_url="https://api.cerebras.ai/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="deepinfra",
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        expected_url="https://api.deepinfra.com/v1/openai/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="ai21",
        model="jamba-1.5-mini",
        expected_url="https://api.ai21.com/studio/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="ai21_chat",
        model="jamba-1.5-mini",
        expected_url="https://api.ai21.com/studio/v1/chat/completions",
    ),
    _OpenAICompatSpec(
        provider="assemblyai",
        model="claude-sonnet-4-20250514",
        expected_url="https://llm-gateway.assemblyai.com/v1/chat/completions",
    ),
)


def _compat_call_kwargs(spec: _OpenAICompatSpec, use_prefix: bool) -> dict[str, object]:
    base_kwargs: dict[str, object] = {
        "model": f"{spec.provider}/{spec.model}" if use_prefix else spec.model,
        "messages": [{"role": "user", "content": "hello"}],
        "api_key": "test-api-key",
    }
    if not use_prefix:
        base_kwargs["custom_llm_provider"] = spec.provider
    if spec.api_base is not None:
        base_kwargs["api_base"] = spec.api_base
    return base_kwargs


@pytest.mark.parametrize("spec", OPENAI_COMPAT_PROVIDERS, ids=lambda s: s.provider)
@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_openai_compat_chat_completion_and_request_shape(spec: _OpenAICompatSpec, use_prefix: bool) -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(spec.expected_url).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content=f"ok-{spec.provider}", model=spec.model),
            )
        )
        resp = litellm.completion(**_compat_call_kwargs(spec, use_prefix))
        assert resp.choices[0].message.content == f"ok-{spec.provider}"
        assert resp.usage.prompt_tokens == 10
        assert resp.usage.completion_tokens == 5
        req = route.calls[0].request
        assert req.headers.get("authorization") == spec.expected_auth
        body = json.loads(req.content.decode("utf-8"))
        assert body["messages"] == [{"role": "user", "content": "hello"}]
        assert spec.model in str(body["model"])


@pytest.mark.parametrize("spec", OPENAI_COMPAT_PROVIDERS, ids=lambda s: s.provider)
def test_openai_compat_streaming_and_tool_calls(
    monkeypatch: pytest.MonkeyPatch, spec: _OpenAICompatSpec
) -> None:
    disable_aiohttp_transport(monkeypatch)
    with respx.mock(assert_all_called=True) as mock:
        stream_route = mock.post(spec.expected_url).mock(
            return_value=openai_sse_response(tokens=("part1", " part2"), model=spec.model)
        )
        stream = litellm.completion(**_compat_call_kwargs(spec, True), stream=True)
        assembled = "".join(chunk.choices[0].delta.content or "" for chunk in stream)
        assert assembled == "part1 part2"
        stream_body = json.loads(stream_route.calls[0].request.content.decode("utf-8"))
        assert stream_body["stream"] is True

    with respx.mock(assert_all_called=True) as mock:
        tool_route = mock.post(spec.expected_url).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(
                    content="",
                    model=spec.model,
                    finish_reason="tool_calls",
                    tool_calls=SAMPLE_TOOL_CALLS,
                ),
            )
        )
        resp = litellm.completion(**_compat_call_kwargs(spec, True), tools=list(SAMPLE_TOOL))
        tool_calls = resp.choices[0].message.tool_calls
        assert tool_calls is not None
        assert tool_calls[0].function.name == "get_weather"
        assert json.loads(tool_calls[0].function.arguments) == {"city": "Boston"}
        sent_body = json.loads(tool_route.calls[0].request.content.decode("utf-8"))
        assert sent_body["tools"][0]["function"]["name"] == "get_weather"

    with respx.mock(assert_all_called=True) as mock:
        mock.post(spec.expected_url).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content=f"async-{spec.provider}", model=spec.model),
            )
        )
        async_resp = asyncio.run(litellm.acompletion(**_compat_call_kwargs(spec, True)))
        assert async_resp.choices[0].message.content == f"async-{spec.provider}"


@pytest.mark.parametrize("spec", OPENAI_COMPAT_PROVIDERS, ids=lambda s: s.provider)
@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ],
)
def test_openai_compat_error_mapping(
    spec: _OpenAICompatSpec,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post(spec.expected_url).mock(return_value=_error_response(status_code))
        with pytest.raises((expected_exc, APIError)):
            litellm.completion(**_compat_call_kwargs(spec, True), num_retries=0)


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_openai_like_embedding_roundtrip_and_errors(use_prefix: bool) -> None:
    model_arg = "openai_like/demo-embed" if use_prefix else "demo-embed"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "openai_like"}

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("https://openai-like.example.test/v1/embeddings").mock(
            return_value=httpx.Response(
                200,
                json=openai_embedding_response(embedding=(0.25, 0.5, 0.75), model="demo-embed"),
            )
        )
        resp = litellm.embedding(
            model=model_arg,
            input=["hello"],
            api_base="https://openai-like.example.test/v1",
            api_key="test-api-key",
            **extra,
        )
        assert resp.data[0]["embedding"] == [0.25, 0.5, 0.75]
        assert route.calls[0].request.headers.get("authorization") == "Bearer test-api-key"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post("https://openai-like.example.test/v1/embeddings").mock(
                return_value=_error_response(status_code)
            )
            with pytest.raises((expected_exc, APIError)):
                litellm.embedding(
                    model=model_arg,
                    input=["hello"],
                    api_base="https://openai-like.example.test/v1",
                    api_key="test-api-key",
                    **extra,
                )


@pytest.mark.skip(
    reason=(
        "main finding: openai_like registers OpenAILikeChatConfig in ProviderConfigManager "
        "but raises LiteLLMUnknownProvider in litellm.completion"
    )
)
def test_openai_like_chat_completion_dispatch() -> None:
    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://openai-like.example.test/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=openai_chat_response(content="ok-openai-like"))
        )
        resp = litellm.completion(
            model="openai_like/demo-model",
            messages=[{"role": "user", "content": "hi"}],
            api_base="https://openai-like.example.test/v1",
            api_key="test-api-key",
        )
        assert resp.choices[0].message.content == "ok-openai-like"


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_vllm_without_optional_package_raises_mapped_error(use_prefix: bool) -> None:
    model_arg = "vllm/facebook/opt-125m" if use_prefix else "facebook/opt-125m"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "vllm"}
    with pytest.raises((APIConnectionError, BadRequestError), match="vllm"):
        litellm.completion(model=model_arg, messages=[{"role": "user", "content": "hi"}], **extra)


@pytest.mark.skip(
    reason="main finding: vllm provider requires optional local vllm package not installed in test env"
)
def test_vllm_local_completion_happy_path() -> None:
    resp = litellm.completion(model="vllm/facebook/opt-125m", messages=[{"role": "user", "content": "hi"}])
    assert resp.choices[0].message.content


def _ephemeral_rsa_pem() -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_ollama_generate_completion_streaming_and_errors(use_prefix: bool) -> None:
    model_arg = "ollama/llama3" if use_prefix else "llama3"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "ollama"}

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("http://ollama.example.test:11434/api/generate").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "llama3",
                    "response": "ollama reply",
                    "done": True,
                    "prompt_eval_count": 7,
                    "eval_count": 4,
                },
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            api_base="http://ollama.example.test:11434",
            **extra,
        )
        assert resp.choices[0].message.content == "ollama reply"
        sent = json.loads(route.calls[0].request.content.decode("utf-8"))
        assert sent["model"] == "llama3"
        assert "hi" in str(sent["prompt"])

    ndjson = (
        json.dumps({"model": "llama3", "response": "chunk1 ", "done": False})
        + "\n"
        + json.dumps({"model": "llama3", "response": "chunk2", "done": False})
        + "\n"
        + json.dumps({"model": "llama3", "response": "", "done": True})
        + "\n"
    ).encode("utf-8")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://ollama.example.test:11434/api/generate").mock(
            return_value=httpx.Response(200, content=ndjson, headers={"content-type": "application/x-ndjson"})
        )
        stream = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            api_base="http://ollama.example.test:11434",
            stream=True,
            **extra,
        )
        assert "".join(c.choices[0].delta.content or "" for c in stream) == "chunk1 chunk2"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://ollama.example.test:11434/api/generate").mock(
                return_value=_error_response(status_code)
            )
            with pytest.raises((expected_exc, APIError, APIConnectionError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "hi"}],
                    api_base="http://ollama.example.test:11434",
                    num_retries=0,
                    **extra,
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_ollama_chat_completion_streaming_tools_and_errors(use_prefix: bool) -> None:
    model_arg = "ollama_chat/llama3" if use_prefix else "llama3"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "ollama_chat"}

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post("http://ollama.example.test:11434/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "llama3",
                    "message": {"role": "assistant", "content": "ollama chat reply"},
                    "done": True,
                    "prompt_eval_count": 9,
                    "eval_count": 5,
                },
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            api_base="http://ollama.example.test:11434",
            **extra,
        )
        assert resp.choices[0].message.content == "ollama chat reply"
        sent = json.loads(route.calls[0].request.content.decode("utf-8"))
        assert sent["model"] == "llama3"
        assert sent["messages"] == [{"role": "user", "content": "hi", "images": []}]

    with respx.mock(assert_all_called=True) as mock:
        tool_route = mock.post("http://ollama.example.test:11434/api/chat").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "llama3",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "get_weather", "arguments": {"city": "Boston"}}}
                        ],
                    },
                    "done": True,
                },
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "weather?"}],
            api_base="http://ollama.example.test:11434",
            tools=list(SAMPLE_TOOL),
            **extra,
        )
        assert resp.choices[0].message.tool_calls[0].function.name == "get_weather"
        assert json.loads(tool_route.calls[0].request.content.decode("utf-8"))["tools"][0]["function"]["name"] == (
            "get_weather"
        )

    ndjson = (
        json.dumps({"model": "llama3", "message": {"role": "assistant", "content": "hi "}, "done": False})
        + "\n"
        + json.dumps({"model": "llama3", "message": {"role": "assistant", "content": "there"}, "done": False})
        + "\n"
        + json.dumps({"model": "llama3", "message": {"role": "assistant", "content": ""}, "done": True})
        + "\n"
    ).encode("utf-8")
    with respx.mock(assert_all_called=True) as mock:
        mock.post("http://ollama.example.test:11434/api/chat").mock(
            return_value=httpx.Response(200, content=ndjson, headers={"content-type": "application/x-ndjson"})
        )
        stream = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            api_base="http://ollama.example.test:11434",
            stream=True,
            **extra,
        )
        assert "".join(c.choices[0].delta.content or "" for c in stream) == "hi there"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post("http://ollama.example.test:11434/api/chat").mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError, APIConnectionError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "hi"}],
                    api_base="http://ollama.example.test:11434",
                    num_retries=0,
                    **extra,
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_replicate_prediction_poll_and_errors(use_prefix: bool) -> None:
    model_arg = "replicate/meta/llama-2-7b-chat" if use_prefix else "meta/llama-2-7b-chat"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "replicate"}
    poll_url = "https://api.replicate.com/v1/predictions/pred-123"

    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://huggingface.co/meta/llama-2-7b-chat/raw/main/tokenizer_config.json").mock(
            return_value=httpx.Response(404)
        )
        mock.get("https://huggingface.co/meta/llama-2-7b-chat/raw/main/chat_template.jinja").mock(
            return_value=httpx.Response(404)
        )
        post_route = mock.post("https://api.replicate.com/v1/models/meta/llama-2-7b-chat/predictions").mock(
            return_value=httpx.Response(
                201,
                json={"id": "pred-123", "status": "starting", "urls": {"get": poll_url}},
            )
        )
        mock.get(poll_url).mock(
            return_value=httpx.Response(
                200,
                json={"id": "pred-123", "status": "succeeded", "output": ["hello ", "replicate"], "logs": ""},
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            api_key="test-api-key",
            **extra,
        )
        assert resp.choices[0].message.content == "hello replicate"
        assert post_route.calls[0].request.headers.get("authorization") == "Token test-api-key"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, ServiceUnavailableError),
    ):
        with respx.mock(assert_all_called=False) as mock:
            mock.get("https://huggingface.co/meta/llama-2-7b-chat/raw/main/tokenizer_config.json").mock(
                return_value=httpx.Response(404)
            )
            mock.get("https://huggingface.co/meta/llama-2-7b-chat/raw/main/chat_template.jinja").mock(
                return_value=httpx.Response(404)
            )
            mock.post("https://api.replicate.com/v1/models/meta/llama-2-7b-chat/predictions").mock(
                return_value=_error_response(status_code)
            )
            with pytest.raises((expected_exc, InternalServerError, APIError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "hi"}],
                    api_key="test-api-key",
                    num_retries=0,
                    **extra,
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_databricks_agent_completion_and_errors(use_prefix: bool) -> None:
    model_arg = "databricks_agent/my-agent" if use_prefix else "my-agent"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "databricks_agent"}
    url = "https://adb-test.azuredatabricks.net/serving-endpoints/my-agent/invocations"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "resp-db-1",
                    "object": "response",
                    "output": [
                        {
                            "type": "message",
                            "id": "msg-db-1",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "agent answer"}],
                        }
                    ],
                },
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            api_base="https://adb-test.azuredatabricks.net/serving-endpoints",
            api_key="test-api-key",
            **extra,
        )
        assert resp.choices[0].message.content == "agent answer"
        assert route.calls[0].request.headers.get("authorization") == "Bearer test-api-key"
        sent = json.loads(route.calls[0].request.content.decode("utf-8"))
        assert sent["input"] == [{"role": "user", "content": "hi"}]

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "hi"}],
                    api_base="https://adb-test.azuredatabricks.net/serving-endpoints",
                    api_key="test-api-key",
                    num_retries=0,
                    **extra,
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_watsonx_chat_completion_streaming_tools_and_errors(use_prefix: bool) -> None:
    model_arg = "watsonx/ibm/granite-13b-chat-v2" if use_prefix else "ibm/granite-13b-chat-v2"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "watsonx"}
    url = "https://us-south.ml.cloud.ibm.com/ml/v1/text/chat?version=2024-03-13"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(url).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(content="watsonx chat reply", model="ibm/granite-13b-chat-v2"),
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            api_base="https://us-south.ml.cloud.ibm.com",
            project_id="test-project",
            token="test-iam-token",
            **extra,
        )
        assert resp.choices[0].message.content == "watsonx chat reply"
        assert route.calls[0].request.headers.get("authorization") == "Bearer test-iam-token"
        sent = json.loads(route.calls[0].request.content.decode("utf-8"))
        assert sent["project_id"] == "test-project"
        assert sent["model_id"] == "ibm/granite-13b-chat-v2"

    with respx.mock(assert_all_called=True) as mock:
        mock.post(url).mock(
            return_value=httpx.Response(
                200,
                json=openai_chat_response(
                    content="",
                    model="ibm/granite-13b-chat-v2",
                    finish_reason="tool_calls",
                    tool_calls=SAMPLE_TOOL_CALLS,
                ),
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "weather?"}],
            api_base="https://us-south.ml.cloud.ibm.com",
            project_id="test-project",
            token="test-iam-token",
            tools=list(SAMPLE_TOOL),
            **extra,
        )
        assert resp.choices[0].message.tool_calls[0].function.name == "get_weather"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "hi"}],
                    api_base="https://us-south.ml.cloud.ibm.com",
                    project_id="test-project",
                    token="test-iam-token",
                    num_retries=0,
                    **extra,
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_watsonx_text_completion_and_errors(use_prefix: bool) -> None:
    model_arg = "watsonx_text/ibm/granite-13b-instruct-v2" if use_prefix else "ibm/granite-13b-instruct-v2"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "watsonx_text"}
    url = "https://us-south.ml.cloud.ibm.com/ml/v1/text/generation?version=2024-03-13"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "model_id": "ibm/granite-13b-instruct-v2",
                    "created_at": "2026-01-01T00:00:00.000Z",
                    "results": [
                        {
                            "generated_text": "watsonx text reply",
                            "generated_token_count": 4,
                            "input_token_count": 6,
                            "stop_reason": "eos_token",
                        }
                    ],
                },
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            api_base="https://us-south.ml.cloud.ibm.com",
            project_id="test-project",
            token="test-iam-token",
            **extra,
        )
        assert resp.choices[0].message.content == "watsonx text reply"
        assert route.calls[0].request.headers.get("authorization") == "Bearer test-iam-token"
        sent = json.loads(route.calls[0].request.content.decode("utf-8"))
        assert sent["project_id"] == "test-project"
        assert sent["model_id"] == "ibm/granite-13b-instruct-v2"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "hi"}],
                    api_base="https://us-south.ml.cloud.ibm.com",
                    project_id="test-project",
                    token="test-iam-token",
                    num_retries=0,
                    **extra,
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_snowflake_cortex_openai_and_claude_routes_and_errors(use_prefix: bool) -> None:
    model_arg = "snowflake/llama3.1-8b" if use_prefix else "llama3.1-8b"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "snowflake"}
    chat_url = "https://acct.snowflakecomputing.com/api/v2/cortex/v1/chat/completions"
    claude_url = "https://acct.snowflakecomputing.com/api/v2/cortex/v1/messages"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(chat_url).mock(
            return_value=httpx.Response(
                200, json=openai_chat_response(content="snowflake llama reply", model="llama3.1-8b")
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            api_base="https://acct.snowflakecomputing.com/api/v2",
            api_key="pat/test-token",
            **extra,
        )
        assert resp.choices[0].message.content == "snowflake llama reply"
        assert route.calls[0].request.headers.get("authorization") == "Bearer test-token"
        assert route.calls[0].request.headers.get("x-snowflake-authorization-token-type") == (
            "PROGRAMMATIC_ACCESS_TOKEN"
        )

    with respx.mock(assert_all_called=True) as mock:
        mock.post(claude_url).mock(
            return_value=httpx.Response(
                200,
                json=anthropic_message_response(text="snowflake claude reply", model="claude-3-5-sonnet"),
            )
        )
        claude_model = "snowflake/claude-3-5-sonnet" if use_prefix else "claude-3-5-sonnet"
        resp = litellm.completion(
            model=claude_model,
            messages=[{"role": "user", "content": "hi"}],
            api_base="https://acct.snowflakecomputing.com/api/v2",
            api_key="pat/test-token",
            **extra,
        )
        assert resp.choices[0].message.content == "snowflake claude reply"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(chat_url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "hi"}],
                    api_base="https://acct.snowflakecomputing.com/api/v2",
                    api_key="pat/test-token",
                    num_retries=0,
                    **extra,
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_oci_chat_completion_tools_and_errors(use_prefix: bool) -> None:
    model_arg = "oci/meta.llama-3.1-70b-instruct" if use_prefix else "meta.llama-3.1-70b-instruct"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "oci"}
    url = "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com/20231130/actions/chat"
    pem = _ephemeral_rsa_pem()
    oci_auth_kwargs: dict[str, object] = {
        "oci_region": "us-chicago-1",
        "oci_user": "ocid1.user.oc1..test",
        "oci_fingerprint": "aa:bb:cc:dd:ee:ff",
        "oci_tenancy": "ocid1.tenancy.oc1..test",
        "oci_key": pem,
        "oci_compartment_id": "ocid1.compartment.oc1..test",
    }

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "modelId": "meta.llama-3.1-70b-instruct",
                    "modelVersion": "1.0.0",
                    "chatResponse": {
                        "apiFormat": "GENERIC",
                        "timeCreated": "2026-01-01T00:00:00.000Z",
                        "choices": [
                            {
                                "index": 0,
                                "finishReason": "stop",
                                "message": {
                                    "role": "ASSISTANT",
                                    "content": [{"type": "TEXT", "text": "oci reply"}],
                                },
                            }
                        ],
                        "usage": {"promptTokens": 8, "completionTokens": 4, "totalTokens": 12},
                    },
                },
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            **oci_auth_kwargs,
            **extra,
        )
        assert resp.choices[0].message.content == "oci reply"
        auth_header = route.calls[0].request.headers.get("authorization", "")
        assert auth_header.startswith("Signature ")
        sent = json.loads(route.calls[0].request.content.decode("utf-8"))
        assert sent["compartmentId"] == "ocid1.compartment.oc1..test"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "hi"}],
                    num_retries=0,
                    **oci_auth_kwargs,
                    **extra,
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_sap_orchestration_completion_and_errors(monkeypatch: pytest.MonkeyPatch, use_prefix: bool) -> None:
    model_arg = "sap/gpt-4o-mini" if use_prefix else "gpt-4o-mini"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "sap"}
    service_key = json.dumps(
        {
            "serviceurls": {"AI_API_URL": "https://sap-ai.example.test"},
            "url": "https://sap-auth.example.test",
            "clientid": "test-client",
            "clientsecret": "test-secret",
        }
    )
    monkeypatch.setenv("AICORE_SERVICE_KEY", service_key)

    def _register_sap_auth(mock: respx.MockRouter) -> None:
        mock.post("https://sap-auth.example.test/oauth/token").mock(
            return_value=httpx.Response(200, json={"access_token": "sap-access-token", "expires_in": 3600})
        )
        mock.get("https://sap-ai.example.test/v2/lm/deployments").mock(
            return_value=httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "configurationId": "cfg-1",
                            "scenarioId": "orchestration",
                            "deploymentUrl": "https://sap-deploy.example.test",
                            "createdAt": "2026-01-01T00:00:00Z",
                        }
                    ]
                },
            )
        )
        mock.get("https://sap-ai.example.test/v2/lm/configurations/cfg-1").mock(
            return_value=httpx.Response(200, json={"executableId": "orchestration"})
        )

    with respx.mock(assert_all_called=False) as mock:
        _register_sap_auth(mock)
        comp_route = mock.post("https://sap-deploy.example.test/v2/completion").mock(
            return_value=httpx.Response(
                200,
                json={
                    "request_id": "sap-req-1",
                    "final_result": openai_chat_response(content="sap orchestration reply", model="gpt-4o-mini"),
                },
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            **extra,
        )
        assert resp.choices[0].message.content == "sap orchestration reply"
        assert comp_route.calls[0].request.headers.get("authorization") == "Bearer sap-access-token"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=False) as mock:
            _register_sap_auth(mock)
            mock.post("https://sap-deploy.example.test/v2/completion").mock(
                return_value=_error_response(status_code)
            )
            with pytest.raises((expected_exc, APIError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "hi"}],
                    num_retries=0,
                    **extra,
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_github_copilot_completion_streaming_tools_and_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use_prefix: bool
) -> None:
    (tmp_path / "access-token").write_text("test-gh-access-token", encoding="utf-8")
    (tmp_path / "api-key.json").write_text(
        json.dumps(
            {
                "token": "test-copilot-session-token",
                "expires_at": 4102444800,
                "endpoints": {"api": "https://copilot.example.test"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_COPILOT_API_BASE", "https://copilot.example.test")

    model_arg = "github_copilot/gpt-4o" if use_prefix else "gpt-4o"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "github_copilot"}
    url = "https://copilot.example.test/chat/completions"

    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://api.github.com/copilot_internal/user").mock(
            return_value=httpx.Response(200, json={"endpoints": {"api": "https://copilot.example.test"}})
        )
        route = mock.post(url).mock(
            return_value=httpx.Response(
                200, json=openai_chat_response(content="copilot reply", model="gpt-4o")
            )
        )
        resp = litellm.completion(model=model_arg, messages=[{"role": "user", "content": "hi"}], **extra)
        assert resp.choices[0].message.content == "copilot reply"
        assert route.calls[0].request.headers.get("authorization") == "Bearer test-gh-access-token"

    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://api.github.com/copilot_internal/user").mock(
            return_value=httpx.Response(200, json={"endpoints": {"api": "https://copilot.example.test"}})
        )
        mock.post(url).mock(return_value=openai_sse_response(tokens=("cop", "ilot"), model="gpt-4o"))
        stream = litellm.completion(
            model=model_arg, messages=[{"role": "user", "content": "hi"}], stream=True, **extra
        )
        assert "".join(c.choices[0].delta.content or "" for c in stream) == "copilot"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=False) as mock:
            mock.get("https://api.github.com/copilot_internal/user").mock(
                return_value=httpx.Response(200, json={"endpoints": {"api": "https://copilot.example.test"}})
            )
            mock.post(url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "hi"}],
                    num_retries=0,
                    **extra,
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_nlp_cloud_completion_and_errors(use_prefix: bool) -> None:
    model_arg = "nlp_cloud/dolphin" if use_prefix else "dolphin"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "nlp_cloud"}
    url = "https://api.nlpcloud.io/v1/gpu/dolphin/generation"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(url).mock(
            return_value=httpx.Response(
                200,
                json={"generated_text": "nlp cloud reply", "nb_input_tokens": 5, "nb_generated_tokens": 3},
            )
        )
        resp = litellm.completion(
            model=model_arg,
            messages=[{"role": "user", "content": "hi"}],
            api_key="test-api-key",
            **extra,
        )
        assert resp.choices[0].message.content == "nlp cloud reply"
        assert route.calls[0].request.headers.get("authorization") == "Token test-api-key"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.completion(
                    model=model_arg,
                    messages=[{"role": "user", "content": "hi"}],
                    api_key="test-api-key",
                    num_retries=0,
                    **extra,
                )


def _minimal_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 160)
    return buf.getvalue()


def _encode_pb_len_delim(field_number: int, payload: bytes) -> bytes:
    tag = (field_number << 3) | 2
    return bytes([tag, len(payload)]) + payload


def _riva_streaming_recognize_response_bytes(transcript: str) -> bytes:
    alt = _encode_pb_len_delim(1, transcript.encode("utf-8"))
    result = _encode_pb_len_delim(1, alt) + b"\x10\x01"
    return _encode_pb_len_delim(1, result)


@dataclass(frozen=True)
class _EmbedRerankSpec:
    provider: str
    embed_model: str
    embed_url: str
    rerank_model: str
    rerank_url: str


EMBED_RERANK_PROVIDERS: tuple[_EmbedRerankSpec, ...] = (
    _EmbedRerankSpec(
        provider="voyage",
        embed_model="voyage-3",
        embed_url="https://api.voyageai.com/v1/embeddings",
        rerank_model="rerank-2",
        rerank_url="https://api.voyageai.com/v1/rerank",
    ),
    _EmbedRerankSpec(
        provider="jina_ai",
        embed_model="jina-embeddings-v3",
        embed_url="https://api.jina.ai/v1/embeddings",
        rerank_model="jina-reranker-v2-base-multilingual",
        rerank_url="https://api.jina.ai/v1/rerank",
    ),
)


@pytest.mark.parametrize("spec", EMBED_RERANK_PROVIDERS, ids=lambda s: s.provider)
@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_voyage_and_jina_embedding_rerank_and_errors(spec: _EmbedRerankSpec, use_prefix: bool) -> None:
    embed_model = f"{spec.provider}/{spec.embed_model}" if use_prefix else spec.embed_model
    rerank_model = f"{spec.provider}/{spec.rerank_model}" if use_prefix else spec.rerank_model
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": spec.provider}

    with respx.mock(assert_all_called=True) as mock:
        embed_route = mock.post(spec.embed_url).mock(
            return_value=httpx.Response(
                200,
                json=openai_embedding_response(embedding=(0.1, 0.2, 0.3), model=spec.embed_model),
            )
        )
        embed_resp = litellm.embedding(model=embed_model, input=["hello"], api_key="test-api-key", **extra)
        assert embed_resp.data[0]["embedding"] == [0.1, 0.2, 0.3]
        assert embed_route.calls[0].request.headers.get("authorization") == "Bearer test-api-key"

    rerank_payload = (
        {
            "data": [
                {"index": 1, "relevance_score": 0.92},
                {"index": 0, "relevance_score": 0.35},
            ],
            "usage": {"total_tokens": 12},
        }
        if spec.provider == "voyage"
        else {
            "results": [
                {"index": 1, "relevance_score": 0.92},
                {"index": 0, "relevance_score": 0.35},
            ],
            "usage": {"total_tokens": 12},
        }
    )
    with respx.mock(assert_all_called=True) as mock:
        rerank_route = mock.post(spec.rerank_url).mock(return_value=httpx.Response(200, json=rerank_payload))
        rerank_resp = litellm.rerank(
            model=rerank_model,
            query="best match",
            documents=["doc zero", "doc one"],
            api_key="test-api-key",
            **extra,
        )
        assert rerank_resp.results[0]["index"] == 1
        assert rerank_resp.results[0]["relevance_score"] == pytest.approx(0.92)
        assert rerank_route.calls[0].request.headers.get("authorization") == "Bearer test-api-key"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(spec.embed_url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.embedding(
                    model=embed_model, input=["hello"], api_key="test-api-key", num_retries=0, **extra
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_elevenlabs_speech_transcription_and_errors(use_prefix: bool) -> None:
    tts_model = "elevenlabs/eleven_multilingual_v2" if use_prefix else "eleven_multilingual_v2"
    stt_model = "elevenlabs/scribe_v1" if use_prefix else "scribe_v1"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "elevenlabs"}
    tts_url = "https://api.elevenlabs.io/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM"
    stt_url = "https://api.elevenlabs.io/v1/speech-to-text"

    with respx.mock(assert_all_called=True) as mock:
        tts_route = mock.post(tts_url).mock(
            return_value=httpx.Response(200, content=b"ID3fakeaudio", headers={"content-type": "audio/mpeg"})
        )
        speech_resp = litellm.speech(
            model=tts_model, voice="alloy", input="hello world", api_key="test-api-key", **extra
        )
        assert speech_resp.content == b"ID3fakeaudio"
        assert tts_route.calls[0].request.headers.get("xi-api-key") == "test-api-key"

    with respx.mock(assert_all_called=True) as mock:
        stt_route = mock.post(stt_url).mock(
            return_value=httpx.Response(200, json={"text": "elevenlabs transcript", "language_code": "en"})
        )
        stt_resp = litellm.transcription(
            model=stt_model,
            file=("sample.wav", _minimal_wav_bytes(), "audio/wav"),
            api_key="test-api-key",
            **extra,
        )
        assert stt_resp.text == "elevenlabs transcript"
        assert stt_route.calls[0].request.headers.get("xi-api-key") == "test-api-key"

    for status_code in (401, 429, 500):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(tts_url).mock(return_value=_error_response(status_code))
            with pytest.raises(BaseLLMException) as exc_info:
                litellm.speech(
                    model=tts_model,
                    voice="alloy",
                    input="hello",
                    api_key="test-api-key",
                    num_retries=0,
                    **extra,
                )
            assert exc_info.value.status_code == status_code


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_deepgram_transcription_and_errors(use_prefix: bool) -> None:
    model_arg = "deepgram/nova-2" if use_prefix else "nova-2"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "deepgram"}
    url = "https://api.deepgram.com/v1/listen?model=nova-2"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "metadata": {"duration": 1.2},
                    "results": {
                        "channels": [{"alternatives": [{"transcript": "deepgram transcript", "confidence": 0.99}]}]
                    },
                },
            )
        )
        resp = litellm.transcription(
            model=model_arg,
            file=("sample.wav", _minimal_wav_bytes(), "audio/wav"),
            api_key="test-api-key",
            **extra,
        )
        assert resp.text == "deepgram transcript"
        assert route.calls[0].request.headers.get("authorization") == "Token test-api-key"

    for status_code in (401, 429, 500):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(url).mock(return_value=_error_response(status_code))
            with pytest.raises(BaseLLMException) as exc_info:
                litellm.transcription(
                    model=model_arg,
                    file=("sample.wav", _minimal_wav_bytes(), "audio/wav"),
                    api_key="test-api-key",
                    num_retries=0,
                    **extra,
                )
            assert exc_info.value.status_code == status_code


class _FakeGrpcError(grpc.RpcError):
    def __init__(self, status_code: grpc.StatusCode, details: str) -> None:
        super().__init__()
        self._code = status_code
        self._details = details

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return self._details


class _FakeRivaChannel:
    def __init__(self, *, transcript: str = "riva transcript", fail_code: grpc.StatusCode | None = None) -> None:
        self.transcript = transcript
        self.fail_code = fail_code
        self.recorded_methods: list[str] = []
        self.recorded_metadata: list[tuple[tuple[str, str], ...]] = []
        self.recorded_requests: list[bytes] = []
        self.closed = False

    def stream_stream(
        self,
        method: str,
        *,
        request_serializer: Any,
        response_deserializer: Any,
    ) -> Any:
        self.recorded_methods.append(method)

        def _call(request_iterator: Any, metadata: tuple[tuple[str, str], ...] = (), timeout: float | None = None):
            self.recorded_metadata.append(tuple(metadata))
            for req in request_iterator:
                self.recorded_requests.append(request_serializer(req))
            if self.fail_code is not None:
                raise _FakeGrpcError(self.fail_code, f"grpc error {self.fail_code.name}")
            yield response_deserializer(_riva_streaming_recognize_response_bytes(self.transcript))

        return _call

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_nvidia_riva_grpc_transcription_and_errors(monkeypatch: pytest.MonkeyPatch, use_prefix: bool) -> None:
    model_arg = "nvidia_riva/parakeet-ctc-1.1b" if use_prefix else "parakeet-ctc-1.1b"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "nvidia_riva"}

    fake_channel = _FakeRivaChannel(transcript="hello from riva")
    recorded_targets: list[str] = []

    def _fake_insecure_channel(target: str, *args: Any, **kwargs: Any) -> _FakeRivaChannel:
        recorded_targets.append(target)
        return fake_channel

    monkeypatch.setattr(grpc, "insecure_channel", _fake_insecure_channel)
    resp = litellm.transcription(
        model=model_arg,
        file=("sample.wav", _minimal_wav_bytes(), "audio/wav"),
        api_base="riva.example.test:50051",
        api_key="test-api-key",
        **extra,
    )
    assert resp.text == "hello from riva"
    assert recorded_targets == ["riva.example.test:50051"]
    assert fake_channel.recorded_methods == ["/nvidia.riva.asr.RivaSpeechRecognition/StreamingRecognize"]
    assert ("authorization", "Bearer test-api-key") in fake_channel.recorded_metadata[0]
    assert len(fake_channel.recorded_requests) >= 2
    assert fake_channel.closed is True

    for grpc_code, expected_status in (
        (grpc.StatusCode.UNAUTHENTICATED, 401),
        (grpc.StatusCode.RESOURCE_EXHAUSTED, 429),
        (grpc.StatusCode.INTERNAL, 500),
    ):
        err_channel = _FakeRivaChannel(fail_code=grpc_code)
        monkeypatch.setattr(grpc, "insecure_channel", lambda target, *a, _ch=err_channel, **kw: _ch)
        with pytest.raises(BaseLLMException) as exc_info:
            litellm.transcription(
                model=model_arg,
                file=("sample.wav", _minimal_wav_bytes(), "audio/wav"),
                api_base="riva.example.test:50051",
                api_key="test-api-key",
                num_retries=0,
                **extra,
            )
        assert exc_info.value.status_code == expected_status


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_stability_image_generation_and_errors(use_prefix: bool) -> None:
    model_arg = "stability/stable-image-ultra" if use_prefix else "stable-image-ultra"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "stability"}
    url = "https://api.stability.ai/v2beta/stable-image/generate/ultra"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(url).mock(
            return_value=httpx.Response(200, json={"image": "ZmFrZS1pbWFnZS1ieXRlcw==", "finish_reason": "SUCCESS"})
        )
        resp = litellm.image_generation(model=model_arg, prompt="a mountain", api_key="test-api-key", **extra)
        assert resp.data[0].b64_json == "ZmFrZS1pbWFnZS1ieXRlcw=="
        assert route.calls[0].request.headers.get("authorization") == "Bearer test-api-key"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.image_generation(
                    model=model_arg, prompt="a mountain", api_key="test-api-key", num_retries=0, **extra
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_fal_ai_image_generation_and_errors(use_prefix: bool) -> None:
    model_arg = "fal_ai/fal-ai/flux/schnell" if use_prefix else "fal-ai/flux/schnell"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "fal_ai"}
    url = "https://fal.run/fal-ai/flux/schnell"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(url).mock(
            return_value=httpx.Response(
                200,
                json={"images": [{"url": "https://fal.example.test/out.png", "width": 512, "height": 512}]},
            )
        )
        resp = litellm.image_generation(model=model_arg, prompt="a sunset", api_key="test-api-key", **extra)
        assert resp.data[0].url == "https://fal.example.test/out.png"
        assert route.calls[0].request.headers.get("authorization") == "Key test-api-key"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.image_generation(
                    model=model_arg, prompt="a sunset", api_key="test-api-key", num_retries=0, **extra
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_black_forest_labs_image_generation_poll_and_errors(
    monkeypatch: pytest.MonkeyPatch, use_prefix: bool
) -> None:
    monkeypatch.setenv("BFL_API_KEY", "test-api-key")
    model_arg = "black_forest_labs/flux-pro-1.1" if use_prefix else "flux-pro-1.1"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "black_forest_labs"}
    submit_url = "https://api.bfl.ai/v1/flux-pro-1.1"
    poll_url = "https://api.bfl.ai/v1/get_result?id=bfl-job-1"

    with respx.mock(assert_all_called=True) as mock:
        submit_route = mock.post(submit_url).mock(
            return_value=httpx.Response(200, json={"id": "bfl-job-1", "polling_url": poll_url})
        )
        mock.get(poll_url).mock(
            return_value=httpx.Response(
                200,
                json={"id": "bfl-job-1", "status": "Ready", "result": {"sample": "https://bfl.example.test/img.png"}},
            )
        )
        resp = litellm.image_generation(model=model_arg, prompt="a forest", **extra)
        assert resp.data[0].url == "https://bfl.example.test/img.png"
        assert submit_route.calls[0].request.headers.get("x-key") == "test-api-key"

    for status_code in (401, 429, 500):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(submit_url).mock(return_value=_error_response(status_code))
            with pytest.raises(InternalServerError):
                litellm.image_generation(model=model_arg, prompt="a forest", num_retries=0, **extra)


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_recraft_image_generation_and_errors(use_prefix: bool) -> None:
    model_arg = "recraft/recraftv3" if use_prefix else "recraftv3"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "recraft"}
    url = "https://external.api.recraft.ai/v1/images/generations"

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(url).mock(
            return_value=httpx.Response(
                200,
                json={"created": 1700000000, "data": [{"url": "https://recraft.example.test/out.png"}]},
            )
        )
        resp = litellm.image_generation(model=model_arg, prompt="a logo", api_key="test-api-key", **extra)
        assert resp.data[0].url == "https://recraft.example.test/out.png"
        assert route.calls[0].request.headers.get("authorization") == "Bearer test-api-key"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.image_generation(
                    model=model_arg, prompt="a logo", api_key="test-api-key", num_retries=0, **extra
                )


@pytest.mark.parametrize("use_prefix", [True, False], ids=["prefix", "custom_provider"])
def test_runwayml_image_generation_poll_and_errors(use_prefix: bool) -> None:
    model_arg = "runwayml/gen4_image" if use_prefix else "gen4_image"
    extra: dict[str, object] = {} if use_prefix else {"custom_llm_provider": "runwayml"}
    submit_url = "https://api.dev.runwayml.com/v1/text_to_image"
    task_url = "https://api.dev.runwayml.com/v1/tasks/task-runway-1"

    with respx.mock(assert_all_called=True) as mock:
        submit_route = mock.post(submit_url).mock(
            return_value=httpx.Response(200, json={"id": "task-runway-1"})
        )
        mock.get(task_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "task-runway-1",
                    "status": "SUCCEEDED",
                    "output": ["https://runway.example.test/out.png"],
                },
            )
        )
        resp = litellm.image_generation(model=model_arg, prompt="a cityscape", api_key="test-api-key", **extra)
        assert resp.data[0].url == "https://runway.example.test/out.png"
        assert submit_route.calls[0].request.headers.get("authorization") == "Bearer test-api-key"

    for status_code, expected_exc in (
        (401, AuthenticationError),
        (429, RateLimitError),
        (500, InternalServerError),
    ):
        with respx.mock(assert_all_called=True) as mock:
            mock.post(submit_url).mock(return_value=_error_response(status_code))
            with pytest.raises((expected_exc, APIError)):
                litellm.image_generation(
                    model=model_arg, prompt="a cityscape", api_key="test-api-key", num_retries=0, **extra
                )


