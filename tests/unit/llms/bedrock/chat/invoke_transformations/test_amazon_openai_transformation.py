import base64
import binascii
import json
import struct
from collections.abc import AsyncIterator, Mapping
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest

import litellm
from litellm.llms.bedrock.chat.invoke_handler import (
    AmazonOpenAICompatibleStreamDecoder,
    _stream_decoder,
)
from litellm.llms.bedrock.chat.invoke_transformations.amazon_openai_transformation import (
    AmazonBedrockOpenAIConfig,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler


def test_openai_imported_model_preserves_message_types_and_request_parameters() -> None:
    arn: Final = "arn:aws:bedrock:us-east-1:117159858402:imported-model/m4gc1mrfuddy"
    model: Final = f"bedrock/openai/{arn}"
    messages: Final = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": "Simple text message"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Spot the difference"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,YWJj"}},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,ZA=="}},
            ],
        },
    ]
    config: Final = AmazonBedrockOpenAIConfig()
    request: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={"max_tokens": 300, "temperature": 0.5},
        litellm_params={},
        headers={},
    )
    url: Final = config.get_complete_url(
        api_base=None,
        api_key=None,
        model=model,
        optional_params={
            "aws_access_key_id": "AKIAUNITTESTKEY",
            "aws_secret_access_key": "unit-test-secret",
            "aws_region_name": "us-east-1",
        },
        litellm_params={},
        stream=False,
    )

    assert request == {
        "model": arn,
        "messages": messages,
        "max_tokens": 300,
        "temperature": 0.5,
    }
    assert url == (
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/"
        "arn:aws:bedrock:us-east-1:117159858402:imported-model%2Fm4gc1mrfuddy/invoke"
    )


@pytest.mark.parametrize(
    ("arn", "encoded_arn"),
    [
        (
            "arn:aws:bedrock:us-east-1:117159858402:custom-model-deployment/k3n7q2xz8w1v",
            "arn:aws:bedrock:us-east-1:117159858402:custom-model-deployment%2Fk3n7q2xz8w1v",
        ),
        (
            "arn:aws:bedrock:us-east-1:117159858402:custom-model/openai.gpt-oss-20b-1:0/k3n7q2xz8w1v",
            "arn:aws:bedrock:us-east-1:117159858402:custom-model%2Fopenai.gpt-oss-20b-1:0%2Fk3n7q2xz8w1v",
        ),
    ],
)
def test_openai_custom_model_arn_reaches_aws_as_one_path_segment(arn: str, encoded_arn: str) -> None:
    url: Final = AmazonBedrockOpenAIConfig().get_complete_url(
        api_base=None,
        api_key=None,
        model=f"bedrock/openai/{arn}",
        optional_params={
            "aws_access_key_id": "AKIAUNITTESTKEY",
            "aws_secret_access_key": "unit-test-secret",
            "aws_region_name": "us-east-1",
        },
        litellm_params={},
        stream=True,
    )

    assert url == f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{encoded_arn}/invoke-with-response-stream"


def _bedrock_event_stream_frame(payload_chunk: Mapping[str, object]) -> bytes:
    """Build a binary AWS event-stream `chunk` frame containing a base64-encoded OpenAI chunk."""
    inner: Final = json.dumps({"bytes": base64.b64encode(json.dumps(payload_chunk).encode()).decode()}).encode()
    headers_map: Final = {
        ":event-type": "chunk",
        ":content-type": "application/json",
        ":message-type": "event",
    }
    headers: Final = b"".join(
        bytes([len(k)]) + k.encode() + bytes([7]) + struct.pack(">H", len(v)) + v.encode()
        for k, v in headers_map.items()
    )
    prelude: Final = struct.pack(">II", 12 + len(headers) + len(inner) + 4, len(headers))
    body: Final = prelude + struct.pack(">I", binascii.crc32(prelude)) + headers + inner
    return body + struct.pack(">I", binascii.crc32(body))


def _openai_bedrock_stream_bytes(*, include_usage: bool = False) -> bytes:
    chunks: list[dict[str, object]] = [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-6-luna",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-6-luna",
            "choices": [{"index": 0, "delta": {"content": "12"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-6-luna",
            "choices": [{"index": 0, "delta": {"content": "345"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "gpt-6-luna",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    ]
    if include_usage:
        chunks.append(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "gpt-6-luna",
                "choices": [],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_tokens_details": {"cached_tokens": 50},
                },
            }
        )
    return b"".join(_bedrock_event_stream_frame(chunk) for chunk in chunks)


@pytest.fixture
def _aws_test_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/openai/us.openai.gpt-6-luna",
        "bedrock/openai/arn:aws:bedrock:us-east-1:117159858402:imported-model/m4gc1mrfuddy",
    ],
)
def test_bedrock_openai_sync_stream_decodes_event_stream(
    _aws_test_credentials: None,
    model: str,
) -> None:
    raw_stream: Final = _openai_bedrock_stream_bytes(include_usage=True)
    response: Final = MagicMock(
        status_code=200,
        headers={"content-type": "application/vnd.amazon.eventstream"},
    )
    response.iter_bytes = lambda chunk_size=None: iter([raw_stream])
    # Simulate failure if caller mistakenly iterates SSE text lines on binary frames.
    response.iter_text = lambda: iter([])

    client: Final = HTTPHandler()
    client.post = MagicMock(return_value=response)

    chunks: Final = list(
        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Count from 1 to 5."}],
            stream=True,
            stream_options={"include_usage": True},
            client=client,
        )
    )

    assert "".join((c.choices[0].delta.content or "") for c in chunks if c.choices) == "12345"
    assert [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason] == ["stop"]
    usage_chunks: Final = [c.usage for c in chunks if getattr(c, "usage", None) is not None]
    assert len(usage_chunks) == 1
    assert usage_chunks[0].prompt_tokens == 100
    assert usage_chunks[0].completion_tokens == 5
    assert usage_chunks[0].prompt_tokens_details is not None
    assert usage_chunks[0].prompt_tokens_details.cached_tokens == 50

    call_kwargs: Final = client.post.call_args.kwargs
    sent_url: Final = client.post.call_args.args[0] if client.post.call_args.args else call_kwargs["url"]
    assert sent_url.endswith("/invoke-with-response-stream")
    sent_body: Final = json.loads(call_kwargs["data"])
    assert "stream" not in sent_body
    assert sent_body["stream_options"] == {"include_usage": True}


@pytest.mark.asyncio
async def test_bedrock_openai_async_stream_decodes_event_stream(_aws_test_credentials: None) -> None:
    raw_stream: Final = _openai_bedrock_stream_bytes(include_usage=True)

    async def _aiter_bytes(chunk_size: int | None = None) -> AsyncIterator[bytes]:
        yield raw_stream

    async def _aiter_text() -> AsyncIterator[str]:
        if False:
            yield ""

    response: Final = MagicMock(
        status_code=200,
        headers={"content-type": "application/vnd.amazon.eventstream"},
    )
    response.aiter_bytes = _aiter_bytes
    response.aiter_text = _aiter_text
    response.aclose = AsyncMock()

    client: Final = AsyncHTTPHandler()
    client.post = AsyncMock(return_value=response)

    stream: Final = await litellm.acompletion(
        model="bedrock/openai/arn:aws:bedrock:us-east-1:117159858402:imported-model/m4gc1mrfuddy",
        messages=[{"role": "user", "content": "Count from 1 to 5."}],
        stream=True,
        stream_options={"include_usage": True},
        client=client,
    )
    chunks: Final = [chunk async for chunk in stream]

    assert "".join((c.choices[0].delta.content or "") for c in chunks if c.choices) == "12345"
    assert [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason] == ["stop"]
    usage_chunks: Final = [c.usage for c in chunks if getattr(c, "usage", None) is not None]
    assert len(usage_chunks) == 1
    assert usage_chunks[0].prompt_tokens == 100
    assert usage_chunks[0].prompt_tokens_details is not None
    assert usage_chunks[0].prompt_tokens_details.cached_tokens == 50
    response.aclose.assert_awaited_once()

    call_kwargs: Final = client.post.call_args.kwargs
    sent_url: Final = client.post.call_args.args[0] if client.post.call_args.args else call_kwargs["url"]
    assert sent_url.endswith("/invoke-with-response-stream")
    sent_body: Final = json.loads(call_kwargs["data"])
    assert "stream" not in sent_body


def test_stream_decoder_selects_openai_compatible_decoder_for_openai() -> None:
    decoder: Final = _stream_decoder("openai", model="us.openai.gpt-6-luna", json_mode=False, sync_stream=True)
    assert isinstance(decoder, AmazonOpenAICompatibleStreamDecoder)
