import base64
import binascii
import json
import struct
from collections.abc import Mapping
from typing import Final
from unittest.mock import AsyncMock, Mock, patch

import httpx2 as httpx
import pytest

import litellm
from litellm.llms.bedrock.chat.invoke_transformations.amazon_openai_transformation import (
    AmazonBedrockOpenAIConfig,
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
    get_httpx_client,
)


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


def _event_stream_frame(chunk: Mapping[str, object]) -> bytes:
    payload: Final = json.dumps({"bytes": base64.b64encode(json.dumps(chunk).encode()).decode()}).encode()
    headers: Final = b"".join(
        bytes([len(name)]) + name.encode() + b"\x07" + struct.pack(">H", len(value)) + value.encode()
        for name, value in ((":event-type", "chunk"), (":content-type", "application/json"), (":message-type", "event"))
    )
    prelude: Final = struct.pack(">II", 16 + len(headers) + len(payload), len(headers))
    body: Final = prelude + struct.pack(">I", binascii.crc32(prelude)) + headers + payload
    return body + struct.pack(">I", binascii.crc32(body))


def _openai_chunk(**fields: object) -> dict[str, object]:
    return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1700000000, "model": "m", **fields}


def _streamed_bedrock_response() -> httpx.Response:
    chunks: Final = (
        _openai_chunk(choices=[{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]),
        _openai_chunk(choices=[{"index": 0, "delta": {"content": "12"}, "finish_reason": None}]),
        _openai_chunk(choices=[{"index": 0, "delta": {"content": "345"}, "finish_reason": None}]),
        _openai_chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}]),
        _openai_chunk(
            choices=[],
            usage={
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "total_tokens": 105,
                "prompt_tokens_details": {"cached_tokens": 50},
            },
        ),
    )
    return httpx.Response(
        200,
        headers={"content-type": "application/vnd.amazon.eventstream"},
        stream=httpx.ByteStream(b"".join(_event_stream_frame(chunk) for chunk in chunks)),
        request=httpx.Request("POST", "https://bedrock-runtime.us-east-1.amazonaws.com"),
    )


_STREAM_REQUEST: Final[Mapping[str, object]] = {
    "model": "bedrock/openai/us.openai.gpt-6-luna",
    "messages": [{"role": "user", "content": "Count from 1 to 5, digits only."}],
    "stream": True,
    "stream_options": {"include_usage": True},
    "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
    "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
    "aws_region_name": "us-east-1",
}


def _content_and_usage(chunks: list[litellm.ModelResponseStream]) -> tuple[str, tuple[int, int, int] | None]:
    usages: Final = [chunk.usage for chunk in chunks if getattr(chunk, "usage", None) is not None]
    return (
        "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices),
        (usages[-1].prompt_tokens, usages[-1].completion_tokens, usages[-1].prompt_tokens_details.cached_tokens)
        if usages
        else None,
    )


def test_openai_route_stream_decodes_content_and_usage_from_the_aws_event_stream() -> None:
    client: Final = HTTPHandler()
    with patch.object(client, "post", new=Mock(return_value=_streamed_bedrock_response())) as post:
        chunks: Final = list(litellm.completion(**_STREAM_REQUEST, client=client))

    assert _content_and_usage(chunks) == ("12345", (100, 5, 50))
    assert post.call_args.args[0].endswith("/model/us.openai.gpt-6-luna/invoke-with-response-stream")
    assert "stream" not in json.loads(post.call_args.kwargs["data"])


@pytest.mark.asyncio
async def test_openai_route_async_stream_decodes_content_and_usage_from_the_aws_event_stream() -> None:
    client: Final = AsyncHTTPHandler()
    with patch.object(client, "post", new=AsyncMock(return_value=_streamed_bedrock_response())) as post:
        chunks: Final = [chunk async for chunk in await litellm.acompletion(**_STREAM_REQUEST, client=client)]

    assert _content_and_usage(chunks) == ("12345", (100, 5, 50))
    assert "stream" not in json.loads(post.call_args.kwargs["data"])


@pytest.mark.parametrize("chunks_read_before_close", [0, 1])
def test_openai_route_stream_closed_before_the_end_releases_the_upstream_response(
    chunks_read_before_close: int,
) -> None:
    client: Final = HTTPHandler()
    response: Final = _streamed_bedrock_response()
    with patch.object(client, "post", new=Mock(return_value=response)):
        stream: Final = litellm.completion(**_STREAM_REQUEST, client=client)
        for _ in range(chunks_read_before_close):
            next(stream)
        open_before_close: Final = not response.is_closed
        stream.close()

    assert (open_before_close, response.is_closed) == (True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks_read_before_close", [0, 1])
async def test_openai_route_async_stream_closed_before_the_end_releases_the_upstream_response(
    chunks_read_before_close: int,
) -> None:
    client: Final = AsyncHTTPHandler()
    response: Final = _streamed_bedrock_response()
    with patch.object(client, "post", new=AsyncMock(return_value=response)):
        stream: Final = await litellm.acompletion(**_STREAM_REQUEST, client=client)
        for _ in range(chunks_read_before_close):
            await stream.__anext__()
        open_before_close: Final = not response.is_closed
        await stream.aclose()

    assert (open_before_close, response.is_closed) == (True, True)


def test_openai_route_stream_with_ssl_verify_disabled_uses_the_unverified_client() -> None:
    unverified_client: Final = get_httpx_client(params={"ssl_verify": False})
    with (
        patch.object(unverified_client, "post", new=Mock(return_value=_streamed_bedrock_response())) as unverified_post,
        patch.object(get_httpx_client(), "post", new=Mock(return_value=_streamed_bedrock_response())) as default_post,
    ):
        chunks: Final = list(litellm.completion(**_STREAM_REQUEST, ssl_verify=False))

    assert _content_and_usage(chunks) == ("12345", (100, 5, 50))
    assert (unverified_post.call_count, default_post.call_count) == (1, 0)


@pytest.mark.asyncio
async def test_openai_route_async_stream_with_ssl_verify_disabled_uses_the_unverified_client() -> None:
    unverified_client: Final = get_async_httpx_client(
        llm_provider=litellm.LlmProviders.BEDROCK, params={"ssl_verify": False}
    )
    default_client: Final = get_async_httpx_client(llm_provider=litellm.LlmProviders.BEDROCK)
    with (
        patch.object(
            unverified_client, "post", new=AsyncMock(return_value=_streamed_bedrock_response())
        ) as unverified_post,
        patch.object(default_client, "post", new=AsyncMock(return_value=_streamed_bedrock_response())) as default_post,
    ):
        chunks: Final = [chunk async for chunk in await litellm.acompletion(**_STREAM_REQUEST, ssl_verify=False)]

    assert _content_and_usage(chunks) == ("12345", (100, 5, 50))
    assert (unverified_post.call_count, default_post.call_count) == (1, 0)
