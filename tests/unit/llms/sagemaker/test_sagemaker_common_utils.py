import json
import logging
import struct
import time
import zlib
from collections.abc import AsyncIterator, Mapping
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest

from botocore.exceptions import ClientError, ConnectionClosedError

from litellm.llms.custom_httpx.http_handler import MaskedHTTPStatusError, decode_error_body, mask_sensitive_info
from litellm.llms.sagemaker.common_utils import AWSEventStreamDecoder, SagemakerError, client_error_details
from litellm.llms.sagemaker.completion.transformation import SagemakerConfig
from litellm.types.utils import GenericStreamingChunk as GChunk
from litellm.types.utils import StreamingChatCompletionChunk


# --------------------------------------------------------------------------- #
# get_sagemaker_response_stream_shape lazy-load tests                         #
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _reset_sagemaker_response_stream_shape_cache():
    """Prevent lru_cache leakage between tests in this module."""
    import litellm.llms.sagemaker.common_utils as mod

    mod.get_sagemaker_response_stream_shape.cache_clear()
    yield
    mod.get_sagemaker_response_stream_shape.cache_clear()


def test_sagemaker_response_stream_shape_lazy_loads_once():
    """
    get_sagemaker_response_stream_shape() loads from botocore at most once per process.
    """
    from unittest.mock import MagicMock, patch

    import litellm.llms.sagemaker.common_utils as mod

    sentinel = MagicMock()
    with patch.object(mod, "_load_sagemaker_response_stream_shape", return_value=sentinel) as mock_load:
        assert mod.get_sagemaker_response_stream_shape() is sentinel
        assert mod.get_sagemaker_response_stream_shape() is sentinel
        mock_load.assert_called_once()


def test_sagemaker_response_stream_shape_loaded_on_first_access():
    """
    get_sagemaker_response_stream_shape() loads once on first use.
    In a standard environment with botocore installed it must be non-None.
    """
    pytest.importorskip("botocore")
    from litellm.llms.sagemaker.common_utils import get_sagemaker_response_stream_shape

    assert get_sagemaker_response_stream_shape() is not None


def test_sagemaker_response_stream_shape_load_failure_returns_none():
    """
    If botocore's Loader raises (e.g. missing data files), _load_sagemaker_response_stream_shape
    should return None rather than propagating the exception, so the module
    still imports cleanly.
    """
    from unittest.mock import patch

    import litellm.llms.sagemaker.common_utils as mod

    pytest.importorskip("botocore")
    with patch(
        "botocore.loaders.Loader.load_service_model",
        side_effect=Exception("no data"),
    ):
        shape = mod._load_sagemaker_response_stream_shape()
        assert shape is None


@pytest.mark.parametrize("service_model", [["shapes"], None])
def test_sagemaker_response_stream_shape_is_none_for_a_service_model_that_is_not_a_mapping(
    service_model: object,
):
    pytest.importorskip("botocore")
    from unittest.mock import patch

    import litellm.llms.sagemaker.common_utils as mod

    with patch("botocore.loaders.Loader.load_service_model", return_value=service_model):
        assert mod._load_sagemaker_response_stream_shape() is None


def test_sagemaker_response_stream_shape_is_structure_shape():
    """
    The loaded shape should be the botocore StructureShape for
    InvokeEndpointWithResponseStreamOutput, not a plain dict or any other type.
    """
    pytest.importorskip("botocore")
    from botocore.model import StructureShape

    from litellm.llms.sagemaker.common_utils import get_sagemaker_response_stream_shape

    shape = get_sagemaker_response_stream_shape()
    assert shape is not None, "get_sagemaker_response_stream_shape() is None — botocore may not be installed"
    assert isinstance(shape, StructureShape)
    assert shape.name == "InvokeEndpointWithResponseStreamOutput"


def test_sagemaker_response_stream_shape_not_reloaded_on_new_decoder():
    """
    Creating multiple AWSEventStreamDecoder instances must not trigger
    additional botocore Loader calls — the shape is cached after first access.
    """
    from litellm.llms.sagemaker.common_utils import get_sagemaker_response_stream_shape

    decoder_a = AWSEventStreamDecoder.__new__(AWSEventStreamDecoder)
    decoder_b = AWSEventStreamDecoder.__new__(AWSEventStreamDecoder)

    assert "_response_stream_shape_cache" not in decoder_a.__dict__
    assert "_response_stream_shape_cache" not in decoder_b.__dict__

    first = get_sagemaker_response_stream_shape()
    second = get_sagemaker_response_stream_shape()
    assert first is second


def test_sagemaker_parse_message_from_event_raises_on_none_shape():
    """
    When get_sagemaker_response_stream_shape() returns None (botocore unavailable),
    _parse_message_from_event must raise SagemakerError before touching the
    botocore parser — not an opaque AttributeError from inside botocore.
    """
    from unittest.mock import MagicMock, patch

    import litellm.llms.sagemaker.common_utils as mod
    from litellm.llms.sagemaker.common_utils import SagemakerError

    decoder = AWSEventStreamDecoder.__new__(AWSEventStreamDecoder)
    decoder.model = "test-model"
    decoder.parser = MagicMock()
    decoder.content_blocks = []
    decoder.is_messages_api = None
    mock_event = MagicMock()

    with patch.object(mod, "get_sagemaker_response_stream_shape", return_value=None):
        with pytest.raises(SagemakerError) as exc_info:
            decoder._parse_message_from_event(mock_event)

    assert exc_info.value.status_code == 500
    assert "botocore" in str(exc_info.value.message).lower()
    # The botocore parser must never have been called
    mock_event.to_response_dict.assert_not_called()


@pytest.mark.asyncio
async def test_aiter_bytes_unicode_decode_error():
    """
    Test that AWSEventStreamDecoder.aiter_bytes() does not raise an error when encountering invalid UTF-8 bytes. (UnicodeDecodeError)


    Ensures stream processing continues despite the error.

    Relevant issue: https://github.com/BerriAI/litellm/issues/9165
    """
    decoder = AWSEventStreamDecoder(model="test-model")

    async def mock_iterator():
        yield _payload_part(b"\xff\xfe")

    chunks = [chunk async for chunk in decoder.aiter_bytes(mock_iterator()) if chunk is not None]

    assert len(chunks) == 0


@pytest.mark.asyncio
async def test_aiter_bytes_valid_chunk_followed_by_unicode_error():
    """
    Test that valid chunks are processed correctly even when followed by Unicode decode errors.
    This ensures errors don't corrupt or prevent processing of valid data that came before.

    Relevant issue: https://github.com/BerriAI/litellm/issues/9165
    """
    decoder = AWSEventStreamDecoder(model="test-model")

    async def mock_iterator():
        yield _payload_part(json.dumps({"token": {"text": "hello"}}))
        yield _payload_part(b"\xff\xfe")

    chunks = [chunk async for chunk in decoder.aiter_bytes(mock_iterator()) if chunk is not None]

    assert len(chunks) == 1
    assert chunks[0]["text"] == "hello"


def _event_header(name: str, value: str) -> bytes:
    return struct.pack("!B", len(name)) + name.encode() + b"\x07" + struct.pack("!H", len(value)) + value.encode()


_PAYLOAD_PART_HEADERS: Final = (
    _event_header(":event-type", "PayloadPart")
    + _event_header(":content-type", "application/octet-stream")
    + _event_header(":message-type", "event")
)
_MODEL_STREAM_ERROR_HEADERS: Final = (
    _event_header(":exception-type", "ModelStreamError")
    + _event_header(":content-type", "application/json")
    + _event_header(":message-type", "exception")
)


def _frame(headers: bytes, body: str | bytes) -> bytes:
    encoded: Final = body.encode() if isinstance(body, str) else body
    prelude: Final = struct.pack("!II", 16 + len(headers) + len(encoded), len(headers))
    message: Final = prelude + struct.pack("!I", zlib.crc32(prelude)) + headers + encoded
    return message + struct.pack("!I", zlib.crc32(message))


def _payload_part(body: str | bytes) -> bytes:
    return _frame(_PAYLOAD_PART_HEADERS, body)


def _cut(stream: str, size: int) -> tuple[bytes, ...]:
    encoded: Final = stream.encode()
    return tuple(encoded[start : start + size] for start in range(0, len(encoded), size))


def _sse(record: Mapping[str, object]) -> str:
    return f"data: {json.dumps(record, ensure_ascii=False)}\n\n"


def _vllm_chunk(choices: list[Mapping[str, object]], **extra: object) -> str:
    return _sse(
        {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": choices, **extra}
    )


_VLLM_EVENTS: Final = (
    _vllm_chunk([{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]),
    _vllm_chunk([{"index": 0, "delta": {"content": "Hél"}, "finish_reason": None}]),
    _vllm_chunk([{"index": 0, "delta": {"content": "lo 👋"}, "finish_reason": "stop"}]),
    _vllm_chunk([], usage={"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}),
    "data: [DONE]\n\n",
)
_VLLM_STREAM: Final = "".join(_VLLM_EVENTS)
_TGI_EVENTS: Final = tuple(
    f"data:{json.dumps({'index': 0, 'token': {'text': text}}, ensure_ascii=False)}\n\n" for text in ("Hél", "lo 👋")
)
_TGI_STREAM: Final = "".join(_TGI_EVENTS)
_TGI_KEEP_ALIVE_STREAM: Final = (
    f"{_TGI_EVENTS[0]}:\n\n: keep-alive\n\nevent: message\nid: 2\nretry: 1000\n{_TGI_EVENTS[1]}"
)
_LMI_STREAM: Final = "".join(
    f"{json.dumps({'token': {'text': text}}, ensure_ascii=False)}\n" for text in ("Hél", "lo 👋")
)


async def _stream_frames(
    frames: tuple[bytes, ...],
    is_messages_api: bool,
    mode: str,
    response_headers: Mapping[str, str] | None = None,
) -> AsyncIterator[GChunk | StreamingChatCompletionChunk | None]:
    decoder: Final = AWSEventStreamDecoder(model="m", is_messages_api=is_messages_api)
    if mode == "sync":
        for chunk in decoder.iter_bytes(iter(frames), response_headers=response_headers):
            yield chunk
        return

    async def stream():
        for frame in frames:
            yield frame

    async for chunk in decoder.aiter_bytes(stream(), response_headers=response_headers):
        yield chunk


async def _decode(
    parts: tuple[str | bytes, ...], is_messages_api: bool, mode: str
) -> list[GChunk | StreamingChatCompletionChunk | None]:
    return [chunk async for chunk in _stream_frames(tuple(map(_payload_part, parts)), is_messages_api, mode)]


def _text(chunk: GChunk | StreamingChatCompletionChunk | None, is_messages_api: bool) -> str | None:
    if chunk is None:
        return None
    return chunk.choices[0].delta.content if is_messages_api else chunk["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "parts",
    [
        pytest.param(_VLLM_EVENTS, id="one-event-per-part"),
        pytest.param((*_VLLM_EVENTS[:3], _VLLM_EVENTS[3] + _VLLM_EVENTS[4]), id="usage-and-done-share-a-part"),
        pytest.param(
            (_VLLM_EVENTS[0] + _VLLM_EVENTS[1], _VLLM_EVENTS[2] + _VLLM_EVENTS[3], _VLLM_EVENTS[4]),
            id="event-pairs-share-a-part",
        ),
        pytest.param((*_VLLM_EVENTS[:4], "data: [DO", "NE]\n\n"), id="done-split-across-parts"),
        pytest.param((_VLLM_STREAM,), id="whole-stream-in-one-part"),
        pytest.param(_cut(_VLLM_STREAM, 7), id="seven-byte-parts"),
        pytest.param(_cut(_VLLM_STREAM, 1), id="one-byte-parts-split-every-utf8-character"),
    ],
)
async def test_messages_api_stream_keeps_every_chunk_however_sagemaker_cuts_the_parts(
    parts: tuple[str | bytes, ...], mode: str, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        chunks: Final = await _decode(parts, is_messages_api=True, mode=mode)

    assert None not in chunks
    assert "".join(chunk.choices[0].delta.content for chunk in chunks if chunk.choices) == "Héllo 👋"
    assert [(chunk.usage.prompt_tokens, chunk.usage.total_tokens) for chunk in chunks if chunk.usage] == [(7, 10)]
    assert caplog.records == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "parts",
    [
        pytest.param(_TGI_EVENTS, id="tgi-sse-one-event-per-part"),
        pytest.param((_TGI_STREAM,), id="tgi-sse-whole-stream-in-one-part"),
        pytest.param(_cut(_TGI_STREAM, 5), id="tgi-sse-five-byte-parts"),
        pytest.param(_cut(_TGI_STREAM, 1), id="tgi-sse-one-byte-parts-split-every-utf8-character"),
        pytest.param((_TGI_KEEP_ALIVE_STREAM,), id="tgi-sse-comments-and-fields-whole-stream-in-one-part"),
        pytest.param(_cut(_TGI_KEEP_ALIVE_STREAM, 1), id="tgi-sse-comments-and-fields-one-byte-parts"),
        pytest.param((_LMI_STREAM,), id="json-lines-whole-stream-in-one-part"),
        pytest.param(_cut(_LMI_STREAM, 5), id="json-lines-five-byte-parts"),
        pytest.param(tuple(_LMI_STREAM.splitlines()), id="undelimited-objects-one-per-part"),
    ],
)
async def test_completion_stream_keeps_every_token_however_sagemaker_cuts_the_parts(
    parts: tuple[str | bytes, ...], mode: str, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        chunks: Final = await _decode(parts, is_messages_api=False, mode=mode)

    assert None not in chunks
    assert "".join(chunk["text"] for chunk in chunks) == "Héllo 👋"
    assert caplog.records == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "last_part",
    [
        pytest.param(_VLLM_EVENTS[2][:20], id="cut-between-characters"),
        pytest.param(
            _VLLM_EVENTS[2].encode()[: _VLLM_EVENTS[2].encode().index("👋".encode()) + 2], id="cut-inside-a-character"
        ),
    ],
)
async def test_stream_that_ends_inside_a_record_raises_after_the_complete_ones(mode: str, last_part: str | bytes):
    stream: Final = _stream_frames(tuple(map(_payload_part, (*_VLLM_EVENTS[:2], last_part))), True, mode)

    assert [_text(await anext(stream), True) for _ in range(2)] == ["", "Hél"]
    with pytest.raises(SagemakerError, match="ended inside a record") as exc_info:
        await anext(stream)
    assert exc_info.value.status_code == 500


_EVENT_STREAM_RESPONSE_HEADERS: Final = httpx.Headers(
    {"content-type": "application/vnd.amazon.eventstream", "x-amzn-RequestId": "req-sagemaker-1"}
)
_UNDECODABLE_SAGEMAKER_BODIES: Final = (
    pytest.param(b"", id="empty"),
    pytest.param(b"\x00\x00\x00\x05", id="shorter-than-a-prelude"),
    pytest.param(_payload_part(_VLLM_EVENTS[1])[:-8], id="truncated-first-message"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("is_messages_api", [True, False])
@pytest.mark.parametrize("body", _UNDECODABLE_SAGEMAKER_BODIES)
async def test_200_body_that_decodes_to_no_events_raises_bad_gateway_naming_the_request(
    body: bytes, is_messages_api: bool, mode: str
):
    stream: Final = _stream_frames((body,), is_messages_api, mode, _EVENT_STREAM_RESPONSE_HEADERS)

    with pytest.raises(SagemakerError) as exc_info:
        await anext(stream)

    assert exc_info.value.status_code == 502
    assert "HTTP 200" in exc_info.value.message
    assert "decoded to no events" in exc_info.value.message
    assert f"{len(body)} bytes received" in exc_info.value.message
    assert "application/vnd.amazon.eventstream" in exc_info.value.message
    assert "req-sagemaker-1" in exc_info.value.message
    assert exc_info.value.headers["x-amzn-requestid"] == "req-sagemaker-1"


_NOT_AN_EVENT_STREAM_BODIES: Final = (
    pytest.param(b"<html><body>Service Unavailable</body></html>", "text/html", id="html-page"),
    pytest.param(b'{"message":"Service Unavailable"}', "application/json", id="json-body"),
    pytest.param(b"\x00" * 16, "application/vnd.amazon.eventstream", id="zero-bytes"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("is_messages_api", [True, False])
@pytest.mark.parametrize(("body", "content_type"), _NOT_AN_EVENT_STREAM_BODIES)
async def test_200_body_that_is_not_an_event_stream_raises_bad_gateway_naming_the_request(
    body: bytes, content_type: str, is_messages_api: bool, mode: str
):
    response_headers: Final = httpx.Headers({"content-type": content_type, "x-amzn-RequestId": "req-sagemaker-1"})
    stream: Final = _stream_frames((body,), is_messages_api, mode, response_headers)

    with pytest.raises(SagemakerError) as exc_info:
        await anext(stream)

    assert exc_info.value.status_code == 502
    assert "stopped decoding as an AWS event stream after 0 events" in exc_info.value.message
    assert f"content-type='{content_type}'" in exc_info.value.message
    assert f"{len(body)} bytes received" in exc_info.value.message
    assert "Service Unavailable" not in exc_info.value.message
    assert exc_info.value.headers["x-amzn-requestid"] == "req-sagemaker-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_stream_whose_next_frame_is_not_an_event_raises_bad_gateway_after_the_complete_chunks(mode: str):
    stream: Final = _stream_frames(
        (_payload_part(_VLLM_EVENTS[1]), b"<html><body>Service Unavailable</body></html>"),
        True,
        mode,
        _EVENT_STREAM_RESPONSE_HEADERS,
    )

    assert _text(await anext(stream), True) == "Hél"
    with pytest.raises(SagemakerError) as exc_info:
        await anext(stream)
    assert exc_info.value.status_code == 502
    assert "stopped decoding as an AWS event stream after 1 events" in exc_info.value.message
    assert "req-sagemaker-1" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_bad_gateway_for_a_first_frame_cut_before_its_checksum_keeps_its_text_out_of_the_error(mode: str):
    body: Final = _payload_part(_sse({"token": {"text": "patient 4471 is allergic"}}))[:-4]
    stream: Final = _stream_frames((body,), False, mode, _EVENT_STREAM_RESPONSE_HEADERS)

    with pytest.raises(SagemakerError) as exc_info:
        await anext(stream)

    assert exc_info.value.status_code == 502
    assert "patient 4471" not in exc_info.value.message
    assert "req-sagemaker-1" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_stream_cut_inside_a_message_raises_bad_gateway_after_the_complete_chunks(mode: str):
    cut_message: Final = _payload_part(_VLLM_EVENTS[2])[:-8]
    stream: Final = _stream_frames(
        (_payload_part(_VLLM_EVENTS[1]), cut_message), True, mode, _EVENT_STREAM_RESPONSE_HEADERS
    )

    assert _text(await anext(stream), True) == "Hél"
    with pytest.raises(SagemakerError) as exc_info:
        await anext(stream)
    assert exc_info.value.status_code == 502
    assert f"{len(cut_message)} undecoded bytes after 1 events" in exc_info.value.message
    assert "req-sagemaker-1" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_text_left_over_that_is_not_a_record_is_logged_once(mode: str, caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        chunks: Final = await _decode((*_VLLM_EVENTS[:3], "data: upstream hiccup\n\n"), is_messages_api=True, mode=mode)

    assert chunks[-1] is None
    assert "".join(chunk.choices[0].delta.content for chunk in chunks[:-1]) == "Héllo 👋"
    assert [record.levelno for record in caplog.records] == [logging.ERROR]
    assert "hiccup" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    ("parts", "is_messages_api", "status_code"),
    [
        pytest.param(
            (
                _VLLM_EVENTS[1],
                _sse(
                    {
                        "error": {
                            "message": "CUDA out of memory while decoding",
                            "type": "InternalServerError",
                            "code": 500,
                        }
                    }
                )
                + "data: [DONE]\n\n",
            ),
            True,
            500,
            id="vllm-500-error-event-shares-a-part-with-done",
        ),
        pytest.param(
            (
                _VLLM_EVENTS[1],
                _sse(
                    {"error": {"message": "CUDA out of memory while decoding", "type": "BadRequestError", "code": 400}}
                ),
                "data: [DONE]\n\n",
            ),
            True,
            500,
            id="vllm-400-error-event-in-its-own-part",
        ),
        pytest.param(
            (
                _VLLM_EVENTS[1],
                _sse(
                    {
                        "object": "error",
                        "message": "CUDA out of memory while decoding",
                        "type": "BadRequestError",
                        "code": 400,
                    }
                ),
            ),
            True,
            500,
            id="legacy-vllm-flat-error-event",
        ),
        pytest.param(
            (
                _VLLM_EVENTS[1],
                _sse({"error": {"message": "CUDA out of memory while decoding", "http_status_code": 422}}),
            ),
            True,
            422,
            id="tgi-messages-api-error-event",
        ),
        pytest.param(
            (
                _VLLM_EVENTS[1],
                _sse({"error": {"message": "CUDA out of memory while decoding", "http_status_code": 424}}),
            ),
            True,
            500,
            id="tgi-messages-api-generation-error-event",
        ),
        pytest.param(
            (
                _VLLM_EVENTS[1],
                _sse(
                    {"error": {"message": "CUDA out of memory while decoding", "type": "RateLimitError", "code": 429}}
                ),
            ),
            True,
            429,
            id="vllm-429-error-event",
        ),
        pytest.param(
            (_VLLM_EVENTS[1], _sse({"error": {"message": "CUDA out of memory while decoding", "code": "oom"}})),
            True,
            500,
            id="error-event-without-a-status",
        ),
        pytest.param(
            (
                _TGI_EVENTS[0]
                + f"data:{json.dumps({'error': 'CUDA out of memory while decoding', 'error_type': 'generation'})}\n\n",
            ),
            False,
            500,
            id="tgi-generation-error-event-shares-a-part-with-a-token",
        ),
        pytest.param(
            (
                _TGI_EVENTS[0],
                f"data:{json.dumps({'error': 'CUDA out of memory while decoding', 'error_type': 'overloaded'})}\n\n",
            ),
            False,
            429,
            id="tgi-overloaded-error-event",
        ),
        pytest.param(
            (
                _TGI_EVENTS[0],
                f"data:{json.dumps({'error': 'CUDA out of memory while decoding', 'error_type': 'incomplete_generation'})}\n\n",
            ),
            False,
            500,
            id="tgi-incomplete-generation-error-event",
        ),
    ],
)
async def test_container_error_event_raises_with_its_message_and_status_after_the_chunks_before_it(
    parts: tuple[str, ...], is_messages_api: bool, status_code: int, mode: str
):
    stream: Final = _stream_frames(tuple(map(_payload_part, parts)), is_messages_api, mode)

    assert _text(await anext(stream), is_messages_api) == "Hél"
    with pytest.raises(SagemakerError, match="CUDA out of memory while decoding") as exc_info:
        await anext(stream)
    assert exc_info.value.status_code == status_code


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    ("last_record", "message"),
    [
        pytest.param(
            {
                "token": {"id": 2, "text": "", "log_prob": 0.0, "error_msg": "CUDA out of memory while decoding"},
                "generated_text": "Hél",
                "details": {"finish_reason": "error"},
            },
            "SageMaker endpoint streamed a failed generation: CUDA out of memory while decoding",
            id="token-error-message",
        ),
        pytest.param(
            {
                "token": {"id": 2, "text": "", "log_prob": 0.0},
                "generated_text": "Hél",
                "details": {"finish_reason": "error"},
            },
            "SageMaker endpoint streamed a failed generation: no error message",
            id="error-finish-without-a-message",
        ),
    ],
)
async def test_lmi_failed_generation_raises_after_the_chunks_before_it(
    last_record: Mapping[str, object], message: str, mode: str
):
    lines: Final = "".join(
        f"{json.dumps(record, ensure_ascii=False)}\n"
        for record in ({"token": {"id": 1, "text": "Hél", "log_prob": -0.1}}, last_record)
    )
    stream: Final = _stream_frames((_payload_part(lines),), False, mode)

    assert _text(await anext(stream), False) == "Hél"
    with pytest.raises(SagemakerError) as exc_info:
        await anext(stream)
    assert exc_info.value.status_code == 500
    assert exc_info.value.message == message


_ECHOED_SECRETS: Final = (
    "fetch https://f.example/d?api_key='SECRETVALUE1'&x-api-key=SECRETVALUE2 with key=\"SECRETVALUE3\","
    r" api_key=\\\"SECRETVALUE4\\\", api_key=\"ab'SECRETVALUE6\", api_key%3DSECRETVALUE7"
    " api_key='ab\"SECRETVALUE8', api_key=\"ab'SECRETVALUE9 and api_key='SECRETVALUE5 in us-east-1"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    ("frames", "is_messages_api"),
    [
        pytest.param(
            (
                _payload_part(_TGI_EVENTS[0]),
                _payload_part(f"data:{json.dumps({'error': _ECHOED_SECRETS, 'error_type': 'generation'})}\n\n"),
            ),
            False,
            id="error-event",
        ),
        pytest.param(
            (
                _payload_part(
                    "".join(
                        f"{json.dumps(record, ensure_ascii=False)}\n"
                        for record in (
                            {"token": {"id": 1, "text": "Hél", "log_prob": -0.1}},
                            {
                                "token": {"id": 2, "text": "", "log_prob": 0.0, "error_msg": _ECHOED_SECRETS},
                                "details": {"finish_reason": "error"},
                            },
                        )
                    )
                ),
            ),
            False,
            id="failed-generation",
        ),
        pytest.param(
            (
                _payload_part(_VLLM_EVENTS[1]),
                _frame(
                    _MODEL_STREAM_ERROR_HEADERS, json.dumps({"Message": _ECHOED_SECRETS, "ErrorCode": "ModelError"})
                ),
            ),
            True,
            id="model-stream-error",
        ),
    ],
)
async def test_a_streamed_error_masks_echoed_key_values_and_keeps_the_rest(
    frames: tuple[bytes, ...], is_messages_api: bool, mode: str
):
    stream: Final = _stream_frames(frames, is_messages_api, mode)

    assert _text(await anext(stream), is_messages_api) == "Hél"
    with pytest.raises(SagemakerError) as exc_info:
        await anext(stream)
    assert "SECRETVALUE" not in exc_info.value.message
    assert "in us-east-1" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_model_stream_error_raises_after_the_chunks_before_it(mode: str):
    frames: Final = (
        _payload_part(_VLLM_EVENTS[1]),
        _frame(
            _MODEL_STREAM_ERROR_HEADERS,
            json.dumps({"Message": "container exited", "ErrorCode": "ModelInvocationTimeExceeded"}),
        ),
        _payload_part(_VLLM_EVENTS[2]),
    )
    stream: Final = _stream_frames(frames, True, mode)

    assert _text(await anext(stream), True) == "Hél"
    with pytest.raises(SagemakerError) as exc_info:
        await anext(stream)
    assert exc_info.value.status_code == 500
    assert exc_info.value.message == (
        "SageMaker stream failed with ModelStreamError (ModelInvocationTimeExceeded): container exited"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    ("parts", "is_messages_api"),
    [
        pytest.param(
            tuple(
                _vllm_chunk([{"index": 0, "delta": {"content": text}, "finish_reason": None}], error=None)
                for text in ("Hél", "lo 👋")
            ),
            True,
            id="vllm-chunks-with-null-error",
        ),
        pytest.param(
            tuple(
                f"data:{json.dumps({'index': 0, 'token': {'text': text}, 'error': None}, ensure_ascii=False)}\n\n"
                for text in ("Hél", "lo 👋")
            ),
            False,
            id="tgi-tokens-with-null-error",
        ),
    ],
)
async def test_chunk_with_a_null_error_field_is_delivered(
    parts: tuple[str, ...], is_messages_api: bool, mode: str, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        chunks: Final = await _decode(parts, is_messages_api=is_messages_api, mode=mode)

    assert "".join(_text(chunk, is_messages_api) or "" for chunk in chunks) == "Héllo 👋"
    assert caplog.records == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_record_that_is_not_a_chunk_is_logged_and_skipped(mode: str, caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        chunks: Final = await _decode(
            (_VLLM_EVENTS[1], _sse({"object": "keepalive", "detail": "still decoding"}), _VLLM_EVENTS[2]),
            is_messages_api=True,
            mode=mode,
        )

    assert "".join(chunk.choices[0].delta.content for chunk in chunks) == "Héllo 👋"
    assert [record.levelno for record in caplog.records] == [logging.ERROR]
    assert "['detail', 'object']" in caplog.records[0].getMessage()
    assert "still decoding" not in caplog.records[0].getMessage()


class TestSagemakerTransform:
    def setup_method(self):
        self.config = SagemakerConfig()
        self.model = "test"
        self.logging_obj = MagicMock()

    def test_map_mistral_params(self):
        """Test that parameters are correctly mapped"""
        test_params = {
            "temperature": 0.7,
            "max_tokens": 200,
            "max_completion_tokens": 256,
        }

        result = self.config.map_openai_params(
            non_default_params=test_params,
            optional_params={},
            model=self.model,
            drop_params=False,
        )

        # The function should properly map max_completion_tokens to max_tokens and override max_tokens
        assert result == {"temperature": 0.7, "max_new_tokens": 256}

    def test_mistral_max_tokens_backward_compat(self):
        """Test that parameters are correctly mapped"""
        test_params = {
            "temperature": 0.7,
            "max_tokens": 200,
        }

        result = self.config.map_openai_params(
            non_default_params=test_params,
            optional_params={},
            model=self.model,
            drop_params=False,
        )

        # The function should properly map max_tokens if max_completion_tokens is not provided
        assert result == {"temperature": 0.7, "max_new_tokens": 200}


NULL_MESSAGE_ERROR = ClientError(
    {"Error": {"Code": "InternalFailure", "Message": None}, "ResponseMetadata": {"HTTPStatusCode": 500}},
    "InvokeEndpoint",
)
DROPPED_CONNECTION_ERROR = ConnectionClosedError(endpoint_url="https://runtime.sagemaker.test/x")
HTTPX_STATUS_ERROR = httpx.HTTPStatusError(
    "boom", request=httpx.Request("POST", "https://runtime.sagemaker.test/x"), response=httpx.Response(400)
)
MASKED_STATUS_ERROR = MaskedHTTPStatusError(HTTPX_STATUS_ERROR, message="masked body", text='{"message": "bad input"}')
EMPTY_MASKED_STATUS_ERROR = MaskedHTTPStatusError(HTTPX_STATUS_ERROR, message="", text="")
PLAIN_TEXT_MASKED_STATUS_ERROR = MaskedHTTPStatusError(HTTPX_STATUS_ERROR, text="upstream gateway error")
STREAMED_MASKED_STATUS_ERROR = MaskedHTTPStatusError(
    HTTPX_STATUS_ERROR, text=mask_sensitive_info('{"Message": "bad streamed input"}')
)
PLAIN_ERROR = RuntimeError("plain failure")


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_message"),
    [
        (
            ClientError(
                {
                    "Error": {"Code": "ValidationError", "Message": "bad input"},
                    "ResponseMetadata": {"HTTPStatusCode": 400},
                },
                "InvokeEndpoint",
            ),
            400,
            "bad input",
        ),
        (NULL_MESSAGE_ERROR, 500, str(NULL_MESSAGE_ERROR)),
        (DROPPED_CONNECTION_ERROR, 500, str(DROPPED_CONNECTION_ERROR)),
        (HTTPX_STATUS_ERROR, 400, str(HTTPX_STATUS_ERROR)),
        (MASKED_STATUS_ERROR, 400, "bad input"),
        (PLAIN_TEXT_MASKED_STATUS_ERROR, 400, "upstream gateway error"),
        (STREAMED_MASKED_STATUS_ERROR, 400, "bad streamed input"),
        (EMPTY_MASKED_STATUS_ERROR, 400, str(EMPTY_MASKED_STATUS_ERROR)),
        (PLAIN_ERROR, 500, str(PLAIN_ERROR)),
        (
            ClientError(
                {
                    "Error": {"Code": "ModelError", "Message": "Received client error (422) in account 000000000000"},
                    "ResponseMetadata": {"HTTPStatusCode": 424},
                    "OriginalStatusCode": 422,
                    "OriginalMessage": "top_p must be < 1",
                },
                "InvokeEndpoint",
            ),
            422,
            "top_p must be < 1",
        ),
    ],
)
def test_client_error_details_reads_every_error_shape(error, expected_status, expected_message):
    assert client_error_details(error) == (expected_status, expected_message)


def _sagemaker_http_error(status: int, error_type: str, body: Mapping[str, object]) -> httpx.HTTPStatusError:
    response: Final = httpx.Response(
        status,
        headers={"x-amzn-ErrorType": f"{error_type}:http://internal.amazon.com/coral/com.amazonaws.sagemaker.runtime/"},
        json=body,
        request=httpx.Request("POST", "https://runtime.sagemaker.test/x"),
    )
    return httpx.HTTPStatusError("boom", request=response.request, response=response)


def _masked(error: httpx.HTTPStatusError) -> MaskedHTTPStatusError:
    return MaskedHTTPStatusError(error, text=error.response.text)


def _sagemaker_client_error(code: str, status: int, **modeled_fields: object) -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": "sagemaker says no"}, "ResponseMetadata": {"HTTPStatusCode": status}}
        | modeled_fields,
        "InvokeEndpoint",
    )


def _model_error_body(original_status: int) -> Mapping[str, object]:
    return {"Message": f"Received error ({original_status}) from primary", "OriginalStatusCode": original_status}


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (_masked(_sagemaker_http_error(400, "ThrottlingException", {"message": "Rate exceeded"})), 429),
        (_sagemaker_http_error(400, "ThrottlingException", {"message": "Rate exceeded"}), 429),
        (_masked(_sagemaker_http_error(400, "ValidationError", {"Message": "1 validation error detected"})), 400),
        (
            _masked(
                _sagemaker_http_error(
                    400, "ValidationError", {"ErrorCode": "NO_SUCH_ENDPOINT", "Message": "Endpoint x not found."}
                )
            ),
            404,
        ),
        (_masked(_sagemaker_http_error(530, "InternalDependencyException", {"Message": "dependency failed"})), 500),
        (_masked(_sagemaker_http_error(424, "ModelError", _model_error_body(530))), 424),
        (_sagemaker_client_error("InternalDependencyException", 530), 500),
        (_masked(_sagemaker_http_error(424, "ModelError", _model_error_body(422))), 422),
        (_masked(_sagemaker_http_error(424, "ModelError", _model_error_body(503))), 424),
        (_masked(_sagemaker_http_error(424, "ModelError", _model_error_body(0))), 424),
        (_masked(_sagemaker_http_error(424, "ModelError", {"Message": "Received error from primary"})),424),
        (_sagemaker_client_error("ThrottlingException", 400), 429),
        (_sagemaker_client_error("ModelError", 424, OriginalStatusCode=422), 422),
        (_sagemaker_client_error("ModelError", 424, OriginalStatusCode=500), 424),
        (_sagemaker_client_error("ModelError", 424, OriginalStatusCode=0), 424),
        (_masked(_sagemaker_http_error(424, "ModelError", _model_error_body(401))), 424),
        (_masked(_sagemaker_http_error(424, "ModelError", _model_error_body(404))), 424),
        (_masked(_sagemaker_http_error(424, "ModelError", _model_error_body(409))), 424),
        (_masked(_sagemaker_http_error(424, "ModelError", _model_error_body(429))), 429),
        (_masked(_sagemaker_http_error(424, "ModelError", _model_error_body(499))), 424),
        (_masked(_sagemaker_http_error(424, "ModelError", _model_error_body(424))), 424),
        (_sagemaker_client_error("ModelError", 424, OriginalStatusCode=424), 424),
        (
            _masked(
                _sagemaker_http_error(
                    400, "ValidationError", {"Message": "Inference Component has no capacity to process this request."}
                )
            ),
            503,
        ),
        (
            ClientError(
                {
                    "Error": {
                        "Code": "ValidationError",
                        "Message": "Inference Component has no capacity to process this request.",
                    },
                    "ResponseMetadata": {"HTTPStatusCode": 400},
                },
                "InvokeEndpoint",
            ),
            503,
        ),
        (_sagemaker_client_error("ModelError", 424, OriginalStatusCode=404), 424),
    ],
)
def test_throttles_answer_429_and_a_container_keeps_only_its_request_errors_status(error, expected_status):
    assert client_error_details(error)[0] == expected_status


def test_a_containers_error_quoting_the_no_capacity_text_keeps_the_containers_status():
    error: Final = _sagemaker_http_error(
        424,
        "ModelError",
        {
            "Message": 'Received client error (422) from primary with message "the prompt quoted: Inference Component '
            'has no capacity to process this request".',
            "OriginalStatusCode": 422,
            "OriginalMessage": "the prompt quoted: Inference Component has no capacity to process this request",
        },
    )
    assert client_error_details(_masked(error))[0] == 422


def test_an_embedding_error_masks_a_key_value_and_keeps_the_rest_of_the_message():
    error: Final = ClientError(
        {
            "Error": {"Code": "ModelError", "Message": "Received client error (400) from primary"},
            "ResponseMetadata": {"HTTPStatusCode": 424},
            "OriginalStatusCode": 400,
            "OriginalMessage": "could not fetch https://files.example/doc?key=SECRETVALUE in us-east-1",
        },
        "InvokeEndpoint",
    )
    status, message = client_error_details(error)
    assert status == 400
    assert "SECRETVALUE" not in message
    assert message.startswith("could not fetch https://files.example/doc?key=")
    assert message.endswith(" in us-east-1")


@pytest.mark.parametrize("wrap", [_masked, lambda error: error], ids=["masked", "plain"])
def test_a_model_message_masks_key_values_in_escaped_or_unclosed_quotes_and_keeps_the_rest(wrap):
    error: Final = _sagemaker_http_error(
        424,
        "ModelError",
        {
            "Message": "Received client error (422) from primary",
            "OriginalStatusCode": 422,
            "OriginalMessage": r'{"error":"grammar is not valid: \"api_key=\\\"SECRETVALUE1\\\" or api_key='
            "'SECRETVALUE2, api_key=\\\"ab'SECRETVALUE3\\\" or api_key%3DSECRETVALUE4"
            r" or api_key='ab\\\"SECRETVALUE5' or api_key=\\\"ab'SECRETVALUE6"
            ' in us-east-1"}',
        },
    )
    status, message = client_error_details(wrap(error))
    assert status == 422
    assert "SECRETVALUE" not in message
    assert message.startswith('{"error":"grammar is not valid: \\"api_key=')
    assert "or api_key=" in message
    assert message.endswith(' in us-east-1"}')


@pytest.mark.parametrize("escape_depth", [0, 1, 2, 3, 4, 5])
def test_a_key_value_is_masked_at_every_json_escape_depth_of_its_quote(escape_depth):
    escaped_quote: Final = "\\" * (2**escape_depth - 1) + '"'
    error: Final = _masked(
        _sagemaker_http_error(
            424,
            "ModelError",
            {
                "Message": "Received client error (422) from primary",
                "OriginalStatusCode": 422,
                "OriginalMessage": f"grammar is not valid: api_key={escaped_quote}SECRETVALUE{escaped_quote} or more",
            },
        )
    )
    status, message = client_error_details(error)
    assert status == 422
    assert "SECRETVALUE" not in message
    assert message.endswith(" or more")


def test_an_echo_with_long_escape_runs_after_key_is_mapped_in_linear_time():
    echoed_unit: Final = "key=" + "\\" * 2000 + "'" + "\\" * 4096 + "x "
    error: Final = _masked(
        _sagemaker_http_error(
            424,
            "ModelError",
            {
                "Message": "Received client error (422) from primary",
                "OriginalStatusCode": 422,
                "OriginalMessage": json.dumps({"error": "grammar is not valid: " + echoed_unit * 48}),
            },
        )
    )
    started: Final = time.process_time()
    status, _ = client_error_details(error)
    assert status == 422
    assert time.process_time() - started < 1.0


@pytest.mark.parametrize(
    "wrap",
    [
        _masked,
        lambda error: MaskedHTTPStatusError(
            error, text=mask_sensitive_info(decode_error_body(error.response.content, error.response))
        ),
    ],
)
def test_model_error_message_is_the_containers_own_without_the_aws_wrapper(wrap):
    error: Final = _sagemaker_http_error(
        424,
        "ModelError",
        {
            "Message": "Received client error (422) from primary. See the log group in account 000000000000",
            "OriginalStatusCode": 422,
            "OriginalMessage": '{"error":"top_p must be < 1"}',
        },
    )
    assert client_error_details(wrap(error)) == (422, '{"error":"top_p must be < 1"}')


_AWS_SESSION_TOKEN: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
_PAYLOAD_HASH: Final = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_a_sagemaker_signature_rejection_keeps_the_signing_credential_out_of_the_error() -> None:
    canonical_request: Final = (
        "POST\n/endpoints/e/invocations\n\nhost:runtime.sagemaker.us-west-2.amazonaws.com\n"
        f"x-amz-security-token:{_AWS_SESSION_TOKEN}\n\nhost;x-amz-security-token\n{_PAYLOAD_HASH}"
    )
    rejected: Final = ClientError(
        {
            "Error": {
                "Code": "InvalidSignatureException",
                "Message": "The request signature we calculated does not match the signature you provided.\n\n"
                f"The Canonical String for this request should have been\n'{canonical_request}'\n",
            },
            "ResponseMetadata": {"HTTPStatusCode": 403},
        },
        "InvokeEndpoint",
    )
    status_code, message = client_error_details(rejected)

    error: Final = SagemakerError(status_code=status_code, message=message)

    assert error.status_code == 403
    assert error.message.startswith("The request signature we calculated does not match")
    assert "should have been\nREDACTED" in error.message
    assert not [detail for detail in (_AWS_SESSION_TOKEN, canonical_request) if detail in error.message]
