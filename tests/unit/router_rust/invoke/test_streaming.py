import io
import json
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx
from pydantic import BaseModel

import litellm
from litellm.images.streaming import AsyncImageStream, ImageStream
from litellm.router_config import build_router_config
from litellm.router_python_host import python_host
from litellm.router_rust.core import RustCore
from litellm.router_rust.invoke.streaming import StreamAttempt, wrap_anthropic_stream


@pytest.fixture
def stream_attempt() -> Iterator[StreamAttempt]:
    core: Final = RustCore.build(build_router_config(MappingProxyType({"model_list": []})), python_host)
    yield StreamAttempt(
        core=core,
        op="anthropic_messages",
        request=MappingProxyType({"model": "claude"}),
        kwargs=MappingProxyType({"stream": True}),
        group="claude",
        order=None,
        depth=0,
        level=0,
        deployment_id=None,
        attempted_retries=0,
    )
    core.retire()


@pytest.mark.asyncio
async def test_a_deeply_nested_line_with_a_usage_key_does_not_end_the_messages_stream(stream_attempt: StreamAttempt):
    frames: Final = (
        b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":7}}}\n\n',
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"hi"}}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","usage":' + b"[" * 100_000 + b"]" * 100_000 + b"}\n\n",
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":5}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )

    async def upstream() -> AsyncIterator[bytes]:
        for frame in frames:
            yield frame

    relayed: Final = b"".join([chunk async for chunk in wrap_anthropic_stream(stream_attempt, upstream())])

    assert relayed == b"".join(frames)


_BLOCKED_API_BASE: Final = "https://blocked.openai.test/v1"
_FALLBACK_API_BASE: Final = "https://fallback.openai.test/v1"
_FALLBACK_IMAGE: Final = "RkFMTEJBQ0s="
_PNG: Final = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class _ClosableEventStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, *frames: Mapping[str, object]) -> None:
        self.body: Final = b"".join(
            f"event: {frame['type']}\ndata: {json.dumps(dict(frame))}\n\n".encode() for frame in frames
        )
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        yield self.body

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.body

    def close(self) -> None:
        self.closed = True

    async def aclose(self) -> None:
        self.closed = True


def _event_stream(upstream: _ClosableEventStream) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=upstream)


def _completed_image(prefix: str) -> Mapping[str, object]:
    return {
        "type": f"{prefix}.completed",
        "b64_json": _FALLBACK_IMAGE,
        "created_at": 1700000000,
        "size": "1024x1024",
        "quality": "low",
        "background": "opaque",
        "output_format": "png",
        "usage": {
            "total_tokens": 220,
            "input_tokens": 20,
            "output_tokens": 200,
            "input_tokens_details": {"text_tokens": 20, "image_tokens": 0},
        },
    }


_MODERATION_BLOCKED_EVENT: Final = MappingProxyType(
    {
        "type": "error",
        "error": {
            "type": "image_generation_user_error",
            "code": "moderation_blocked",
            "message": "Your request was rejected by the safety system.",
            "param": None,
        },
        "sequence_number": 0,
    }
)


@pytest.fixture
def image_router(monkeypatch: pytest.MonkeyPatch) -> Iterator[litellm.Router]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "openai/gpt-image-1", "api_base": api_base, "api_key": "test"},
            }
            for name, api_base in (("blocked", _BLOCKED_API_BASE), ("fallback", _FALLBACK_API_BASE))
        ],
        content_policy_fallbacks=[{"blocked": ["fallback"]}],
        num_retries=0,
    )
    litellm.in_memory_llm_clients_cache.flush_cache()


async def _streamed_image(router: litellm.Router, kind: str, is_async: bool) -> Sequence[BaseModel]:
    if kind == "edit":
        stream: Final = await router.aimage_edit(
            model="blocked", image=io.BytesIO(_PNG), prompt="Make it blue", stream=True
        )
        assert isinstance(stream, AsyncImageStream), type(stream)
        return [event async for event in stream]
    if is_async:
        async_stream: Final = await router.aimage_generation(model="blocked", prompt="A red circle", stream=True)
        assert isinstance(async_stream, AsyncImageStream), type(async_stream)
        return [event async for event in async_stream]
    sync_stream: Final = router.image_generation(model="blocked", prompt="A red circle", stream=True)
    assert isinstance(sync_stream, ImageStream), type(sync_stream)
    return list(sync_stream)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "is_async"), [("generation", True), ("generation", False), ("edit", True)], ids=["async", "sync", "edit"]
)
async def test_an_image_stream_blocked_before_its_first_event_falls_back_on_content_policy(
    respx_mock: respx.MockRouter, image_router: litellm.Router, kind: str, is_async: bool
):
    path: Final = "generations" if kind == "generation" else "edits"
    blocked_upstream: Final = _ClosableEventStream(_MODERATION_BLOCKED_EVENT)
    blocked: Final = respx_mock.post(f"{_BLOCKED_API_BASE}/images/{path}").mock(
        return_value=_event_stream(blocked_upstream)
    )
    fallback: Final = respx_mock.post(f"{_FALLBACK_API_BASE}/images/{path}").mock(
        return_value=_event_stream(_ClosableEventStream(_completed_image(f"image_{kind}")))
    )

    events: Final = await _streamed_image(image_router, kind, is_async)

    assert [event.model_dump().get("b64_json") for event in events] == [_FALLBACK_IMAGE]
    assert (blocked.call_count, fallback.call_count) == (1, 1)
    assert blocked_upstream.closed
