from collections.abc import AsyncIterator, Iterator
from types import MappingProxyType
from typing import Final

import pytest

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


@pytest.mark.parametrize("separator", [b"", b" "], ids=["no_space_after_colon", "space_after_colon"])
@pytest.mark.asyncio
async def test_messages_text_deltas_reach_the_client_as_they_arrive_while_a_retry_can_take_over(separator: bytes):
    def frame(event: bytes, data: bytes) -> bytes:
        return b"event:" + separator + event + b"\ndata: " + data + b"\n\n"

    deltas: Final = tuple(
        frame(
            b"content_block_delta",
            b'{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"t%d"}}' % index,
        )
        for index in range(3)
    )
    frames: Final = (
        frame(b"message_start", b'{"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":7}}}'),
        frame(b"ping", b'{"type":"ping"}'),
        *deltas,
        frame(b"message_stop", b'{"type":"message_stop"}'),
    )
    sent_upstream: Final[list[bytes]] = []  # mutable-ok: records what the provider had sent when each chunk was relayed

    async def upstream() -> AsyncIterator[bytes]:
        for item in frames:
            sent_upstream.append(item)
            yield item

    core: Final = RustCore.build(
        build_router_config(
            MappingProxyType(
                {
                    "model_list": [{"model_name": "claude", "litellm_params": {"model": "anthropic/claude"}}],
                    "num_retries": 1,
                }
            )
        ),
        python_host,
    )
    attempt: Final = StreamAttempt(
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
    try:
        assert attempt.policy().get("can_retry") is True, attempt.policy()
        relayed: Final = [(chunk, len(sent_upstream)) async for chunk in wrap_anthropic_stream(attempt, upstream())]
    finally:
        core.retire()

    assert b"".join(chunk for chunk, _ in relayed) == b"".join(frames)
    assert relayed[0] == (frames[0], 1), relayed
    sent_when_delta_relayed: Final = {
        delta: next(sent for chunk, sent in relayed if delta in chunk) for delta in deltas
    }
    assert sent_when_delta_relayed == {delta: frames.index(delta) + 1 for delta in deltas}, relayed
