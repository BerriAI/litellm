import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Final

import pytest

from litellm.llms.anthropic.messages.context_management import PolyfillResult
from litellm.llms.anthropic.messages.native.gateway_context_management import with_gateway_context_management
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse

_COMPACTED_MESSAGES: Final = [{"role": "user", "content": "What next?"}]
_USAGE: Final = {"input_tokens": 40, "output_tokens": 7}
_COMPACT_EDIT: Final = {"type": "compact_20260112", "summary_input_tokens": 900, "summary_output_tokens": 60}


def _compacted() -> PolyfillResult:
    return PolyfillResult(
        messages=_COMPACTED_MESSAGES,
        system="Summary of the earlier turns",
        applied_edits=[_COMPACT_EDIT],
        compaction_block={"type": "compaction", "content": "The user asked for a plan"},
        iterations_usage=[{"type": "compaction", "input_tokens": 900, "output_tokens": 60}],
    )


async def _resolved(polyfill: PolyfillResult | None) -> PolyfillResult | None:
    return polyfill


def _frame(event: Mapping[str, object]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


async def _provider_stream() -> AsyncIterator[bytes]:
    events: Final = (
        {"type": "message_start", "message": {"id": "msg_1", "content": [], "usage": {**_USAGE, "output_tokens": 0}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Next"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": _USAGE},
        {"type": "message_stop"},
    )
    for event in events:
        yield _frame(event)


class _Provider:
    def __init__(self, stream: bool) -> None:
        self._stream: Final = stream
        self.sent: list[tuple[Sequence[object], Mapping[str, object]]] = []  # mutable-ok: test probe records calls

    async def send(
        self, messages: Sequence[object], request_params: Mapping[str, object]
    ) -> AnthropicMessagesResponse | AsyncIterator[bytes]:
        self.sent.append((messages, request_params))
        if self._stream:
            return _provider_stream()
        return {"id": "msg_1", "type": "message", "content": [{"type": "text", "text": "Next"}], "usage": _USAGE}


async def _received(stream: bool, polyfill: PolyfillResult | None) -> tuple[_Provider, tuple[Mapping[str, object], ...]]:
    provider: Final = _Provider(stream)
    response: Final = await with_gateway_context_management(
        _resolved(polyfill),
        [{"role": "user", "content": "A long history"}],
        {"max_tokens": 32, "system": "Be brief", "context_management": {"edits": [_COMPACT_EDIT]}},
        provider.send,
    )
    if isinstance(response, dict):
        return provider, (response,)
    frames: Final = b"".join([frame async for frame in response])
    return provider, tuple(json.loads(line[6:]) for line in frames.splitlines() if line.startswith(b"data: "))


@pytest.mark.asyncio
async def test_a_compacted_stream_starts_with_the_compaction_block_and_reports_the_edit():
    provider, events = await _received(True, _compacted())

    blocks: Final = tuple((event["type"], event.get("index")) for event in events if "index" in event)
    message_delta: Final = next(event for event in events if event["type"] == "message_delta")
    assert provider.sent == [(_COMPACTED_MESSAGES, {"max_tokens": 32, "system": "Summary of the earlier turns"})]
    assert blocks == (
        ("content_block_start", 0),
        ("content_block_delta", 0),
        ("content_block_stop", 0),
        ("content_block_start", 1),
        ("content_block_delta", 1),
        ("content_block_stop", 1),
    )
    assert events[2]["delta"] == {"type": "compaction_delta", "content": "The user asked for a plan"}
    assert message_delta["context_management"] == {"applied_edits": [_COMPACT_EDIT]}
    assert message_delta["usage"]["iterations"] == [
        {"type": "compaction", "input_tokens": 900, "output_tokens": 60},
        {"type": "message", **_USAGE},
    ]


@pytest.mark.asyncio
async def test_a_compacted_message_starts_with_the_compaction_block_and_reports_the_edit():
    _, (message,) = await _received(False, _compacted())

    assert [block["type"] for block in message["content"]] == ["compaction", "text"]
    assert message["context_management"] == {"applied_edits": [_COMPACT_EDIT]}
    assert list(message["usage"]["iterations"]) == [
        {"type": "compaction", "input_tokens": 900, "output_tokens": 60},
        {"type": "message", **_USAGE},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("whole", "stream"))
async def test_a_request_with_nothing_to_edit_reaches_the_provider_without_context_management(stream: bool):
    provider, received = await _received(stream, None)

    assert provider.sent == [([{"role": "user", "content": "A long history"}], {"max_tokens": 32, "system": "Be brief"})]
    assert all("context_management" not in event for event in received)
