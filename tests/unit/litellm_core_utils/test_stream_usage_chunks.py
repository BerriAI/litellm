from collections.abc import AsyncIterator, Sequence
from typing import Final

import pytest

from litellm.litellm_core_utils.stream_usage_chunks import usage_on_finish_chunk
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices, Usage

_USAGE: Final = Usage(prompt_tokens=22, completion_tokens=18, total_tokens=40)


def _text(content: str) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(content=content))])


def _finish(index: int = 0) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=index, delta=Delta(), finish_reason="stop")])


def _usage_only() -> ModelResponseStream:
    return ModelResponseStream(choices=[], usage=_USAGE)


def _choiceless() -> ModelResponseStream:
    return ModelResponseStream(choices=[])


async def _sent(items: Sequence[object]) -> list[tuple[object, ...]]:
    async def upstream() -> AsyncIterator[object]:
        for item in items:
            yield item

    def shape(item: object) -> tuple[object, ...]:
        if not isinstance(item, ModelResponseStream):
            return ("raw", item)
        usage: Final = getattr(item, "usage", None)
        return (
            tuple((choice.index, choice.delta.content, choice.finish_reason) for choice in item.choices),
            None if usage is None else usage.total_tokens,
        )

    return [shape(item) async for item in usage_on_finish_chunk(upstream())]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("items", "sent"),
    [
        (
            (_choiceless(), _text("pong"), _finish(), _usage_only()),
            [(((0, "pong", None),), None), (((0, None, "stop"),), 40)],
        ),
        (
            (_text("pong"), _finish(0), _finish(1), _usage_only()),
            [(((0, "pong", None),), None), (((0, None, "stop"),), None), (((1, None, "stop"),), 40)],
        ),
        (
            (_text("pong"), _finish(), _text("late"), _usage_only()),
            [(((0, "pong", None),), None), (((0, None, "stop"),), None), (((0, "late", None),), None), ((), 40)],
        ),
        (
            (b"data: raw\n\n", _finish()),
            [("raw", b"data: raw\n\n"), (((0, None, "stop"),), None)],
        ),
    ],
    ids=["usage-joins-the-finish-chunk", "usage-joins-the-last-finish-chunk", "usage-with-no-finish-left-to-join", "raw-frames-pass"],
)
async def test_usage_on_finish_chunk_sends_mistral_shaped_chunks(
    items: Sequence[object], sent: list[tuple[object, ...]]
) -> None:
    assert await _sent(items) == sent
