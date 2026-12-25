from collections.abc import AsyncIterator, Sequence
from typing import Final

import pytest

from litellm.litellm_core_utils.stream_usage_chunks import mistral_shaped_stream
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices, Usage

_USAGE: Final = Usage(prompt_tokens=22, completion_tokens=18, total_tokens=40)
_FILTER_RESULTS: Final = [{"prompt_index": 0, "content_filter_results": {}}]


def _text(content: str) -> ModelResponseStream:
    return ModelResponseStream(choices=[StreamingChoices(index=0, delta=Delta(content=content))])


def _finish(index: int = 0, reported_usage: Usage | None = None) -> ModelResponseStream:
    chunk: Final = ModelResponseStream(choices=[StreamingChoices(index=index, delta=Delta(), finish_reason="stop")])
    if reported_usage is not None:
        chunk._hidden_params["usage"] = reported_usage
    return chunk


def _usage_only() -> ModelResponseStream:
    return ModelResponseStream(choices=[], usage=_USAGE)


def _content_filter() -> ModelResponseStream:
    return ModelResponseStream(choices=[], prompt_filter_results=_FILTER_RESULTS)


async def _sent(items: Sequence[object], adds_unrequested_usage: bool = True) -> list[tuple[object, ...]]:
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
            getattr(item, "prompt_filter_results", None) is not None,
        )

    return [shape(item) async for item in mistral_shaped_stream(upstream(), adds_unrequested_usage)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("items", "adds_unrequested_usage", "sent"),
    [
        (
            (_content_filter(), _text("pong"), _finish(), _usage_only()),
            True,
            [(((0, "pong", None),), None, True), (((0, None, "stop"),), 40, False)],
        ),
        (
            (_text("pong"), _finish(0), _finish(1), _usage_only()),
            True,
            [(((0, "pong", None),), None, False), (((0, None, "stop"),), None, False), (((1, None, "stop"),), 40, False)],
        ),
        (
            (_text("pong"), _finish(), _text("late"), _usage_only()),
            True,
            [(((0, "pong", None),), None, False), (((0, None, "stop"),), None, False), (((0, "late", None),), 40, False)],
        ),
        (
            (_text("pong"), _finish(reported_usage=_USAGE)),
            True,
            [(((0, "pong", None),), None, False), (((0, None, "stop"),), 40, False)],
        ),
        (
            (_text("pong"), _finish(reported_usage=_USAGE)),
            False,
            [(((0, "pong", None),), None, False), (((0, None, "stop"),), None, False)],
        ),
        (
            (_text("pong"), _finish(), _usage_only()),
            False,
            [(((0, "pong", None),), None, False), (((0, None, "stop"),), 40, False)],
        ),
        (
            (b"data: raw\n\n", _finish()),
            True,
            [("raw", b"data: raw\n\n"), (((0, None, "stop"),), None, False)],
        ),
    ],
    ids=[
        "filter-results-ride-the-first-choice-and-usage-the-finish",
        "usage-joins-the-last-finish-chunk",
        "usage-joins-the-last-chunk-after-a-finish",
        "reported-usage-joins-the-finish-chunk",
        "reported-usage-stays-off-when-usage-is-turned-off",
        "usage-the-client-asked-for-always-arrives",
        "raw-frames-pass",
    ],
)
async def test_mistral_shaped_stream_puts_every_field_on_a_chunk_with_a_choice(
    items: Sequence[object], adds_unrequested_usage: bool, sent: list[tuple[object, ...]]
) -> None:
    assert await _sent(items, adds_unrequested_usage) == sent
