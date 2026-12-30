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


def _usage_with_service_tier() -> ModelResponseStream:
    return ModelResponseStream(choices=[], usage=_USAGE, service_tier="default")


def _provider_fields_only(fields: dict[str, object]) -> ModelResponseStream:
    return ModelResponseStream(choices=[], provider_specific_fields=fields)


def _text_with_provider_fields(content: str, fields: dict[str, object]) -> ModelResponseStream:
    return ModelResponseStream(
        choices=[StreamingChoices(index=0, delta=Delta(content=content))], provider_specific_fields=fields
    )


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
            getattr(item, "prompt_filter_results", None) is not None,
            getattr(item, "service_tier", None),
            item.provider_specific_fields,
        )

    return [shape(item) async for item in mistral_shaped_stream(upstream())]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("items", "sent"),
    [
        (
            (_content_filter(), _text("pong"), _finish(), _usage_only()),
            [(((0, "pong", None),), None, True, None, None), (((0, None, "stop"),), 40, False, None, None)],
        ),
        (
            (_text("pong"), _finish(0), _finish(1), _usage_only()),
            [
                (((0, "pong", None),), None, False, None, None),
                (((0, None, "stop"),), None, False, None, None),
                (((1, None, "stop"),), 40, False, None, None),
            ],
        ),
        (
            (_text("pong"), _finish(), _text("late"), _usage_only()),
            [
                (((0, "pong", None),), None, False, None, None),
                (((0, None, "stop"),), None, False, None, None),
                (((0, "late", None),), 40, False, None, None),
            ],
        ),
        (
            (_text("pong"), _finish(reported_usage=_USAGE)),
            [(((0, "pong", None),), None, False, None, None), (((0, None, "stop"),), 40, False, None, None)],
        ),
        (
            (_text("pong"), _finish(), _usage_with_service_tier()),
            [(((0, "pong", None),), None, False, None, None), (((0, None, "stop"),), 40, False, "default", None)],
        ),
        (
            (_provider_fields_only({"a": 1, "b": 1}), _text_with_provider_fields("pong", {"b": 2}), _finish()),
            [
                (((0, "pong", None),), None, False, None, {"a": 1, "b": 2}),
                (((0, None, "stop"),), None, False, None, None),
            ],
        ),
        (
            (b"data: raw\n\n", _finish()),
            [("raw", b"data: raw\n\n"), (((0, None, "stop"),), None, False, None, None)],
        ),
        (
            (_text("pong"), _finish(reported_usage=_USAGE), b"data: blocked\n\n"),
            [
                (((0, "pong", None),), None, False, None, None),
                (((0, None, "stop"),), None, False, None, None),
                ("raw", b"data: blocked\n\n"),
            ],
        ),
    ],
    ids=[
        "filter-results-ride-the-first-choice-and-usage-the-finish",
        "usage-joins-the-last-finish-chunk",
        "usage-joins-the-last-chunk-after-a-finish",
        "reported-usage-joins-the-finish-chunk",
        "fields-beside-the-usage-join-the-finish-chunk",
        "provider-fields-merge-into-the-next-chunk",
        "raw-frames-pass",
        "a-raw-frame-after-the-finish-chunk-keeps-its-place",
    ],
)
async def test_mistral_shaped_stream_puts_every_field_on_a_chunk_with_a_choice(
    items: Sequence[object], sent: list[tuple[object, ...]]
) -> None:
    assert await _sent(items) == sent


@pytest.mark.asyncio
async def test_mistral_shaped_stream_sends_the_held_finish_chunk_before_a_late_error() -> None:
    async def upstream() -> AsyncIterator[object]:
        yield _text("pong")
        yield _finish(reported_usage=_USAGE)
        raise RuntimeError("callback failed after the reply")

    sent: Final[list[tuple[object, ...]]] = []

    async def consume() -> None:
        async for item in mistral_shaped_stream(upstream()):
            assert isinstance(item, ModelResponseStream)
            usage = getattr(item, "usage", None)
            sent.append(
                (
                    tuple((choice.delta.content, choice.finish_reason) for choice in item.choices),
                    None if usage is None else usage.total_tokens,
                )
            )

    with pytest.raises(RuntimeError, match="callback failed after the reply"):
        await consume()

    assert sent == [((("pong", None),), None), (((None, "stop"),), 40)]
