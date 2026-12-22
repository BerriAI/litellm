import asyncio
import time
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import Final

import pytest

import litellm
from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator
from litellm.types.llms.openai import OutputTextDeltaEvent, ResponsesAPIResponse, ResponsesAPIStreamingResponse

MOCK_TEXT: Final = "hello from the mock"
MOCKED_MODEL: Final = "anthropic/claude-sonnet-4-5"


@dataclass(frozen=True)
class _MockedCall:
    result: ResponsesAPIResponse | BaseResponsesAPIStreamingIterator
    events: tuple[ResponsesAPIStreamingResponse, ...]


async def _mocked_call(*, sync_mode: bool, stream: bool | None, mock_delay: float | None = None) -> _MockedCall:
    kwargs: Final = {
        "model": MOCKED_MODEL,
        "input": "hi",
        "mock_response": MOCK_TEXT,
        "stream": stream,
        **({} if mock_delay is None else {"mock_delay": mock_delay}),
    }
    result: Final = litellm.responses(**kwargs) if sync_mode else await litellm.aresponses(**kwargs)
    if isinstance(result, ResponsesAPIResponse):
        return _MockedCall(result, ())
    if sync_mode:
        assert isinstance(result, Iterator)
        return _MockedCall(result, tuple(result))
    assert isinstance(result, AsyncIterator)
    return _MockedCall(result, tuple([event async for event in result]))


@pytest.fixture
def recorded_sleeps(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[float]]:
    sleeps: Final[dict[str, list[float]]] = {"sync": [], "async": []}
    real_async_sleep: Final = asyncio.sleep

    async def async_sleep(seconds: float) -> None:
        sleeps["async"].append(seconds)
        await real_async_sleep(0)

    monkeypatch.setattr(time, "sleep", sleeps["sync"].append)
    monkeypatch.setattr(asyncio, "sleep", async_sleep)
    return sleeps


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_a_streamed_mock_response_yields_typed_events_that_rebuild_the_mock_text(sync_mode: bool) -> None:
    streamed: Final = await _mocked_call(sync_mode=sync_mode, stream=True)
    plain: Final = await _mocked_call(sync_mode=sync_mode, stream=None)

    event_types: Final = [event.type for event in streamed.events]
    assert event_types[:2] == ["response.created", "response.in_progress"], event_types
    assert event_types[-1] == "response.completed", event_types
    assert [event.sequence_number for event in streamed.events] == list(range(len(streamed.events)))
    assert "".join(e.delta for e in streamed.events if isinstance(e, OutputTextDeltaEvent)) == MOCK_TEXT
    assert isinstance(plain.result, ResponsesAPIResponse)
    completed: Final = streamed.events[-1].response
    assert completed.output_text == plain.result.output_text == MOCK_TEXT
    assert completed.model == MOCKED_MODEL, "a streamed mock is priced by the model its response names"
    assert completed.usage.total_tokens == plain.result.usage.total_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_a_mock_response_waits_for_mock_delay_without_blocking_the_event_loop(
    sync_mode: bool, stream: bool, recorded_sleeps: dict[str, list[float]]
) -> None:
    call: Final = await _mocked_call(sync_mode=sync_mode, stream=stream, mock_delay=1.5)

    assert isinstance(call.result, ResponsesAPIResponse) is not stream
    waited: Final = {mode: [s for s in sleeps if s == 1.5] for mode, sleeps in recorded_sleeps.items()}
    assert waited == ({"sync": [1.5], "async": []} if sync_mode else {"sync": [], "async": [1.5]})
