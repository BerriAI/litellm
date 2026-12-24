"""What a stream translated from the Responses API reports the moment it opens."""

import json
from collections.abc import Mapping
from typing import Final

import pytest
import respx

import litellm
from litellm.interactions.litellm_responses_transformation.streaming_iterator import (
    LiteLLMResponsesInteractionsStreamingIterator,
)
from litellm.litellm_core_utils.add_retry_fallback_headers import HiddenParamsAsyncIteratorWrapper
from litellm.litellm_core_utils.hidden_params import get_hidden_params

_API_BASE: Final = "http://upstream.test/v1"
_USAGE: Final = {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
_RESPONSE: Final = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "model": "gpt-5.4-mini",
    "status": "in_progress",
    "output": [],
}
_MESSAGE: Final = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "144", "annotations": []}],
}
_EVENTS: Final[tuple[Mapping[str, object], ...]] = (
    {"type": "response.created", "sequence_number": 0, "response": _RESPONSE},
    {
        "type": "response.output_text.delta",
        "sequence_number": 1,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "delta": "144",
    },
    {
        "type": "response.completed",
        "sequence_number": 2,
        "response": {**_RESPONSE, "status": "completed", "output": [_MESSAGE], "usage": _USAGE},
    },
)
_RESPONSES_SSE: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in _EVENTS)
_PRICED_PER_SECOND: Final = {
    "model": "openai/gpt-5.4-mini",
    "api_base": _API_BASE,
    "api_key": "local",
    "input_cost_per_second": 1.0,
}


@pytest.fixture(autouse=True)
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


def _router() -> litellm.Router:
    return litellm.Router(model_list=[{"model_name": "per-second", "litellm_params": _PRICED_PER_SECOND}])


def _upstream(upstream: respx.MockRouter, headers: Mapping[str, str] | None = None) -> None:
    upstream.post(f"{_API_BASE}/responses").respond(
        text=_RESPONSES_SSE, headers={"content-type": "text/event-stream", **(headers or {})}
    )


@pytest.mark.asyncio
async def test_router_streamed_interaction_is_returned_in_the_hidden_params_wrapper() -> None:
    with respx.mock() as upstream:
        _upstream(upstream, {"x-firerouter-region": "us-test-1"})
        stream: Final = await _router().acreate_interaction(model="per-second", input="12 * 12", stream=True)
        events: Final = [event async for event in stream]

    assert isinstance(stream, HiddenParamsAsyncIteratorWrapper)
    assert isinstance(stream.inner, LiteLLMResponsesInteractionsStreamingIterator)
    assert len(events) > 1
    headers: Final = (get_hidden_params(stream) or {})["additional_headers"]
    assert headers["llm_provider-x-firerouter-region"] == "us-test-1"
    assert headers["x-litellm-model-group"] == "per-second"


@pytest.mark.asyncio
async def test_streamed_interaction_priced_per_second_reports_no_cost_before_it_is_read() -> None:
    with respx.mock() as upstream:
        _upstream(upstream)
        stream: Final = await _router().acreate_interaction(model="per-second", input="12 * 12", stream=True)
        at_open: Final = dict(get_hidden_params(stream) or {})
        _ = [event async for event in stream]

    assert "response_cost" not in at_open
    assert "callback_duration_ms" not in at_open


@pytest.mark.asyncio
async def test_streamed_messages_on_the_responses_bridge_priced_per_second_reports_no_cost_before_it_is_read() -> None:
    with respx.mock() as upstream:
        _upstream(upstream)
        stream: Final = await _router().aanthropic_messages(
            model="per-second", messages=[{"role": "user", "content": "12 * 12"}], max_tokens=16, stream=True
        )
        at_open: Final = dict(get_hidden_params(stream) or {})
        frames: Final = [frame async for frame in stream]

    assert any(b"144" in frame for frame in frames)
    assert "response_cost" not in at_open
    assert "callback_duration_ms" not in at_open
