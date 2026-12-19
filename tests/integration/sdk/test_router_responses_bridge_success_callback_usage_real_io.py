import asyncio
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass
from queue import Empty, SimpleQueue
from typing import Final

import pytest
from integration._support.client import eventually
from integration._support.responses_replay import MODEL, responses_upstream
from integration._support.wire import Wire, wire_server
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.types.utils import ModelResponse, Usage

_GROUP: Final = "responses-bridge"
_ANSWER: Final = "The intake form is filled."
_SCRIPTED_TOKENS: Final = (10, 5, 15)
_TURN: Final = (
    TypeAdapter(dict[str, JsonValue]).validate_python(
        {
            "type": "message",
            "id": "msg_answer",
            "status": "completed",
            "role": "assistant",
            "phase": "final_answer",
            "content": [{"type": "output_text", "text": _ANSWER, "annotations": []}],
        }
    ),
)


@dataclass(frozen=True, slots=True)
class _Logged:
    response_type: str
    content: str | None
    usage_type: str
    tokens: tuple[object, object, object]


_CHAT_RESPONSE_WITH_USAGE: Final = _Logged("ModelResponse", _ANSWER, "Usage", _SCRIPTED_TOKENS)


def _content(response_obj: object) -> str | None:
    if not isinstance(response_obj, ModelResponse) or not response_obj.choices:
        return None
    return response_obj.choices[0].message.content


def _tokens(usage: object) -> tuple[object, object, object]:
    if not isinstance(usage, Usage):
        return (None, None, None)
    return (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)


def _logged(response_obj: object) -> _Logged:
    usage: Final[object] = getattr(response_obj, "usage", None)
    return _Logged(
        response_type=type(response_obj).__name__,
        content=_content(response_obj),
        usage_type=type(usage).__name__,
        tokens=_tokens(usage),
    )


class _SuccessProbe(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.sync_events: Final[SimpleQueue[_Logged]] = SimpleQueue()
        self.async_events: Final[SimpleQueue[_Logged]] = SimpleQueue()

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.sync_events.put(_logged(response_obj))

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.async_events.put(_logged(response_obj))


def _drained(events: SimpleQueue[_Logged]) -> Iterator[_Logged]:
    while True:
        try:
            yield events.get_nowait()
        except Empty:
            return


def _settled(events: SimpleQueue[_Logged]) -> tuple[_Logged, ...]:
    eventually(events.qsize, lambda count: count >= 1)
    return tuple(_drained(events))


def _router(wire: Wire) -> Router:
    return Router(
        model_list=[
            {
                "model_name": _GROUP,
                "litellm_params": {
                    "model": f"openai/responses/{MODEL}",
                    "api_base": wire.url,
                    "api_key": "synthetic-openai-key",
                },
            }
        ]
    )


def _deltas(chunks: CustomStreamWrapper) -> Iterator[str]:
    for chunk in chunks:
        yield from (choice.delta.content or "" for choice in chunk.choices)


async def _async_deltas(chunks: CustomStreamWrapper) -> AsyncIterator[str]:
    async for chunk in chunks:
        for choice in chunk.choices:
            yield choice.delta.content or ""


def _message_text(response: ModelResponse | CustomStreamWrapper) -> str:
    assert isinstance(response, ModelResponse), type(response)
    return str(response.choices[0].message.content)


def _posted(wire: Wire) -> tuple[tuple[str, str], ...]:
    return tuple((request.method, request.target) for request in wire.drain())


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "not-streamed"])
def test_sync_router_call_through_the_responses_bridge_logs_the_chat_response_with_usage(stream: bool) -> None:
    probe: Final = _SuccessProbe()
    litellm.callbacks.append(probe)
    with wire_server(responses_upstream(_TURN)) as wire:
        response: Final = _router(wire).completion(
            model=_GROUP,
            messages=[{"role": "user", "content": "Fill the intake form."}],
            stream=stream,
            stream_options={"include_usage": True} if stream else None,
        )
        text: Final = (
            "".join(_deltas(response)) if isinstance(response, CustomStreamWrapper) else _message_text(response)
        )
        logged: Final = _settled(probe.sync_events)
        assert _posted(wire) == (("POST", "/responses"),)
    assert text == _ANSWER, text
    assert logged == (_CHAT_RESPONSE_WITH_USAGE,), (
        f"log_success_event must get the chat response the caller got, with a litellm Usage, got {logged}"
    )


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "not-streamed"])
async def test_async_router_call_through_the_responses_bridge_logs_the_chat_response_with_usage(stream: bool) -> None:
    probe: Final = _SuccessProbe()
    litellm.callbacks.append(probe)
    with wire_server(responses_upstream(_TURN)) as wire:
        response: Final = await _router(wire).acompletion(
            model=_GROUP,
            messages=[{"role": "user", "content": "Fill the intake form."}],
            stream=stream,
            stream_options={"include_usage": True} if stream else None,
        )
        text: Final = (
            "".join([delta async for delta in _async_deltas(response)])
            if isinstance(response, CustomStreamWrapper)
            else _message_text(response)
        )
        logged: Final = await asyncio.to_thread(_settled, probe.async_events)
        assert _posted(wire) == (("POST", "/responses"),)
    assert text == _ANSWER, text
    assert logged == (_CHAT_RESPONSE_WITH_USAGE,), (
        f"async_log_success_event must get the chat response the caller got, with a litellm Usage, got {logged}"
    )
