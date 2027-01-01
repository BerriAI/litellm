import asyncio
import json
import uuid
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

import pytest
from integration._support.responses_replay import MODEL
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm import Router
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.types.utils import Choices, ModelResponse, ModelResponseStream

_PRIMARY: Final = "responses-bridge"
_BACKUP: Final = "backup"
_BACKUP_TEXT: Final = "the backup answered"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_OVERFLOW: Final[Mapping[str, JsonValue]] = {
    "message": "Your input exceeds the context window of this model. Please adjust your input and try again.",
    "type": "invalid_request_error",
    "param": "input",
    "code": "context_length_exceeded",
}
_PLAIN: Final[Mapping[str, JsonValue]] = {
    "message": "Invalid value for 'temperature': expected a number between 0 and 2.",
    "type": "invalid_request_error",
    "param": "temperature",
    "code": None,
}


def _rejected(error: Mapping[str, JsonValue]) -> Callable[[Request], Reply]:
    return lambda _request: Reply(status=400, body=json.dumps({"error": error}).encode())


def _response(status: str, error: JsonValue) -> JsonValue:
    return {
        "id": "resp_context_window",
        "object": "response",
        "created_at": 1789788253,
        "status": status,
        "model": MODEL,
        "output": [],
        "error": error,
        "incomplete_details": None,
    }


def _sse(event: Mapping[str, JsonValue]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


def _failed_in_stream(_request: Request) -> Reply:
    events: Final[tuple[Mapping[str, JsonValue], ...]] = (
        {"type": "response.created", "sequence_number": 0, "response": _response("in_progress", None)},
        {
            "type": "response.failed",
            "sequence_number": 1,
            "response": _response("failed", {"code": _OVERFLOW["code"], "message": _OVERFLOW["message"]}),
        },
    )
    return Reply(content_type="text/event-stream", chunks=tuple(_sse(event) for event in events))


def _backup(request: Request) -> Reply:
    chunk: Final[Mapping[str, JsonValue]] = {"id": "chatcmpl-backup", "created": 1, "model": MODEL}
    if _JSON_OBJECT.validate_json(request.body).get("stream") is not True:
        return Reply(
            body=json.dumps(
                {
                    **chunk,
                    "object": "chat.completion",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": _BACKUP_TEXT}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
                }
            ).encode()
        )
    frames: Final[tuple[Mapping[str, JsonValue], ...]] = (
        {
            **chunk,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": _BACKUP_TEXT}}],
        },
        {**chunk, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    )
    return Reply(
        content_type="text/event-stream",
        chunks=(*(f"data: {json.dumps(frame)}\n\n".encode() for frame in frames), b"data: [DONE]\n\n"),
    )


_OVERFLOWS: Final[Mapping[str, tuple[bool, Callable[[Request], Reply]]]] = MappingProxyType(
    {
        "http-400": (False, _rejected(_OVERFLOW)),
        "streamed-http-400": (True, _rejected(_OVERFLOW)),
        "streamed-response-failed": (True, _failed_in_stream),
    }
)


def _router(primary: Wire, backup: Wire) -> Router:
    return Router(
        model_list=[
            {
                "model_name": _PRIMARY,
                "litellm_params": {
                    "model": f"openai/responses/{MODEL}",
                    "api_base": primary.url,
                    "api_key": "synthetic-openai-key",
                },
            },
            {
                "model_name": _BACKUP,
                "litellm_params": {
                    "model": f"openai/{MODEL}",
                    "api_base": backup.url,
                    "api_key": "synthetic-openai-key",
                },
            },
        ],
        context_window_fallbacks=[{_PRIMARY: [_BACKUP]}],
        num_retries=0,
    )


def _delta(chunk: ModelResponseStream) -> str:
    return "".join(choice.delta.content or "" for choice in chunk.choices)


def _content(response: ModelResponse) -> str:
    choice: Final = response.choices[0]
    assert isinstance(choice, Choices), type(choice)
    return choice.message.content or ""


def _sync_answer(router: Router, stream: bool) -> str:
    response: Final = router.completion(
        model=_PRIMARY,
        messages=[{"role": "user", "content": f"Summarize the attached record {uuid.uuid4().hex}"}],
        stream=stream,
    )
    if isinstance(response, CustomStreamWrapper):
        return "".join(_delta(chunk) for chunk in response)
    assert isinstance(response, ModelResponse), type(response)
    return _content(response)


async def _streamed_text(response: CustomStreamWrapper) -> str:
    return "".join([_delta(chunk) async for chunk in response])


async def _acompletion(router: Router, stream: bool) -> str:
    response: Final = await router.acompletion(
        model=_PRIMARY,
        messages=[{"role": "user", "content": f"Summarize the attached record {uuid.uuid4().hex}"}],
        stream=stream,
    )
    if isinstance(response, CustomStreamWrapper):
        return await _streamed_text(response)
    assert isinstance(response, ModelResponse), type(response)
    return _content(response)


def _async_answer(router: Router, stream: bool) -> str:
    return asyncio.run(_acompletion(router, stream))


def _posted(wire: Wire) -> tuple[tuple[str, str], ...]:
    return tuple((request.method, request.target) for request in wire.drain())


@pytest.mark.parametrize("answer", (_sync_answer, _async_answer), ids=("sync", "async"))
@pytest.mark.parametrize("shape", sorted(_OVERFLOWS))
def test_an_openai_responses_overflow_runs_the_context_window_fallback(
    shape: str, answer: Callable[[Router, bool], str]
) -> None:
    stream, respond = _OVERFLOWS[shape]
    with wire_server(respond) as primary, wire_server(_backup) as backup:
        text: Final = answer(_router(primary, backup), stream)
        primary_posts: Final = _posted(primary)
        backup_posts: Final = _posted(backup)
    assert text == _BACKUP_TEXT, f"the context-window fallback must answer a {shape} overflow, got {text!r}"
    assert primary_posts == (("POST", "/responses"),), primary_posts
    assert backup_posts == (("POST", "/chat/completions"),), backup_posts


@pytest.mark.parametrize("stream", (False, True), ids=("http-400", "streamed-http-400"))
def test_a_plain_400_from_the_responses_bridge_skips_the_context_window_fallback(stream: bool) -> None:
    with wire_server(_rejected(_PLAIN)) as primary, wire_server(_backup) as backup:
        with pytest.raises(litellm.BadRequestError) as raised:
            _sync_answer(_router(primary, backup), stream)
        backup_posts: Final = _posted(backup)
    assert not isinstance(raised.value, litellm.ContextWindowExceededError), repr(raised.value)
    assert backup_posts == (), f"a plain 400 must not reach the context-window fallback, got {backup_posts}"
