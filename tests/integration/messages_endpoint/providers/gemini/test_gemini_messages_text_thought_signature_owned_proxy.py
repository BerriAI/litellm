import base64
import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Final
from urllib.parse import urlsplit

import httpx
import pytest
from integration._support.client import gateway_from_environment
from integration._support.process import OwnedProxy, graceful_stop_seconds, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from integration.providers._cache_control_marks_support import marker_of, owned_config
from pydantic import JsonValue, TypeAdapter

_BACKEND: Final = "gemini-4-carbon"
_GROUP: Final = "gemini-text-signature"
_TIMEOUT: Final = 2 * graceful_stop_seconds() + 120
_SIGNATURE: Final = base64.b64encode(bytes(range(256)) * 2).decode()
_ANSWER: Final = "Two, three and five."
_THINKING: Final[dict[str, JsonValue]] = {"type": "enabled", "budget_tokens": 1024}
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_TOOLS: Final[list[JsonValue]] = [
    {
        "name": "read_file",
        "description": "Read a file.",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    }
]
_USAGE: Final = {"promptTokenCount": 12, "candidatesTokenCount": 4, "totalTokenCount": 16}


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    wire: Wire


def _contents(request: Request) -> list[dict[str, JsonValue]]:
    contents: Final = _JSON_OBJECT.validate_json(request.body)["contents"]
    assert isinstance(contents, list), contents
    return [content for content in contents if isinstance(content, dict)]


def _parts(request: Request, role: str | None = None) -> tuple[dict[str, JsonValue], ...]:
    return tuple(
        chain.from_iterable(
            content.get("parts", ()) for content in _contents(request) if role is None or content.get("role") == role
        )
    )


# Gemini accepts both spellings of a part field, and LiteLLM sends the snake_case one
def _field(part: dict[str, JsonValue], field: str) -> JsonValue:
    snake: Final = "".join(f"_{letter.lower()}" if letter.isupper() else letter for letter in field)
    return part.get(field, part.get(snake))


def _gemini_peer(request: Request) -> Reply:
    body: Final = _JSON_OBJECT.validate_json(request.body)
    if any(_field(part, "functionResponse") is not None for part in _parts(request)):
        part: dict[str, JsonValue] = {"text": "a.txt holds the notes"}
    elif body.get("tools"):
        part = {"functionCall": {"name": "read_file", "args": {"path": "a.txt"}}, "thoughtSignature": _SIGNATURE}
    else:
        part = {"text": _ANSWER, "thoughtSignature": _SIGNATURE}
    candidate: Final = {"content": {"role": "model", "parts": [part]}, "finishReason": "STOP", "index": 0}
    payload: Final = json.dumps({"candidates": [candidate], "usageMetadata": _USAGE, "modelVersion": _BACKEND})
    if "streamGenerateContent" in request.target:
        return Reply(body=f"data: {payload}\r\n\r\n".encode(), content_type="text/event-stream")
    return Reply(body=payload.encode())


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("gemini-messages-text-thought-signature")
    with gateway_from_environment() as gateway, wire_server(_gemini_peer) as wire:
        config: Final = owned_config(
            directory,
            [
                {
                    "model_name": _GROUP,
                    "litellm_params": {
                        "model": f"gemini/{_BACKEND}",
                        "api_base": wire.url,
                        "api_key": "synthetic-gemini-key",
                    },
                    "model_info": {"id": f"{_GROUP}-{uuid.uuid4().hex}"},
                }
            ],
            litellm_settings={"cache": False},
        )
        with owned_proxy_process(gateway, directory, {}, config=config, client_timeout=120) as owned:
            yield _Rig(owned, wire)


_DELTA_FIELDS: Final = {"text_delta": "text", "thinking_delta": "thinking", "signature_delta": "signature"}


def _streamed_blocks(response: httpx.Response) -> list[dict[str, JsonValue]]:
    blocks: Final[dict[int, dict[str, JsonValue]]] = {}
    arguments: Final[dict[int, str]] = {}
    for line in response.text.splitlines():
        if not line.startswith("data:") or line.removeprefix("data:").strip() in ("", "[DONE]"):
            continue
        event: Final = _JSON_OBJECT.validate_json(line.removeprefix("data:"))
        index = event.get("index")
        delta = event.get("delta")
        if event.get("type") == "content_block_start" and isinstance(index, int):
            block = event["content_block"]
            assert isinstance(block, dict), event
            blocks[index] = dict(block)
        elif event.get("type") == "content_block_delta" and isinstance(index, int) and isinstance(delta, dict):
            kind = str(delta.get("type"))
            if kind == "input_json_delta":
                arguments[index] = arguments.get(index, "") + str(delta.get("partial_json") or "")
            elif kind in _DELTA_FIELDS:
                field = _DELTA_FIELDS[kind]
                previous = "" if field == "signature" else str(blocks[index].get(field) or "")
                blocks[index][field] = previous + str(delta.get(field) or "")
    for index, raw in arguments.items():
        if raw:
            blocks[index]["input"] = json.loads(raw)
    return [blocks[index] for index in sorted(blocks)]


def _ask(rig: _Rig, messages: list[JsonValue], *, stream: bool, tools: bool) -> list[dict[str, JsonValue]]:
    request: Final[dict[str, JsonValue]] = {
        "model": _GROUP,
        "max_tokens": 2048,
        "thinking": _THINKING,
        "messages": messages,
        "stream": stream,
    }
    if tools:
        request["tools"] = _TOOLS
    response: Final = rig.owned.gateway.request("POST", "/v1/messages", request)
    assert response.status_code == 200, response.text
    if stream:
        return _streamed_blocks(response)
    content: Final = _JSON_OBJECT.validate_json(response.content)["content"]
    assert isinstance(content, list), content
    return [block for block in content if isinstance(block, dict)]


def _replay(rig: _Rig, marker: str, messages: list[JsonValue], *, tools: bool) -> Request:
    _ask(rig, messages, stream=False, tools=tools)
    replays: Final = tuple(
        request for request in rig.wire.drain() if marker_of(request) == marker and _parts(request, "model")
    )
    assert tuple(urlsplit(request.target).path for request in replays) == (f"/models/{_BACKEND}:generateContent",)
    return replays[0]


def _signatures(parts: tuple[dict[str, JsonValue], ...]) -> list[JsonValue]:
    return [_field(part, "thoughtSignature") for part in parts]


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_a_gemini_text_reply_is_returned_on_messages(rig: _Rig, stream: bool) -> None:
    question: Final[JsonValue] = {"role": "user", "content": f"Name three primes. marker-{uuid.uuid4().hex}"}
    blocks: Final = _ask(rig, [question], stream=stream, tools=False)
    assert "".join(str(block["text"]) for block in blocks if block.get("type") == "text") == _ANSWER, blocks


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_a_gemini_tool_call_replayed_as_returned_sends_its_thought_signature(rig: _Rig, stream: bool) -> None:
    marker: Final = uuid.uuid4().hex
    question: Final[JsonValue] = {"role": "user", "content": f"Read a.txt. marker-{marker}"}
    blocks: Final = _ask(rig, [question], stream=stream, tools=True)
    tool_uses: Final = [block for block in blocks if block.get("type") == "tool_use"]
    assert len(tool_uses) == 1, blocks
    result: Final[JsonValue] = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": tool_uses[0]["id"], "content": "notes"}],
    }
    replay: Final = _replay(rig, marker, [question, {"role": "assistant", "content": list(blocks)}, result], tools=True)
    calls: Final = tuple(part for part in _parts(replay, "model") if _field(part, "functionCall") is not None)
    assert _signatures(calls) == [_SIGNATURE], calls


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "BUG: on /v1/messages with thinking requested, the thoughtSignature of a Gemini text-only reply is not "
        "returned in any content block, so the replayed text part reaches Gemini unsigned "
        "https://github.com/BerriAI/litellm/issues/59670"
    ),
)
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_a_gemini_text_reply_replayed_as_returned_sends_its_thought_signature(rig: _Rig, stream: bool) -> None:
    marker: Final = uuid.uuid4().hex
    question: Final[JsonValue] = {"role": "user", "content": f"Name three primes. marker-{marker}"}
    blocks: Final = _ask(rig, [question], stream=stream, tools=False)
    follow_up: Final[JsonValue] = {"role": "user", "content": "Two more?"}
    replay: Final = _replay(
        rig, marker, [question, {"role": "assistant", "content": list(blocks)}, follow_up], tools=False
    )
    texts: Final = tuple(part for part in _parts(replay, "model") if _field(part, "text") == _ANSWER)
    assert _signatures(texts) == [_SIGNATURE], texts
