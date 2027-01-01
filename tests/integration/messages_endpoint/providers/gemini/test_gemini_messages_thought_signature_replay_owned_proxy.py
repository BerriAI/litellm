import base64
import json
import re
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
_GROUP: Final = "gemini-tools"
_TIMEOUT: Final = 2 * graceful_stop_seconds() + 120
# Standard base64 with '+' and '/', which an Anthropic tool_use id cannot hold as is
_SIGNATURE: Final = base64.b64encode(bytes(range(256)) * 2).decode()
_PLACEHOLDER: Final = base64.b64encode(b"skip_thought_signature_validator").decode()
_ANTHROPIC_TOOL_USE_ID: Final = re.compile(r"^[a-zA-Z0-9_-]+$")
_STRICT_CLIENT_KEYS: Final = ("type", "id", "name", "input")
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


def _parts(request: Request) -> tuple[dict[str, JsonValue], ...]:
    contents: Final = _JSON_OBJECT.validate_json(request.body)["contents"]
    assert isinstance(contents, list), contents
    return tuple(chain.from_iterable(content.get("parts", ()) for content in contents if isinstance(content, dict)))


# Gemini accepts both spellings of a part field, and LiteLLM sends the snake_case one
def _has(part: dict[str, JsonValue], field: str) -> bool:
    snake: Final = "".join(f"_{letter.lower()}" if letter.isupper() else letter for letter in field)
    return field in part or snake in part


def _answers_a_tool_call(request: Request) -> bool:
    return any(_has(part, "functionResponse") for part in _parts(request))


def _gemini_peer(request: Request) -> Reply:
    answered: Final = _answers_a_tool_call(request)
    part: Final = (
        {"text": "a.txt holds the notes"}
        if answered
        else {"functionCall": {"name": "read_file", "args": {"path": "a.txt"}}, "thoughtSignature": _SIGNATURE}
    )
    candidate: Final = {"content": {"role": "model", "parts": [part]}, "finishReason": "STOP", "index": 0}
    payload: Final = json.dumps({"candidates": [candidate], "usageMetadata": _USAGE, "modelVersion": _BACKEND})
    if "streamGenerateContent" in request.target:
        return Reply(body=f"data: {payload}\r\n\r\n".encode(), content_type="text/event-stream")
    return Reply(body=payload.encode())


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("gemini-messages-thought-signature")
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


def _streamed_blocks(response: httpx.Response) -> list[dict[str, JsonValue]]:
    blocks: Final[list[dict[str, JsonValue]]] = []
    arguments: Final[dict[int, str]] = {}
    for line in response.text.splitlines():
        if not line.startswith("data:") or line.removeprefix("data:").strip() in ("", "[DONE]"):
            continue
        event: Final = _JSON_OBJECT.validate_json(line.removeprefix("data:"))
        delta: Final = event.get("delta")
        if event.get("type") == "content_block_start":
            block = event["content_block"]
            assert isinstance(block, dict), event
            blocks.append(dict(block))
        elif isinstance(delta, dict) and delta.get("type") == "input_json_delta" and blocks:
            arguments[len(blocks) - 1] = arguments.get(len(blocks) - 1, "") + str(delta.get("partial_json") or "")
    for index, raw in arguments.items():
        if raw:
            blocks[index]["input"] = json.loads(raw)
    return blocks


def _first_turn(rig: _Rig, marker: str, *, stream: bool) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    question: Final[dict[str, JsonValue]] = {"role": "user", "content": f"Read a.txt. marker-{marker}"}
    response: Final = rig.owned.gateway.request(
        "POST",
        "/v1/messages",
        {"model": _GROUP, "max_tokens": 64, "tools": _TOOLS, "messages": [question], "stream": stream},
    )
    assert response.status_code == 200, response.text
    blocks: Final = (
        _streamed_blocks(response) if stream else list(_JSON_OBJECT.validate_json(response.content)["content"])
    )
    tool_uses: Final = [block for block in blocks if isinstance(block, dict) and block.get("type") == "tool_use"]
    assert len(tool_uses) == 1, blocks
    return question, tool_uses[0]


def _replayed_signatures(
    rig: _Rig, marker: str, question: dict[str, JsonValue], tool_use: dict[str, JsonValue]
) -> tuple[str, ...]:
    response: Final = rig.owned.gateway.request(
        "POST",
        "/v1/messages",
        {
            "model": _GROUP,
            "max_tokens": 64,
            "tools": _TOOLS,
            "messages": [
                question,
                {"role": "assistant", "content": [tool_use]},
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": tool_use["id"], "content": "notes"}],
                },
            ],
        },
    )
    assert response.status_code == 200, response.text
    replays: Final = tuple(
        request for request in rig.wire.drain() if marker_of(request) == marker and _answers_a_tool_call(request)
    )
    assert tuple(urlsplit(request.target).path for request in replays) == (f"/models/{_BACKEND}:generateContent",)
    return tuple(
        str(part.get("thoughtSignature", part.get("thought_signature")))
        for part in _parts(replays[0])
        if _has(part, "functionCall")
    )


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_a_replay_that_keeps_every_tool_use_field_sends_the_gemini_thought_signature(rig: _Rig, stream: bool) -> None:
    marker: Final = uuid.uuid4().hex
    question, tool_use = _first_turn(rig, marker, stream=stream)
    assert _replayed_signatures(rig, marker, question, tool_use) == (_SIGNATURE,)


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "BUG: on /v1/messages a Gemini thought signature survives only in tool_use.provider_specific_fields, so a "
    "client that replays type/id/name/input sends the skip_thought_signature_validator placeholder "
    "https://github.com/BerriAI/litellm/issues/59657"
    ))
@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
def test_a_replay_of_only_type_id_name_and_input_sends_the_gemini_thought_signature(rig: _Rig, stream: bool) -> None:
    marker: Final = uuid.uuid4().hex
    question, tool_use = _first_turn(rig, marker, stream=stream)
    tool_use_id: Final = tool_use["id"]
    assert isinstance(tool_use_id, str) and _ANTHROPIC_TOOL_USE_ID.match(tool_use_id), tool_use
    strict: Final = {key: tool_use[key] for key in _STRICT_CLIENT_KEYS}
    signatures: Final = _replayed_signatures(rig, marker, question, strict)
    assert _PLACEHOLDER not in signatures, signatures
    assert signatures == (_SIGNATURE,)
