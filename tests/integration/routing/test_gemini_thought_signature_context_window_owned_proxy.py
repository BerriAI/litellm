import base64
import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Final

import pytest
from integration._support.client import gateway_from_environment
from integration._support.process import OwnedProxy, graceful_stop_seconds, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from integration.providers._cache_control_marks_support import marker_of, owned_config
from pydantic import JsonValue

_MODEL: Final = "gemini/gemini-4-hydrogen"
_TARGET: Final = "/models/gemini-4-hydrogen:generateContent"
_WINDOW: Final = 4000
_TURNS: Final = 3
_SIGNATURE: Final = base64.b64encode(bytes(range(256)) * 40).decode()
_BUG: Final = (
    "BUG: a Gemini thought signature on tool_call_id is counted as prompt text by the context window pre-call check "
    "https://github.com/BerriAI/litellm/issues/55522"
)
_REPLY: Final = json.dumps(
    {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "done"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 1, "totalTokenCount": 41},
    }
).encode()
_TOOLS: Final[list[JsonValue]] = [
    {
        "type": "function",
        "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
    }
]


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    wire: Wire


def _gemini_peer(request: Request) -> Reply:
    return Reply(body=_REPLY)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("gemini-thought-signature-window")
    with gateway_from_environment() as gateway, wire_server(_gemini_peer) as wire:
        config: Final = owned_config(
            directory,
            [
                {
                    "model_name": "small-window",
                    "litellm_params": {"model": _MODEL, "api_base": wire.url, "api_key": "synthetic-gemini-key"},
                    "model_info": {"id": f"small-window-{uuid.uuid4().hex}", "max_input_tokens": _WINDOW},
                }
            ],
            litellm_settings={"cache": False},
            router_settings={"enable_pre_call_checks": True},
        )
        with owned_proxy_process(gateway, directory, {}, config=config, client_timeout=120) as owned:
            yield _Rig(owned, wire)


def _call_id(turn: int, *, signed: bool) -> str:
    return f"call_{turn}__thought__{_SIGNATURE}" if signed else f"call_{turn}"


def _chat_turn(turn: int, *, signed: bool) -> tuple[dict[str, JsonValue], ...]:
    return (
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": _call_id(turn, signed=signed),
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": _call_id(turn, signed=signed), "content": "file body"},
    )


def _responses_turn(turn: int, *, signed: bool) -> tuple[dict[str, JsonValue], ...]:
    return (
        {
            "type": "function_call",
            "call_id": _call_id(turn, signed=signed),
            "name": "read_file",
            "arguments": '{"path": "a.txt"}',
        },
        {"type": "function_call_output", "call_id": _call_id(turn, signed=signed), "output": "file body"},
    )


def _chat_body(marker: str, *, signed: bool) -> dict[str, JsonValue]:
    turns: Final = tuple(chain.from_iterable(_chat_turn(turn, signed=signed) for turn in range(_TURNS)))
    return {
        "model": "small-window",
        "max_tokens": 16,
        "tools": _TOOLS,
        "messages": [{"role": "user", "content": f"Summarise the files. marker-{marker}"}, *turns],
    }


def _responses_body(marker: str, *, signed: bool) -> dict[str, JsonValue]:
    turns: Final = tuple(chain.from_iterable(_responses_turn(turn, signed=signed) for turn in range(_TURNS)))
    return {
        "model": "small-window",
        "max_output_tokens": 16,
        "tools": [{"type": "function", "name": "read_file", "parameters": {"type": "object", "properties": {}}}],
        "input": [{"role": "user", "content": f"Summarise the files. marker-{marker}"}, *turns],
    }


def _send(rig: _Rig, surface: str, *, signed: bool) -> tuple[int, str, tuple[Request, ...]]:
    marker: Final = uuid.uuid4().hex
    path, body = (
        ("/v1/responses", _responses_body(marker, signed=signed))
        if surface == "responses"
        else ("/v1/chat/completions", _chat_body(marker, signed=signed))
    )
    response: Final = rig.owned.gateway.request("POST", path, body)
    reached: Final = tuple(request for request in rig.wire.drain() if marker_of(request) == marker)
    return response.status_code, response.text, reached


def _sent_signatures(request: Request) -> tuple[str, ...]:
    contents: Final = json.loads(request.body)["contents"]
    parts: Final = tuple(chain.from_iterable(content.get("parts", ()) for content in contents))
    return tuple(part["thoughtSignature"] for part in parts if "thoughtSignature" in part)


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
@pytest.mark.parametrize("surface", ["chat", "responses"])
def test_an_unsigned_tool_conversation_within_the_window_reaches_gemini(rig: _Rig, surface: str) -> None:
    status, text, reached = _send(rig, surface, signed=False)
    assert status == 200, text
    assert tuple(request.target for request in reached) == (_TARGET,)


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
def test_a_prompt_over_the_window_is_rejected_before_gemini(rig: _Rig) -> None:
    marker: Final = uuid.uuid4().hex
    response: Final = rig.owned.gateway.request(
        "POST",
        "/v1/chat/completions",
        {"model": "small-window", "messages": [{"role": "user", "content": f"{'word ' * (2 * _WINDOW)} {marker}"}]},
    )
    assert response.status_code == 400, response.text
    assert "ContextWindowExceededError" in response.text, response.text
    assert not tuple(request for request in rig.wire.drain() if marker in request.body.decode())


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason=_BUG)
@pytest.mark.parametrize("surface", ["chat", "responses"])
def test_thought_signatures_on_tool_call_ids_do_not_count_toward_the_window(rig: _Rig, surface: str) -> None:
    control_status, control_text, _ = _send(rig, surface, signed=False)
    if control_status != 200:
        pytest.fail(f"the unsigned control conversation failed: {control_status} {control_text}")
    status, text, reached = _send(rig, surface, signed=True)
    assert status == 200, text
    assert tuple(_sent_signatures(request) for request in reached) == ((_SIGNATURE,) * _TURNS,)
