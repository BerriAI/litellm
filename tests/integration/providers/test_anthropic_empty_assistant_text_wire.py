from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import pytest
from integration._support.client import Gateway, object_value
from integration._support.wire import Wire, wire_server
from integration.providers._cache_control_marks_support import (
    ANTHROPIC_MODEL,
    ASK,
    PROVIDER_KEY,
    TOOL,
    anthropic_peer,
    call_id,
    final_text,
    new_marker,
    tool_call,
)
from pydantic import JsonValue, TypeAdapter

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_CITY: Final = "London"
_TEXT: Final = "Let me look up the weather."
_EMPTY_TEXT: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {
        "empty-string": "",
        "whitespace": " \n",
        "empty-text-block": [{"type": "text", "text": ""}],
    }
)


@dataclass(frozen=True, slots=True)
class _Rig:
    gateway: Gateway
    provider: Wire
    model: str


@pytest.fixture(scope="module")
def rig(session_gateway: Gateway) -> Iterator[_Rig]:
    with wire_server(anthropic_peer) as provider, session_gateway.scenario() as scenario:
        model: Final = scenario.model(model=f"anthropic/{ANTHROPIC_MODEL}", api_base=provider.url, api_key=PROVIDER_KEY)
        yield _Rig(session_gateway, provider, model)


def _block_label(block: JsonValue) -> str:
    part: Final = object_value(block)
    return f"text:{part['text']}" if part.get("type") == "text" else f"{part.get('type')}:{part.get('id')}"


def _assistant_blocks_sent(rig: _Rig, assistant_content: JsonValue) -> tuple[str, ...]:
    marker: Final = new_marker()
    body: Final[Mapping[str, JsonValue]] = {
        "model": rig.model,
        "max_tokens": 64,
        "tools": [TOOL],
        "messages": [
            {"role": "user", "content": ASK},
            {"role": "assistant", "content": assistant_content, "tool_calls": [tool_call(_CITY)]},
            {"role": "tool", "tool_call_id": call_id(_CITY), "content": "sunny."},
            {"role": "user", "content": final_text(marker)},
        ],
    }
    response: Final = rig.gateway.request("POST", "/v1/chat/completions", body)
    assert response.status_code == 200, response.text
    needle: Final = marker.encode()
    requests: Final = [request for request in rig.provider.drain() if needle in request.body]
    assert len(requests) == 1, requests
    messages: Final = _JSON_OBJECT.validate_json(requests[0].body)["messages"]
    assert isinstance(messages, list), messages
    assistant: Final = object_value(messages[1])
    assert assistant["role"] == "assistant", messages
    content: Final = assistant["content"]
    assert isinstance(content, list), assistant
    return tuple(_block_label(block) for block in content)


@pytest.mark.parametrize("kind", tuple(_EMPTY_TEXT))
def test_chat_tool_call_turn_with_empty_text_reaches_anthropic_as_tool_use_only(rig: _Rig, kind: str) -> None:
    sent: Final = _assistant_blocks_sent(rig, _EMPTY_TEXT[kind])
    assert sent == (f"tool_use:{call_id(_CITY)}",), (
        f"{kind} assistant text with a tool call reached Anthropic as {sent}"
    )


def test_chat_tool_call_turn_keeps_its_text(rig: _Rig) -> None:
    sent: Final = _assistant_blocks_sent(rig, _TEXT)
    assert sent == (f"text:{_TEXT}", f"tool_use:{call_id(_CITY)}"), (
        f"assistant text with a tool call reached Anthropic as {sent}"
    )
