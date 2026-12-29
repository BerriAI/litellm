"""A JSON integer too large for 64 bits reaches the provider with the digits the caller sent, on chat completions,
completions, responses and messages, instead of being rewritten as a rounded float."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration.compatibility._status_code_audit import (
    CHAT,
    CHAT_FRAMES,
    MESSAGE,
    MESSAGE_FRAMES,
    RESPONSE,
    RESPONSES_FRAMES,
    USER_MESSAGES,
    json_response,
    one_outbound,
    post,
    register,
    sse_response,
    stream_lines,
)
from pydantic import JsonValue

from tests.integration.cost_calculation.cost_tracking_case import StoredResponse

pytestmark: Final = pytest.mark.timeout(180)

_ABOVE_UNSIGNED_64: Final = 12345678901234567890123
_BELOW_SIGNED_64: Final = -9223372036854775809
_UNSIGNED_64_MAX: Final = 18446744073709551615
_ABOVE_FLOAT_EXACT: Final = 9007199254740993
_FLOAT_SPELLED: Final = 1.2345678901234568e22
_BOUNDS: Final[dict[str, JsonValue]] = {
    "type": "integer",
    "maximum": _ABOVE_UNSIGNED_64,
    "minimum": _BELOW_SIGNED_64,
    "enum": [_UNSIGNED_64_MAX, _ABOVE_FLOAT_EXACT],
    "default": _FLOAT_SPELLED,
}
_SCHEMA: Final[dict[str, JsonValue]] = {"type": "object", "properties": {"count": _BOUNDS}}
_PROMPT: Final = "Reply with the single word: ok"
_TEXT_COMPLETION: Final[dict[str, JsonValue]] = {
    "id": "cmpl-$UNIQUE_ID",
    "object": "text_completion",
    "created": 1,
    "model": "Qwen/Qwen3-0.6B",
    "choices": [{"index": 0, "text": "scripted", "finish_reason": "stop", "logprobs": None}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_TEXT_COMPLETION_FRAMES: Final = (
    'data: {"id":"cmpl-$UNIQUE_ID","object":"text_completion","created":1,"model":"Qwen/Qwen3-0.6B",'
    '"choices":[{"index":0,"text":"scripted","finish_reason":"stop","logprobs":null}]}',
    "data: [DONE]",
)
_CHAT_TOOLS: Final[list[JsonValue]] = [{"type": "function", "function": {"name": "set_count", "parameters": _SCHEMA}}]


def _values_under(value: JsonValue, key: str) -> Iterator[JsonValue]:
    if isinstance(value, dict):
        if key in value:
            yield value[key]
        for child in value.values():
            yield from _values_under(child, key)
    elif isinstance(value, list):
        for item in value:
            yield from _values_under(item, key)


def _typed(value: JsonValue) -> JsonValue:
    """Tags every number with its type, so an integer never compares equal to the float spelling of the same value."""
    if isinstance(value, list):
        return [_typed(item) for item in value]
    if isinstance(value, dict):
        return {name: _typed(item) for name, item in value.items()}
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{type(value).__name__}:{value!r}"
    return value


@pytest.mark.parametrize("stream", (False, True), ids=("unary", "stream"))
@pytest.mark.parametrize(
    ("provider_model", "path", "request_body", "unary", "frames"),
    (
        pytest.param(
            "hosted_vllm/Qwen/Qwen3-0.6B",
            "/v1/chat/completions",
            {"messages": USER_MESSAGES, "tools": _CHAT_TOOLS},
            CHAT,
            CHAT_FRAMES,
            id="vllm-chat",
        ),
        pytest.param(
            "hosted_vllm/Qwen/Qwen3-0.6B",
            "/v1/completions",
            {"prompt": _PROMPT, "max_tokens": 16, "tools": _CHAT_TOOLS},
            _TEXT_COMPLETION,
            _TEXT_COMPLETION_FRAMES,
            id="vllm-completions",
        ),
        pytest.param(
            "hosted_vllm/Qwen/Qwen3-0.6B",
            "/v1/responses",
            {"input": _PROMPT, "tools": [{"type": "function", "name": "set_count", "parameters": _SCHEMA}]},
            RESPONSE,
            RESPONSES_FRAMES,
            id="vllm-responses",
        ),
        pytest.param(
            "hosted_vllm/Qwen/Qwen3-0.6B",
            "/v1/messages",
            {"messages": USER_MESSAGES, "max_tokens": 16, "tools": [{"name": "set_count", "input_schema": _SCHEMA}]},
            CHAT,
            CHAT_FRAMES,
            id="vllm-messages",
        ),
        pytest.param(
            "openai/gpt-4o-mini",
            "/v1/chat/completions",
            {"messages": USER_MESSAGES, "tools": _CHAT_TOOLS},
            CHAT,
            CHAT_FRAMES,
            id="openai-chat",
        ),
        pytest.param(
            "openai/gpt-4o-mini",
            "/v1/responses",
            {"input": _PROMPT, "tools": [{"type": "function", "name": "set_count", "parameters": _SCHEMA}]},
            RESPONSE,
            RESPONSES_FRAMES,
            id="openai-responses",
        ),
        pytest.param(
            "anthropic/claude-haiku-4-5",
            "/v1/messages",
            {"messages": USER_MESSAGES, "max_tokens": 16, "tools": [{"name": "set_count", "input_schema": _SCHEMA}]},
            MESSAGE,
            MESSAGE_FRAMES,
            id="anthropic-messages",
        ),
    ),
)
def test_integer_beyond_64_bits_reaches_the_provider_with_the_callers_digits(
    gateway: Gateway,
    scenario: Scenario,
    provider_model: str,
    path: str,
    request_body: dict[str, JsonValue],
    unary: dict[str, JsonValue],
    frames: tuple[str, ...],
    stream: bool,
) -> None:
    scripted: Final[StoredResponse] = sse_response(frames) if stream else json_response(unary)
    identity, handle = register(scenario, "large-integer", scripted)
    model: Final = scenario.model(model=provider_model, api_base=handle.api_base(), api_key=identity)
    body: Final[dict[str, JsonValue]] = {"model": model, **request_body, "stream": stream}

    if stream:
        status, lines = stream_lines(gateway, path, body)
        assert status == 200, lines
    else:
        response: Final = post(gateway, path, body)
        assert response.status_code == 200, response.text

    outbound: Final = one_outbound(gateway, identity)
    assert [_typed(bounds) for bounds in _values_under(outbound, "count")] == [_typed(_BOUNDS)], outbound


def test_integer_beyond_64_bits_survives_a_key_model_alias_rewriting_the_body(
    gateway: Gateway, scenario: Scenario
) -> None:
    identity, handle = register(scenario, "large-integer-alias", json_response(CHAT))
    model: Final = scenario.model(model="hosted_vllm/Qwen/Qwen3-0.6B", api_base=handle.api_base(), api_key=identity)
    alias: Final = f"alias-{identity}"
    key: Final = scenario.key(router_settings={"model_group_alias": {alias: model}})

    response: Final = post(
        gateway, "/v1/chat/completions", {"model": alias, "messages": USER_MESSAGES, "tools": _CHAT_TOOLS}, key=key
    )

    assert response.status_code == 200, response.text
    outbound: Final = one_outbound(gateway, identity)
    assert [_typed(bounds) for bounds in _values_under(outbound, "count")] == [_typed(_BOUNDS)], outbound
