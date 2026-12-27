"""Regression tests for injected cache breakpoints ahead of a client 1h mark.

Covers https://github.com/BerriAI/litellm/issues/56969.
"""

from collections.abc import Mapping, Sequence
from typing import Final

import pytest

from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook
from litellm.types.integrations.anthropic_cache_control_hook import CacheControlMessageInjectionPoint
from litellm.types.llms.openai import AllMessageValues, ChatCompletionCachedContent

ONE_HOUR: Final[ChatCompletionCachedContent] = {"type": "ephemeral", "ttl": "1h"}
SYSTEM_POINT: Final[CacheControlMessageInjectionPoint] = {
    "location": "message",
    "role": "system",
    "index": None,
    "control": None,
}


def _chat(messages: Sequence[AllMessageValues], points: Sequence[Mapping[str, object]]) -> Sequence[AllMessageValues]:
    hook: Final = AnthropicCacheControlHook()
    _, processed, _ = hook.get_chat_completion_prompt(
        model="anthropic/claude-sonnet-4-5",
        messages=list(messages),
        non_default_params={"cache_control_injection_points": list(points)},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )
    return processed


def test_system_role_injection_uses_1h_when_later_client_mark_is_1h() -> None:
    messages: Final[tuple[AllMessageValues, ...]] = (
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [{"type": "text", "text": "hi", "cache_control": ONE_HOUR}],
        },
    )

    processed: Final = _chat(messages, [{"location": "message", "role": "system"}])

    assert processed[0].get("cache_control") == ONE_HOUR
    user_content: Final = processed[1].get("content")
    assert isinstance(user_content, list)
    assert user_content[0]["cache_control"] == ONE_HOUR


def test_index_injection_uses_1h_when_later_client_mark_is_1h() -> None:
    messages: Final[tuple[AllMessageValues, ...]] = (
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d"},
        {
            "role": "user",
            "content": [{"type": "text", "text": "e", "cache_control": ONE_HOUR}],
        },
    )

    processed: Final = _chat(messages, [{"location": "message", "index": -3}])

    assert processed[2].get("cache_control") == ONE_HOUR


def test_explicit_5m_control_upgrades_to_1h_and_preserves_extra_fields() -> None:
    configured_control: Final = {"type": "ephemeral", "ttl": "5m", "scope": "global"}
    messages: Final[tuple[AllMessageValues, ...]] = (
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [{"type": "text", "text": "hi", "cache_control": ONE_HOUR}],
        },
    )

    processed: Final = _chat(
        messages,
        [{"location": "message", "role": "system", "control": configured_control}],
    )

    assert processed[0].get("cache_control") == {"type": "ephemeral", "ttl": "1h", "scope": "global"}
    assert configured_control == {"type": "ephemeral", "ttl": "5m", "scope": "global"}


def test_messages_endpoint_system_injection_uses_1h_when_later_tool_call_mark_is_1h() -> None:
    out_messages, out_system, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
        messages=[
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "search", "arguments": "{}"},
                        "cache_control": ONE_HOUR,
                    }
                ],
            }
        ],
        system="You are a helpful assistant.",
        injection_points=[SYSTEM_POINT],
    )

    assert isinstance(out_system, list)
    assert out_system[0]["cache_control"] == ONE_HOUR
    tool_calls: Final = out_messages[0]["tool_calls"]
    assert isinstance(tool_calls, list)
    assert tool_calls[0]["cache_control"] == ONE_HOUR


def test_messages_endpoint_system_injection_uses_1h_when_later_client_mark_is_1h() -> None:
    out_messages, out_system, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
        messages=[
            {
                "role": "user",
                "content": [{"type": "text", "text": "hi", "cache_control": ONE_HOUR}],
            }
        ],
        system="You are a helpful assistant.",
        injection_points=[SYSTEM_POINT],
    )

    assert isinstance(out_system, list)
    assert out_system[0]["cache_control"] == ONE_HOUR
    content: Final = out_messages[0]["content"]
    assert isinstance(content, list)
    assert content[0]["cache_control"] == ONE_HOUR


def test_messages_endpoint_list_system_injection_uses_1h_when_later_client_mark_is_1h() -> None:
    out_messages, out_system, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
        messages=[
            {
                "role": "user",
                "content": [{"type": "text", "text": "hi", "cache_control": ONE_HOUR}],
            }
        ],
        system=[{"type": "text", "text": "You are a helpful assistant."}],
        injection_points=[SYSTEM_POINT],
    )

    assert isinstance(out_system, list)
    assert out_system[0]["cache_control"] == ONE_HOUR
    content: Final = out_messages[0]["content"]
    assert isinstance(content, list)
    assert content[0]["cache_control"] == ONE_HOUR


@pytest.mark.parametrize("client_mark", [{"type": "ephemeral"}, {"type": "ephemeral", "ttl": "5m"}])
def test_injection_keeps_default_ttl_when_later_client_mark_is_not_1h(
    client_mark: ChatCompletionCachedContent,
) -> None:
    messages: Final[tuple[AllMessageValues, ...]] = (
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [{"type": "text", "text": "hi", "cache_control": client_mark}],
        },
    )

    processed: Final = _chat(messages, [{"location": "message", "role": "system"}])

    assert processed[0].get("cache_control") == {"type": "ephemeral"}


def test_injection_keeps_default_ttl_when_only_earlier_client_mark_is_1h() -> None:
    messages: Final[tuple[AllMessageValues, ...]] = (
        {
            "role": "system",
            "content": [{"type": "text", "text": "sys", "cache_control": ONE_HOUR}],
        },
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
    )

    processed: Final = _chat(messages, [{"location": "message", "role": "assistant"}])

    assert processed[2].get("cache_control") == {"type": "ephemeral"}
    system_content: Final = processed[0].get("content")
    assert isinstance(system_content, list)
    assert system_content[0]["cache_control"] == ONE_HOUR


def test_injection_without_client_marks_keeps_default_ttl() -> None:
    messages: Final[tuple[AllMessageValues, ...]] = (
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "hi"},
    )

    processed: Final = _chat(messages, [{"location": "message", "role": "system"}])

    assert processed[0].get("cache_control") == {"type": "ephemeral"}
