"""Regression tests for injected cache breakpoints ahead of a client 1h mark.

Covers https://github.com/BerriAI/litellm/issues/56969.
"""

from typing import Final

import pytest

from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook
from litellm.types.llms.openai import AllMessageValues

ONE_HOUR: Final = {"type": "ephemeral", "ttl": "1h"}


def _chat(messages: list[AllMessageValues], points: list[dict[str, object]]) -> list[AllMessageValues]:
    hook: Final = AnthropicCacheControlHook()
    _, processed, _ = hook.get_chat_completion_prompt(
        model="anthropic/claude-sonnet-4-5",
        messages=messages,
        non_default_params={"cache_control_injection_points": points},
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )
    return processed


def test_system_role_injection_uses_1h_when_later_client_mark_is_1h() -> None:
    messages: list[AllMessageValues] = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [{"type": "text", "text": "hi", "cache_control": ONE_HOUR}],
        },
    ]

    processed = _chat(messages, [{"location": "message", "role": "system"}])

    assert processed[0].get("cache_control") == ONE_HOUR
    assert processed[1]["content"][0]["cache_control"] == ONE_HOUR  # type: ignore[index]


def test_index_injection_uses_1h_when_later_client_mark_is_1h() -> None:
    messages: list[AllMessageValues] = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d"},
        {
            "role": "user",
            "content": [{"type": "text", "text": "e", "cache_control": ONE_HOUR}],
        },
    ]

    processed = _chat(messages, [{"location": "message", "index": -3}])

    assert processed[2].get("cache_control") == ONE_HOUR


def test_messages_endpoint_system_injection_uses_1h_when_later_client_mark_is_1h() -> None:
    messages: Final = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "hi", "cache_control": ONE_HOUR}],
        }
    ]

    out_messages, out_system, _ = AnthropicCacheControlHook.apply_to_anthropic_messages_request(
        messages=messages,
        system="You are a helpful assistant.",
        injection_points=[{"location": "message", "role": "system"}],
    )

    assert isinstance(out_system, list)
    assert out_system[0]["cache_control"] == ONE_HOUR
    assert out_messages[0]["content"][0]["cache_control"] == ONE_HOUR


@pytest.mark.parametrize("client_mark", [{"type": "ephemeral"}, {"type": "ephemeral", "ttl": "5m"}])
def test_injection_keeps_default_ttl_when_later_client_mark_is_not_1h(client_mark: dict[str, str]) -> None:
    messages: list[AllMessageValues] = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [{"type": "text", "text": "hi", "cache_control": client_mark}],
        },
    ]

    processed = _chat(messages, [{"location": "message", "role": "system"}])

    assert processed[0].get("cache_control") == {"type": "ephemeral"}


def test_injection_keeps_default_ttl_when_only_earlier_client_mark_is_1h() -> None:
    messages: list[AllMessageValues] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "sys", "cache_control": ONE_HOUR}],
        },
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
    ]

    processed = _chat(messages, [{"location": "message", "role": "assistant"}])

    assert processed[2].get("cache_control") == {"type": "ephemeral"}
    assert processed[0]["content"][0]["cache_control"] == ONE_HOUR  # type: ignore[index]


def test_injection_without_client_marks_keeps_default_ttl() -> None:
    messages: list[AllMessageValues] = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "hi"},
    ]

    processed = _chat(messages, [{"location": "message", "role": "system"}])

    assert processed[0].get("cache_control") == {"type": "ephemeral"}
