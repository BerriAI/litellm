from typing import Final

import pytest

from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook
from litellm.types.llms.openai import AllMessageValues

DEVELOPER_TURNS: Final = 3_000
SYSTEM_POINT: Final = {"cache_control_injection_points": [{"location": "message", "role": "system"}]}


def _processed(messages: list[AllMessageValues]) -> list[AllMessageValues]:
    _, processed, _ = AnthropicCacheControlHook().get_chat_completion_prompt(
        model="anthropic/claude-haiku-5-5",
        messages=messages,
        non_default_params=dict(SYSTEM_POINT),
        prompt_id=None,
        prompt_variables=None,
        dynamic_callback_params={},
    )
    return processed


def _one_hour_question_after_developer_rules() -> list[AllMessageValues]:
    return [
        *({"role": "developer", "content": f"Rule {turn}."} for turn in range(DEVELOPER_TURNS)),
        {
            "role": "user",
            "content": [{"type": "text", "text": "Which rule?", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        },
    ]


def _empty_developer_messages(prompt: AllMessageValues) -> list[AllMessageValues]:
    return [
        *({"role": "developer", "content": []} for _ in range(DEVELOPER_TURNS)),
        prompt,
        {"role": "user", "content": "Which rule?"},
    ]


@pytest.mark.benchmark
def test_system_injection_point_when_a_one_hour_question_refuses_every_developer_mark() -> None:
    assert _processed(_one_hour_question_after_developer_rules()) == _one_hour_question_after_developer_rules()


@pytest.mark.benchmark
def test_system_injection_point_past_developer_messages_with_nothing_to_mark() -> None:
    assert _processed(
        _empty_developer_messages({"role": "developer", "content": "Answer briefly."})
    ) == _empty_developer_messages(
        {"role": "developer", "content": "Answer briefly.", "cache_control": {"type": "ephemeral"}}
    )
