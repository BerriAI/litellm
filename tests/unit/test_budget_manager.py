from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.types.llms.openai import AllMessageValues

_MODEL: Final = "gpt-4o"
_TOOL_CALLS: Final = [
    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
]


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Hello"}],
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe the image."},
                    {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png", "detail": "high"}},
                ],
            }
        ],
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": _TOOL_CALLS},
        ],
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "tool_calls": _TOOL_CALLS},
        ],
    ],
    ids=["string-content", "vision-content-list", "tool-call-with-null-content", "tool-call-without-content-key"],
)
def test_projected_cost_adds_the_prompt_cost_of_any_chat_message_shape_to_current_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, messages: list[AllMessageValues]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "user_cost.json").write_text('{"reader": {"current_cost": 0.25}}', encoding="utf-8")
    manager: Final = litellm.BudgetManager(project_name="projection")
    prompt_tokens: Final = litellm.token_counter(model=_MODEL, messages=messages, use_default_image_token_count=True)
    prompt_cost, _ = litellm.cost_per_token(model=_MODEL, prompt_tokens=prompt_tokens, completion_tokens=0)

    projected: Final = manager.projected_cost(model=_MODEL, messages=messages, user="reader")

    assert prompt_cost > 0, f"{_MODEL} must price {prompt_tokens} prompt tokens above zero"
    assert projected == pytest.approx(0.25 + prompt_cost)
