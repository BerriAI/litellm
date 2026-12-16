from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.types.llms.openai import AllMessageValues

_MODEL: Final = "gpt-6.3-astra"


@pytest.mark.parametrize(
    "assistant_message",
    [
        {"role": "assistant", "content": None},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{}"}},
            ],
        },
    ],
    ids=["null-content", "tool-call-without-content"],
)
def test_projected_cost_counts_structured_messages_without_fetching_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assistant_message: AllMessageValues
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "user_cost.json").write_text('{"reader":{"current_cost":0.25}}', encoding="utf-8")
    manager: Final = litellm.BudgetManager(project_name="projection")
    messages: Final[Sequence[AllMessageValues]] = (
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe the image."},
                {"type": "image_url", "image_url": {"url": "https://example.invalid/image.png", "detail": "high"}},
            ],
        },
        assistant_message,
    )
    tokens: Final = litellm.token_counter(model=_MODEL, messages=messages, use_default_image_token_count=True)
    input_cost, _ = litellm.cost_per_token(model=_MODEL, prompt_tokens=tokens, completion_tokens=0)

    assert manager.projected_cost(model=_MODEL, messages=messages, user="reader") == pytest.approx(0.25 + input_cost)


def test_projected_cost_preserves_the_text_only_estimate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    manager: Final = litellm.BudgetManager(project_name="projection")
    manager.create_budget(total_budget=1, user="reader")
    messages: Final[Sequence[AllMessageValues]] = (
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Hello"},
    )
    tokens: Final = litellm.token_counter(model=_MODEL, text="Answer briefly.Hello")
    input_cost, _ = litellm.cost_per_token(model=_MODEL, prompt_tokens=tokens, completion_tokens=0)

    assert manager.projected_cost(model=_MODEL, messages=messages, user="reader") == pytest.approx(input_cost)
