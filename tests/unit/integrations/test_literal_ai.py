from datetime import datetime, timedelta
from typing import Final

import pytest

from litellm.integrations.literal_ai import LiteralAILogger

START: Final = datetime(2026, 9, 1, 12, 0, 0)
ASSISTANT_MESSAGE: Final = {"role": "assistant", "content": "it ships tomorrow"}


@pytest.mark.parametrize(
    ("response", "expected_completion"),
    [
        pytest.param({"choices": [{"message": ASSISTANT_MESSAGE}]}, ASSISTANT_MESSAGE, id="chat-completion"),
        pytest.param({"choices": ["it ships tomorrow"]}, None, id="first-choice-is-text"),
        pytest.param({"choices": []}, None, id="no-choices"),
        pytest.param({"choices": "it ships tomorrow"}, None, id="choices-is-text"),
        pytest.param("it ships tomorrow", None, id="text-response"),
    ],
)
def test_literal_ai_step_carries_the_first_choice_message_only_when_the_response_has_one(
    response: object, expected_completion: object
) -> None:
    logger: Final = LiteralAILogger(literalai_api_key="literal-key")
    kwargs: Final = {
        "model": "gpt-4o",
        "litellm_params": {"metadata": {"step_id": "step-403"}},
        "standard_logging_object": {
            "metadata": {},
            "model_parameters": {"temperature": 0.2},
            "messages": [{"role": "user", "content": "where is my order?"}],
            "response": response,
            "error_str": None,
            "prompt_tokens": 7,
            "completion_tokens": 5,
            "total_tokens": 12,
        },
    }

    step: Final = logger._prepare_log_data(kwargs, None, START, START + timedelta(seconds=2))

    assert step["id"] == "step-403"
    assert step["generation"]["messageCompletion"] == expected_completion
    assert step["generation"]["messages"] == [{"role": "user", "content": "where is my order?"}]
