import json
from datetime import datetime, timedelta
from typing import Final

import httpx
import pytest
import respx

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


def _logged_call(model_parameters: dict[str, object], step_id: str) -> dict[str, object]:
    return {
        "model": "gpt-4o",
        "litellm_params": {"metadata": {"step_id": step_id}},
        "standard_logging_object": {
            "metadata": {},
            "model_parameters": model_parameters,
            "messages": [{"role": "user", "content": "where is my order?"}],
            "response": "it ships tomorrow",
            "error_str": None,
            "prompt_tokens": 7,
            "completion_tokens": 5,
            "total_tokens": 12,
        },
    }


def test_literal_ai_reports_tools_without_removing_them_for_the_next_logger() -> None:
    tools: Final = [{"type": "function", "function": {"name": "track_order"}}]
    kwargs: Final = _logged_call({"temperature": 0.2, "tools": tools}, step_id="step-1")

    step: Final = LiteralAILogger(literalai_api_key="literal-key")._prepare_log_data(kwargs, None, START, START)

    assert step["generation"]["tools"] == tools
    assert step["generation"]["settings"] == {"temperature": 0.2}
    assert kwargs["standard_logging_object"]["model_parameters"] == {"temperature": 0.2, "tools": tools}


def test_literal_ai_sync_logging_uploads_each_step_once(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("LITERAL_BATCH_SIZE", "2")
    monkeypatch.delenv("LITERAL_API_URL", raising=False)
    route: Final = respx_mock.post("https://literal.example/api/graphql").mock(return_value=httpx.Response(200, json={}))
    logger: Final = LiteralAILogger(literalai_api_key="literal-key", literalai_api_url="https://literal.example")

    for step_id in ("a", "b", "c", "d"):
        logger.log_success_event(_logged_call({}, step_id), None, START, START)

    uploads: Final = [json.loads(call.request.content)["variables"] for call in route.calls]
    assert [(upload["id_0"], upload["id_1"]) for upload in uploads] == [("a", "b"), ("c", "d")]
    assert not any("id_2" in upload for upload in uploads)
    assert logger.log_queue == []
