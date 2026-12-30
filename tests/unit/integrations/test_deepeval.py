import json
import os
import unittest
from litellm._uuid import uuid
from datetime import datetime, timezone
from typing import Final
from unittest.mock import MagicMock, patch

import pytest

import litellm
from litellm.integrations.deepeval.api import Endpoints, HttpMethods
from litellm.integrations.deepeval.deepeval import DeepEvalLogger, _usage_and_completion
from litellm.integrations.deepeval.types import SpanApiType, TraceSpanApiStatus
from litellm.constants import INTERNAL_CALL_ORIGIN_METADATA_KEY
from litellm.litellm_core_utils.internal_call_metadata import BACKGROUND_RESPONSE_COST_REQUEST_ID_SUFFIX
from litellm.types.utils import BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN


class TestDeepEvalLogger(unittest.TestCase):
    @patch.dict(os.environ, {"CONFIDENT_API_KEY": "test-api-key"})
    def setUp(self):
        # Mock the Api class before initializing DeepEvalLogger
        self.api_patcher = patch("litellm.integrations.deepeval.deepeval.Api")
        self.mock_api_class = self.api_patcher.start()
        self.mock_api_instance = MagicMock()
        self.mock_api_class.return_value = self.mock_api_instance

        self.logger = DeepEvalLogger()
        self.start_time = datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        self.end_time = datetime(2023, 1, 1, 12, 0, 1, tzinfo=timezone.utc)
        self.mock_response_obj = {"id": "resp_123"}
        self.trace_id = str(uuid.uuid4())
        self.span_id = str(uuid.uuid4())
        self.model = "gpt-3.5-turbo"
        self.input_str = "Hello, world!"

    def tearDown(self):
        self.api_patcher.stop()

    def _common_assertions(
        self, expected_status: TraceSpanApiStatus, expected_output: str
    ):
        self.mock_api_instance.send_request.assert_called_once()
        call_args = self.mock_api_instance.send_request.call_args

        self.assertEqual(call_args.kwargs["method"], HttpMethods.POST)
        self.assertEqual(call_args.kwargs["endpoint"], Endpoints.TRACING_ENDPOINT)

        body = call_args.kwargs["body"]

        self.assertIsInstance(body, dict)
        self.assertEqual(body["uuid"], self.trace_id)
        self.assertIn("startTime", body)
        self.assertIn("endTime", body)

        self.assertIsInstance(body["llmSpans"], list)
        self.assertEqual(len(body["llmSpans"]), 1)

        llm_span = body["llmSpans"][0]
        self.assertEqual(llm_span["uuid"], self.span_id)

        expected_name = (
            "litellm_success_callback"
            if expected_status == TraceSpanApiStatus.SUCCESS
            else "litellm_failure_callback"
        )
        self.assertEqual(llm_span["name"], expected_name)

        self.assertEqual(llm_span["status"], expected_status.value)
        self.assertEqual(llm_span["type"], SpanApiType.LLM.value)
        self.assertEqual(llm_span["traceUuid"], self.trace_id)
        self.assertIn("startTime", llm_span)
        self.assertIn("endTime", llm_span)
        self.assertEqual(llm_span["input"], self.input_str)
        self.assertEqual(llm_span["output"], expected_output)
        self.assertEqual(llm_span["model"], self.model)

        return llm_span

    def test_log_success_event(self):
        kwargs = {
            "input": self.input_str,
            "standard_logging_object": {
                "id": self.span_id,
                "trace_id": self.trace_id,
                "model": self.model,
                "response": {
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20},
                    "choices": [{"message": {"content": "This is a success."}}],
                },
            },
        }

        self.logger.log_success_event(
            kwargs, self.mock_response_obj, self.start_time, self.end_time
        )

        llm_span = self._common_assertions(
            TraceSpanApiStatus.SUCCESS, "This is a success."
        )
        self.assertEqual(llm_span["inputTokenCount"], 10)
        self.assertEqual(llm_span["outputTokenCount"], 20)

    def test_background_cost_span_keeps_its_own_uuid_beside_its_create(self) -> None:
        standard_logging_object: Final = {
            "id": "resp_YWJjZA",
            "trace_id": self.trace_id,
            "model": self.model,
            "response": {"usage": {}, "choices": [{"message": {"content": "OK"}}]},
        }
        create_kwargs: Final = {
            "input": self.input_str,
            "call_type": "aresponses",
            "litellm_params": {"metadata": {}},
            "standard_logging_object": standard_logging_object,
        }
        cost_kwargs: Final = {
            "input": self.input_str,
            "call_type": "aget_responses",
            "litellm_params": {
                "metadata": {INTERNAL_CALL_ORIGIN_METADATA_KEY: BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN}
            },
            "standard_logging_object": standard_logging_object,
        }

        for kwargs in (create_kwargs, cost_kwargs):
            self.logger.log_success_event(kwargs, self.mock_response_obj, self.start_time, self.end_time)

        span_uuids: Final = [
            call.kwargs["body"]["llmSpans"][0]["uuid"]
            for call in self.mock_api_instance.send_request.call_args_list
        ]
        self.assertEqual(span_uuids, ["resp_YWJjZA", f"resp_YWJjZA{BACKGROUND_RESPONSE_COST_REQUEST_ID_SUFFIX}"])

    def test_log_failure_event(self):
        error_message = "This is an error."
        kwargs = {
            "input": self.input_str,
            "standard_logging_object": {
                "id": self.span_id,
                "trace_id": self.trace_id,
                "model": self.model,
                "error_string": error_message,
                "response": {},
            },
        }

        self.logger.log_failure_event(
            kwargs, self.mock_response_obj, self.start_time, self.end_time
        )

        llm_span = self._common_assertions(TraceSpanApiStatus.ERRORED, error_message)
        self.assertIsNone(llm_span.get("inputTokenCount"))
        self.assertIsNone(llm_span.get("outputTokenCount"))


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ({"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 1}}, ({"prompt_tokens": 1}, "hi")),
        ({"choices": [{"message": {}}]}, ({}, "NO_OUTPUT")),
        ({"data": [{"embedding": [0.1]}], "usage": {"prompt_tokens": 2}}, ({"prompt_tokens": 2}, "NO_OUTPUT")),
        ({"id": "file-1"}, ({}, "NO_OUTPUT")),
        ({"id": "resp_1", "usage": {"prompt_tokens": 4}}, ({"prompt_tokens": 4}, "NO_OUTPUT")),
        ("redacted-by-litellm", ({}, "NO_OUTPUT")),
        (None, ({}, "NO_OUTPUT")),
    ],
)
def test_usage_and_completion_come_from_the_logged_response_arm(
    response: object, expected: tuple[object, object]
) -> None:
    assert _usage_and_completion(response) == expected


_TEXT_PART: Final = {"type": "text", "text": "What is in this picture?"}
_IMAGE_PART: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="}}
_CALL_TIME: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("strip_files", "logged_content"),
    [(True, [_TEXT_PART]), (False, [_TEXT_PART, _IMAGE_PART])],
)
def test_deepeval_span_input_drops_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip_files: bool, logged_content: list[dict[str, object]]
) -> None:
    monkeypatch.setenv("CONFIDENT_API_KEY", "test-api-key")
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip_files)
    kwargs: Final = {
        "input": [{"role": "user", "content": [_TEXT_PART, _IMAGE_PART]}],
        "standard_logging_object": {"id": "span-1", "trace_id": "trace-1", "model": "gpt-4o", "response": {}},
    }

    body: Final = DeepEvalLogger()._prepare_trace_api(kwargs, None, _CALL_TIME, _CALL_TIME, is_success=True)

    assert body["llmSpans"][0]["input"] == [{"role": "user", "content": logged_content}]


@pytest.mark.parametrize("strip_files", [True, False])
def test_deepeval_span_input_is_the_stripped_messages_when_the_call_input_is_the_provider_body_as_text(
    monkeypatch: pytest.MonkeyPatch, strip_files: bool
) -> None:
    monkeypatch.setenv("CONFIDENT_API_KEY", "test-api-key")
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip_files)
    messages: Final = [{"role": "user", "content": [_TEXT_PART, _IMAGE_PART]}]
    provider_input: Final = [{"role": "user", "content": json.dumps({"messages": messages})}]
    kwargs: Final = {
        "input": provider_input,
        "messages": messages,
        "standard_logging_object": {"id": "span-1", "trace_id": "trace-1", "model": "claude", "response": {}},
    }

    body: Final = DeepEvalLogger()._prepare_trace_api(kwargs, None, _CALL_TIME, _CALL_TIME, is_success=True)

    assert body["llmSpans"][0]["input"] == (
        [{"role": "user", "content": [_TEXT_PART]}] if strip_files else provider_input
    )
