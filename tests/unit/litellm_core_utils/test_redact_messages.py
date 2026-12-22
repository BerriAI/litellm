"""
Tests for litellm.litellm_core_utils.redact_messages.should_redact_message_logging

Covers the proxy flow where headers arrive in litellm_params["metadata"]["headers"]
but litellm_params["litellm_metadata"] is None.
"""

import asyncio
import copy
import importlib
import json
import os
import threading
from collections.abc import AsyncIterator, Mapping
from datetime import datetime
from functools import reduce
from types import MappingProxyType, SimpleNamespace
from typing import Final, Optional, Union
from unittest.mock import patch

import httpx
import pytest
import pytest_asyncio
from fastapi.encoders import jsonable_encoder
from pydantic import JsonValue

import litellm
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import LOGGING_WORKER_MAX_TIME_PER_COROUTINE, REDACTED_BY_LITELLM
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.shadow_eval_logger import GuardrailRequestSnapshot, ShadowEvalLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.redact_messages import (
    _redact_responses_api_output,
    perform_redaction,
    redacted_model_call_details_for_custom_logger,
    redacted_standard_logging_payload,
    should_redact_message_logging,
)
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.responses.main import mock_responses_api_response
from litellm.responses.utils import responses_api_response_keeping_valid_fields
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import ResponseCompletedEvent
from litellm.types.router import BaselineRouteStamp
from litellm.types.utils import (
    ModelResponse,
    ModelResponseStream,
    ResponsesAPIResponse,
    StandardLoggingPayload,
    TextCompletionResponse,
)
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

SECRET: Final = "private-redaction-canary"
SIGNATURE: Final = "opaque-thought-signature"
_CALL_TIME: Final = datetime(2026, 1, 1)


def _provider_fields() -> dict[str, object]:
    return {
        "reasoning_content": SECRET,
        "thinking_blocks": [{"type": "thinking", "thinking": SECRET}],
        "reasoningContentBlocks": [{"reasoningText": {"text": SECRET}}],
        "citations": [{"cited_text": SECRET}],
        "thought_signatures": [SIGNATURE],
    }


def _request_params(metadata: dict[str, object]) -> dict[str, object]:
    return {
        "metadata": metadata,
        "proxy_server_request": {
            "url": "http://localhost/v1/chat/completions",
            "body": {
                "model": "redaction-model",
                "system": "kept-system",
                "messages": [{"role": "user", "content": SECRET}],
                "metadata": metadata,
            },
        },
    }


@pytest.mark.parametrize("shape", ["object", "dict_message", "dict_delta"])
def test_redaction_reuses_message_rules_for_request_body_and_provider_fields(shape: str) -> None:
    response: Final = ModelResponse(
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": SECRET, "provider_specific_fields": _provider_fields()},
            }
        ]
    )
    result: Final = (
        response
        if shape == "object"
        else {"choices": [{"index": 0, "delta": {"content": SECRET, "provider_specific_fields": _provider_fields()}}]}
        if shape == "dict_delta"
        else response.model_dump()
    )
    original_result: Final = copy.deepcopy(result)
    params: Final = _request_params({"session_id": "session"})
    original_params: Final = copy.deepcopy(params)
    details: Final[dict[str, object]] = {"litellm_params": params}

    redacted: Final = perform_redaction(details, result)

    assert SECRET not in str(redacted) and SECRET not in str(details), (redacted, details)
    assert SIGNATURE in str(redacted)
    body: Final = details["litellm_params"]["proxy_server_request"]["body"]
    assert body["messages"] == [{"role": "user", "content": "redacted-by-litellm"}]
    assert body["system"] == "kept-system" and body["model"] == "redaction-model"
    assert body["metadata"] is params["metadata"]
    assert result == original_result and params == original_params


def test_redaction_redacts_reasoning_copied_into_hidden_params_in_place() -> None:
    hidden_params: Final = {"model_id": "deployment", "provider_specific_fields": _provider_fields()}
    original_hidden_params: Final = copy.deepcopy(hidden_params)
    metadata: Final[dict[str, object]] = {"session_id": "session", "hidden_params": hidden_params}
    params: Final = _request_params(metadata)
    details: Final[dict[str, object]] = {"litellm_params": params}

    perform_redaction(details, None)

    assert details["litellm_params"]["metadata"] is metadata
    assert SECRET not in str(details), details
    assert metadata["hidden_params"]["model_id"] == "deployment"
    assert metadata["hidden_params"]["provider_specific_fields"]["thought_signatures"] == [SIGNATURE]
    assert hidden_params == original_hidden_params


def test_per_callback_redaction_leaves_shared_request_body_and_hidden_params() -> None:
    metadata: Final[dict[str, object]] = {"hidden_params": {"provider_specific_fields": _provider_fields()}}
    params: Final = _request_params(metadata)
    original_params: Final = copy.deepcopy(params)
    details: Final[dict[str, object]] = {"litellm_params": params}

    perform_redaction(details, None, redact_streaming_responses=False)

    assert details["litellm_params"] == original_params


def test_logger_level_redaction_redacts_its_copy_of_the_request_body() -> None:
    params: Final = _request_params({"session_id": "session"})
    original_params: Final = copy.deepcopy(params)
    details: Final[dict[str, object]] = {"litellm_params": params}

    redacted: Final = CustomLogger(
        turn_off_message_logging=True
    ).redact_standard_logging_payload_from_model_call_details(details)

    assert SECRET not in str(redacted["litellm_params"]), redacted
    assert details["litellm_params"] == original_params


@pytest.mark.parametrize("key", ["complete_streaming_response", "async_complete_streaming_response"])
def test_streaming_redaction_redacts_delta_provider_fields_without_touching_the_chunk_dict(key: str) -> None:
    fields: Final = _provider_fields()
    response: Final = ModelResponseStream(
        choices=[
            litellm.utils.StreamingChoices(delta=litellm.utils.Delta(content=SECRET, provider_specific_fields=fields))
        ]
    )
    details: Final[dict[str, object]] = {"stream": True, key: response}

    perform_redaction(details, None)

    assert SECRET not in str(response.choices[0].delta), response
    assert response.choices[0].delta.provider_specific_fields["thought_signatures"] == [SIGNATURE]
    assert fields == _provider_fields()


@pytest.fixture(autouse=True)
def _reset_global_redaction():
    """Ensure the global setting is off for every test."""
    original = litellm.turn_off_message_logging
    litellm.turn_off_message_logging = False
    yield
    litellm.turn_off_message_logging = original


def _make_model_call_details(
    metadata_headers=None,
    litellm_metadata=None,
    metadata=None,
    standard_callback_dynamic_params=None,
):
    """Build a model_call_details dict that mimics real proxy/SDK flows."""
    litellm_params = {}
    if metadata is not None:
        litellm_params["metadata"] = metadata
    elif metadata_headers is not None:
        litellm_params["metadata"] = {"headers": metadata_headers}
    else:
        litellm_params["metadata"] = {}

    # get_litellm_params always sets this key (even when value is None)
    litellm_params["litellm_metadata"] = litellm_metadata

    details = {"litellm_params": litellm_params}
    if standard_callback_dynamic_params is not None:
        details["standard_callback_dynamic_params"] = standard_callback_dynamic_params
    return details


def test_redaction_hides_the_answer_of_a_responses_api_reply_the_client_gets_as_sent() -> None:
    served: Final = OpenAIResponsesAPIConfig().transform_response_api_response(
        model="gpt-5.6",
        raw_response=httpx.Response(
            200,
            json={
                "id": "resp_1",
                "created_at": 1,
                "model": "gpt-5.6",
                "object": "response",
                "status": "completed",
                "truncation": "",
                "output": [
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": SECRET, "annotations": []}],
                    }
                ],
            },
        ),
        logging_obj=Logging(
            model="gpt-5.6",
            messages=[],
            stream=False,
            call_type="responses",
            start_time=None,
            litellm_call_id="test",
            function_id="test",
        ),
    )

    logged: Final = json.dumps(jsonable_encoder(perform_redaction({}, served)))

    assert SECRET not in logged, logged
    assert REDACTED_BY_LITELLM in logged, logged
    assert jsonable_encoder(served)["output"][0]["content"][0]["text"] == SECRET


class TestShouldRedactMessageLogging:
    """Unit tests for should_redact_message_logging()."""

    # ---- proxy flow: headers in metadata, litellm_metadata is None ----

    def test_enable_redaction_via_x_header_proxy_flow(self):
        """x-litellm-enable-message-redaction header should enable redaction
        even when litellm_metadata is None (proxy path)."""
        details = _make_model_call_details(
            metadata_headers={"x-litellm-enable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True

    def test_enable_redaction_via_old_header_proxy_flow(self):
        """litellm-enable-message-redaction header should enable redaction
        even when litellm_metadata is None (proxy path)."""
        details = _make_model_call_details(
            metadata_headers={"litellm-enable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True

    def test_disable_redaction_via_header_proxy_flow(self):
        """Core helper still honors the explicit disable-redaction header."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata_headers={"litellm-disable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    def test_disable_redaction_via_header_when_global_off(self):
        """litellm-disable-message-redaction is still honored when global redaction is off."""
        details = _make_model_call_details(
            metadata_headers={"litellm-disable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    # ---- SDK direct-call flow: headers in litellm_metadata ----

    def test_enable_redaction_via_header_in_litellm_metadata(self):
        """Headers inside litellm_metadata (SDK direct call) should work."""
        details = _make_model_call_details(
            litellm_metadata={"headers": {"x-litellm-enable-message-redaction": "true"}},
        )
        assert should_redact_message_logging(details) is True

    # ---- no headers at all ----

    def test_no_headers_defaults_to_global_off(self):
        """Without headers, falls back to global setting (False)."""
        details = _make_model_call_details(
            metadata_headers=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    def test_no_headers_global_on(self):
        """Without headers, respects global turn_off_message_logging=True."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata_headers=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True

    # ---- dynamic params take precedence ----

    def test_dynamic_param_enables_redaction(self):
        """Dynamic turn_off_message_logging=True should enable redaction."""
        details = _make_model_call_details(
            metadata_headers={},
            litellm_metadata=None,
            standard_callback_dynamic_params={"turn_off_message_logging": True},
        )
        assert should_redact_message_logging(details) is True

    def test_dynamic_param_false_overrides_header(self):
        """Dynamic turn_off_message_logging=False should take precedence over enable header."""
        details = _make_model_call_details(
            metadata_headers={"x-litellm-enable-message-redaction": "true"},
            litellm_metadata=None,
            standard_callback_dynamic_params={"turn_off_message_logging": False},
        )
        assert should_redact_message_logging(details) is False

    def test_dynamic_param_false_overrides_global_redaction(self):
        """Dynamic turn_off_message_logging=False should take precedence."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata_headers={},
            litellm_metadata=None,
            standard_callback_dynamic_params={"turn_off_message_logging": False},
        )
        assert should_redact_message_logging(details) is False

    # ---- non-dict metadata safety ----

    def test_both_metadata_fields_none(self):
        """When both litellm_metadata and metadata are None, should not raise."""
        details = _make_model_call_details(
            metadata=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    def test_both_metadata_fields_none_global_on(self):
        """When both metadata fields are None but global is on, should still return True."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True


class TestPerformRedaction:
    def test_redacts_standard_logging_and_responses_api_dicts(self):
        details = {
            "messages": [{"role": "user", "content": "sensitive input"}],
            "prompt": "sensitive prompt",
            "input": "sensitive input",
            "standard_logging_object": {
                "messages": [{"role": "user", "content": "sensitive input"}],
                "response": {
                    "output": [
                        {"text": "top-level text"},
                        {"content": [{"text": "nested text"}]},
                        {"type": "reasoning", "summary": [{"text": "reasoning"}]},
                    ],
                    "usage": {"total_tokens": 1},
                },
            },
        }
        result = {
            "output": [
                {"text": "top-level result"},
                {"content": [{"text": "nested result"}]},
                {"type": "reasoning", "summary": [{"text": "reasoning result"}]},
            ],
            "usage": {"total_tokens": 1},
        }

        redacted = perform_redaction(details, result)

        assert details["messages"] == [{"role": "user", "content": "redacted-by-litellm"}]
        assert details["prompt"] == ""
        assert details["input"] == ""

        logged_response = details["standard_logging_object"]["response"]
        assert logged_response["usage"] == {"total_tokens": 1}
        assert logged_response["output"][0]["text"] == "redacted-by-litellm"
        assert logged_response["output"][1]["content"][0]["text"] == ("redacted-by-litellm")
        assert logged_response["output"][2]["summary"][0]["text"] == ("redacted-by-litellm")

        assert redacted["usage"] == {"total_tokens": 1}
        assert redacted["output"][0]["text"] == "redacted-by-litellm"
        assert redacted["output"][1]["content"][0]["text"] == "redacted-by-litellm"
        assert redacted["output"][2]["summary"][0]["text"] == "redacted-by-litellm"
        assert result["output"][0]["text"] == "top-level result"

    def test_redacts_model_response_dict_choices(self):
        result = {
            "choices": [
                {
                    "message": {
                        "content": "message content",
                        "reasoning_content": "message reasoning",
                        "thinking_blocks": ["thinking"],
                        "audio": {"data": "audio"},
                    }
                },
                {
                    "delta": {
                        "content": "delta content",
                        "reasoning_content": "delta reasoning",
                        "thinking_blocks": ["delta thinking"],
                        "audio": {"data": "audio"},
                    }
                },
            ]
        }

        redacted = perform_redaction({}, result)

        message = redacted["choices"][0]["message"]
        assert message["content"] == "redacted-by-litellm"
        assert message["reasoning_content"] == "redacted-by-litellm"
        assert message["thinking_blocks"] is None
        assert message["audio"] is None

        delta = redacted["choices"][1]["delta"]
        assert delta["content"] == "redacted-by-litellm"
        assert delta["reasoning_content"] == "redacted-by-litellm"
        assert delta["thinking_blocks"] is None
        assert delta["audio"] is None

    def test_redacts_standard_logging_model_response_dict_choices(self):
        details = {
            "standard_logging_object": {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": "message content",
                                "reasoning_content": "message reasoning",
                                "thinking_blocks": ["thinking"],
                                "audio": {"data": "audio"},
                            }
                        },
                        {
                            "delta": {
                                "content": "delta content",
                                "reasoning_content": "delta reasoning",
                                "thinking_blocks": ["delta thinking"],
                                "audio": {"data": "audio"},
                            }
                        },
                    ]
                }
            }
        }

        perform_redaction(details, None)

        choices = details["standard_logging_object"]["response"]["choices"]
        message = choices[0]["message"]
        assert message["content"] == "redacted-by-litellm"
        assert message["reasoning_content"] == "redacted-by-litellm"
        assert message["thinking_blocks"] is None
        assert message["audio"] is None

        delta = choices[1]["delta"]
        assert delta["content"] == "redacted-by-litellm"
        assert delta["reasoning_content"] == "redacted-by-litellm"
        assert delta["thinking_blocks"] is None
        assert delta["audio"] is None

    def test_redacts_text_completion_choices_in_standard_logging_object(self):
        details = {
            "standard_logging_object": {
                "response": {
                    "object": "text_completion",
                    "choices": [
                        {"text": " Paris.", "finish_reason": "stop", "index": 0},
                        {"text": "\n\nBlue", "finish_reason": "length", "index": 1},
                    ],
                }
            }
        }

        perform_redaction(details, None)

        assert details["standard_logging_object"]["response"]["choices"] == [
            {"text": "redacted-by-litellm", "finish_reason": "stop", "index": 0},
            {"text": "redacted-by-litellm", "finish_reason": "length", "index": 1},
        ]

    def test_redacts_object_choices_inside_model_response_dict(self):
        result = {
            "choices": [
                litellm.Choices(
                    message=litellm.Message(
                        content="message content",
                        role="assistant",
                        reasoning_content="message reasoning",
                    )
                )
            ]
        }

        redacted = perform_redaction({}, result)

        choice = redacted["choices"][0]
        assert choice.message.content == "redacted-by-litellm"
        assert choice.message.reasoning_content == "redacted-by-litellm"

    def test_redacts_tool_call_arguments_in_model_response_dict(self):
        """Assistant tool call arguments must not leak when redaction is on."""
        result = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "sensitive-city"}',
                                },
                            }
                        ],
                        "function_call": {
                            "name": "get_weather",
                            "arguments": '{"city": "sensitive-city"}',
                        },
                    }
                }
            ]
        }

        redacted = perform_redaction({}, result)

        message = redacted["choices"][0]["message"]
        assert message["content"] is None
        tool_call = message["tool_calls"][0]
        assert tool_call["function"]["arguments"] == "redacted-by-litellm"
        assert tool_call["function"]["name"] == "get_weather"
        assert message["function_call"]["arguments"] == "redacted-by-litellm"

    def test_redacts_tool_call_arguments_in_streaming_delta_dict(self):
        result = {
            "choices": [
                {
                    "delta": {
                        "content": None,
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "sensitive-city"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }

        redacted = perform_redaction({}, result)

        delta = redacted["choices"][0]["delta"]
        assert delta["tool_calls"][0]["function"]["arguments"] == "redacted-by-litellm"

    def test_redacts_tool_call_arguments_on_model_response_object(self):
        result = litellm.ModelResponse(
            id="resp-1",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "sensitive-city"}',
                                },
                            }
                        ],
                    )
                )
            ],
            model="gpt-4o",
        )

        redacted = perform_redaction({}, result)

        tool_call = redacted.choices[0].message.tool_calls[0]
        assert tool_call.function.arguments == "redacted-by-litellm"
        assert tool_call.function.name == "get_weather"
        assert result.choices[0].message.tool_calls[0].function.arguments == ('{"city": "sensitive-city"}')

    def test_redacts_tool_call_arguments_on_streaming_response_object(self):
        """Reproduces the Stream=True path where tool calls arrive as deltas."""
        streaming_choice = litellm.utils.StreamingChoices(
            delta=litellm.utils.Delta(
                content=None,
                role="assistant",
                tool_calls=[
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "sensitive-city"}',
                        },
                    }
                ],
            )
        )
        streaming_response = SimpleNamespace(choices=[streaming_choice])
        details = {
            "stream": True,
            "complete_streaming_response": streaming_response,
        }

        perform_redaction(details, None)

        tool_call = streaming_response.choices[0].delta.tool_calls[0]
        assert tool_call.function.arguments == "redacted-by-litellm"

    def test_redacts_tool_call_arguments_in_standard_logging_object(self):
        details = {
            "standard_logging_object": {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city": "sensitive-city"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            }
        }

        perform_redaction(details, None)

        message = details["standard_logging_object"]["response"]["choices"][0]["message"]
        assert message["tool_calls"][0]["function"]["arguments"] == "redacted-by-litellm"

    def test_redacts_responses_api_function_call_arguments_dict(self):
        result = {
            "output": [
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "arguments": '{"city": "sensitive-city"}',
                    "call_id": "call_1",
                }
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0]["arguments"] == "redacted-by-litellm"
        assert redacted["output"][0]["name"] == "get_weather"

    def test_redacts_responses_api_custom_tool_call_input_dict(self):
        result = {
            "output": [
                {"type": "custom_tool_call", "name": "grep", "input": "-r secret-token", "call_id": "call_1"},
                {"type": "function_call", "name": "get_weather", "input": "not-a-custom-input", "call_id": "call_2"},
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0]["input"] == "redacted-by-litellm"
        assert redacted["output"][0]["name"] == "grep"
        assert redacted["output"][1]["input"] == "not-a-custom-input"

    def test_redacts_responses_api_refusal_parts_dict(self):
        result = {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "refusal", "refusal": "I cannot share the secret"},
                        {"type": "output_text", "text": "ok"},
                    ],
                }
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0]["content"][0]["refusal"] == "redacted-by-litellm"
        assert redacted["output"][0]["content"][0]["type"] == "refusal"
        assert redacted["output"][0]["content"][1]["text"] == "redacted-by-litellm"

    def test_redacts_every_tool_call_in_multi_element_list(self):
        result = litellm.ModelResponse(
            id="resp-multi",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "a"}'},
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "get_time", "arguments": '{"tz": "b"}'},
                            },
                        ],
                    )
                )
            ],
            model="gpt-4o",
        )

        redacted = perform_redaction({}, result)

        tool_calls = redacted.choices[0].message.tool_calls
        assert tool_calls[0].function.arguments == "redacted-by-litellm"
        assert tool_calls[1].function.arguments == "redacted-by-litellm"

    def test_preserves_none_content_on_tool_call_only_message(self):
        result = litellm.ModelResponse(
            id="resp-none",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "a"}'},
                            }
                        ],
                    )
                )
            ],
            model="gpt-4o",
        )

        redacted = perform_redaction({}, result)

        assert redacted.choices[0].message.content is None

    def test_redacts_responses_api_function_call_arguments_object(self):
        output_item = SimpleNamespace(
            type="function_call",
            name="get_weather",
            arguments='{"city": "sensitive-city"}',
            call_id="call_1",
        )

        _redact_responses_api_output([output_item])

        assert output_item.arguments == "redacted-by-litellm"
        assert output_item.name == "get_weather"

    def test_redacts_responses_api_custom_tool_call_input_object(self):
        output_item = SimpleNamespace(type="custom_tool_call", name="grep", input="-r secret-token", call_id="call_1")

        _redact_responses_api_output([output_item])

        assert output_item.input == "redacted-by-litellm"
        assert output_item.name == "grep"

    def test_redacts_responses_api_refusal_parts_object(self):
        refusal = SimpleNamespace(type="refusal", refusal="I cannot share the secret")
        output_item = SimpleNamespace(type="message", role="assistant", content=[refusal])

        _redact_responses_api_output([output_item])

        assert refusal.refusal == "redacted-by-litellm"
        assert refusal.type == "refusal"

    def test_redacts_response_output_objects_with_top_level_text(self):
        output_items = [
            SimpleNamespace(text="top-level output"),
            "non-dict output item",
        ]

        _redact_responses_api_output(output_items)

        assert output_items[0].text == "redacted-by-litellm"
        assert output_items[1] == "non-dict output item"

    def test_preserves_none_text_in_responses_output(self):
        from litellm.litellm_core_utils.redact_messages import _redact_responses_api_output_dict

        none_item = SimpleNamespace(type="output_text", text=None, content=[SimpleNamespace(text=None)])
        real_item = SimpleNamespace(type="output_text", text="real answer", content=[SimpleNamespace(text="real part")])

        _redact_responses_api_output([none_item, real_item])

        assert none_item.text is None
        assert none_item.content[0].text is None
        assert real_item.text == "redacted-by-litellm"
        assert real_item.content[0].text == "redacted-by-litellm"

        none_dict = {"type": "output_text", "text": None, "content": [{"text": None}]}
        real_dict = {"type": "output_text", "text": "real answer", "content": [{"text": "real part"}]}

        _redact_responses_api_output_dict([none_dict, real_dict], "redacted-by-litellm")

        assert none_dict["text"] is None
        assert none_dict["content"][0]["text"] is None
        assert real_dict["text"] == "redacted-by-litellm"
        assert real_dict["content"][0]["text"] == "redacted-by-litellm"

    def test_skips_non_dict_response_output_items(self):
        result = {
            "output": [
                "non-dict output item",
                {"content": [{"text": "nested result"}]},
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0] == "non-dict output item"
        assert redacted["output"][1]["content"][0]["text"] == "redacted-by-litellm"

    def test_redacts_responses_api_response_object(self):
        response = mock_responses_api_response("sensitive output")

        redacted = perform_redaction({}, response)

        assert redacted.output[0].content[0].text == "redacted-by-litellm"
        assert response.output[0].content[0].text == "sensitive output"

    def test_redacts_vertex_provider_metadata_in_standard_logging_response(self):
        details = {
            "standard_logging_object": {
                "messages": [{"role": "user", "content": "sensitive prompt"}],
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": "sensitive answer",
                                "role": "assistant",
                            }
                        }
                    ],
                    "vertex_ai_grounding_metadata": [{"webSearchQueries": ["sensitive search term"]}],
                    "vertex_ai_url_context_metadata": [{"urlMetadata": [{"retrievedUrl": "https://example.com"}]}],
                },
            }
        }

        perform_redaction(details, None)

        response = details["standard_logging_object"]["response"]
        assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
        assert response["vertex_ai_grounding_metadata"] == []
        assert response["vertex_ai_url_context_metadata"] == []

    def test_redacts_vertex_provider_metadata_on_streaming_model_response(self):
        response = litellm.ModelResponse(
            id="resp-1",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content="sensitive answer",
                        role="assistant",
                    )
                )
            ],
            model="gemini-2.5-flash",
        )
        setattr(
            response,
            "vertex_ai_grounding_metadata",
            [{"webSearchQueries": ["sensitive search term"]}],
        )
        response._hidden_params["vertex_ai_grounding_metadata"] = [{"webSearchQueries": ["sensitive search term"]}]

        details = {
            "stream": True,
            "complete_streaming_response": response,
        }

        perform_redaction(details, response)

        assert response.choices[0].message.content == "redacted-by-litellm"
        assert getattr(response, "vertex_ai_grounding_metadata") == []
        assert "vertex_ai_grounding_metadata" not in response._hidden_params

    def test_redacts_vertex_provider_metadata_from_metadata_hidden_params(self):
        """Streaming success_handler copies _hidden_params into metadata before redaction."""
        details = {
            "stream": True,
            "litellm_params": {
                "metadata": {
                    "hidden_params": {
                        "response_cost": 0.01,
                        "vertex_ai_grounding_metadata": [{"webSearchQueries": ["sensitive search term"]}],
                        "vertex_ai_url_context_metadata": [{"urlMetadata": [{"retrievedUrl": "https://example.com"}]}],
                        "vertex_ai_safety_ratings": [{"category": "HARM"}],
                        "vertex_ai_citation_metadata": [{"citations": ["source"]}],
                    }
                }
            },
        }

        perform_redaction(details, None)

        hidden_params = details["litellm_params"]["metadata"]["hidden_params"]
        assert hidden_params["response_cost"] == 0.01
        assert "vertex_ai_grounding_metadata" not in hidden_params
        assert "vertex_ai_url_context_metadata" not in hidden_params
        assert "vertex_ai_safety_ratings" not in hidden_params
        assert "vertex_ai_citation_metadata" not in hidden_params

    def test_vertex_metadata_redaction_leaves_the_response_hidden_params_it_was_copied_from(self):
        """Non-streamed success_handler stores the response's own _hidden_params dict in metadata, and the
        proxy still reads that response after logging."""
        grounding: Final = [{"webSearchQueries": ["sensitive search term"]}]
        response_hidden_params: Final = {"response_cost": 0.01, "vertex_ai_grounding_metadata": grounding}
        details: Final[dict[str, object]] = {"litellm_params": {"metadata": {"hidden_params": response_hidden_params}}}

        perform_redaction(details, None)

        assert details["litellm_params"]["metadata"]["hidden_params"] == {"response_cost": 0.01}
        assert response_hidden_params == {"response_cost": 0.01, "vertex_ai_grounding_metadata": grounding}

    def test_streaming_redaction_leaves_the_callers_responses_api_reply_as_sent(self):
        """The MCP auto-execute loop runs tools from the streamed reply the caller holds."""
        arguments: Final = '{"text": "lavender field"}'
        served: Final = responses_api_response_keeping_valid_fields(
            {
                "id": "resp_1",
                "created_at": 1,
                "model": "grok-4.7",
                "object": "response",
                "status": "completed",
                "truncation": "",
                "output": [
                    {
                        "id": "fc_1",
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "reverse_text",
                        "arguments": arguments,
                        "status": "completed",
                    }
                ],
            }
        )
        details: Final[dict[str, object]] = {"stream": True, "async_complete_streaming_response": served}

        perform_redaction(details, None)

        assert details["async_complete_streaming_response"].output[0].arguments == REDACTED_BY_LITELLM
        assert served.output[0].arguments == arguments

    def test_redact_async_complete_streaming_response(self):
        """Test that async_complete_streaming_response is properly redacted."""
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        model_call_details = {
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": "hi",
            "input": "hi",
            "stream": True,
            "async_complete_streaming_response": response_obj,
        }

        perform_redaction(model_call_details, result=None)

        redacted_response = model_call_details["async_complete_streaming_response"]
        assert redacted_response.choices[0].message.content == "redacted-by-litellm"

    def test_redact_complete_streaming_response(self):
        """Test that complete_streaming_response is properly redacted."""
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        model_call_details = {
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": "hi",
            "input": "hi",
            "stream": True,
            "complete_streaming_response": response_obj,
        }

        perform_redaction(model_call_details, result=None)

        redacted_response = model_call_details["complete_streaming_response"]
        assert redacted_response.choices[0].message.content == "redacted-by-litellm"

    def test_streaming_responses_untouched_when_disabled(self):
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        model_call_details = {
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": "hi",
            "input": "hi",
            "stream": True,
            "async_complete_streaming_response": response_obj,
        }

        perform_redaction(model_call_details, result=None, redact_streaming_responses=False)

        assert response_obj.choices[0].message.content == "secret content"

    def test_unredactable_result_is_not_deepcopied(self):
        """A result shape no branch can redact must not be deepcopied.

        Binary/HTTP response bodies (batch output, file content, audio) hold an
        unpicklable ``_thread.lock``. Copying one raises TypeError inside
        ``Logging.success_handler``, which aborts the handler body at the redaction call so
        everything after it is skipped. The copy is also pointless: an unrecognized shape
        returns the placeholder and the copy is discarded.

        The lock is the assertion. If a deepcopy is ever reintroduced ahead of the type
        check, this raises instead of returning.
        """

        class _BinaryResponseBody:
            def __init__(self) -> None:
                self.text = "batch output bytes"
                self._client_lock = threading.Lock()

        body = _BinaryResponseBody()

        redacted = perform_redaction({"litellm_params": {}}, body)

        assert redacted == {"text": "redacted-by-litellm"}

    def test_recognized_shapes_still_redact_a_copy(self):
        """The type gate must not change behaviour for shapes that were already handled."""
        original = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        redacted = perform_redaction({"litellm_params": {}}, original)

        assert redacted.choices[0].message.content == "redacted-by-litellm"
        assert original.choices[0].message.content == "secret content"

        embedding = litellm.EmbeddingResponse(data=[{"embedding": [1.0, 2.0]}])
        assert perform_redaction({"litellm_params": {}}, embedding).data == []

        as_dict = {"choices": [{"message": {"role": "assistant", "content": "secret content"}}]}
        assert (
            perform_redaction({"litellm_params": {}}, as_dict)["choices"][0]["message"]["content"]
            == "redacted-by-litellm"
        )


class TestRedactedModelCallDetailsForCustomLogger:
    def _model_call_details(self):
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )
        return {
            "stream": True,
            "async_complete_streaming_response": response_obj,
        }, response_obj

    def test_opted_out_logger_gets_redacted_copy(self):
        model_call_details, response_obj = self._model_call_details()
        opted_out_logger = CustomLogger(message_logging=False)

        redacted_details = redacted_model_call_details_for_custom_logger(
            model_call_details=model_call_details, custom_logger=opted_out_logger
        )

        redacted_response = redacted_details["async_complete_streaming_response"]
        assert redacted_response.choices[0].message.content == "redacted-by-litellm"
        assert response_obj.choices[0].message.content == "secret content"
        assert model_call_details["async_complete_streaming_response"] is response_obj

    def test_compliant_logger_gets_shared_response(self):
        model_call_details, response_obj = self._model_call_details()
        compliant_logger = CustomLogger()

        result_details = redacted_model_call_details_for_custom_logger(
            model_call_details=model_call_details, custom_logger=compliant_logger
        )

        assert result_details is model_call_details
        assert response_obj.choices[0].message.content == "secret content"


@pytest.mark.parametrize("callback_only", [False, True])
def test_classifier_audit_redaction_removes_both_fields_and_source_carrier(callback_only: bool) -> None:
    audit: Final = {
        "classifier_input": {"system": "private rubric"},
        "originating_request_masked": {"input": "private source"},
    }
    standard_payload: Final = {
        **audit,
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
        "model": "classifier",
    }
    details: Final = {
        "standard_logging_object": standard_payload,
        "litellm_params": {
            "proxy_server_request": {"body": {}, "originating_request_masked": audit["originating_request_masked"]}
        },
    }
    logger: Final = CustomLogger()
    logger.turn_off_message_logging = True
    if callback_only:
        redacted: Final = logger.redact_standard_logging_payload_from_model_call_details(details)
        assert "classifier_input" not in redacted["standard_logging_object"]
        assert "originating_request_masked" not in redacted["standard_logging_object"]
        assert "originating_request_masked" not in redacted["litellm_params"]["proxy_server_request"]
        assert details["standard_logging_object"]["classifier_input"] == audit["classifier_input"]
        assert (
            details["litellm_params"]["proxy_server_request"]["originating_request_masked"]
            == audit["originating_request_masked"]
        )
    else:
        perform_redaction(details, result=None)
        assert "classifier_input" not in details["standard_logging_object"]
        assert "originating_request_masked" not in details["standard_logging_object"]
        assert "originating_request_masked" not in details["litellm_params"]["proxy_server_request"]

    assert standard_payload["classifier_input"] == audit["classifier_input"]
    assert standard_payload["originating_request_masked"] == audit["originating_request_masked"]
    assert standard_payload["messages"][0]["content"] == "private prompt"
    assert standard_payload["response"]["choices"][0]["message"]["content"] == "private answer"


@pytest.mark.parametrize("excluded", [False, True])
def test_classifier_callback_redaction_preserves_exclusions(monkeypatch: pytest.MonkeyPatch, excluded: bool) -> None:
    monkeypatch.setattr(
        litellm, "standard_logging_payload_excluded_fields", ["messages", "response"] if excluded else []
    )
    payload: Final = {
        "classifier_input": {"system": "private rubric"},
        "originating_request_masked": {"input": "private source"},
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
        "model": "classifier",
    }
    logger: Final = CustomLogger()
    logger.turn_off_message_logging = True
    redacted: Final = logger.redact_standard_logging_payload_from_model_call_details(
        {"standard_logging_object": payload}
    )
    stored: Final = redacted["standard_logging_object"]
    assert "classifier_input" not in stored
    assert "originating_request_masked" not in stored
    assert stored["model"] == "classifier"
    assert ("messages" not in stored) is excluded
    assert ("response" not in stored) is excluded
    if not excluded:
        assert stored["messages"][0]["content"] == "redacted-by-litellm"
        assert stored["response"]["choices"][0]["message"]["content"] == "redacted-by-litellm"

    failure_payload: Final = redacted_standard_logging_payload(payload)
    assert "classifier_input" not in failure_payload
    assert "originating_request_masked" not in failure_payload
    assert failure_payload["messages"][0]["content"] == "redacted-by-litellm"
    assert failure_payload["response"]["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert payload["classifier_input"] == {"system": "private rubric"}
    assert payload["response"]["choices"][0]["message"]["content"] == "private answer"


class _SelfRedactingLogger(CustomLogger):
    def redacts_messages_itself(self) -> bool:
        return True


@pytest.mark.parametrize("logger", [CustomLogger(), _SelfRedactingLogger()], ids=["default", "redacts_itself"])
def test_field_exclusion_alone_leaves_messages_and_responses_intact(
    monkeypatch: pytest.MonkeyPatch, logger: CustomLogger
) -> None:
    monkeypatch.setattr(litellm, "standard_logging_payload_excluded_fields", ["model"])
    payload: Final = {
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
        "model": "classifier",
    }
    stored: Final = logger.redact_standard_logging_payload_from_model_call_details(
        {"standard_logging_object": payload}
    )["standard_logging_object"]
    assert stored == {"messages": payload["messages"], "response": payload["response"]}


def test_a_callback_that_redacts_itself_keeps_its_messages_but_not_the_classifier_audit() -> None:
    payload: Final = {
        "classifier_input": {"system": "private rubric"},
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
    }
    logger: Final = _SelfRedactingLogger()
    logger.turn_off_message_logging = True
    stored: Final = logger.redact_standard_logging_payload_from_model_call_details(
        {"standard_logging_object": payload}
    )["standard_logging_object"]
    assert "classifier_input" not in stored
    assert stored["messages"] == payload["messages"]
    assert stored["response"] == payload["response"]


def test_perform_redaction_drops_the_served_output_texts_from_the_callback_kwargs() -> None:
    from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY

    details: Final = {"litellm_params": {}, SERVED_OUTPUT_TEXTS_KEY: ("Card: <CREDIT_CARD>",)}
    perform_redaction(details, None)
    assert SERVED_OUTPUT_TEXTS_KEY not in details


@pytest.mark.parametrize("callback_only", (False, True))
@pytest.mark.parametrize("with_standard_payload", (False, True))
def test_baseline_snapshots_are_redacted_without_mutating_request_state(
    callback_only: bool, with_standard_payload: bool
) -> None:
    snapshot: Final[Mapping[str, JsonValue]] = MappingProxyType({"system": "private system"})
    route: Final = BaselineRouteStamp("router", "baseline", "deployment", snapshot)
    metadata: Final = {"_autorouter_baseline_route": route, "session_id": "session"}
    params: Final = {"metadata": metadata, "litellm_metadata": metadata}
    details: Final = {
        "litellm_params": params,
        **({"standard_logging_object": {"model": "model"}} if with_standard_payload else {}),
    }
    logger: Final = CustomLogger()
    logger.turn_off_message_logging = True
    if not callback_only:
        perform_redaction(details, None)
    redacted: Final = (
        logger.redact_standard_logging_payload_from_model_call_details(details) if callback_only else details
    )
    expected: Final = BaselineRouteStamp(route.router_name, route.baseline_model, route.baseline_deployment_id)
    assert redacted["litellm_params"] == {
        key: {"_autorouter_baseline_route": expected, "session_id": "session"}
        for key in ("metadata", "litellm_metadata")
    }
    assert route.request_parameters is snapshot
    assert params["metadata"]["_autorouter_baseline_route"] is route
    assert params["litellm_metadata"]["_autorouter_baseline_route"] is route
    if callback_only:
        assert details["litellm_params"] is params


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest_asyncio.fixture(loop_scope="function")
async def drain_logging_worker(isolate_litellm_state: None) -> AsyncIterator[None]:
    yield
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)


LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS: Final = LOGGING_WORKER_MAX_TIME_PER_COROUTINE + 5.0


@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm state to the true defaults captured at conftest import time,
    then restores after the test. This prevents module-level mutations (e.g.
    `litellm.num_retries = 3` at the top of test_langfuse_e2e_test.py) from
    leaking across tests within the same xdist worker.
    """
    from litellm.litellm_core_utils import litellm_logging as ll_logging
    from litellm.proxy.management_helpers import audit_logs as ll_audit_logs

    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    ll_logging._in_memory_loggers.clear()
    ll_audit_logs._audit_log_callback_cache.clear()
    for attr in _LIST_ATTRS:
        if attr in _DEFAULTS:
            default = _DEFAULTS[attr]
            setattr(litellm, attr, default.copy() if isinstance(default, list) else default)
    for attr in _SCALAR_ATTRS:
        if attr in _DEFAULTS:
            setattr(litellm, attr, _DEFAULTS[attr])
    yield
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    ll_logging._in_memory_loggers.clear()
    ll_audit_logs._audit_log_callback_cache.clear()
    for attr in _LIST_ATTRS:
        if attr in _DEFAULTS:
            default = _DEFAULTS[attr]
            setattr(litellm, attr, default.copy() if isinstance(default, list) else default)
    for attr in _SCALAR_ATTRS:
        if attr in _DEFAULTS:
            setattr(litellm, attr, _DEFAULTS[attr])


_LIST_ATTRS = (
    "callbacks",
    "success_callback",
    "failure_callback",
    "_async_success_callback",
    "_async_failure_callback",
    "service_callback",
    "pre_call_rules",
    "post_call_rules",
)

_SCALAR_ATTRS = (
    "set_verbose",
    "cache",
    "num_retries",
    "num_retries_per_request",
    "turn_off_message_logging",
    "redact_messages_in_exceptions",
    "redact_user_api_key_info",
    "s3_callback_params",
    "s3_audit_callback_params",
    "datadog_params",
    "vector_store_registry",
)

_DEFAULTS: dict = {}


@pytest.fixture(scope="module")
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception:
            pass
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


class TestCustomLogger(CustomLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logged_standard_logging_payload: Optional[StandardLoggingPayload] = None
        self.response_obj: Optional[Union[ModelResponse, TextCompletionResponse, ResponsesAPIResponse]] = None

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        standard_logging_payload = kwargs.get("standard_logging_object", None)
        self.logged_standard_logging_payload = standard_logging_payload
        self.response_obj = response_obj


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_global_redaction_on():
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]
    response = await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="hello",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None
    response = standard_logging_payload["response"]
    assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"
    print(
        "logged standard logging payload",
        json.dumps(standard_logging_payload, indent=2),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    "dynamic_turn_off, expect_redacted",
    [(True, True), (False, False)],
)
@pytest.mark.asyncio
async def test_dynamic_turn_off_message_logging_overrides_global_on(dynamic_turn_off, expect_redacted):
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]
    await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        turn_off_message_logging=dynamic_turn_off,
        mock_response="hello",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    expected_response_content = "redacted-by-litellm" if expect_redacted else "hello"
    expected_message_content = "redacted-by-litellm" if expect_redacted else "hi"
    assert standard_logging_payload["response"]["choices"][0]["message"]["content"] == expected_response_content
    assert standard_logging_payload["messages"][0]["content"] == expected_message_content


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    "dynamic_turn_off, expect_redacted",
    [(True, True), (False, False)],
)
@pytest.mark.asyncio
async def test_dynamic_turn_off_message_logging_overrides_global_off(dynamic_turn_off, expect_redacted):
    litellm.turn_off_message_logging = False
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]
    await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        turn_off_message_logging=dynamic_turn_off,
        mock_response="hello",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    expected_response_content = "redacted-by-litellm" if expect_redacted else "hello"
    expected_message_content = "redacted-by-litellm" if expect_redacted else "hi"
    assert standard_logging_payload["response"]["choices"][0]["message"]["content"] == expected_response_content
    assert standard_logging_payload["messages"][0]["content"] == expected_message_content


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_custom_logger_streaming():
    """Test redaction of responses for custom logger callbacks"""
    from litellm.litellm_core_utils.litellm_logging import Logging

    class LoggingWithoutSyncSuccessHandler(Logging):
        def success_handler(self, result=None, start_time=None, end_time=None, cache_hit=None, **kwargs):
            pass

    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()

    try:
        litellm_logging_obj = LoggingWithoutSyncSuccessHandler(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="acompletion",
            litellm_call_id="1234",
            start_time=datetime.now(),
            function_id="1234",
            dynamic_async_success_callbacks=[test_custom_logger],
        )

        response = await litellm.acompletion(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="hello",
            stream=True,
            litellm_logging_obj=litellm_logging_obj,
        )

        # Consume the stream to trigger logging
        chunks = []
        async for chunk in response:
            chunks.append(chunk)

        await asyncio.sleep(1)
        async_complete_streaming_response = test_custom_logger.response_obj
        assert async_complete_streaming_response is not None
        assert async_complete_streaming_response.choices[0].message.content == "redacted-by-litellm"
    finally:
        litellm.turn_off_message_logging = False


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_streaming_redaction_scoped_to_opted_out_logger():
    """One logger opting out of message logging must not blank the response for other loggers"""
    litellm.turn_off_message_logging = False
    opted_out_logger = TestCustomLogger(message_logging=False)
    compliant_logger = TestCustomLogger()
    litellm.callbacks = [opted_out_logger, compliant_logger]

    try:
        response = await litellm.acompletion(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="hello",
            stream=True,
        )
        async for _ in response:
            pass

        await asyncio.sleep(1)
        assert opted_out_logger.response_obj is not None
        assert opted_out_logger.response_obj.choices[0].message.content == "redacted-by-litellm"
        assert compliant_logger.response_obj is not None
        assert compliant_logger.response_obj.choices[0].message.content == "hello"
    finally:
        litellm.callbacks = []


class _PromptAndAnswerRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.hooked: tuple[tuple[object, object], ...] = ()
        self.seen: tuple[tuple[object, object], ...] = ()
        self.logged: Final = asyncio.Event()

    async def async_logging_hook(self, kwargs, result, call_type):
        self.hooked = (*self.hooked, (kwargs["messages"][0]["content"], result.choices[0].message.content))
        return kwargs, result

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.seen = (*self.seen, (kwargs["messages"][0]["content"], response_obj.choices[0].message.content))
        self.logged.set()


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_leaves_the_next_logger_its_prompt_and_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    opted_out_logger: Final = _PromptAndAnswerRecorder(message_logging=False)
    compliant_logger: Final = _PromptAndAnswerRecorder()
    monkeypatch.setattr(litellm, "callbacks", [opted_out_logger, compliant_logger])

    _ = await litellm.acompletion(
        model="gpt-5-mini", messages=[{"role": "user", "content": "hi"}], mock_response="hello"
    )
    _ = await asyncio.wait_for(
        asyncio.gather(opted_out_logger.logged.wait(), compliant_logger.logged.wait()), timeout=5
    )

    assert (opted_out_logger.hooked, opted_out_logger.seen, compliant_logger.hooked, compliant_logger.seen) == (
        ((REDACTED_BY_LITELLM, REDACTED_BY_LITELLM),),
        ((REDACTED_BY_LITELLM, REDACTED_BY_LITELLM),),
        (("hi", "hello"),),
        (("hi", "hello"),),
    )


class _HookOutputRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.seen: tuple[tuple[object, ...], ...] = ()
        self.logged: Final = asyncio.Event()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.seen = (
            *self.seen,
            (
                kwargs.get("hook_tag"),
                response_obj.system_fingerprint,
                kwargs["messages"][0]["content"],
                response_obj.choices[0].message.content,
            ),
        )
        self.logged.set()


class _TaggingHookOutputRecorder(_HookOutputRecorder):
    async def async_logging_hook(self, kwargs, result, call_type):
        return {**kwargs, "hook_tag": "added-by-hook"}, result.model_copy(update={"system_fingerprint": "added-by-hook"})


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_its_own_hook_output_and_the_next_logger_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    opted_out_logger: Final = _TaggingHookOutputRecorder(message_logging=False)
    compliant_logger: Final = _HookOutputRecorder()
    monkeypatch.setattr(litellm, "callbacks", [opted_out_logger, compliant_logger])

    _ = await litellm.acompletion(
        model="gpt-5-mini", messages=[{"role": "user", "content": "hi"}], mock_response="hello"
    )
    _ = await asyncio.wait_for(
        asyncio.gather(opted_out_logger.logged.wait(), compliant_logger.logged.wait()), timeout=5
    )

    assert (opted_out_logger.seen, compliant_logger.seen) == (
        (("added-by-hook", "added-by-hook", REDACTED_BY_LITELLM, REDACTED_BY_LITELLM),),
        ((None, None, "hi", "hello"),),
    )


class _StreamEventHookOutputRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__(message_logging=False)
        self.seen: tuple[object, ...] = ()

    async def async_logging_hook(self, kwargs, result, call_type):
        return kwargs, {**result, "hook_tag": "added-by-hook"}

    async def async_log_stream_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.seen = (*self.seen, response_obj)


@pytest.mark.usefixtures("isolate_litellm_state")
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_its_own_hook_output_on_a_mid_stream_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    recorder: Final = _StreamEventHookOutputRecorder()
    logging_obj: Final = Logging(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=_CALL_TIME,
        litellm_call_id="mid-stream",
        function_id="mid-stream",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="gpt-5-mini",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": "mid-stream", "metadata": {}},
        custom_llm_provider="openai",
    )
    chunk: Final = ModelResponseStream(choices=[{"index": 0, "delta": {"role": "assistant", "content": "hel"}}])

    await logging_obj.async_success_handler(result=chunk, start_time=_CALL_TIME, end_time=_CALL_TIME)

    assert recorder.seen == ({"text": REDACTED_BY_LITELLM, "hook_tag": "added-by-hook"},)


HOOK_NOTE: Final = "added-by-hook"
METADATA_KEYS: Final = ("metadata", "litellm_metadata")
STREAMED_REPLY_KEYS: Final = ("complete_streaming_response", "async_complete_streaming_response", "complete_response")


def _logging_with_callbacks(call_type: str, *, stream: bool, callbacks: list[CustomLogger]) -> Logging:
    is_async: Final = call_type.startswith("a")
    return Logging(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        call_type=call_type,
        start_time=_CALL_TIME,
        litellm_call_id=call_type,
        function_id=call_type,
        dynamic_success_callbacks=None if is_async else callbacks,
        dynamic_async_success_callbacks=callbacks if is_async else None,
    )


async def _log_success(logging_obj: Logging, call_type: str, result: object) -> None:
    if call_type.startswith("a"):
        await logging_obj.async_success_handler(result=result, start_time=_CALL_TIME, end_time=_CALL_TIME)
        return
    logging_obj.success_handler(result=result, start_time=_CALL_TIME, end_time=_CALL_TIME)


def _metadata_by_location(kwargs: Mapping[str, object]) -> Mapping[str, dict[str, object]]:
    params: Final = kwargs["litellm_params"]
    return {
        **{key: kwargs[key] for key in METADATA_KEYS if isinstance(kwargs.get(key), dict)},
        **{f"litellm_params.{key}": params[key] for key in METADATA_KEYS if isinstance(params.get(key), dict)},
    }


def _noted_locations(kwargs: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(
        sorted(
            location
            for location, metadata in _metadata_by_location(kwargs).items()
            if metadata.get("hook_note") == HOOK_NOTE or HOOK_NOTE in metadata.get("tags", ())
        )
    )


class _MetadataNoteRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.seen: tuple[tuple[str, ...], ...] = ()

    def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.seen = (*self.seen, _noted_locations(kwargs))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


class _MetadataNotingRecorder(_MetadataNoteRecorder):
    def logging_hook(self, kwargs, result, call_type):
        for metadata in _metadata_by_location(kwargs).values():
            metadata["hook_note"] = HOOK_NOTE
        return kwargs, result

    async def async_logging_hook(self, kwargs, result, call_type):
        return self.logging_hook(kwargs, result, call_type)


@pytest.mark.usefixtures("isolate_litellm_state")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_keeps_its_hook_metadata_writes_from_the_next_logger(
    call_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    opted_out_logger: Final = _MetadataNotingRecorder(message_logging=False)
    plain_logger: Final = _MetadataNoteRecorder()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[opted_out_logger, plain_logger])
    logging_obj.update_environment_variables(
        model="gpt-5-mini",
        user=None,
        optional_params={},
        litellm_params={
            "litellm_call_id": call_type,
            "metadata": {"user_api_key_alias": "team-key"},
            "litellm_metadata": {"user_api_key_alias": "team-key"},
        },
        custom_llm_provider="openai",
        metadata={"request_tag": "nightly"},
        litellm_metadata={"request_tag": "nightly"},
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert (opted_out_logger.seen, plain_logger.seen) == (
        (("litellm_metadata", "litellm_params.litellm_metadata", "litellm_params.metadata", "metadata"),),
        ((),),
    )


class _MetadataTagAppendingRecorder(_MetadataNoteRecorder):
    def logging_hook(self, kwargs, result, call_type):
        for metadata in _metadata_by_location(kwargs).values():
            metadata["tags"].append(HOOK_NOTE)
        return kwargs, result

    async def async_logging_hook(self, kwargs, result, call_type):
        return self.logging_hook(kwargs, result, call_type)


@pytest.mark.usefixtures("isolate_litellm_state")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_keeps_its_hook_tag_appends_from_the_next_logger(
    call_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    opted_out_logger: Final = _MetadataTagAppendingRecorder(message_logging=False)
    plain_logger: Final = _MetadataNoteRecorder()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[opted_out_logger, plain_logger])
    logging_obj.update_environment_variables(
        model="gpt-5-mini",
        user=None,
        optional_params={},
        litellm_params={
            "litellm_call_id": call_type,
            "metadata": {"tags": ["nightly"]},
            "litellm_metadata": {"tags": ["nightly"]},
        },
        custom_llm_provider="openai",
        metadata={"tags": ["nightly"]},
        litellm_metadata={"tags": ["nightly"]},
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert (opted_out_logger.seen, plain_logger.seen) == (
        (("litellm_metadata", "litellm_params.litellm_metadata", "litellm_params.metadata", "metadata"),),
        ((),),
    )


class _LaterHookRewriter(CustomLogger):
    def logging_hook(self, kwargs, result, call_type):
        kwargs["litellm_params"]["metadata"]["later_hook_note"] = HOOK_NOTE
        return kwargs, result.model_copy(update={"id": "rewritten-by-a-later-hook"})

    async def async_logging_hook(self, kwargs, result, call_type):
        return self.logging_hook(kwargs, result, call_type)


class _OptedOutHookRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__(message_logging=False)
        self.hooked: tuple[object, ...] = ()
        self.seen: tuple[tuple[object, object], ...] = ()

    def logging_hook(self, kwargs, result, call_type):
        self.hooked = (*self.hooked, result.id)
        return kwargs, result

    async def async_logging_hook(self, kwargs, result, call_type):
        return self.logging_hook(kwargs, result, call_type)

    def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.seen = (*self.seen, (kwargs["litellm_params"]["metadata"].get("later_hook_note"), response_obj.id))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


@pytest.mark.usefixtures("isolate_litellm_state")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_what_hooks_registered_after_it_wrote(
    call_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    opted_out_logger: Final = _OptedOutHookRecorder()
    logging_obj: Final = _logging_with_callbacks(
        call_type, stream=False, callbacks=[opted_out_logger, _LaterHookRewriter()]
    )
    logging_obj.update_environment_variables(
        model="gpt-5-mini",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {}},
        custom_llm_provider="openai",
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert (opted_out_logger.hooked, opted_out_logger.seen) == (
        ("rewritten-by-a-later-hook",),
        ((HOOK_NOTE, "rewritten-by-a-later-hook"),),
    )


class _RequestNoteRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.seen: tuple[tuple[tuple[str, ...], object], ...] = ()

    def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.seen = (*self.seen, (_noted_locations(kwargs), kwargs["optional_params"].get("hook_note")))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


def _body_metadata(kwargs: Mapping[str, object]) -> dict[str, object]:
    return reduce(_dict_at, ("proxy_server_request", "body", "metadata"), _dict_at(kwargs, "litellm_params"))


class _RequestBodyWritingRecorder(_RequestNoteRecorder):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        tags: Final = _body_metadata(kwargs)["tags"]
        assert isinstance(tags, list)
        tags.append(HOOK_NOTE)
        _dict_at(kwargs, "optional_params")["hook_note"] = HOOK_NOTE
        return kwargs, result

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self.logging_hook(kwargs, result, call_type)


@pytest.mark.usefixtures("isolate_litellm_state")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_keeps_its_hook_writes_through_the_request_body_to_itself(
    call_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    opted_out_logger: Final = _RequestBodyWritingRecorder(message_logging=False)
    plain_logger: Final = _RequestNoteRecorder()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[opted_out_logger, plain_logger])
    tags: Final = ["nightly"]
    logging_obj.update_environment_variables(
        model="gpt-5-mini",
        user=None,
        optional_params={},
        litellm_params={
            "litellm_call_id": call_type,
            "metadata": {"tags": tags},
            "proxy_server_request": {"body": {"metadata": {"tags": tags}}},
        },
        custom_llm_provider="openai",
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert (opted_out_logger.seen, plain_logger.seen) == (
        ((("litellm_params.metadata",), HOOK_NOTE),),
        (((), None),),
    )

class _BodyMetadataRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.seen: tuple[tuple[object, object], ...] = ()

    def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        metadata: Final = kwargs["litellm_params"]["proxy_server_request"]["body"]["metadata"]
        self.seen = (*self.seen, (metadata.get("hook_note"), metadata["payload"]))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


class _BodyMetadataWritingRecorder(_BodyMetadataRecorder):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        _body_metadata(kwargs)["hook_note"] = HOOK_NOTE
        return kwargs, result

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self.logging_hook(kwargs, result, call_type)


@pytest.mark.usefixtures("isolate_litellm_state")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_keeps_its_body_metadata_writes_without_copying_the_payload_below(
    call_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    opted_out_logger: Final = _BodyMetadataWritingRecorder(message_logging=False)
    plain_logger: Final = _BodyMetadataRecorder()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[opted_out_logger, plain_logger])
    payload: Final = [{"row": row, "labels": ["a", "b"]} for row in range(3)]
    logging_obj.update_environment_variables(
        model="gpt-5-mini",
        user=None,
        optional_params={},
        litellm_params={
            "litellm_call_id": call_type,
            "metadata": {},
            "proxy_server_request": {"body": {"metadata": {"payload": payload}}},
        },
        custom_llm_provider="openai",
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert len(opted_out_logger.seen) == len(plain_logger.seen) == 1
    assert (opted_out_logger.seen[0][0], plain_logger.seen[0][0]) == (HOOK_NOTE, None)
    assert opted_out_logger.seen[0][1] is payload
    assert plain_logger.seen[0][1] is payload


class _ParentSpan:
    pass


class _ParentSpanRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__(message_logging=False)
        self.seen: tuple[object, ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.seen = (*self.seen, _dict_at(_dict_at(kwargs, "litellm_params"), "metadata")["litellm_parent_otel_span"])

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


@pytest.mark.usefixtures("isolate_litellm_state")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_the_request_parent_span_itself(
    call_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    opted_out_logger: Final = _ParentSpanRecorder()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[opted_out_logger])
    parent_span: Final = _ParentSpan()
    logging_obj.update_environment_variables(
        model="gpt-5-mini",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {"litellm_parent_otel_span": parent_span}},
        custom_llm_provider="openai",
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert len(opted_out_logger.seen) == 1
    assert opted_out_logger.seen[0] is parent_span

class _OptedOutMaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(
            guardrail_name="opted-out-masking-guardrail",
            event_hook=GuardrailEventHooks.logging_only,
            default_on=True,
            message_logging=False,
        )
        self.hook_runs: tuple[str, ...] = ()

    def logging_hook(self, kwargs, result, call_type):
        self.hook_runs = (*self.hook_runs, call_type)
        kwargs["litellm_params"]["metadata"]["hook_note"] = HOOK_NOTE
        return kwargs, result

    async def async_logging_hook(self, kwargs, result, call_type):
        return self.logging_hook(kwargs, result, call_type)


@pytest.mark.usefixtures("isolate_litellm_state")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_guardrail_opted_out_of_message_logging_masks_every_callbacks_logs_with_one_hook_run(
    call_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    guardrail: Final = _OptedOutMaskingGuardrail()
    plain_logger: Final = _MetadataNoteRecorder()
    logging_obj: Final = _logging_with_callbacks(call_type, stream=False, callbacks=[guardrail, plain_logger])
    logging_obj.update_environment_variables(
        model="gpt-5-mini",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {}},
        custom_llm_provider="openai",
    )
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )

    await _log_success(logging_obj, call_type, reply)

    assert (guardrail.hook_runs, plain_logger.seen) == ((call_type,), (("litellm_params.metadata",),))


class _StreamedReplyRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen: tuple[object, ...] = ()

    def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.seen = (*self.seen, response_obj.id)

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


class _StreamedReplyTaggingRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__(message_logging=False)
        self.returned: tuple[object, ...] = ()
        self.seen: tuple[frozenset[int], ...] = ()

    def logging_hook(self, kwargs, result, call_type):
        if not isinstance(result, (ModelResponse, ResponsesAPIResponse)):
            return kwargs, result
        tagged = result.model_copy(update={"id": HOOK_NOTE})
        self.returned = (*self.returned, tagged)
        return kwargs, tagged

    async def async_logging_hook(self, kwargs, result, call_type):
        return self.logging_hook(kwargs, result, call_type)

    def log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        streamed_replies = (kwargs[key] for key in STREAMED_REPLY_KEYS if key in kwargs)
        self.seen = (*self.seen, frozenset(map(id, (response_obj, *streamed_replies))))

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


def _chat_stream_end() -> tuple[object, str]:
    reply: Final = litellm.ModelResponse(
        choices=[litellm.Choices(message=litellm.Message(content="hello", role="assistant"))]
    )
    return reply, reply.id


def _responses_stream_end() -> tuple[object, str]:
    reply: Final = mock_responses_api_response("hello")
    return ResponseCompletedEvent(type="response.completed", response=reply), reply.id


@pytest.mark.usefixtures("isolate_litellm_state")
@pytest.mark.parametrize(
    ("call_type", "stream_end"),
    [
        ("completion", _chat_stream_end),
        ("acompletion", _chat_stream_end),
        ("responses", _responses_stream_end),
        ("aresponses", _responses_stream_end),
    ],
)
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_the_streamed_reply_its_hook_returned(
    call_type: str, stream_end, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    opted_out_logger: Final = _StreamedReplyTaggingRecorder()
    plain_loggers: Final = (_StreamedReplyRecorder(), _StreamedReplyRecorder())
    logging_obj: Final = _logging_with_callbacks(
        call_type, stream=True, callbacks=[plain_loggers[0], opted_out_logger, plain_loggers[1]]
    )
    logging_obj.update_environment_variables(
        model="gpt-5-mini",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {}},
        custom_llm_provider="openai",
    )
    last_event, served_id = stream_end()

    await _log_success(logging_obj, call_type, last_event)

    assert len(opted_out_logger.returned) == 1
    assert (opted_out_logger.seen, tuple(logger.seen for logger in plain_loggers)) == (
        (frozenset({id(opted_out_logger.returned[0])}),),
        ((served_id,), (served_id,)),
    )


WRITTEN_COST: Final = 0.000315
WRITTEN_AT_DELIVERY: Final = "written-at-delivery"


def _dict_at(holder: Mapping[str, object], key: str) -> dict[str, object]:
    value: Final = holder.get(key)
    assert isinstance(value, dict)
    return value


def _request_metadata(kwargs: Mapping[str, object]) -> dict[str, object]:
    return _dict_at(_dict_at(kwargs, "litellm_params"), "metadata")


class _DeliveryWriter(CustomLogger):
    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        _request_metadata(kwargs)["delivery_note"] = WRITTEN_AT_DELIVERY
        _dict_at(kwargs, "standard_logging_object")["response_cost"] = WRITTEN_COST

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


class _DeliveryRecorder(CustomLogger):
    def __init__(self, **kwargs: bool) -> None:
        super().__init__(**kwargs)
        self.seen: tuple[tuple[object, object, object, object], ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        metadata: Final = _request_metadata(kwargs)
        self.seen = (
            *self.seen,
            (
                _dict_at(kwargs, "standard_logging_object").get("response_cost"),
                metadata.get("delivery_note"),
                metadata.get("hook_note"),
                kwargs.get("messages"),
            ),
        )

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


class _HookNotingDeliveryRecorder(_DeliveryRecorder):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        _request_metadata(kwargs)["hook_note"] = HOOK_NOTE
        return kwargs, result

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        return self.logging_hook(kwargs, result, call_type)


class _RaisingHookDeliveryRecorder(_DeliveryRecorder):
    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        raise RuntimeError(HOOK_NOTE)

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        raise RuntimeError(HOOK_NOTE)


def _logging_after_deliveries(call_type: str, *, stream: bool, callbacks: list[CustomLogger]) -> Logging:
    logging_obj: Final = _logging_with_callbacks(call_type, stream=stream, callbacks=callbacks)
    logging_obj.update_environment_variables(
        model="gpt-5-mini",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {}},
        custom_llm_provider="openai",
    )
    return logging_obj


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_the_cost_an_earlier_callback_wrote_into_a_streamed_call(
    call_type: str,
) -> None:
    opted_out_loggers: Final = (
        _DeliveryRecorder(message_logging=False),
        _HookNotingDeliveryRecorder(message_logging=False),
    )
    logging_obj: Final = _logging_after_deliveries(
        call_type, stream=True, callbacks=[_DeliveryWriter(), *opted_out_loggers]
    )
    reply, _ = _chat_stream_end()

    await _log_success(logging_obj, call_type, reply)

    assert tuple(tuple(cost for cost, *_ in logger.seen) for logger in opted_out_loggers) == (
        (WRITTEN_COST,),
        (WRITTEN_COST,),
    )


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_gets_metadata_an_earlier_callback_wrote_and_keeps_its_hook_note(
    call_type: str, stream: bool
) -> None:
    opted_out_logger: Final = _HookNotingDeliveryRecorder(message_logging=False)
    plain_logger: Final = _DeliveryRecorder()
    logging_obj: Final = _logging_after_deliveries(
        call_type, stream=stream, callbacks=[_DeliveryWriter(), opted_out_logger, plain_logger]
    )
    reply, _ = _chat_stream_end()

    await _log_success(logging_obj, call_type, reply)

    assert tuple(tuple(seen[1:3] for seen in logger.seen) for logger in (opted_out_logger, plain_logger)) == (
        ((WRITTEN_AT_DELIVERY, HOOK_NOTE),),
        ((WRITTEN_AT_DELIVERY, None),),
    )


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.asyncio
async def test_logger_opted_out_of_message_logging_whose_hook_raises_still_gets_its_redacted_event(
    call_type: str,
) -> None:
    opted_out_logger: Final = _RaisingHookDeliveryRecorder(message_logging=False)
    plain_logger: Final = _DeliveryRecorder()
    logging_obj: Final = _logging_after_deliveries(call_type, stream=False, callbacks=[opted_out_logger, plain_logger])
    reply, _ = _chat_stream_end()

    await _log_success(logging_obj, call_type, reply)

    assert tuple(tuple(seen[3] for seen in logger.seen) for logger in (opted_out_logger, plain_logger)) == (
        ([{"role": "user", "content": REDACTED_BY_LITELLM}],),
        ([{"role": "user", "content": "hi"}],),
    )


class _OptedOutShadowEvalRecorder(ShadowEvalLogger):
    message_logging = False

    def __init__(self) -> None:
        super().__init__(prisma_provider=lambda: None, jobs_cache=InMemoryCache())
        self.seen: tuple[object, ...] = ()
        self.logged: Final = asyncio.Event()

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
        *,
        guardrail_snapshot: GuardrailRequestSnapshot | None = None,
    ) -> None:
        assert isinstance(response_obj, ModelResponse)
        self.seen = (*self.seen, response_obj.choices[0].message.content)
        self.logged.set()


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_shadow_eval_logger_opted_out_of_message_logging_gets_the_answer_redacted_and_the_next_logger_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    shadow_logger: Final = _OptedOutShadowEvalRecorder()
    compliant_logger: Final = _PromptAndAnswerRecorder()
    monkeypatch.setattr(litellm, "callbacks", [shadow_logger, compliant_logger])

    _ = await litellm.acompletion(
        model="gpt-5-mini", messages=[{"role": "user", "content": "hi"}], mock_response="hello"
    )
    _ = await asyncio.wait_for(asyncio.gather(shadow_logger.logged.wait(), compliant_logger.logged.wait()), timeout=5)

    assert (shadow_logger.seen, compliant_logger.seen) == ((REDACTED_BY_LITELLM,), (("hi", "hello"),))


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_responses_api_reply_without_output_still_reaches_callbacks_when_message_logging_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    recorder: Final = TestCustomLogger()
    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="aresponses",
        start_time=_CALL_TIME,
        litellm_call_id="no-output",
        function_id="no-output",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": "no-output", "metadata": {}},
        custom_llm_provider="openai",
    )
    served: Final = OpenAIResponsesAPIConfig().transform_response_api_response(
        model="gpt-5.6",
        raw_response=httpx.Response(
            200,
            json={
                "id": "resp_no_output",
                "created_at": 1,
                "model": "gpt-5.6",
                "object": "response",
                "status": "completed",
                "usage": {"input_tokens": 15, "output_tokens": 2, "total_tokens": 17},
            },
        ),
        logging_obj=logging_obj,
    )

    await logging_obj.async_success_handler(result=served, start_time=_CALL_TIME, end_time=_CALL_TIME)

    assert recorder.response_obj is not None
    assert recorder.response_obj.model_dump(exclude={"usage"}) == served.model_dump(exclude={"usage"})
    assert recorder.logged_standard_logging_payload is not None
    assert (
        recorder.logged_standard_logging_payload["prompt_tokens"],
        recorder.logged_standard_logging_payload["completion_tokens"],
    ) == (15, 2)


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_responses_api():
    """Test redaction with ResponsesAPIResponse format"""
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger(turn_off_message_logging=True)
    litellm.callbacks = [test_custom_logger]

    response = await litellm.aresponses(
        model="gpt-5-mini",
        input="hi",
        mock_response="This is a test response",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify redaction in ResponsesAPIResponse format
    # The response is now the full ResponsesAPIResponse object with transformed usage
    assert isinstance(standard_logging_payload["response"], dict)
    assert "usage" in standard_logging_payload["response"]
    # Check that usage has been transformed to chat completion format
    assert "prompt_tokens" in standard_logging_payload["response"]["usage"]
    assert "completion_tokens" in standard_logging_payload["response"]["usage"]

    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"

    # Verify that output content is redacted
    assert "output" in standard_logging_payload["response"]
    output_items = standard_logging_payload["response"]["output"]
    for output_item in output_items:
        if "content" in output_item and isinstance(output_item["content"], list):
            for content_item in output_item["content"]:
                if "text" in content_item:
                    assert content_item["text"] == "redacted-by-litellm", (
                        f"Expected redacted text but got: {content_item['text']}"
                    )
    assert "This is a test response" not in json.dumps(standard_logging_payload)
    print(
        "logged standard logging payload for ResponsesAPIResponse",
        json.dumps(standard_logging_payload, indent=2),
    )


def _vector_store_search_details(query_image: Mapping[str, str]) -> dict[str, object]:
    return {
        "query_image": query_image,
        "optional_params": {"query_image": query_image},
        "litellm_params": {"proxy_server_request": {"body": {"query_image": query_image}}},
        "standard_logging_object": {"model_parameters": {"query_image": query_image}, "messages": [], "response": {}},
    }


def test_redaction_removes_a_vector_store_query_image_from_every_logged_copy() -> None:
    details: Final = _vector_store_search_details({"type": "base64", "media_type": "image/jpeg", "data": SECRET})

    perform_redaction(details, result=None)

    assert details["query_image"] == REDACTED_BY_LITELLM
    assert SECRET not in json.dumps(details, default=str)


def test_redaction_removes_a_query_image_sent_inside_extra_body() -> None:
    image: Final = {"type": "base64", "media_type": "image/jpeg", "data": SECRET}
    details: Final[dict[str, object]] = {
        "optional_params": {"extra_body": {"query_image": image}},
        "litellm_params": {"proxy_server_request": {"body": {"extra_body": {"query_image": image}}}},
    }

    perform_redaction(details, result=None)

    assert SECRET not in json.dumps(details, default=str)


@pytest.mark.parametrize("retrieval_query_param", ["retrievalQuery", "retrieval_query"])
def test_redaction_removes_a_raw_retrieval_query_sent_inside_extra_body(retrieval_query_param: str) -> None:
    retrieval_query: Final = {"type": "IMAGE", "image": {"format": "jpeg", "inlineContent": SECRET}}
    details: Final[dict[str, object]] = {
        "litellm_params": {"proxy_server_request": {"body": {"extra_body": {retrieval_query_param: retrieval_query}}}},
    }

    perform_redaction(details, result=None)

    assert SECRET not in json.dumps(details, default=str)


def test_redaction_removes_the_image_from_the_provider_request_copy() -> None:
    retrieval_query: Final = {"type": "IMAGE", "image": {"format": "jpeg", "inlineContent": SECRET}}
    details: Final[dict[str, object]] = {
        "additional_args": {"complete_input_dict": {"retrievalQuery": retrieval_query, "knowledgeBaseId": "kb"}},
    }

    perform_redaction(details, result=None)

    assert SECRET not in json.dumps(details, default=str)
    assert details["additional_args"]["complete_input_dict"]["knowledgeBaseId"] == "kb"


def test_a_callback_opting_out_gets_a_query_image_redacted_outside_the_spend_log_body() -> None:
    details: Final = _vector_store_search_details({"type": "base64", "media_type": "image/jpeg", "data": SECRET})

    perform_redaction(details, result=None, redact_streaming_responses=False)

    logged: Final = {key: details[key] for key in ("query_image", "optional_params", "standard_logging_object")}
    assert SECRET not in json.dumps(logged, default=str)
    assert SECRET in json.dumps(details["litellm_params"], default=str)


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_responses_api_stream():
    """Test redaction with ResponsesAPIResponse format"""
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger(turn_off_message_logging=True)
    litellm.callbacks = [test_custom_logger]

    mocked_response_payload = mock_responses_api_response("This is a test response").model_dump()

    async def mock_post(self, url, headers, timeout, stream=False, **kwargs):
        stream_content = (
            "data: "
            + json.dumps(
                {
                    "type": "response.completed",
                    "response": mocked_response_payload,
                }
            )
            + "\n\ndata: [DONE]\n\n"
        )
        return httpx.Response(
            status_code=200,
            content=stream_content,
            request=httpx.Request("POST", url),
        )

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new=mock_post,
    ):
        response = await litellm.aresponses(
            model="gpt-5-mini",
            input="hi",
            stream=True,
        )

    # Consume the stream
    chunks = []
    async for chunk in response:
        chunks.append(chunk)

    # Wait for async success callback to fire (streaming logs run via asyncio.create_task)
    await asyncio.sleep(0.5)  # Let event loop schedule the create_task'd success handler
    for _ in range(100):  # Up to 10 seconds total
        if test_custom_logger.logged_standard_logging_payload is not None:
            break
        await asyncio.sleep(0.1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify redaction in ResponsesAPIResponse format
    # The streaming response is in ModelResponse format (choices), not ResponsesAPIResponse format (output)
    assert isinstance(standard_logging_payload["response"], dict)
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"

    # Verify that response content is redacted (ModelResponse format)
    if "choices" in standard_logging_payload["response"]:
        # ModelResponse format
        assert standard_logging_payload["response"]["choices"][0]["message"]["content"] == "redacted-by-litellm"
    elif "output" in standard_logging_payload["response"]:
        # ResponsesAPIResponse format
        output_items = standard_logging_payload["response"]["output"]
        for output_item in output_items:
            if "content" in output_item and isinstance(output_item["content"], list):
                for content_item in output_item["content"]:
                    if "text" in content_item:
                        assert content_item["text"] == "redacted-by-litellm", (
                            f"Expected redacted text but got: {content_item['text']}"
                        )
    print(
        "logged standard logging payload for ResponsesAPIResponse stream",
        json.dumps(standard_logging_payload, indent=2),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_responses_api_with_reasoning_summary():
    """Test that reasoning summary in ResponsesAPIResponse output is properly redacted"""
    import litellm
    from litellm.litellm_core_utils.redact_messages import perform_redaction

    response = litellm.ResponsesAPIResponse(
        id="resp_123",
        created_at=1234567890,
        output=[
            {
                "type": "reasoning",
                "id": "rs_123",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": "This is a detailed reasoning summary that should be redacted",
                    }
                ],
            },
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "This is the actual message content",
                        "annotations": [],
                    }
                ],
            },
        ],
        reasoning={"effort": "low", "summary": "auto"},
    )

    model_call_details = {
        "messages": [{"role": "user", "content": "test"}],
        "prompt": "test prompt",
        "input": "test input",
    }

    redacted_result = perform_redaction(model_call_details, response)

    assert isinstance(redacted_result, litellm.ResponsesAPIResponse), (
        "Redaction should preserve the ResponsesAPIResponse type"
    )

    reasoning_item = redacted_result.output[0]
    assert reasoning_item.summary[0].text == "redacted-by-litellm", "Reasoning summary text should be redacted"

    message_item = redacted_result.output[1]
    assert message_item.content[0].text == "redacted-by-litellm", "Message content text should be redacted"

    assert redacted_result.reasoning is None, "Top-level reasoning field should be None"

    assert model_call_details["messages"][0]["content"] == "redacted-by-litellm", "Input messages should be redacted"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_coroutine_objects():
    """Test that redaction handles coroutine objects correctly without pickle errors"""
    from litellm.litellm_core_utils.redact_messages import perform_redaction

    # Test with a coroutine object (simulating streaming response)
    async def mock_async_generator():
        yield {"text": "test response"}

    coroutine = mock_async_generator()

    # This should not raise a pickle error
    result = perform_redaction({}, coroutine)
    assert result == {"text": "redacted-by-litellm"}

    # Test with an async function
    async def mock_async_function():
        return "test"

    async_func = mock_async_function()
    result = perform_redaction({}, async_func)
    assert result == {"text": "redacted-by-litellm"}

    # Test with an object that has __aiter__ method (async generator)
    class MockAsyncGenerator:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    mock_gen = MockAsyncGenerator()
    result = perform_redaction({}, mock_gen)
    assert result == {"text": "redacted-by-litellm"}

    # Test with an object that has __anext__ method (async iterator)
    class MockAsyncIterator:
        def __anext__(self):
            raise StopAsyncIteration

    mock_iter = MockAsyncIterator()
    result = perform_redaction({}, mock_iter)
    assert result == {"text": "redacted-by-litellm"}


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_streaming_response():
    """Test that redaction works correctly with streaming responses that return coroutines"""
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]

    # This simulates the scenario where a streaming response returns a coroutine
    # that would normally cause the pickle error
    response = await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        mock_response="hello",
    )

    # Consume the stream to trigger logging
    chunks = []
    async for chunk in response:
        chunks.append(chunk)

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify that redaction worked without pickle errors
    response = standard_logging_payload["response"]
    assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"
    print(
        "logged standard logging payload for streaming with coroutine handling",
        json.dumps(standard_logging_payload, indent=2),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_disable_redaction_header_responses_api():
    """
    Test that LiteLLM-Disable-Message-Redaction header works for Responses API.

    This test verifies the fix for the issue where the header wasn't respected
    because Responses API uses 'litellm_metadata' instead of 'metadata'.
    """
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]

    # Pass the header via litellm_metadata (as the proxy does for Responses API)
    response = await litellm.aresponses(
        model="gpt-5-mini",
        input="hi",
        mock_response="This is a test response",
        litellm_metadata={"headers": {"litellm-disable-message-redaction": "true"}},
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify that the direct SDK path still honors the explicit header.
    print(
        "logged standard logging payload for ResponsesAPI with disable header",
        json.dumps(standard_logging_payload, indent=2, default=str),
    )

    response = standard_logging_payload["response"]
    assert response["output"][0]["content"][0]["text"] == "This is a test response"
    assert standard_logging_payload["messages"][0]["content"] == "hi"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_metadata_completion_api():
    """
    Test redaction behavior with metadata field for Completion API.

    This test verifies that get_metadata_variable_name_from_kwargs properly
    selects the appropriate metadata field for header detection.
    """
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]

    # When metadata is passed, the system uses get_metadata_variable_name_from_kwargs
    # to determine which field to check. No headers means redaction should happen
    # based on the global setting (litellm.turn_off_message_logging = True)
    response = await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="hello",
        metadata={},
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    print(
        "logged standard logging payload for Completion API with metadata",
        json.dumps(standard_logging_payload, indent=2),
    )

    # Verify the helper function works correctly - with get_metadata_variable_name_from_kwargs,
    # the system checks the appropriate field for headers
    response = standard_logging_payload["response"]
    assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"


def test_redact_standard_logging_payload_redacts_error_provider_specific_fields() -> None:
    from typing import Final

    from litellm.litellm_core_utils.redact_messages import redacted_standard_logging_payload

    payload: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": "secret prompt"}],
        "error_information": {
            "error_code": "400",
            "error_class": "ContentPolicyViolationError",
            "error_message": "Filtered",
            "provider_specific_fields": {
                "innererror": {"code": "ContentFiltered"},
                "input": [{"content": "secret prompt"}],
                "request": json.dumps({"messages": [{"role": "user", "content": "encoded prompt"}]}),
            },
        },
    }
    redacted: Final = redacted_standard_logging_payload(payload)
    error_info: Final = redacted["error_information"]
    assert isinstance(error_info, dict)
    provider_fields: Final = error_info["provider_specific_fields"]
    assert isinstance(provider_fields, dict)
    assert provider_fields["innererror"] == {"code": "ContentFiltered"}
    assert provider_fields["input"] == "REDACTED_BY_LITELM"
    assert "encoded prompt" not in str(provider_fields["request"])
    assert json.loads(str(provider_fields["request"]))["messages"] == "REDACTED_BY_LITELM"



def _failure_payload_with_provider_fields(provider_fields: dict[str, object]) -> dict[str, object]:
    return {
        "messages": [{"role": "user", "content": "secret prompt"}],
        "error_information": {
            "error_code": "403",
            "error_class": "PermissionDeniedError",
            "error_message": "Input was flagged",
            "provider_specific_fields": provider_fields,
        },
    }


def test_redact_standard_logging_payload_redacts_moderation_flagged_input() -> None:
    from typing import Final

    from litellm.litellm_core_utils.redact_messages import redacted_standard_logging_payload

    redacted: Final = redacted_standard_logging_payload(
        _failure_payload_with_provider_fields(
            {"metadata": {"reasons": ["harassment"], "flagged_input": "secret prompt", "model_slug": "m"}}
        )
    )
    error_info: Final = redacted["error_information"]
    assert isinstance(error_info, dict)
    assert error_info["provider_specific_fields"] == {
        "metadata": {"reasons": ["harassment"], "flagged_input": "REDACTED_BY_LITELM", "model_slug": "m"}
    }


@pytest.mark.parametrize(
    "raw",
    [
        '{"detail":[{"type":"enum","msg":"Rôle invalide","input":"secret prompt"}]}',
        '{"detail": [{"type": "enum", "msg": "R\\u00f4le invalide", "input": "secret prompt"}]}',
    ],
)
def test_redact_standard_logging_payload_keeps_provider_json_string_format(raw: str) -> None:
    from typing import Final

    from litellm.litellm_core_utils.redact_messages import redacted_standard_logging_payload

    redacted: Final = redacted_standard_logging_payload(_failure_payload_with_provider_fields({"metadata": {"raw": raw}}))
    error_info: Final = redacted["error_information"]
    assert isinstance(error_info, dict)
    assert error_info["provider_specific_fields"] == {
        "metadata": {"raw": raw.replace('"secret prompt"', '"REDACTED_BY_LITELM"')}
    }


@pytest.mark.parametrize(
    ("provider_fields", "expected"),
    [
        ({"errors": ['{"input":"secret prompt"}']}, {"errors": ['{"input":"REDACTED_BY_LITELM"}']}),
        ({"metadata": {"raw": '[{"input":"secret prompt"}]'}}, {"metadata": {"raw": '[{"input":"REDACTED_BY_LITELM"}]'}}),
    ],
    ids=["json-string-in-list", "top-level-json-array-string"],
)
def test_redact_standard_logging_payload_redacts_prompts_in_json_strings(
    provider_fields: dict[str, object], expected: dict[str, object]
) -> None:
    from typing import Final

    from litellm.litellm_core_utils.redact_messages import redacted_standard_logging_payload

    redacted: Final = redacted_standard_logging_payload(_failure_payload_with_provider_fields(provider_fields))
    error_info: Final = redacted["error_information"]
    assert isinstance(error_info, dict)
    assert error_info["provider_specific_fields"] == expected


def test_redact_standard_logging_payload_keeps_json_string_without_prompt_unchanged() -> None:
    from typing import Final

    from litellm.litellm_core_utils.redact_messages import redacted_standard_logging_payload

    raw: Final = '{\n  "detail": "bad role",\n  "temperature": 1e-7\n}'
    redacted: Final = redacted_standard_logging_payload(_failure_payload_with_provider_fields({"metadata": {"raw": raw}}))
    error_info: Final = redacted["error_information"]
    assert isinstance(error_info, dict)
    assert error_info["provider_specific_fields"] == {"metadata": {"raw": raw}}
