import copy
import logging
from typing import Final
from unittest.mock import patch

import httpx
import pytest

import litellm
from litellm.cost.shared.tool_call_cost_tracking import (
    StandardBuiltInToolCostTracking,
)
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.groq.chat.transformation import (
    GroqChatCompletionStreamingHandler,
    GroqChatConfig,
)
from litellm.utils import get_optional_params

WEB_SEARCH_MODELS = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-safeguard-20b",
)

COMPOUND_MODELS = ("compound", "compound-mini", "groq/compound", "groq/compound-mini")

# Groq answers 400 for each of these at any value on every chat model it serves
# (checked 2026-12-23 on openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.8-27b and allam-2-7b)
PARAMS_GROQ_REJECTS: Final = (
    ("prompt_cache_key", "session-abc"),
    ("prompt_cache_retention", "24h"),
    ("safety_identifier", "user-1"),
    ("modalities", ["text"]),
    ("audio", {"voice": "alloy", "format": "wav"}),
    ("prediction", {"type": "content", "content": "hi"}),
    ("top_logprobs", 0),
)
# Groq answers 400 for these values but 200 for logprobs=false, logit_bias={}, store=false and n=1 (checked 2026-12-23)
VALUES_GROQ_REFUSES: Final = (
    ("logprobs", True),
    ("logprobs", 1),
    ("logit_bias", {"1": 1}),
    ("n", 2),
    ("n", 2.0),
    ("store", True),
)


@pytest.mark.parametrize("param, value", PARAMS_GROQ_REJECTS + VALUES_GROQ_REFUSES)
def test_groq_drops_a_field_it_rejects_with_drop_params(param: str, value: object):
    optional_params = get_optional_params(
        model="openai/gpt-oss-120b", custom_llm_provider="groq", drop_params=True, **{param: value}
    )
    assert param not in optional_params


@pytest.mark.parametrize("param, value", PARAMS_GROQ_REJECTS)
def test_groq_raises_on_a_field_it_rejects_without_drop_params(param: str, value: object):
    with pytest.raises(litellm.UnsupportedParamsError):
        get_optional_params(
            model="openai/gpt-oss-120b", custom_llm_provider="groq", drop_params=False, **{param: value}
        )


@pytest.mark.parametrize("param, value", VALUES_GROQ_REFUSES)
def test_groq_still_sends_a_refused_value_without_drop_params(param: str, value: object):
    optional_params = get_optional_params(
        model="openai/gpt-oss-120b", custom_llm_provider="groq", drop_params=False, **{param: value}
    )
    assert optional_params[param] == value


def test_groq_drops_a_refused_value_when_drop_params_is_set_globally(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "drop_params", True)
    optional_params = get_optional_params(
        model="openai/gpt-oss-120b", custom_llm_provider="groq", logprobs=True, n=2
    )
    assert "logprobs" not in optional_params
    assert "n" not in optional_params


def test_groq_sends_a_refused_value_the_caller_allows_even_with_drop_params():
    optional_params = get_optional_params(
        model="openai/gpt-oss-120b",
        custom_llm_provider="groq",
        drop_params=True,
        logprobs=True,
        allowed_openai_params=["logprobs"],
    )
    assert optional_params["logprobs"] is True


def test_groq_drops_a_refused_value_without_restoring_what_the_json_workaround_removed():
    optional_params = get_optional_params(
        model="llama-3.3-70b-versatile",
        custom_llm_provider="groq",
        drop_params=True,
        logprobs=True,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "test", "schema": {"type": "object", "properties": {"name": {"type": "string"}}}},
        },
    )
    assert "logprobs" not in optional_params
    assert "response_format" not in optional_params
    assert optional_params["tools"][0]["function"]["name"] == "json_tool_call"


# Groq answers 200 for these values (checked 2026-12-23), though it refuses logprobs=true and a non-empty logit_bias
@pytest.mark.parametrize("param, value", [("store", False), ("logprobs", False), ("logit_bias", {})])
def test_groq_still_sends_values_it_accepts(param: str, value: object):
    optional_params = get_optional_params(
        model="openai/gpt-oss-120b", custom_llm_provider="groq", drop_params=True, **{param: value}
    )
    assert optional_params[param] == value


class TestGroqWebSearchOptions:
    @pytest.mark.parametrize("model", WEB_SEARCH_MODELS + COMPOUND_MODELS)
    def test_supported_on_search_capable_models(self, model: str):
        assert "web_search_options" in GroqChatConfig().get_supported_openai_params(model)

    def test_not_supported_on_other_models(self):
        assert "web_search_options" not in GroqChatConfig().get_supported_openai_params("llama-3.3-70b-versatile")

    @pytest.mark.parametrize("web_search_options", [{"search_context_size": "high"}, {}])
    def test_translates_to_browser_search_tool(self, web_search_options: dict):
        optional_params = get_optional_params(
            model="openai/gpt-oss-20b",
            custom_llm_provider="groq",
            web_search_options=web_search_options,
        )
        assert optional_params["tools"] == [{"type": "browser_search"}]
        assert "web_search_options" not in optional_params

    def test_no_duplicate_browser_search_tool(self):
        optional_params = get_optional_params(
            model="openai/gpt-oss-20b",
            custom_llm_provider="groq",
            web_search_options={"search_context_size": "high"},
            tools=[{"type": "browser_search"}],
        )
        assert optional_params["tools"] == [{"type": "browser_search"}]

    def test_caller_function_tools_preserved(self):
        function_tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        optional_params = get_optional_params(
            model="openai/gpt-oss-20b",
            custom_llm_provider="groq",
            web_search_options={},
            tools=[function_tool],
        )
        assert optional_params["tools"] == [function_tool, {"type": "browser_search"}]

    def test_unsupported_model_drops_param_with_drop_params(self):
        optional_params = get_optional_params(
            model="llama-3.3-70b-versatile",
            custom_llm_provider="groq",
            web_search_options={"search_context_size": "high"},
            drop_params=True,
        )
        assert "web_search_options" not in optional_params
        assert "tools" not in optional_params

    def test_unsupported_model_raises_without_drop_params(self):
        with pytest.raises(litellm.UnsupportedParamsError):
            get_optional_params(
                model="llama-3.3-70b-versatile",
                custom_llm_provider="groq",
                web_search_options={"search_context_size": "high"},
                drop_params=False,
            )

    @pytest.mark.parametrize("model", COMPOUND_MODELS)
    def test_compound_injects_no_tool(self, model: str):
        optional_params = get_optional_params(
            model=model,
            custom_llm_provider="groq",
            web_search_options={"search_context_size": "high"},
        )
        assert "web_search_options" not in optional_params
        assert "tools" not in optional_params

    def test_ignored_fields_logged_as_info(self, caplog: pytest.LogCaptureFixture):
        with caplog.at_level(logging.INFO, logger="LiteLLM"):
            get_optional_params(
                model="openai/gpt-oss-20b",
                custom_llm_provider="groq",
                web_search_options={"search_context_size": "high", "user_location": {"type": "approximate"}},
            )
        ignored_fields_records = tuple(
            record
            for record in caplog.records
            if "search_context_size" in record.message and "user_location" in record.message
        )
        assert len(ignored_fields_records) == 1
        assert ignored_fields_records[0].levelno == logging.INFO
        assert "enabled" in ignored_fields_records[0].message

    def test_empty_options_log_nothing(self, caplog: pytest.LogCaptureFixture):
        with caplog.at_level(logging.INFO, logger="LiteLLM"):
            get_optional_params(
                model="openai/gpt-oss-20b",
                custom_llm_provider="groq",
                web_search_options={},
            )
        assert not [record for record in caplog.records if "web_search_options" in record.message]


def _searched_groq_response(executed_tools: list | None) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "openai/gpt-oss-20b",
        "service_tier": "auto",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Top headline: example",
                    **({"executed_tools": executed_tools} if executed_tools is not None else {}),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    }


EXECUTED_TOOLS_THREE_SEARCHES_TWO_OPENS = [
    {"name": "browser.search", "type": "browser_search"},
    {"name": "browser.open", "type": "function"},
    {"name": "browser.search", "type": "browser_search"},
    {"type": "browser_search"},
    {"name": "browser.open", "type": "browser_search"},
    {"name": "browser.find", "type": "browser.find"},
]

EXECUTED_TOOLS_OPENS_ONLY = [
    {"name": "browser.open", "type": "browser.open"},
    {"name": "browser.open", "type": "function"},
    {"name": "browser.find", "type": "browser.find"},
]


def _groq_completion_with_mocked_response(response_json: dict) -> litellm.ModelResponse:
    client = HTTPHandler()
    fake_response = httpx.Response(
        status_code=200,
        json=response_json,
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )
    with patch.object(client, "post", return_value=fake_response):
        return litellm.completion(
            model="groq/openai/gpt-oss-20b",
            messages=[{"role": "user", "content": "hi"}],
            web_search_options={"search_context_size": "high"},
            api_key="fake-key",
            client=client,
        )


class TestGroqWebSearchUsageSignal:
    @pytest.mark.parametrize(
        "executed_tools, expected_searches, expected_opens",
        [
            (EXECUTED_TOOLS_THREE_SEARCHES_TWO_OPENS, 3, 2),
            (EXECUTED_TOOLS_OPENS_ONLY, 0, 2),
        ],
    )
    def test_counts_actions_into_usage(self, executed_tools: list, expected_searches: int, expected_opens: int):
        response = _groq_completion_with_mocked_response(_searched_groq_response(executed_tools))
        assert response.usage.server_tool_use.web_search_requests == expected_searches
        assert response.usage.server_tool_use.browser_open_requests == expected_opens

    def test_no_signal_without_executed_tools(self):
        response = _groq_completion_with_mocked_response(_searched_groq_response(None))
        assert getattr(response.usage, "server_tool_use", None) is None

    def test_malformed_executed_tools_skips_billing_without_breaking_response(self):
        response = _groq_completion_with_mocked_response(
            _searched_groq_response(["not-a-dict", {"name": {"nested": "junk"}}])
        )
        assert response.choices[0].message.content == "Top headline: example"
        assert getattr(response.usage, "server_tool_use", None) is None

    def test_response_without_usage_is_left_untouched(self):
        model_response = litellm.ModelResponse()
        GroqChatConfig()._add_web_search_usage(model_response=model_response)
        assert getattr(model_response, "usage", None) is None


def test_reply_without_service_tier_is_reported_as_auto():
    reply_without_tier: Final = {k: v for k, v in _searched_groq_response(None).items() if k != "service_tier"}
    response: Final = _groq_completion_with_mocked_response(reply_without_tier)
    assert response.service_tier == "auto"
    assert response.choices[0].message.content == "Top headline: example"


@pytest.mark.parametrize(
    "model",
    ["groq/qwen/qwen3.8-27b", "groq/openai/gpt-oss-20b", "groq/openai/gpt-oss-120b"],
)
def test_reasoning_effort_in_supported_params(model):
    """Test that reasoning_effort is in the list of supported parameters for Groq"""
    supported_params = GroqChatConfig().get_supported_openai_params(model=model)
    assert "reasoning_effort" in supported_params


class TestGroqStructuredOutputs:
    """
    Tests for Groq structured outputs handling.
    Related issues:
    - https://github.com/BerriAI/litellm/issues/11001
    - https://github.com/openai/openai-agents-python/issues/2140
    """

    def test_structured_output_with_tools_raises_error_for_non_native_models(self):
        """
        Test that using structured outputs + tools with models that don't support
        native json_schema raises a clear error message.

        Groq does not support structured outputs + tools together.
        See: https://console.groq.com/docs/structured-outputs
        "Streaming and tool use are not currently supported with Structured Outputs"
        """
        config = GroqChatConfig()


        model = "llama-3.3-70b-versatile"

        non_default_params = {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test",
                    "schema": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                    },
                },
            },
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        }

        with pytest.raises(litellm.BadRequestError) as exc_info:
            config.map_openai_params(
                non_default_params=non_default_params,
                optional_params={},
                model=model,
                drop_params=False,
            )

        assert "does not support native structured outputs" in str(exc_info.value)
        assert "incompatible with user-provided tools" in str(exc_info.value)

    def test_structured_output_without_tools_uses_workaround_for_non_native_models(
        self,
    ):
        """
        Test that structured outputs without tools works using the json_tool_call workaround
        for models that don't support native json_schema.
        """
        config = GroqChatConfig()

        model = "llama-3.3-70b-versatile"

        non_default_params = {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test",
                    "schema": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                    },
                },
            }
        }

        result = config.map_openai_params(
            non_default_params=non_default_params,
            optional_params={},
            model=model,
            drop_params=False,
        )


        assert "tools" in result
        assert len(result["tools"]) == 1
        assert result["tools"][0]["function"]["name"] == "json_tool_call"
        assert result["tool_choice"]["function"]["name"] == "json_tool_call"
        assert result.get("json_mode") is True

    def test_structured_output_passes_through_for_native_models(self):
        """
        Test that structured outputs pass through directly for models that
        support native json_schema (e.g., gpt-oss-120b).
        """
        config = GroqChatConfig()


        model = "openai/gpt-oss-120b"

        non_default_params = {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test",
                    "schema": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                    },
                },
            }
        }

        result = config.map_openai_params(
            non_default_params=non_default_params,
            optional_params={},
            model=model,
            drop_params=False,
        )



        assert result.get("json_mode") is not True

        if "tools" in result:
            tool_names = [t.get("function", {}).get("name") for t in result["tools"]]
            assert "json_tool_call" not in tool_names


class TestGroqReasoning:
    """
    Tests for Groq reasoning field mapping.

    Groq returns 'reasoning' field in delta, but LiteLLM expects 'reasoning_content'.
    """

    def test_reasoning_field_mapping_in_streaming_chunks(self):
        """
        Test that Groq's 'reasoning' field in streaming chunks is properly mapped
        to LiteLLM's 'reasoning_content' field.
        """
        handler = GroqChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )


        groq_chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1769511767,
            "model": "qwen/qwen3-32b",
            "choices": [
                {
                    "delta": {
                        "reasoning": "This is reasoning content",
                        "role": None,
                    },
                    "finish_reason": None,
                    "index": 0,
                }
            ],
        }


        parsed_chunk = handler.chunk_parser(groq_chunk)


        assert (
            parsed_chunk.choices[0].delta.reasoning_content
            == "This is reasoning content"
        )

        assert not hasattr(parsed_chunk.choices[0].delta, "reasoning")

    def test_reasoning_field_not_present(self):
        """
        Test that chunks without reasoning field still work correctly.
        """
        handler = GroqChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )


        groq_chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1769511767,
            "model": "qwen/qwen3-32b",
            "choices": [
                {
                    "delta": {
                        "content": "Regular content",
                        "role": "assistant",
                    },
                    "finish_reason": None,
                    "index": 0,
                }
            ],
        }


        parsed_chunk = handler.chunk_parser(groq_chunk)


        assert parsed_chunk.choices[0].delta.content == "Regular content"
        assert parsed_chunk.choices[0].delta.role == "assistant"

        assert not hasattr(parsed_chunk.choices[0].delta, "reasoning_content")

    def test_reasoning_with_tool_calls(self):
        """
        Test that reasoning field is properly mapped even when tool_calls are present.
        """
        handler = GroqChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )


        groq_chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1769511767,
            "model": "qwen/qwen3-32b",
            "choices": [
                {
                    "delta": {
                        "reasoning": "Reasoning before tool call",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_123",
                                "function": {
                                    "name": "test_function",
                                    "arguments": "{}",
                                },
                                "type": "function",
                            }
                        ],
                    },
                    "finish_reason": None,
                    "index": 0,
                }
            ],
        }


        parsed_chunk = handler.chunk_parser(groq_chunk)


        assert (
            parsed_chunk.choices[0].delta.reasoning_content
            == "Reasoning before tool call"
        )

        assert parsed_chunk.choices[0].delta.tool_calls is not None
        assert len(parsed_chunk.choices[0].delta.tool_calls) == 1
        assert (
            parsed_chunk.choices[0].delta.tool_calls[0]["function"]["name"]
            == "test_function"
        )


def test_tool_search_reply_sent_to_groq_drops_litellm_response_fields():
    tool_search_reply = {
        "role": "assistant",
        "content": "",
        "reasoning_items": [{"type": "reasoning", "id": "rs_1", "summary": []}],
        "provider_specific_fields": {"tool_search_items": [{"type": "tool_search_call", "id": "ts_1"}]},
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                "provider_specific_fields": {"namespace": "weather"},
            }
        ],
    }
    request = GroqChatConfig().transform_request(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "user", "content": "Weather in Paris?"},
            tool_search_reply,
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert request["messages"][1] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
            }
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("with_tool_call", [False, True])
async def test_streamed_reasoning_reply_can_be_replayed(is_async: bool, with_tool_call: bool) -> None:
    tool_calls: Final = [
        {
            "index": 0,
            "id": "call_weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
        }
    ]
    handler: Final = GroqChatCompletionStreamingHandler(streaming_response=iter(()), sync_stream=True)
    chunk: Final = handler.chunk_parser(
        {
            "id": "chatcmpl-reasoning",
            "object": "chat.completion.chunk",
            "created": 1769511767,
            "model": "openai/gpt-oss-20b",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "reasoning": "I should check the weather.",
                        "content": "" if with_tool_call else "Hello there!",
                        **({"tool_calls": tool_calls} if with_tool_call else {}),
                    },
                    "finish_reason": "tool_calls" if with_tool_call else "stop",
                }
            ],
        }
    )
    reply: Final = litellm.stream_chunk_builder([chunk]).choices[0].message
    assert reply.reasoning_content == "I should check the weather."
    history: Final = [reply.model_dump(exclude_none=True)]
    config: Final = GroqChatConfig()

    if is_async:
        replayed = await config._transform_messages(messages=history, model="openai/gpt-oss-20b", is_async=True)
    else:
        replayed = config._transform_messages(messages=history, model="openai/gpt-oss-20b", is_async=False)

    assert replayed == [
        {
            "role": "assistant",
            "content": "" if with_tool_call else "Hello there!",
            **(
                {
                    "tool_calls": [
                        {
                            "id": "call_weather",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                        }
                    ]
                }
                if with_tool_call
                else {}
            ),
        }
    ]
    assert reply.reasoning_content == "I should check the weather."


def test_groq_request_drops_null_assistant_fields_without_touching_the_callers_messages() -> None:
    messages: Final = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello", "function_call": None, "tool_calls": None},
        {"role": "user", "content": "Again"},
    ]
    messages_before: Final = copy.deepcopy(messages)

    body: Final = GroqChatConfig().transform_request(
        model="openai/gpt-oss-120b", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert body["messages"][1] == {"role": "assistant", "content": "Hello"}
    assert messages == messages_before


class TestGroqReasoningParams:
    """Tests for Groq reasoning_effort and reasoning_format handling (Issue #49875)."""

    @pytest.mark.parametrize(
        "model",
        [
            "groq/qwen/qwen3.8-27b",
            "groq/openai/gpt-oss-120b",
            "groq/openai/gpt-oss-20b",
        ],
    )
    def test_reasoning_format_in_supported_params_for_reasoning_models(self, model: str):
        config = GroqChatConfig()
        supported = config.get_supported_openai_params(model=model)
        assert "reasoning_format" in supported

    def test_reasoning_format_not_in_supported_params_for_non_reasoning_models(self):
        config = GroqChatConfig()
        supported = config.get_supported_openai_params(model="llama-3.3-70b-versatile")
        assert "reasoning_format" not in supported

    def test_reasoning_effort_not_in_supported_params_when_disabled_in_catalog(self):
        config = GroqChatConfig()
        with (
            patch("litellm.supports_reasoning", return_value=True),
            patch("litellm.utils.get_model_info", return_value={"supports_reasoning_effort": False}),
        ):
            supported = config.get_supported_openai_params(model="groq/custom-reasoning-only")
        assert "reasoning_format" in supported
        assert "reasoning_effort" not in supported

    def test_reasoning_effort_raises_without_drop_params_when_disabled(self):
        config = GroqChatConfig()
        with patch("litellm.utils.get_model_info", return_value={"supports_reasoning_effort": False}):
            with pytest.raises(litellm.UnsupportedParamsError) as exc_info:
                config.map_openai_params(
                    non_default_params={"reasoning_effort": "low"},
                    optional_params={},
                    model="groq/custom-reasoning-only",
                    drop_params=False,
                )
        assert "reasoning_effort is not supported" in str(exc_info.value)

    def test_reasoning_effort_dropped_with_drop_params_when_disabled(self):
        config = GroqChatConfig()
        optional_params = {}
        with patch("litellm.utils.get_model_info", return_value={"supports_reasoning_effort": False}):
            result = config.map_openai_params(
                non_default_params={"reasoning_effort": "low"},
                optional_params=optional_params,
                model="groq/custom-reasoning-only",
                drop_params=True,
            )
        assert "reasoning_effort" not in result

    @pytest.mark.parametrize("format_value", ["raw", "parsed", "hidden"])
    def test_reasoning_format_maps_to_optional_params(self, format_value: str):
        config = GroqChatConfig()
        optional_params = {}
        result = config.map_openai_params(
            non_default_params={"reasoning_format": format_value},
            optional_params=optional_params,
            model="groq/deepseek-r1-distill-llama-70b",
            drop_params=False,
        )
        assert result.get("reasoning_format") == format_value
