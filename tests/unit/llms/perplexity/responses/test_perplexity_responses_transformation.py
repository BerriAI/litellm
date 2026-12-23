"""
Tests for Perplexity Responses API transformation

Tests the PerplexityResponsesConfig class that handles Perplexity-specific
transformations for the Agent API (Responses API).

Source: litellm/llms/perplexity/responses/transformation.py
"""

import asyncio
import json
from typing import Final

import httpx
import pytest
import respx
from fastapi.encoders import jsonable_encoder

import litellm
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    LiteLLMResponsesTransformationHandler,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.perplexity.responses.transformation import PerplexityResponsesConfig
from litellm.llms.vertex_ai.gemini.web_search_calls import gemini_web_search_calls
from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import Choices, LlmProviders, ModelResponse, Usage
from litellm.utils import ProviderConfigManager

_SUCCESS_RESPONSE: Final[dict[str, object]] = {
    "id": "resp_moderation_test",
    "object": "response",
    "created_at": 1700000000,
    "status": "completed",
    "model": "openai/gpt-5.2",
    "output": [],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}


class TestPerplexityResponsesTransformation:
    """Test Perplexity Responses API configuration and transformations"""

    def test_function_tool_passthrough(self):
        """Function tools with name/description/parameters are preserved"""
        config = PerplexityResponsesConfig()

        params = ResponsesAPIOptionalRequestParams(
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {"type": "string"},
                                "unit": {
                                    "type": "string",
                                    "enum": ["celsius", "fahrenheit"],
                                },
                            },
                        },
                    },
                }
            ]
        )

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="perplexity/openai/gpt-5.2",
            drop_params=False,
        )

        assert "tools" in result
        assert len(result["tools"]) == 1
        assert result["tools"][0]["type"] == "function"
        assert result["tools"][0]["function"]["name"] == "get_weather"
        assert result["tools"][0]["function"]["description"] == "Get the current weather"
        assert "parameters" in result["tools"][0]["function"]

    def test_web_search_tool_passthrough(self):
        """web_search tools are passed through unchanged"""
        config = PerplexityResponsesConfig()

        params = ResponsesAPIOptionalRequestParams(tools=[{"type": "web_search"}])

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="perplexity/openai/gpt-5.2",
            drop_params=False,
        )

        assert "tools" in result
        assert len(result["tools"]) == 1
        assert result["tools"][0]["type"] == "web_search"

    def test_fetch_url_tool_passthrough(self):
        """fetch_url tools are passed through"""
        config = PerplexityResponsesConfig()

        params = ResponsesAPIOptionalRequestParams(tools=[{"type": "fetch_url"}])

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="perplexity/openai/gpt-5.2",
            drop_params=False,
        )

        assert "tools" in result
        assert len(result["tools"]) == 1
        assert result["tools"][0]["type"] == "fetch_url"

    def test_mixed_tools_function_and_web_search(self):
        """Mixed function and web_search tools are transformed correctly"""
        config = PerplexityResponsesConfig()

        params = ResponsesAPIOptionalRequestParams(
            tools=[
                {"type": "web_search"},
                {
                    "type": "function",
                    "function": {
                        "name": "custom_tool",
                        "description": "A custom tool",
                        "parameters": {"type": "object"},
                    },
                },
            ]
        )

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="perplexity/openai/gpt-5.2",
            drop_params=False,
        )

        assert len(result["tools"]) == 2
        assert result["tools"][0]["type"] == "web_search"
        assert result["tools"][1]["type"] == "function"
        assert result["tools"][1]["function"]["name"] == "custom_tool"

    def test_tool_choice_mapping(self):
        """tool_choice passes through"""
        config = PerplexityResponsesConfig()

        params = ResponsesAPIOptionalRequestParams(tool_choice="required", temperature=0.7)

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="perplexity/openai/gpt-5.2",
            drop_params=False,
        )

        assert result.get("tool_choice") == "required"

    def test_parallel_tool_calls(self):
        """parallel_tool_calls passes through"""
        config = PerplexityResponsesConfig()

        params = ResponsesAPIOptionalRequestParams(parallel_tool_calls=True, temperature=0.7)

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="perplexity/openai/gpt-5.2",
            drop_params=False,
        )

        assert result.get("parallel_tool_calls") is True

    def test_max_tool_calls_mapping(self):
        """max_tool_calls passes through"""
        config = PerplexityResponsesConfig()

        params = ResponsesAPIOptionalRequestParams(max_tool_calls=5, temperature=0.7)

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="perplexity/openai/gpt-5.2",
            drop_params=False,
        )

        assert result.get("max_tool_calls") == 5

    def test_text_passthrough(self):
        """text param passes through as-is (Perplexity accepts Open Responses format directly)"""
        config = PerplexityResponsesConfig()

        text_value = {
            "format": {
                "type": "json_schema",
                "name": "weather_response",
                "schema": {
                    "type": "object",
                    "properties": {"temp": {"type": "number"}},
                },
                "strict": True,
            }
        }

        params = ResponsesAPIOptionalRequestParams(
            text=text_value,
            temperature=0.7,
        )

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="perplexity/openai/gpt-5.2",
            drop_params=False,
        )

        assert "text" in result
        assert result["text"] == text_value
        assert "response_format" not in result

    def test_previous_response_id(self):
        """previous_response_id passes through"""
        config = PerplexityResponsesConfig()

        params = ResponsesAPIOptionalRequestParams(
            previous_response_id="resp_abc123",
            temperature=0.7,
        )

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="perplexity/openai/gpt-5.2",
            drop_params=False,
        )

        assert result.get("previous_response_id") == "resp_abc123"

    def test_store_background_truncation(self):
        """Lifecycle params pass through"""
        config = PerplexityResponsesConfig()

        params = ResponsesAPIOptionalRequestParams(
            store=True,
            background=False,
            truncation="auto",
            temperature=0.7,
        )

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="perplexity/openai/gpt-5.2",
            drop_params=False,
        )

        assert result.get("store") is True
        assert result.get("background") is False
        assert result.get("truncation") == "auto"

    def test_metadata_safety_identifier_user(self):
        """Metadata params pass through"""
        config = PerplexityResponsesConfig()

        params = ResponsesAPIOptionalRequestParams(
            metadata={"request_id": "req_123"},
            safety_identifier="safety_123",
            user="user_456",
            temperature=0.7,
        )

        result = config.map_openai_params(
            response_api_optional_params=params,
            model="perplexity/openai/gpt-5.2",
            drop_params=False,
        )

        assert result.get("metadata") == {"request_id": "req_123"}
        assert result.get("safety_identifier") == "safety_123"
        assert result.get("user") == "user_456"

    def test_all_supported_params_declared(self):
        """get_supported_openai_params returns Perplexity-specific restricted list"""
        config = PerplexityResponsesConfig()
        supported = config.get_supported_openai_params("perplexity/openai/gpt-5.2")

        # Perplexity Responses API supports a restricted set of params
        # Ref: https://docs.perplexity.ai/api-reference/responses-post
        expected = [
            "max_output_tokens",
            "stream",
            "temperature",
            "top_p",
            "tools",
            "reasoning",
            "instructions",
            "models",
        ]

        for param in expected:
            assert param in supported, f"Missing supported param: {param}"

    def test_cost_dict_to_float_via_validator(self):
        """Perplexity cost dict is parsed by generic ResponseAPIUsage.parse_cost validator"""
        from litellm.types.llms.openai import ResponseAPIUsage

        usage = ResponseAPIUsage(
            input_tokens=100,
            output_tokens=200,
            total_tokens=300,
            cost={
                "currency": "USD",
                "input_cost": 0.0001,
                "output_cost": 0.0002,
                "total_cost": 0.0003,
            },
        )

        assert usage.input_tokens == 100
        assert usage.output_tokens == 200
        assert usage.total_tokens == 300
        assert usage.cost == 0.0003

    def test_cost_float_passthrough_via_validator(self):
        """Cost already float passes through validator unchanged"""
        from litellm.types.llms.openai import ResponseAPIUsage

        usage = ResponseAPIUsage(
            input_tokens=100,
            output_tokens=200,
            total_tokens=300,
            cost=0.0005,
        )

        assert usage.cost == 0.0005

    def test_preset_handling(self):
        """Preset model names work"""
        config = PerplexityResponsesConfig()

        data = config.transform_responses_api_request(
            model="preset/pro-search",
            input="What is AI?",
            response_api_optional_request_params={"temperature": 0.7},
            litellm_params={},
            headers={},
        )

        assert data["preset"] == "pro-search"
        assert data["input"] == "What is AI?"
        assert "temperature" in data

    def test_preset_handling_list_input(self):
        """Preset with list input preserves type field"""
        config = PerplexityResponsesConfig()

        list_input = [
            {"type": "message", "role": "user", "content": "What is AI?"},
        ]

        data = config.transform_responses_api_request(
            model="preset/pro-search",
            input=list_input,
            response_api_optional_request_params={"temperature": 0.7},
            litellm_params={},
            headers={},
        )

        assert data["preset"] == "pro-search"
        assert isinstance(data["input"], list)
        assert data["input"][0]["type"] == "message"
        assert data["input"][0]["role"] == "user"

    @pytest.mark.parametrize("model", ["preset/pro-search", "perplexity/openai/gpt-6.2-sol"])
    def test_resent_gemini_web_searches_are_not_sent(self, model: str) -> None:
        config: Final = PerplexityResponsesConfig()
        follow_up: Final = {"type": "message", "role": "user", "content": "Which fruit?"}
        search: Final = gemini_web_search_calls("resp_1", ["persimmon tree"])[0].model_dump()

        with_search: Final = config.transform_responses_api_request(
            model=model,
            input=[search, follow_up],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        text_only: Final = config.transform_responses_api_request(
            model=model,
            input=[follow_up],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert with_search == text_only

    def test_preset_drops_a_set_created_by_under_drop_params(self):
        tool_output: Final = {"type": "function_call_output", "call_id": "call_1", "output": "sunny"}

        data: Final = PerplexityResponsesConfig().transform_responses_api_request(
            model="preset/pro-search",
            input=[{**tool_output, "created_by": "user_1"}],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(drop_params=True),
            headers={},
        )

        assert data["input"] == [tool_output]

    def test_non_preset_list_input(self):
        """Non-preset with list input preserves type field"""
        config = PerplexityResponsesConfig()

        list_input = [
            {"type": "message", "role": "user", "content": "Hello"},
        ]

        data = config.transform_responses_api_request(
            model="openai/gpt-5.2",
            input=list_input,
            response_api_optional_request_params={},
            litellm_params={},
            headers={},
        )

        assert data["model"] == "openai/gpt-5.2"
        assert isinstance(data["input"], list)
        assert data["input"][0]["type"] == "message"

    def test_list_input_adds_type_message_when_missing(self):
        """Input items without type get type='message' added automatically"""
        config = PerplexityResponsesConfig()

        list_input = [
            {"role": "user", "content": "Hello"},
        ]

        data = config.transform_responses_api_request(
            model="openai/gpt-5.2",
            input=list_input,
            response_api_optional_request_params={},
            litellm_params={},
            headers={},
        )

        assert data["input"][0]["type"] == "message"
        assert data["input"][0]["role"] == "user"
        assert data["input"][0]["content"] == "Hello"

    def test_list_input_preserves_existing_type(self):
        """Input items that already have type are not modified"""
        config = PerplexityResponsesConfig()

        list_input = [
            {"type": "function_call_output", "call_id": "123", "output": "{}"},
        ]

        data = config.transform_responses_api_request(
            model="openai/gpt-5.2",
            input=list_input,
            response_api_optional_request_params={},
            litellm_params={},
            headers={},
        )

        assert data["input"][0]["type"] == "function_call_output"

    def test_get_complete_url(self):
        """Correct endpoint URL"""
        config = PerplexityResponsesConfig()

        url = config.get_complete_url(api_base=None, litellm_params={})
        assert url == "https://api.perplexity.ai/v1/responses"

        custom_url = config.get_complete_url(
            api_base="https://custom.perplexity.ai",
            litellm_params={},
        )
        assert custom_url == "https://custom.perplexity.ai/v1/responses"

        url_with_slash = config.get_complete_url(
            api_base="https://api.perplexity.ai/",
            litellm_params={},
        )
        assert url_with_slash == "https://api.perplexity.ai/v1/responses"

    def test_perplexity_provider_config_registration(self):
        """Test that Perplexity provider returns PerplexityResponsesConfig"""
        config = ProviderConfigManager.get_provider_responses_api_config(
            model="perplexity/openai/gpt-5.2",
            provider=LlmProviders.PERPLEXITY,
        )

        assert config is not None
        assert isinstance(config, PerplexityResponsesConfig)
        assert config.custom_llm_provider == LlmProviders.PERPLEXITY

    def test_successful_response_passes_through(self):
        """Normal completed response delegates to base OpenAI handler"""
        config = PerplexityResponsesConfig()

        success_body = {
            "id": "resp_123",
            "object": "response",
            "created_at": 1700000000,
            "status": "completed",
            "model": "openai/gpt-5.2",
            "output": [
                {
                    "type": "message",
                    "id": "msg_123",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "Hello!", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            },
        }

        raw_response = httpx.Response(
            status_code=200,
            json=success_body,
            request=httpx.Request("POST", "https://api.perplexity.ai/v1/responses"),
        )

        logging_obj = LiteLLMLoggingObj(
            model="perplexity/openai/gpt-5.2",
            messages=[],
            stream=False,
            call_type="responses",
            start_time=None,
            litellm_call_id="test",
            function_id="test",
        )

        response = config.transform_response_api_response(
            model="perplexity/openai/gpt-5.2",
            raw_response=raw_response,
            logging_obj=logging_obj,
        )

        assert response.id == "resp_123"
        assert response.status == "completed"

    def test_streaming_cost_dict_to_float_via_validator(self):
        """Cost dict in a streaming response.completed chunk is converted to float
        end-to-end through transform_streaming_response via pydantic's recursive
        construction of ResponsesAPIResponse → ResponseAPIUsage.parse_cost."""
        config = PerplexityResponsesConfig()

        completed_chunk = {
            "type": "response.completed",
            "response": {
                "id": "resp_streaming_123",
                "object": "response",
                "created_at": 1700000000,
                "status": "completed",
                "model": "openai/gpt-5.2",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_123",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "Hello!", "annotations": []}],
                    }
                ],
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 200,
                    "total_tokens": 300,
                    "cost": {
                        "currency": "USD",
                        "input_cost": 0.0001,
                        "output_cost": 0.0002,
                        "total_cost": 0.0003,
                    },
                },
            },
        }

        logging_obj = LiteLLMLoggingObj(
            model="perplexity/openai/gpt-5.2",
            messages=[],
            stream=True,
            call_type="responses",
            start_time=None,
            litellm_call_id="test",
            function_id="test",
        )

        result = config.transform_streaming_response(
            model="perplexity/openai/gpt-5.2",
            parsed_chunk=completed_chunk,
            logging_obj=logging_obj,
        )

        assert result.type == "response.completed"
        assert result.response.usage.cost == 0.0003
        assert isinstance(result.response.usage.cost, float)


@pytest.mark.asyncio
async def test_aresponses_rejects_moderation_for_perplexity_without_drop_params(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/responses").mock(
        return_value=httpx.Response(200, json=_SUCCESS_RESPONSE)
    )

    with pytest.raises(litellm.UnsupportedParamsError):
        await litellm.aresponses(
            model="perplexity/openai/gpt-5.2",
            api_base="https://api.perplexity.ai",
            api_key="fake-api-key",
            input="hi",
            moderation={"model": "omni-moderation-latest"},
        )

    assert upstream.call_count == 0


class _FailureCostRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failure_costs: Final[asyncio.Queue[object]] = asyncio.Queue()

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failure_costs.put_nowait(kwargs.get("response_cost"))


@pytest.mark.asyncio
async def test_a_failed_perplexity_response_raises_the_shared_failure_with_its_request_id_and_bills_its_usage(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    recorder: Final = _FailureCostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    respx_mock.post("https://api.perplexity.ai/v1/responses").mock(
        return_value=httpx.Response(
            200,
            json={
                **_SUCCESS_RESPONSE,
                "status": "failed",
                "error": None,
                "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
            },
            headers={"x-request-id": "req_perplexity_failed"},
        )
    )

    with pytest.raises(litellm.InternalServerError, match="The provider reported a failed response") as raised:
        await litellm.aresponses(
            model="perplexity/openai/gpt-5.2",
            api_base="https://api.perplexity.ai",
            api_key="fake-api-key",
            input="hi",
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
        )

    response_headers: Final[object] = getattr(raised.value, "litellm_response_headers", None)
    assert isinstance(response_headers, httpx.Headers)
    assert response_headers.get("x-request-id") == "req_perplexity_failed"
    assert await asyncio.wait_for(recorder.failure_costs.get(), timeout=5) == pytest.approx(5 * 0.001 + 3 * 0.002)


@pytest.mark.asyncio
async def test_a_failed_perplexity_response_the_responses_model_cannot_parse_raises_the_providers_message(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    recorder: Final = _FailureCostRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    respx_mock.post("https://api.perplexity.ai/v1/responses").mock(
        return_value=httpx.Response(
            200,
            json={"status": "failed", "error": {"message": "Model quota exceeded"}},
            headers={"x-request-id": "req_perplexity_unparsed"},
        )
    )

    with pytest.raises(litellm.InternalServerError) as raised:
        await litellm.aresponses(
            model="perplexity/openai/gpt-5.2",
            api_base="https://api.perplexity.ai",
            api_key="fake-api-key",
            input="hi",
        )

    assert "Model quota exceeded" in str(raised.value)
    assert '"status"' not in str(raised.value)
    response_headers: Final[object] = getattr(raised.value, "litellm_response_headers", None)
    assert isinstance(response_headers, httpx.Headers)
    assert response_headers.get("x-request-id") == "req_perplexity_unparsed"
    assert not await asyncio.wait_for(recorder.failure_costs.get(), timeout=5)


@pytest.mark.asyncio
async def test_aresponses_sends_tool_choice_and_parallel_tool_calls_to_perplexity_without_drop_params(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "drop_params", False)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.post("https://api.perplexity.ai/v1/responses").mock(
        return_value=httpx.Response(200, json=_SUCCESS_RESPONSE)
    )
    tool: Final = {"type": "function", "name": "get_time", "parameters": {"type": "object", "properties": {}}}

    await litellm.aresponses(
        model="perplexity/anthropic/claude-sonnet-5-5",
        api_key="fake-api-key",
        input="What time is it in Vienna?",
        tools=[tool],
        tool_choice={"type": "function", "name": "get_time"},
        parallel_tool_calls=False,
    )

    sent: Final = json.loads(upstream.calls.last.request.content)
    assert sent["tools"] == [tool]
    assert sent["tool_choice"] == {"type": "function", "name": "get_time"}
    assert sent["parallel_tool_calls"] is False


def test_reply_that_fails_validation_reaches_the_client_as_sent_while_chat_translation_reads_it_typed() -> None:
    sent: Final = {
        "background": False,
        "completed_at": 1797036013,
        "created_at": 1797036013,
        "error": None,
        "frequency_penalty": 0,
        "id": "resp_304ea841",
        "incomplete_details": {"reason": "max_output_tokens"},
        "instructions": None,
        "max_output_tokens": 700,
        "max_tool_calls": None,
        "metadata": {},
        "model": "xai/grok-4.7",
        "object": "response",
        "output": [
            {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Periwinkle is a pale blue"}],
            },
            {
                "content": [{"annotations": [], "text": "Periwinkle", "type": "output_text"}],
                "id": "msg_49f1725b",
                "role": "assistant",
                "status": "completed",
                "type": "message",
            },
        ],
        "parallel_tool_calls": True,
        "presence_penalty": 0,
        "previous_response_id": None,
        "prompt_cache_key": None,
        "reasoning": None,
        "safety_identifier": None,
        "service_tier": "default",
        "status": "incomplete",
        "store": True,
        "temperature": 1,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_logprobs": 0,
        "top_p": 1,
        "truncation": "",
        "usage": {
            "cost": {"currency": "USD", "input_cost": 0.00018, "output_cost": 0.004, "total_cost": 0.00418},
            "input_tokens": 1241,
            "input_tokens_details": {"cache_creation_input_tokens": 0, "cached_tokens": 0},
            "output_tokens": 667,
            "output_tokens_details": {"reasoning_tokens": 655},
            "total_tokens": 1908,
        },
        "user": None,
    }
    logging_obj: Final = LiteLLMLoggingObj(
        model="perplexity/xai/grok-4.7",
        messages=[],
        stream=False,
        call_type="responses",
        start_time=None,
        litellm_call_id="test",
        function_id="test",
    )

    served: Final = PerplexityResponsesConfig().transform_response_api_response(
        model="perplexity/xai/grok-4.7",
        raw_response=httpx.Response(
            200, json=sent, request=httpx.Request("POST", "https://api.perplexity.ai/v1/responses")
        ),
        logging_obj=logging_obj,
    )
    chat: Final = LiteLLMResponsesTransformationHandler().transform_response(
        model="perplexity/xai/grok-4.7",
        raw_response=served,
        model_response=ModelResponse(),
        logging_obj=logging_obj,
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={},
        encoding=litellm.encoding,
    )

    assert jsonable_encoder(served) == sent
    choice: Final = chat.choices[0]
    assert isinstance(choice, Choices)
    assert (choice.finish_reason, choice.message.content, choice.message.reasoning_content) == (
        "length",
        "Periwinkle",
        "Periwinkle is a pale blue",
    )
    assert isinstance(chat.usage, Usage)
    assert (chat.usage.prompt_tokens, chat.usage.completion_tokens) == (1241, 667)
