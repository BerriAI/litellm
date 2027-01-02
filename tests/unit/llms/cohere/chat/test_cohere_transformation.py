import functools
import itertools
import json
import logging
from collections.abc import Callable, Iterator, Mapping
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx

import litellm
from litellm._logging import verbose_logger
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MINIMAL_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
)
from litellm.llms.cohere.chat.transformation import CohereChatConfig
from litellm.llms.cohere.chat.v2_transformation import CohereV2ChatConfig

COHERE_V1_CHAT_URL: Final = "https://api.cohere.ai/v1/chat"
COHERE_V2_CHAT_URL: Final = "https://api.cohere.com/v2/chat"


@pytest.fixture
def _cohere_httpx_transport(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    client_cache: Final = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", client_cache)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "force_ipv4", False)
    monkeypatch.setattr(litellm, "sync_transport", None, raising=False)
    yield
    client_cache.flush_cache()


def _mock_post_response(mock_post: MagicMock, response: httpx.Response) -> Callable[[httpx.Request], httpx.Response]:
    def _respond(request: httpx.Request) -> httpx.Response:
        mock_post(request)
        return response

    return _respond


class TestCohereTransform:
    def setup_method(self):
        self.config = CohereChatConfig()
        self.model = "command-r-plus-latest"
        self.logging_obj = MagicMock()

    def test_map_cohere_params(self):
        """Test that parameters are correctly mapped"""
        test_params = {
            "temperature": 0.7,
            "max_tokens": 200,
            "max_completion_tokens": 256,
        }

        result = self.config.map_openai_params(
            non_default_params=test_params,
            optional_params={},
            model=self.model,
            drop_params=False,
        )

        # The function should properly map max_completion_tokens to max_tokens and override max_tokens
        assert result == {"temperature": 0.7, "max_tokens": 256}

    def test_cohere_max_tokens_backward_compat(self):
        """Test that parameters are correctly mapped"""
        test_params = {
            "temperature": 0.7,
            "max_tokens": 200,
        }

        result = self.config.map_openai_params(
            non_default_params=test_params,
            optional_params={},
            model=self.model,
            drop_params=False,
        )

        # The function should properly map max_tokens if max_completion_tokens is not provided
        assert result == {"temperature": 0.7, "max_tokens": 200}

    def test_cohere_stop_string_to_list(self):
        """Test that a string stop parameter is converted to a list of strings for stop_sequences"""
        result = self.config.map_openai_params(
            non_default_params={"stop": "END"},
            optional_params={},
            model=self.model,
            drop_params=False,
        )
        assert result == {"stop_sequences": ["END"]}

    def test_cohere_stop_list_preserved(self):
        """Test that a list stop parameter is preserved as a list for stop_sequences"""
        result = self.config.map_openai_params(
            non_default_params={"stop": ["END", "STOP"]},
            optional_params={},
            model=self.model,
            drop_params=False,
        )
        assert result == {"stop_sequences": ["END", "STOP"]}


class TestCohereV2Transform:
    def setup_method(self):
        self.config = CohereV2ChatConfig()
        self.model = "command-r"

    def test_v2_supports_max_completion_tokens(self):
        """max_completion_tokens must be advertised so get_optional_params does not reject it"""
        assert "max_completion_tokens" in self.config.get_supported_openai_params(self.model)

    def test_v2_max_tokens_only_still_maps(self):
        """max_tokens alone maps to cohere max_tokens when max_completion_tokens is absent"""
        result = self.config.map_openai_params(
            non_default_params={"temperature": 0.7, "max_tokens": 200},
            optional_params={},
            model=self.model,
            drop_params=False,
        )

        assert result == {"temperature": 0.7, "max_tokens": 200}

    def test_v2_map_max_completion_tokens_overrides_max_tokens(self):
        """max_completion_tokens maps to cohere max_tokens and overrides max_tokens, matching v1"""
        result = self.config.map_openai_params(
            non_default_params={
                "temperature": 0.7,
                "max_tokens": 200,
                "max_completion_tokens": 256,
            },
            optional_params={},
            model=self.model,
            drop_params=False,
        )

        assert result == {"temperature": 0.7, "max_tokens": 256}

    def test_v2_max_completion_tokens_precedence_is_order_independent(self):
        """max_completion_tokens wins over max_tokens regardless of dict ordering"""
        max_tokens_first = self.config.map_openai_params(
            non_default_params={"max_tokens": 200, "max_completion_tokens": 256},
            optional_params={},
            model=self.model,
            drop_params=False,
        )
        max_completion_first = self.config.map_openai_params(
            non_default_params={"max_completion_tokens": 256, "max_tokens": 200},
            optional_params={},
            model=self.model,
            drop_params=False,
        )

        assert max_tokens_first == {"max_tokens": 256}
        assert max_completion_first == {"max_tokens": 256}

    def test_v2_default_route_accepts_max_completion_tokens(self):
        """The default cohere_chat route resolves to v2; max_completion_tokens must not raise"""
        optional_params = litellm.get_optional_params(
            model=self.model,
            custom_llm_provider="cohere_chat",
            max_completion_tokens=256,
        )

        assert optional_params["max_tokens"] == 256

    def test_v2_stop_string_to_list(self):
        """Test that a string stop parameter is converted to a list of strings for stop_sequences in v2"""
        result = self.config.map_openai_params(
            non_default_params={"stop": "END"},
            optional_params={},
            model=self.model,
            drop_params=False,
        )
        assert result == {"stop_sequences": ["END"]}

    def test_v2_stop_list_preserved(self):
        """Test that a list stop parameter is preserved as a list for stop_sequences in v2"""
        result = self.config.map_openai_params(
            non_default_params={"stop": ["END", "STOP"]},
            optional_params={},
            model=self.model,
            drop_params=False,
        )
        assert result == {"stop_sequences": ["END", "STOP"]}


@pytest.mark.asyncio
async def test_cohere_request_body_with_allowed_params():
    """
    Test to validate that when allowed_openai_params is provided, the request body contains
    the correct response_format and reasoning_effort values.
    """
    # Define test parameters
    test_response_format = {"type": "json"}
    test_reasoning_effort = "low"
    test_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "Get the current time in a given location.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city name, e.g. San Francisco",
                        }
                    },
                    "required": ["location"],
                },
            },
        }
    ]

    # Create a mock response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "text": "I am Command, a language model developed by Cohere.",
        "generation_id": "mock-generation-id",
        "finish_reason": "COMPLETE",
    }

    # Mock the AsyncHTTPHandler.post method at the module level
    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        return_value=mock_response,
    ) as mock_post:
        try:
            await litellm.acompletion(
                model="cohere/v1/command",
                messages=[{"content": "what llm are you", "role": "user"}],
                allowed_openai_params=["tools", "response_format", "reasoning_effort"],
                response_format=test_response_format,
                reasoning_effort=test_reasoning_effort,
                tools=test_tools,
            )
        except Exception:
            pass  # We only care about the request body validation

        # Verify the API call was made
        mock_post.assert_called_once()

        # Get and parse the request body
        request_data = json.loads(mock_post.call_args.kwargs["data"])
        print(f"request_data: {request_data}")

        # Validate request contains our specified parameters
        assert "allowed_openai_params" not in request_data
        assert request_data["response_format"] == test_response_format
        assert request_data["reasoning_effort"] == test_reasoning_effort


@pytest.mark.asyncio
async def test_cohere_documents_options_in_request_body():
    """
    Test that documents parameters is properly included
    in the request body after transformation (sent via extra_body).
    """
    # Create a mock response
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "text": "Test response with citations",
        "generation_id": "mock-generation-id",
        "finish_reason": "COMPLETE",
    }

    # Mock the AsyncHTTPHandler.post method
    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        return_value=mock_response,
    ) as mock_post:
        try:
            # Test documents and citation_options parameters
            test_documents = [
                {
                    "data": {
                        "title": "Test Document 1",
                        "snippet": "This is test content 1",
                    }
                },
                {
                    "data": {
                        "title": "Test Document 2",
                        "snippet": "This is test content 2",
                    }
                },
            ]
            await litellm.acompletion(
                model="cohere_chat/command-a-03-2025",
                messages=[{"role": "user", "content": "Test message"}],
                documents=test_documents,
            )
        except Exception:
            pass  # We only care about the request body validation

        # Verify the API call was made
        mock_post.assert_called_once()

        # Get and parse the request body
        request_data = json.loads(mock_post.call_args.kwargs["data"])
        print(f"Request body: {request_data}")

        # Validate that documents and citation_options are in the request body
        assert "documents" in request_data
        assert request_data["documents"] == test_documents


def test_cohere_invalid_max_tokens_maps_to_bad_request_error(
    respx_mock: respx.MockRouter, _cohere_httpx_transport: None
) -> None:
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).respond(
        400, json={"message": "invalid request: max_tokens must be a number"}
    )

    with pytest.raises(litellm.BadRequestError) as error:
        litellm.completion(
            model="command-nightly",
            messages=[{"content": "hey, how's it going?", "role": "user"}],
            max_tokens="hello world",
            api_key="cohere-test-key",
        )

    assert error.value.status_code == 400
    assert error.value.llm_provider == "cohere"
    assert "CohereException" in str(error.value)
    assert "max_tokens must be a number" in str(error.value)
    assert json.loads(route.calls.last.request.content)["max_tokens"] == "hello world"


PENGUIN_CITATIONS: Final = [{"start": 0, "end": 16, "text": "Emperor penguins", "document_ids": ["doc_0"]}]
WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "The city and state, e.g. San Francisco, CA"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    },
}


def _cohere_v2_response(message: dict[str, object], finish_reason: str = "COMPLETE") -> dict[str, object]:
    return {
        "id": "c14c80c3-18eb-4519-9460-6c92edd8cfb4",
        "finish_reason": finish_reason,
        "message": {"role": "assistant", **message},
        "usage": {
            "billed_units": {"input_tokens": 17, "output_tokens": 9},
            "tokens": {"input_tokens": 211, "output_tokens": 9},
        },
    }


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("stream", [True, False])
async def test_chat_completion_cohere_citations(respx_mock: respx.MockRouter, stream: bool) -> None:
    documents: Final = [
        {"title": "Tall penguins", "text": "Emperor penguins are the tallest."},
        {"title": "Penguin habitats", "text": "Emperor penguins only live in Antarctica."},
    ]
    final_response: Final = {
        "response_id": "5b3a4a52-2f1c-4b0f-9b43-0b5e2b0f3a5c",
        "text": "Emperor penguins are the tallest.",
        "generation_id": "0c2cf4b3-7ab0-4b0c-8f6b-3a0f2d3c1b7e",
        "citations": PENGUIN_CITATIONS,
        "finish_reason": "COMPLETE",
        "meta": {"api_version": {"version": "1"}, "billed_units": {"input_tokens": 5, "output_tokens": 6}},
    }
    stream_events: Final = (
        {"is_finished": False, "event_type": "stream-start", "generation_id": final_response["generation_id"]},
        {"is_finished": False, "event_type": "text-generation", "text": "Emperor penguins"},
        {"is_finished": False, "event_type": "citation-generation", "citations": PENGUIN_CITATIONS},
        {"is_finished": True, "event_type": "stream-end", "finish_reason": "COMPLETE", "response": final_response},
    )
    route: Final = respx_mock.post(COHERE_V1_CHAT_URL).mock(
        return_value=(
            httpx.Response(200, content="".join(json.dumps(event) + "\n" for event in stream_events).encode())
            if stream
            else httpx.Response(200, json=final_response)
        )
    )

    response: Final = await litellm.acompletion(
        model="cohere_chat/v1/command-r",
        messages=[{"role": "user", "content": "Which penguins are the tallest?"}],
        documents=documents,
        stream=stream,
        api_key="cohere-test-key",
    )

    assert json.loads(route.calls.last.request.content)["documents"] == documents
    if stream:
        chunks: Final = [chunk async for chunk in response]
        assert [getattr(chunk, "citations", None) for chunk in chunks] == [None, PENGUIN_CITATIONS, None]
    else:
        assert response.citations == PENGUIN_CITATIONS


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_completion_cohere_command_r_plus_function_call(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(COHERE_V1_CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "response_id": "8d1a1e0e-4f4e-4c9a-9a52-3b8d3f0f6c11",
                "text": "",
                "generation_id": "f7a1a4f0-6c1f-4f1d-9c1e-2d6c4a3b2e10",
                "finish_reason": "COMPLETE",
                "tool_calls": [
                    {"name": "get_current_weather", "parameters": {"location": "Boston, MA", "unit": "fahrenheit"}}
                ],
                "meta": {"api_version": {"version": "1"}, "billed_units": {"input_tokens": 30, "output_tokens": 20}},
            },
        )
    )

    response: Final = litellm.completion(
        model="cohere_chat/v1/command-r-plus",
        messages=[{"role": "user", "content": "What's the weather like in Boston today in Fahrenheit?"}],
        tools=[WEATHER_TOOL],
        tool_choice="auto",
        api_key="cohere-test-key",
    )

    assert json.loads(route.calls.last.request.content)["tools"] == [
        {
            "name": "get_current_weather",
            "description": "Get the current weather in a given location",
            "parameter_definitions": {
                "location": {
                    "description": "The city and state, e.g. San Francisco, CA",
                    "type": "string",
                    "required": True,
                },
                "unit": {"description": "", "type": "string", "required": False},
            },
        }
    ]
    tool_call: Final = response.choices[0].message.tool_calls[0]
    assert tool_call.function.name == "get_current_weather"
    assert json.loads(tool_call.function.arguments) == {"location": "Boston, MA", "unit": "fahrenheit"}


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_cohere_v2_chat_completion(respx_mock: respx.MockRouter, sync_mode: bool) -> None:
    messages: Final = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "2+2 equals 4."},
        {"role": "user", "content": "What about 3+3?"},
    ]
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(
            200, json=_cohere_v2_response({"content": [{"type": "text", "text": "3+3 equals 6."}]})
        )
    )
    kwargs: Final = {
        "model": "cohere_chat/v2/command-a-03-2025",
        "messages": messages,
        "max_tokens": 50,
        "api_key": "cohere-test-key",
    }

    response: Final = litellm.completion(**kwargs) if sync_mode else await litellm.acompletion(**kwargs)

    assert json.loads(route.calls.last.request.content) == {
        "model": "command-a-03-2025",
        "messages": messages,
        "max_tokens": 50,
    }
    assert response.choices[0].message.content == "3+3 equals 6."
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 17
    assert response.usage.completion_tokens == 9
    assert response.usage.total_tokens == 26


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("stream", [True, False])
async def test_cohere_v2_streaming(respx_mock: respx.MockRouter, stream: bool) -> None:
    stream_events: Final = (
        {
            "type": "message-start",
            "id": "29f14a5a-11de-4cae-9800-25e4747408ea",
            "delta": {"message": {"role": "assistant"}},
        },
        {"type": "content-start", "index": 0, "delta": {"message": {"content": {"type": "text", "text": ""}}}},
        {"type": "content-delta", "index": 0, "delta": {"message": {"content": {"text": "Once upon"}}}},
        {"type": "content-delta", "index": 0, "delta": {"message": {"content": {"text": " a time"}}}},
        {"type": "content-end", "index": 0},
        {"type": "message-end", "delta": {"finish_reason": "COMPLETE"}},
    )
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=(
            httpx.Response(200, content="".join(json.dumps(event) + "\n" for event in stream_events).encode())
            if stream
            else httpx.Response(
                200, json=_cohere_v2_response({"content": [{"type": "text", "text": "Once upon a time"}]})
            )
        )
    )

    response: Final = await litellm.acompletion(
        model="cohere_chat/v2/command-a-03-2025",
        messages=[{"role": "user", "content": "Tell me a short story about a robot."}],
        max_tokens=100,
        stream=stream,
        api_key="cohere-test-key",
    )

    if stream:
        chunks: Final = [chunk async for chunk in response]
        assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Once upon a time"
        assert chunks[-1].choices[0].finish_reason == "stop"
    else:
        assert response.choices[0].message.content == "Once upon a time"


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_tool_calling(respx_mock: respx.MockRouter) -> None:
    tool: Final = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "The city and state"}},
                "required": ["location"],
            },
        },
    }
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json=_cohere_v2_response(
                {
                    "tool_plan": "I will look up the weather in New York.",
                    "tool_calls": [
                        {
                            "id": "get_weather_k9q2xw1n",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"location":"New York, NY"}'},
                        }
                    ],
                },
                finish_reason="TOOL_CALL",
            ),
        )
    )

    response: Final = litellm.completion(
        model="cohere_chat/v2/command-a-03-2025",
        messages=[{"role": "user", "content": "What's the weather like in New York?"}],
        tools=[tool],
        tool_choice="auto",
        max_tokens=100,
        api_key="cohere-test-key",
    )

    assert json.loads(route.calls.last.request.content)["tools"] == [tool]
    tool_calls: Final = response.choices[0].message.tool_calls
    assert [(call.id, call.function.name, call.function.arguments) for call in tool_calls] == [
        ("get_weather_k9q2xw1n", "get_weather", '{"location":"New York, NY"}')
    ]
    assert response.choices[0].finish_reason == "tool_calls"


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("cohere_finish_reason", "expected_finish_reason"),
    [("COMPLETE", "stop"), ("MAX_TOKENS", "length"), ("STOP_SEQUENCE", "stop")],
)
def test_cohere_v2_maps_finish_reason(
    respx_mock: respx.MockRouter, cohere_finish_reason: str, expected_finish_reason: str
) -> None:
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json=_cohere_v2_response(
                {"content": [{"type": "text", "text": "Hello"}]},
                finish_reason=cohere_finish_reason,
            ),
        )
    )

    response: Final = litellm.completion(
        model="cohere_chat/v2/command-a-03-2025",
        messages=[{"role": "user", "content": "Say hello"}],
        api_key="cohere-test-key",
    )

    assert response.choices[0].finish_reason == expected_finish_reason


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_missing_finish_reason_defaults_to_stop(respx_mock: respx.MockRouter) -> None:
    body_without_finish_reason: Final = {
        key: value
        for key, value in _cohere_v2_response({"content": [{"type": "text", "text": "Hello"}]}).items()
        if key != "finish_reason"
    }
    respx_mock.post(COHERE_V2_CHAT_URL).mock(return_value=httpx.Response(200, json=body_without_finish_reason))

    response: Final = litellm.completion(
        model="cohere_chat/v2/command-a-03-2025",
        messages=[{"role": "user", "content": "Say hello"}],
        api_key="cohere-test-key",
    )

    assert (response.choices[0].message.content, response.choices[0].finish_reason) == ("Hello", "stop")


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_cohere_v2_annotations(respx_mock: respx.MockRouter) -> None:
    documents: Final = [
        {"data": {"title": "Renewable Energy Benefits Document", "snippet": "Solar and wind provide clean power."}},
        {"data": {"title": "Environmental Impact Study", "snippet": "Renewables reduce carbon footprint."}},
    ]
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json=_cohere_v2_response(
                {
                    "content": [{"type": "text", "text": "Renewables provide clean power and cut emissions."}],
                    "citations": [
                        {
                            "start": 0,
                            "end": 32,
                            "text": "Renewables provide clean power",
                            "type": "TEXT_CONTENT",
                            "sources": [
                                {
                                    "type": "document",
                                    "id": "doc:0",
                                    "document": {"id": "doc:0", "title": "Renewable Energy Benefits Document"},
                                },
                                {
                                    "type": "document",
                                    "id": "doc:1",
                                    "url": "https://example.com/impact-study",
                                    "document": {"id": "doc:1", "title": "Environmental Impact Study"},
                                },
                            ],
                        }
                    ],
                }
            ),
        )
    )

    response: Final = await litellm.acompletion(
        model="cohere_chat/v2/command-a-03-2025",
        messages=[{"role": "user", "content": "What are the benefits of renewable energy?"}],
        documents=documents,
        max_tokens=100,
        api_key="cohere-test-key",
    )

    assert json.loads(route.calls.last.request.content)["documents"] == documents
    assert response.choices[0].message.annotations == [
        {
            "type": "url_citation",
            "url_citation": {
                "start_index": 0,
                "end_index": 32,
                "title": "Renewable Energy Benefits Document",
                "url": "source:doc:0",
            },
        },
        {
            "type": "url_citation",
            "url_citation": {
                "start_index": 0,
                "end_index": 32,
                "title": "Environmental Impact Study",
                "url": "https://example.com/impact-study",
            },
        },
    ]
    assert not hasattr(response, "citations")


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_parameter_mapping(respx_mock: respx.MockRouter) -> None:
    messages: Final = [{"role": "user", "content": "Generate a creative story."}]
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "A story."}]}))
    )

    litellm.completion(
        model="cohere_chat/v2/command-a-03-2025",
        messages=messages,
        temperature=0.7,
        max_tokens=50,
        top_p=0.9,
        frequency_penalty=0.1,
        presence_penalty=0.1,
        stop=["END", "STOP"],
        seed=42,
        api_key="cohere-test-key",
    )

    assert json.loads(route.calls.last.request.content) == {
        "model": "command-a-03-2025",
        "messages": messages,
        "temperature": 0.7,
        "p": 0.9,
        "stop_sequences": ["END", "STOP"],
        "max_tokens": 50,
        "presence_penalty": 0.1,
        "frequency_penalty": 0.1,
        "seed": 42,
    }


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_error_handling(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(
            400, json={"id": "7f0c", "message": "invalid request: model 'invalid-model' not found"}
        )
    )

    with pytest.raises(litellm.BadRequestError) as error:
        litellm.completion(
            model="cohere_chat/v2/invalid-model",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=10,
            num_retries=0,
            api_key="cohere-test-key",
        )

    assert error.value.status_code == 400
    assert error.value.llm_provider == "cohere"
    assert "invalid request: model 'invalid-model' not found" in error.value.message


def _cohere_v2_tool_call_events(index: int, call_id: str, city: str) -> tuple[dict[str, object], ...]:
    return (
        {
            "type": "tool-call-start",
            "index": index,
            "delta": {
                "message": {
                    "tool_calls": {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": ""},
                    }
                }
            },
        },
        {
            "type": "tool-call-delta",
            "index": index,
            "delta": {"message": {"tool_calls": {"function": {"arguments": '{"city": '}}}},
        },
        {
            "type": "tool-call-delta",
            "index": index,
            "delta": {"message": {"tool_calls": {"function": {"arguments": json.dumps(city) + "}"}}}},
        },
        {"type": "tool-call-end", "index": index},
    )


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_cohere_v2_stream_returns_parallel_tool_calls(respx_mock: respx.MockRouter) -> None:
    stream_events: Final = (
        {"type": "message-start", "id": "c0a2b6e1", "delta": {"message": {"role": "assistant"}}},
        *_cohere_v2_tool_call_events(0, "get_weather_paris", "Paris"),
        *_cohere_v2_tool_call_events(1, "get_weather_tokyo", "Tokyo"),
        {
            "type": "message-end",
            "delta": {"finish_reason": "TOOL_CALL", "usage": {"tokens": {"input_tokens": 40, "output_tokens": 30}}},
        },
    )
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, content="".join(json.dumps(event) + "\n" for event in stream_events).encode())
    )

    response: Final = await litellm.acompletion(
        model="cohere_chat/v2/command-a-plus-05-2026",
        messages=[{"role": "user", "content": "What is the weather in Paris and in Tokyo?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
        stream=True,
        api_key="cohere-test-key",
    )
    chunks: Final = [chunk async for chunk in response]
    rebuilt: Final = litellm.stream_chunk_builder(chunks)

    assert rebuilt is not None
    assert [
        (call.id, call.function.name, json.loads(call.function.arguments))
        for call in rebuilt.choices[0].message.tool_calls
    ] == [
        ("get_weather_paris", "get_weather", {"city": "Paris"}),
        ("get_weather_tokyo", "get_weather", {"city": "Tokyo"}),
    ]
    assert chunks[-1].choices[0].finish_reason == "tool_calls"


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_cohere_v2_stream_closes_argument_less_tool_call_with_empty_object(respx_mock: respx.MockRouter) -> None:
    stream_events: Final = (
        {"type": "message-start", "id": "5d1e9f20", "delta": {"message": {"role": "assistant"}}},
        {
            "type": "tool-call-start",
            "index": 0,
            "delta": {
                "message": {
                    "tool_calls": {
                        "id": "get_server_time_0",
                        "type": "function",
                        "function": {"name": "get_server_time", "arguments": ""},
                    }
                }
            },
        },
        {"type": "tool-call-end", "index": 0},
        {"type": "message-end", "delta": {"finish_reason": "TOOL_CALL"}},
    )
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, content="".join(json.dumps(event) + "\n" for event in stream_events).encode())
    )

    response: Final = await litellm.acompletion(
        model="cohere_chat/v2/command-a-plus-05-2026",
        messages=[{"role": "user", "content": "What time is it on the server?"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "get_server_time", "parameters": {"type": "object", "properties": {}}},
            }
        ],
        stream=True,
        api_key="cohere-test-key",
    )
    deltas_per_chunk: Final = [chunk.choices[0].delta.tool_calls or () async for chunk in response]
    streamed_calls: Final = tuple(itertools.chain.from_iterable(deltas_per_chunk))

    assert [(call.id, call.function.name) for call in streamed_calls if call.id] == [
        ("get_server_time_0", "get_server_time")
    ]
    assert json.loads("".join(call.function.arguments for call in streamed_calls)) == {}


def _cohere_chat_model(capability: str, supported: bool) -> str:
    return next(
        name
        for name, info in litellm.model_cost.items()
        if info.get("litellm_provider") == "cohere_chat" and bool(info.get(capability)) is supported
    )


REASONING_MODEL: Final = _cohere_chat_model("supports_reasoning", True)
NON_REASONING_MODEL: Final = _cohere_chat_model("supports_reasoning", False)
TOOL_CHOICE_MODEL: Final = _cohere_chat_model("supports_tool_choice", True)
NO_TOOL_CHOICE_MODEL: Final = _cohere_chat_model("supports_tool_choice", False)
JSON_SCHEMA_MODEL: Final = _cohere_chat_model("supports_response_schema", True)
NO_JSON_SCHEMA_MODEL: Final = _cohere_chat_model("supports_response_schema", False)
CITY_SCHEMA: Final = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
    "required": ["city", "country"],
    "additionalProperties": False,
}
TIME_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}},
    },
}
NAMED_WEATHER_CHOICE: Final = {"type": "function", "function": {"name": "get_current_weather"}}


def _json_schema_format(schema: Mapping[str, object]) -> Mapping[str, object]:
    return {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}


def _object_schema(properties: Mapping[str, object], **extra: object) -> Mapping[str, object]:
    return {"type": "object", "properties": properties, "required": list(properties), **extra}


def _nested_schema(levels: int, leaf: Mapping[str, object]) -> Mapping[str, object]:
    return functools.reduce(lambda inner, _: _object_schema({"child": inner}), range(levels), leaf)


LOW_THINKING: Final = {"type": "enabled", "token_budget": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET}
WEATHER_QUESTION: Final = {"role": "user", "content": "What is the weather in Paris?"}


def _sent_body(route: respx.Route) -> Mapping[str, object]:
    return json.loads(route.calls.last.request.content)


def _cohere_v2_body(model: str, fields: Mapping[str, object]) -> Mapping[str, object]:
    return {"model": model.removeprefix("v2/"), "messages": [WEATHER_QUESTION], **fields}


def _cohere_v2_request_body(
    respx_mock: respx.MockRouter, model: str, params: Mapping[str, object]
) -> Mapping[str, object]:
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "ok"}]}))
    )
    litellm.completion(
        model=f"cohere_chat/{model}",
        messages=[WEATHER_QUESTION],
        api_key="cohere-test-key",
        **params,
    )
    return _sent_body(route)


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("reasoning_effort", "cohere_fields"),
    [
        ("none", {"thinking": {"type": "disabled"}}),
        (
            "minimal",
            {"thinking": {"type": "enabled", "token_budget": DEFAULT_REASONING_EFFORT_MINIMAL_THINKING_BUDGET}},
        ),
        ("low", {"thinking": LOW_THINKING}),
        ("medium", {"thinking": {"type": "enabled", "token_budget": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET}}),
        ("high", {"thinking": {"type": "enabled", "token_budget": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET}}),
        ("xhigh", {"thinking": {"type": "enabled", "token_budget": DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET}}),
        ("max", {"thinking": {"type": "enabled", "token_budget": DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET}}),
        ("default", {}),
        ({"effort": "low", "summary": "auto"}, {"thinking": LOW_THINKING}),
    ],
)
def test_cohere_v2_reasoning_effort_becomes_thinking(
    respx_mock: respx.MockRouter, reasoning_effort: object, cohere_fields: Mapping[str, object]
) -> None:
    body: Final = _cohere_v2_request_body(respx_mock, f"v2/{REASONING_MODEL}", {"reasoning_effort": reasoning_effort})

    assert body == _cohere_v2_body(REASONING_MODEL, cohere_fields)


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("token_limit", "max_tokens", "token_budget"),
    [
        ({"max_tokens": 1000}, 1000, 1000),
        ({"max_completion_tokens": 1000, "max_tokens": 64000}, 1000, 1000),
        (
            {"max_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET + 1},
            DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET + 1,
            DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
        ),
    ],
)
def test_cohere_v2_thinking_budget_fits_within_max_tokens(
    respx_mock: respx.MockRouter, token_limit: Mapping[str, int], max_tokens: int, token_budget: int
) -> None:
    body: Final = _cohere_v2_request_body(respx_mock, REASONING_MODEL, {"reasoning_effort": "high", **token_limit})

    assert body == _cohere_v2_body(
        REASONING_MODEL, {"max_tokens": max_tokens, "thinking": {"type": "enabled", "token_budget": token_budget}}
    )


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("response_format", "cohere_fields"),
    [
        (
            {"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": CITY_SCHEMA}},
            {"response_format": {"type": "json_object", "json_schema": CITY_SCHEMA}},
        ),
        ({"type": "json_schema", "json_schema": {"name": "city"}}, {"response_format": {"type": "json_object"}}),
        ({"type": "json_object"}, {"response_format": {"type": "json_object"}}),
        (
            {"type": "json_object", "json_schema": CITY_SCHEMA},
            {"response_format": {"type": "json_object", "json_schema": CITY_SCHEMA}},
        ),
        ({"type": "text"}, {}),
    ],
)
def test_cohere_v2_response_format_reaches_cohere(
    respx_mock: respx.MockRouter, response_format: Mapping[str, object], cohere_fields: Mapping[str, object]
) -> None:
    body: Final = _cohere_v2_request_body(respx_mock, JSON_SCHEMA_MODEL, {"response_format": response_format})

    assert body == _cohere_v2_body(JSON_SCHEMA_MODEL, cohere_fields)


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("model", "tool_choice", "cohere_fields"),
    [
        (TOOL_CHOICE_MODEL, "none", {"tool_choice": "NONE"}),
        (f"v2/{TOOL_CHOICE_MODEL}", "required", {"tool_choice": "REQUIRED"}),
        (TOOL_CHOICE_MODEL, "auto", {}),
        (NO_TOOL_CHOICE_MODEL, "auto", {}),
        (TOOL_CHOICE_MODEL, "REQUIRED", {"tool_choice": "REQUIRED"}),
        (TOOL_CHOICE_MODEL, NAMED_WEATHER_CHOICE, {"tool_choice": "REQUIRED"}),
    ],
)
def test_cohere_v2_tool_choice_reaches_cohere(
    respx_mock: respx.MockRouter, model: str, tool_choice: object, cohere_fields: Mapping[str, object]
) -> None:
    body: Final = _cohere_v2_request_body(respx_mock, model, {"tools": [WEATHER_TOOL], "tool_choice": tool_choice})

    assert body == _cohere_v2_body(model, {"tools": [WEATHER_TOOL], **cohere_fields})


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "companion",
    [{"tools": [WEATHER_TOOL]}, {"documents": [{"data": {"text": "Paris is in France"}}]}],
    ids=["tools", "documents"],
)
@pytest.mark.parametrize("drop_via", ["request", "global", None])
def test_cohere_v2_response_format_beside_tools_or_documents_reaches_models_that_take_it(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    companion: Mapping[str, object],
    drop_via: str | None,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_via == "global")
    request_params: Final = {
        **companion,
        "response_format": {"type": "json_object"},
        **({"drop_params": True} if drop_via == "request" else {}),
    }

    body: Final = _cohere_v2_request_body(respx_mock, "command-a-03-2025", request_params)

    assert body == _cohere_v2_body("command-a-03-2025", {**companion, "response_format": {"type": "json_object"}})


CITY_PARAMETERS: Final = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


def _city_tool(name: str, **strict: bool) -> Mapping[str, object]:
    return {"type": "function", "function": {"name": name, "parameters": CITY_PARAMETERS, **strict}}


SOME_TOOLS_STRICT_WITH_A_SCHEMA_COHERE_REFUSES: Final = {
    "tools": [
        _city_tool("get_weather", strict=True),
        {
            "type": "function",
            "function": {"name": "get_time", "parameters": _object_schema({"days": {"type": "integer", "minimum": 1}})},
        },
    ]
}


UNSUPPORTED_COHERE_V2_PARAMS: Final = [
    pytest.param(NO_TOOL_CHOICE_MODEL, {"tools": [WEATHER_TOOL], "tool_choice": "required"}, id="no-tool-choice-model"),
    pytest.param(
        TOOL_CHOICE_MODEL,
        {"tools": [WEATHER_TOOL, TIME_TOOL], "tool_choice": NAMED_WEATHER_CHOICE},
        id="named-tool-choice-among-several",
    ),
    pytest.param(NON_REASONING_MODEL, {"reasoning_effort": "low"}, id="non-reasoning-model"),
    pytest.param(REASONING_MODEL, {"reasoning_effort": "extreme"}, id="unknown-effort"),
    pytest.param(REASONING_MODEL, {"response_format": {"type": "grammar"}}, id="unknown-response-format"),
    pytest.param(
        TOOL_CHOICE_MODEL,
        {"tools": [WEATHER_TOOL], "parallel_tool_calls": True, "response_format": {"type": "json"}},
        id="parallel-tool-calls-and-json-type",
    ),
    pytest.param(
        NO_JSON_SCHEMA_MODEL,
        {"response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": CITY_SCHEMA}}},
        id="no-json-schema-model",
    ),
    pytest.param(NO_JSON_SCHEMA_MODEL, {"response_format": {"type": "json_object"}}, id="no-json-mode-model"),
    pytest.param(NO_JSON_SCHEMA_MODEL, {"response_format": {"type": "text"}}, id="text-on-no-json-mode-model"),
    pytest.param(
        "command-r-08-2024",
        {"tools": [WEATHER_TOOL], "response_format": {"type": "json_object"}},
        id="response-format-beside-tools-on-command-r",
    ),
    pytest.param(
        "command-r-plus-08-2024",
        {"documents": [{"data": {"text": "Paris is in France"}}], "response_format": {"type": "json_object"}},
        id="response-format-beside-documents-on-command-r-plus",
    ),
    pytest.param(
        JSON_SCHEMA_MODEL,
        {"response_format": _json_schema_format(_object_schema({"age": {"type": "integer", "minimum": 0}}))},
        id="schema-minimum",
    ),
    pytest.param(
        JSON_SCHEMA_MODEL,
        {"response_format": _json_schema_format(_object_schema({"name": {"type": "string", "pattern": "^[A-Z]"}}))},
        id="schema-anchored-pattern",
    ),
    pytest.param(
        JSON_SCHEMA_MODEL,
        {
            "response_format": _json_schema_format(
                _object_schema({"tags": {"anyOf": [{"type": "array", "items": {"type": "string"}, "minItems": 1}]}})
            )
        },
        id="schema-min-items-inside-any-of",
    ),
    pytest.param(
        JSON_SCHEMA_MODEL,
        {
            "response_format": _json_schema_format(
                _object_schema({"pair": {"type": "array", "items": [{"type": "string"}, {"type": "integer"}]}})
            )
        },
        id="schema-items-list",
    ),
    pytest.param(
        JSON_SCHEMA_MODEL,
        {"response_format": _json_schema_format(_nested_schema(64, {"type": "integer", "minimum": 0}))},
        id="schema-minimum-at-the-deepest-checked-level",
    ),
    pytest.param(
        JSON_SCHEMA_MODEL,
        {"response_format": _json_schema_format(_nested_schema(65, {"type": "integer"}))},
        id="schema-nested-past-the-check",
    ),
]


@pytest.mark.parametrize(("model", "params"), UNSUPPORTED_COHERE_V2_PARAMS)
def test_cohere_v2_unsupported_param_is_a_400_without_drop_params(model: str, params: Mapping[str, object]) -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as error:
        litellm.completion(
            model=f"cohere_chat/{model}",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            api_key="cohere-test-key",
            **params,
        )

    assert error.value.status_code == 400


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(("model", "params"), UNSUPPORTED_COHERE_V2_PARAMS)
@pytest.mark.parametrize("drop_via", ["request", "global"])
def test_cohere_v2_unsupported_param_is_dropped_with_drop_params(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    params: Mapping[str, object],
    drop_via: str,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_via == "global")
    request_params: Final = {**params, "drop_params": True} if drop_via == "request" else params

    body: Final = _cohere_v2_request_body(respx_mock, model, request_params)

    assert body == _cohere_v2_body(
        model, {key: value for key, value in params.items() if key in ("tools", "documents")}
    )


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("model", "params", "dropped"),
    [
        pytest.param(NO_TOOL_CHOICE_MODEL, {"tools": [WEATHER_TOOL], "tool_choice": "none"}, "tool_choice", id="tool"),
        pytest.param(REASONING_MODEL, {"reasoning_effort": "extreme"}, "reasoning_effort", id="effort"),
        pytest.param(TOOL_CHOICE_MODEL, SOME_TOOLS_STRICT_WITH_A_SCHEMA_COHERE_REFUSES, "strict", id="strict"),
        pytest.param(
            TOOL_CHOICE_MODEL,
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_time",
                            "parameters": _object_schema({"days": {"type": "integer", "minimum": 1}}),
                        },
                    }
                ],
                "strict_tools": True,
            },
            "strict_tools",
            id="callers-strict-tools-with-a-schema-cohere-refuses",
        ),
        pytest.param(
            TOOL_CHOICE_MODEL,
            {"tools": [WEATHER_TOOL], "strict_tools": "true"},
            "strict_tools",
            id="non-boolean-strict-tools",
        ),
    ],
)
def test_cohere_v2_drop_params_warns_about_the_dropped_param(
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
    model: str,
    params: Mapping[str, object],
    dropped: str,
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        _cohere_v2_request_body(respx_mock, model, {**params, "drop_params": True})

    assert any(
        record.levelno == logging.WARNING and record.getMessage().startswith(f"Dropping {dropped}=")
        for record in caplog.records
    )


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("tool_choice", ["none", "required", NAMED_WEATHER_CHOICE, ""])
def test_cohere_v2_tool_choice_without_tools_is_left_out(respx_mock: respx.MockRouter, tool_choice: object) -> None:
    body: Final = _cohere_v2_request_body(respx_mock, NO_TOOL_CHOICE_MODEL, {"tool_choice": tool_choice})

    assert body == _cohere_v2_body(NO_TOOL_CHOICE_MODEL, {})


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("tools", "cohere_fields"),
    [
        pytest.param(
            [_city_tool("get_weather", strict=False)],
            {"tools": [_city_tool("get_weather")]},
            id="strict-false",
        ),
        pytest.param(
            [_city_tool("get_weather", strict=True), _city_tool("get_time", strict=True)],
            {"tools": [_city_tool("get_weather"), _city_tool("get_time")], "strict_tools": True},
            id="every-tool-strict",
        ),
        pytest.param(
            [_city_tool("get_weather", strict=False), _city_tool("get_time")],
            {"tools": [_city_tool("get_weather"), _city_tool("get_time")]},
            id="no-tool-strict",
        ),
    ],
)
def test_cohere_v2_tool_strict_becomes_strict_tools(
    respx_mock: respx.MockRouter, tools: list[Mapping[str, object]], cohere_fields: Mapping[str, object]
) -> None:
    body: Final = _cohere_v2_request_body(respx_mock, TOOL_CHOICE_MODEL, {"tools": tools})

    assert body == _cohere_v2_body(TOOL_CHOICE_MODEL, cohere_fields)


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("other_tool_strict", [{}, {"strict": False}], ids=["strict-omitted", "strict-false"])
def test_cohere_v2_strict_on_only_some_tools_turns_strict_tools_on(
    respx_mock: respx.MockRouter, other_tool_strict: Mapping[str, bool]
) -> None:
    body: Final = _cohere_v2_request_body(
        respx_mock,
        TOOL_CHOICE_MODEL,
        {"tools": [_city_tool("get_weather", strict=True), _city_tool("get_time", **other_tool_strict)]},
    )

    assert body == _cohere_v2_body(
        TOOL_CHOICE_MODEL, {"tools": [_city_tool("get_weather"), _city_tool("get_time")], "strict_tools": True}
    )


def test_cohere_v2_strict_on_only_some_tools_with_a_schema_cohere_refuses_is_a_400_without_drop_params() -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as error:
        litellm.completion(
            model=f"cohere_chat/{TOOL_CHOICE_MODEL}",
            messages=[WEATHER_QUESTION],
            api_key="cohere-test-key",
            **SOME_TOOLS_STRICT_WITH_A_SCHEMA_COHERE_REFUSES,
        )

    assert error.value.status_code == 400
    assert "a tool without strict is held to it too" in str(error.value)


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("drop_via", ["request", "global"])
def test_cohere_v2_strict_on_only_some_tools_with_a_schema_cohere_refuses_is_dropped_with_drop_params(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, drop_via: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_via == "global")
    params: Final = SOME_TOOLS_STRICT_WITH_A_SCHEMA_COHERE_REFUSES
    request_params: Final = {**params, "drop_params": True} if drop_via == "request" else params

    body: Final = _cohere_v2_request_body(respx_mock, TOOL_CHOICE_MODEL, request_params)

    assert body == _cohere_v2_body(TOOL_CHOICE_MODEL, {"tools": [_city_tool("get_weather"), params["tools"][1]]})


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("strict", "strict_tools"),
    [({}, None), ({"strict": False}, None), ({"strict": True}, True)],
    ids=["strict-omitted", "strict-false", "strict-true"],
)
@pytest.mark.parametrize("other_tools", [(), ({},)], ids=["one-tool", "with-a-tool-without-strict"])
def test_cohere_v2_responses_function_tool_reaches_cohere_without_strict(
    respx_mock: respx.MockRouter,
    strict: Mapping[str, bool],
    strict_tools: bool | None,
    other_tools: tuple[Mapping[str, bool], ...],
) -> None:
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "ok"}]}))
    )
    names: Final = ("get_weather", *(f"get_time_{index}" for index, _ in enumerate(other_tools)))
    flags: Final = (strict, *other_tools)

    litellm.responses(
        model=f"cohere_chat/{TOOL_CHOICE_MODEL}",
        input="What is the weather in Paris?",
        tools=[
            {"type": "function", "name": name, "parameters": CITY_PARAMETERS, **flag} for name, flag in zip(names, flags)
        ],
        api_key="cohere-test-key",
    )

    sent: Final = _sent_body(route)
    assert (sent["tools"], sent.get("strict_tools")) == (
        [
            {"type": "function", "function": {"name": name, "description": "", "parameters": CITY_PARAMETERS}}
            for name in names
        ],
        strict_tools,
    )


def _tool(name: str, parameters: Mapping[str, object], **strict: object) -> Mapping[str, object]:
    return {"type": "function", "function": {"name": name, "parameters": parameters, **strict}}


def _strict_tools(schema: Mapping[str, object], strict: object = True) -> list[Mapping[str, object]]:
    return [_tool("get_weather", CITY_PARAMETERS, strict=strict), _tool("get_time", schema, strict=strict)]


def _tools_without_strict(schema: Mapping[str, object]) -> list[Mapping[str, object]]:
    return [_tool("get_weather", CITY_PARAMETERS), _tool("get_time", schema)]


def _place_schema(place: Mapping[str, object]) -> Mapping[str, object]:
    return {**_object_schema({"place": place}), "$defs": {"Place": CITY_PARAMETERS}}


def _nested_list(levels: int) -> object:
    return [_nested_list(levels - 1)] if levels else "x"


MINIMUM_SCHEMA: Final = _object_schema({"days": {"type": "integer", "minimum": 1}})
CITY_ONLY: Final = {"city": {"type": "string"}}
PLACE_DEFS: Final = {"$defs": {"Place": CITY_PARAMETERS}}
REF_SHAPED_VALUE: Final = {"$ref": "#/$defs/Place"}
REMOTE_REGION: Final = {"$ref": "https://example.com/region.json"}
# Cohere /v2/chat answered 400 "unknown field" for each of these under strict_tools on 2026-12-06 (direct calls)
COHERE_STRICT_REFUSED_ANNOTATIONS: Final = {
    "example": "UTC",
    "examples": ["UTC"],
    "deprecated": False,
    "readOnly": False,
    "writeOnly": False,
    "nullable": True,
    "$comment": "time zone",
    "x-source": "tz",
}

STRICT_TOOL_SCHEMAS_COHERE_REFUSES: Final = [
    pytest.param({"type": "object", "properties": {}, "required": []}, id="no-arguments"),
    pytest.param({"type": "object", "properties": {"zone": {"type": "string"}}}, id="optional-only"),
    pytest.param(MINIMUM_SCHEMA, id="minimum"),
    pytest.param(
        _object_schema({"tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3}}), id="max-items"
    ),
    pytest.param(_object_schema({"zone": {"type": "string", "pattern": "^[A-Z]+"}}), id="anchored-pattern"),
    pytest.param(_object_schema({"zone": {"type": "string", "pattern": "(?=.*a)[A-Za-z]+"}}), id="lookahead"),
    pytest.param(_object_schema({"zone": {"type": "string", "pattern": "(?<=x)y"}}), id="lookbehind"),
    pytest.param(
        _object_schema({"place": {"type": "object", "properties": {"zone": {"type": "string"}}}}),
        id="nested-optional-only-object",
    ),
    pytest.param(_object_schema({"place": {"type": "object", "required": ["city"]}}), id="object-without-properties"),
    pytest.param(
        _place_schema({"$ref": "#/properties/other/Place"}), id="ref-to-another-path-ending-in-a-definition-name"
    ),
    pytest.param(
        _place_schema({"$ref": "#/$defs/Place", "enum": [{"city": "Paris"}]}), id="ref-with-a-constraint-beside-it"
    ),
    pytest.param(
        {
            **_object_schema(
                {"place": {**_object_schema({"inner": {"$ref": "#/$defs/Place"}}), "$defs": {"Place": {}}}}
            ),
            "$defs": {"Place": CITY_PARAMETERS},
        },
        id="nested-defs-shadowing-a-top-level-one",
    ),
    pytest.param(_place_schema({"$ref": "#/$defs/Region"}), id="ref-to-a-missing-definition"),
    pytest.param(_place_schema({"$ref": "#/definitions/Place"}), id="ref-to-definitions-when-only-defs-has-it"),
    pytest.param(
        {**_object_schema({"place": {"$ref": "#/$defs/Place"}}), "$defs": {"Place": 1}},
        id="ref-to-a-definition-that-is-not-a-schema",
    ),
    pytest.param(
        _place_schema({"$ref": "#/$defs/Place", "deep": _nested_schema(300, {"type": "string"})}),
        id="ref-beside-a-schema-nested-too-deep-to-inline",
    ),
    pytest.param(
        {
            **_object_schema({"node": {"$ref": "#/$defs/Node"}}),
            "$defs": {"Node": _object_schema({"next": {"$ref": "#/$defs/Node"}})},
        },
        id="recursive-ref",
    ),
    pytest.param(
        _place_schema(_object_schema(CITY_ONLY, additionalProperties={"$ref": "#/$defs/Region"})),
        id="missing-ref-under-additional-properties",
    ),
    pytest.param(
        _object_schema({"place": {**_object_schema(CITY_ONLY), "type": ["object", "null"]}}),
        id="nested-type-list-with-object",
    ),
    pytest.param(
        _object_schema({"place": {**CITY_PARAMETERS, "definitions": {"Place": CITY_PARAMETERS}}}),
        id="nested-definitions",
    ),
    pytest.param(_object_schema({"zone": {"type": "string", "pattern": "a\\\\$"}}), id="end-anchor-after-a-backslash"),
    pytest.param(
        {**_object_schema({"place": {"$ref": "#/$defs/Place"}, "kind": {"const": REF_SHAPED_VALUE}}), **PLACE_DEFS},
        id="ref-beside-a-ref-shaped-const",
    ),
    pytest.param(
        {
            **_object_schema({"place": {"$ref": "#/$defs/Place"}, "kind": {"enum": [{"value": REF_SHAPED_VALUE}]}}),
            **PLACE_DEFS,
        },
        id="ref-beside-a-ref-shaped-value-nested-in-enum",
    ),
    pytest.param(
        {
            **_object_schema({"place": {"$ref": "#/$defs/Place"}}, additionalProperties={"example": REF_SHAPED_VALUE}),
            **PLACE_DEFS,
        },
        id="ref-beside-a-ref-shaped-openapi-example",
    ),
    pytest.param(
        {
            **_object_schema({"place": {"$ref": "#/$defs/Place"}}, additionalProperties={"x-source": REF_SHAPED_VALUE}),
            **PLACE_DEFS,
        },
        id="ref-beside-a-ref-shaped-extension-value",
    ),
    *(
        pytest.param(_object_schema({"zone": {"type": "string", keyword: value}}), id=f"{keyword}-annotation")
        for keyword, value in COHERE_STRICT_REFUSED_ANNOTATIONS.items()
    ),
    pytest.param(
        {**_object_schema({"place": {"$ref": "#/$defs/Place"}, "kind": {"default": _nested_list(65)}}), **PLACE_DEFS},
        id="ref-beside-a-value-nested-too-deep-to-check",
    ),
]


@pytest.mark.parametrize("schema", STRICT_TOOL_SCHEMAS_COHERE_REFUSES)
def test_cohere_v2_strict_tool_schema_cohere_refuses_is_a_400_without_drop_params(
    schema: Mapping[str, object],
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as error:
        litellm.completion(
            model=f"cohere_chat/{TOOL_CHOICE_MODEL}",
            messages=[WEATHER_QUESTION],
            api_key="cohere-test-key",
            tools=_strict_tools(schema),
        )

    assert error.value.status_code == 400


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("schema", STRICT_TOOL_SCHEMAS_COHERE_REFUSES)
def test_cohere_v2_strict_tool_schema_cohere_refuses_drops_strict_with_drop_params(
    respx_mock: respx.MockRouter, schema: Mapping[str, object]
) -> None:
    body: Final = _cohere_v2_request_body(
        respx_mock, TOOL_CHOICE_MODEL, {"tools": _strict_tools(schema), "drop_params": True}
    )

    assert body == _cohere_v2_body(TOOL_CHOICE_MODEL, {"tools": _tools_without_strict(schema)})


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(_object_schema({"zone": {"type": "string", "not": {"const": "UTC"}}}), id="not"),
        pytest.param(_object_schema({"zone": {"type": "string", "pattern": "[A-Z]+"}}), id="unanchored-pattern"),
        pytest.param(_object_schema({"price": {"type": "string", "pattern": "\\$[0-9]+"}}), id="escaped-dollar"),
        pytest.param(
            _object_schema({"price": {"type": "string", "pattern": "[0-9]+\\\\\\$"}}),
            id="escaped-dollar-after-a-backslash",
        ),
        pytest.param(_object_schema({"place": _object_schema({"zone": {"type": "string"}})}), id="nested-object"),
        pytest.param(
            _object_schema(CITY_ONLY, additionalProperties={"type": "integer", "minimum": 1}),
            id="minimum-under-additional-properties",
        ),
        pytest.param(
            _object_schema({"pair": {"type": "array", "prefixItems": [{"type": "string", "minLength": 1}]}}),
            id="min-length-under-prefix-items",
        ),
        pytest.param(_object_schema({**CITY_ONLY, "$ref": {"type": "string"}}), id="property-named-ref"),
        pytest.param(
            _object_schema({"link": {**_object_schema({"href": {"type": "string"}}), "default": {"$ref": "#/x"}}}),
            id="ref-in-default",
        ),
        pytest.param(
            _object_schema(CITY_ONLY, additionalProperties={"type": "string", "example": {"$ref": "#/x"}}),
            id="ref-in-openapi-example",
        ),
        pytest.param(
            _object_schema(CITY_ONLY, additionalProperties={"type": "string", "x-link": {"$ref": "#/x"}}),
            id="ref-in-extension-key",
        ),
        pytest.param(_object_schema({"kind": {"type": "string", "enum": ["$ref"]}}), id="ref-in-enum"),
        pytest.param(_object_schema({"place": {"$ref": "https://example.com/place.json"}}), id="remote-ref"),
    ],
)
def test_cohere_v2_strict_tool_schema_cohere_accepts_keeps_strict_tools(
    respx_mock: respx.MockRouter, schema: Mapping[str, object]
) -> None:
    body: Final = _cohere_v2_request_body(respx_mock, TOOL_CHOICE_MODEL, {"tools": _strict_tools(schema)})

    assert body == _cohere_v2_body(TOOL_CHOICE_MODEL, {"tools": _tools_without_strict(schema), "strict_tools": True})


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "strict_via",
    [{"strict": True}, {"strict_tools": True}],
    ids=["tool-strict", "callers-strict-tools"],
)
@pytest.mark.parametrize(
    ("schema", "inlined"),
    [
        pytest.param(_place_schema({"$ref": "#/$defs/Place"}), _object_schema({"place": CITY_PARAMETERS}), id="ref"),
        pytest.param(
            _place_schema({"$ref": "#/$defs/Place", "description": "Where to look"}),
            _object_schema({"place": {**CITY_PARAMETERS, "description": "Where to look"}}),
            id="ref-with-description",
        ),
        pytest.param(
            _place_schema(_object_schema(CITY_ONLY, additionalProperties={"$ref": "#/$defs/Place"})),
            _object_schema({"place": _object_schema(CITY_ONLY, additionalProperties=CITY_PARAMETERS)}),
            id="ref-under-additional-properties",
        ),
        pytest.param(
            _place_schema({"type": "array", "prefixItems": [{"$ref": "#/$defs/Place"}]}),
            _object_schema({"place": {"type": "array", "prefixItems": [CITY_PARAMETERS]}}),
            id="ref-under-prefix-items",
        ),
        pytest.param(
            {**_object_schema({"place": {"$ref": "#/definitions/Place"}}), "definitions": {"Place": CITY_PARAMETERS}},
            _object_schema({"place": CITY_PARAMETERS}),
            id="definitions-ref",
        ),
        pytest.param(_place_schema(CITY_PARAMETERS), _object_schema({"place": CITY_PARAMETERS}), id="unused-defs"),
        pytest.param(
            _object_schema(CITY_ONLY, definitions={"Place": CITY_PARAMETERS}),
            _object_schema(CITY_ONLY),
            id="unused-definitions",
        ),
        pytest.param(
            {**_object_schema({"place": {"$ref": "#/$defs/Place"}, "region": REMOTE_REGION}), **PLACE_DEFS},
            _object_schema({"place": CITY_PARAMETERS, "region": REMOTE_REGION}),
            id="local-ref-beside-a-remote-ref",
        ),
        pytest.param(
            _object_schema({"region": REMOTE_REGION}, definitions={"Place": CITY_PARAMETERS}),
            _object_schema({"region": REMOTE_REGION}),
            id="remote-ref-beside-definitions",
        ),
        pytest.param(
            _place_schema({"$ref": "https://example.com/schemas/Place"}),
            _object_schema({"place": {"$ref": "https://example.com/schemas/Place"}}),
            id="remote-ref-ending-in-a-definition-name",
        ),
    ],
)
def test_cohere_v2_strict_tool_schema_with_local_refs_reaches_cohere_inlined(
    respx_mock: respx.MockRouter,
    strict_via: Mapping[str, bool],
    schema: Mapping[str, object],
    inlined: Mapping[str, object],
) -> None:
    tool_strict: Final = {key: value for key, value in strict_via.items() if key == "strict"}
    callers_strict_tools: Final = {key: value for key, value in strict_via.items() if key == "strict_tools"}

    body: Final = _cohere_v2_request_body(
        respx_mock,
        TOOL_CHOICE_MODEL,
        {
            "tools": [_tool("get_weather", CITY_PARAMETERS, **tool_strict), _tool("get_time", schema, **tool_strict)],
            **callers_strict_tools,
        },
    )

    assert body == _cohere_v2_body(TOOL_CHOICE_MODEL, {"tools": _tools_without_strict(inlined), "strict_tools": True})


def _callers_strict_tools(via: str, strict_tools: object) -> Mapping[str, object]:
    return {"strict_tools": strict_tools} if via == "kwarg" else {"extra_body": {"strict_tools": strict_tools}}


STRICT_TOOLS_VIA: Final = pytest.mark.parametrize("via", ["kwarg", "extra_body"])


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@STRICT_TOOLS_VIA
@pytest.mark.parametrize(
    ("tools", "strict_tools", "schema"),
    [
        pytest.param(_strict_tools(MINIMUM_SCHEMA), False, MINIMUM_SCHEMA, id="every-tool-strict"),
        pytest.param(
            [_tool("get_weather", CITY_PARAMETERS, strict=True), _tool("get_time", CITY_PARAMETERS)],
            True,
            CITY_PARAMETERS,
            id="some-tools-strict",
        ),
        pytest.param(
            _strict_tools(CITY_PARAMETERS, strict="true"), False, CITY_PARAMETERS, id="strict-flag-cohere-cannot-take"
        ),
        pytest.param(
            _tools_without_strict(_nested_schema(65, {"type": "string"})),
            True,
            _nested_schema(65, {"type": "string"}),
            id="schema-nested-past-the-check",
        ),
    ],
)
def test_cohere_v2_callers_own_strict_tools_wins_over_tool_strict(
    respx_mock: respx.MockRouter,
    via: str,
    tools: list[Mapping[str, object]],
    strict_tools: bool,
    schema: Mapping[str, object],
) -> None:
    body: Final = _cohere_v2_request_body(
        respx_mock, TOOL_CHOICE_MODEL, {"tools": tools, **_callers_strict_tools(via, strict_tools)}
    )

    assert body == _cohere_v2_body(
        TOOL_CHOICE_MODEL, {"tools": _tools_without_strict(schema), "strict_tools": strict_tools}
    )


@STRICT_TOOLS_VIA
def test_cohere_v2_callers_strict_tools_with_a_schema_cohere_refuses_is_a_400_without_drop_params(via: str) -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as error:
        litellm.completion(
            model=f"cohere_chat/{TOOL_CHOICE_MODEL}",
            messages=[WEATHER_QUESTION],
            api_key="cohere-test-key",
            tools=_tools_without_strict(MINIMUM_SCHEMA),
            **_callers_strict_tools(via, True),
        )

    assert error.value.status_code == 400


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@STRICT_TOOLS_VIA
def test_cohere_v2_callers_strict_tools_with_a_schema_cohere_refuses_is_dropped_with_drop_params(
    respx_mock: respx.MockRouter, via: str
) -> None:
    body: Final = _cohere_v2_request_body(
        respx_mock,
        TOOL_CHOICE_MODEL,
        {"tools": _tools_without_strict(MINIMUM_SCHEMA), "drop_params": True, **_callers_strict_tools(via, True)},
    )

    assert body == _cohere_v2_body(TOOL_CHOICE_MODEL, {"tools": _tools_without_strict(MINIMUM_SCHEMA)})


@STRICT_TOOLS_VIA
@pytest.mark.parametrize("strict_tools", ["true", 1])
def test_cohere_v2_callers_non_boolean_strict_tools_is_a_400_without_drop_params(
    via: str, strict_tools: object
) -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as error:
        litellm.completion(
            model=f"cohere_chat/{TOOL_CHOICE_MODEL}",
            messages=[WEATHER_QUESTION],
            api_key="cohere-test-key",
            tools=_tools_without_strict(CITY_PARAMETERS),
            **_callers_strict_tools(via, strict_tools),
        )

    assert error.value.status_code == 400


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@STRICT_TOOLS_VIA
@pytest.mark.parametrize(
    ("strict_tools", "drop_params"),
    [("true", True), (None, False)],
    ids=["string-dropped", "null-means-not-set"],
)
@pytest.mark.parametrize(
    ("tools", "cohere_fields"),
    [
        pytest.param(
            _tools_without_strict(CITY_PARAMETERS), {"tools": _tools_without_strict(CITY_PARAMETERS)}, id="no-tool-strict"
        ),
        pytest.param(
            _strict_tools(CITY_PARAMETERS),
            {"tools": _tools_without_strict(CITY_PARAMETERS), "strict_tools": True},
            id="every-tool-strict",
        ),
    ],
)
def test_cohere_v2_callers_strict_tools_cohere_cannot_take_leaves_strict_to_the_tools(
    respx_mock: respx.MockRouter,
    via: str,
    strict_tools: object,
    drop_params: bool,
    tools: list[Mapping[str, object]],
    cohere_fields: Mapping[str, object],
) -> None:
    body: Final = _cohere_v2_request_body(
        respx_mock,
        TOOL_CHOICE_MODEL,
        {"tools": tools, **_callers_strict_tools(via, strict_tools), **({"drop_params": True} if drop_params else {})},
    )

    assert body == _cohere_v2_body(TOOL_CHOICE_MODEL, cohere_fields)


@pytest.mark.parametrize("flag", ["true", 1, "false"])
def test_cohere_v2_non_boolean_strict_is_a_400_without_drop_params(flag: object) -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as error:
        litellm.completion(
            model=f"cohere_chat/{TOOL_CHOICE_MODEL}",
            messages=[WEATHER_QUESTION],
            api_key="cohere-test-key",
            tools=_strict_tools(CITY_PARAMETERS, strict=flag),
        )

    assert error.value.status_code == 400


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("flag", "drop_params"),
    [("true", True), (1, True), (None, False)],
    ids=["string-dropped", "integer-dropped", "null-means-not-strict"],
)
def test_cohere_v2_strict_flag_cohere_cannot_take_reaches_cohere_without_strict(
    respx_mock: respx.MockRouter, flag: object, drop_params: bool
) -> None:
    body: Final = _cohere_v2_request_body(
        respx_mock,
        TOOL_CHOICE_MODEL,
        {"tools": _strict_tools(CITY_PARAMETERS, strict=flag), **({"drop_params": True} if drop_params else {})},
    )

    assert body == _cohere_v2_body(TOOL_CHOICE_MODEL, {"tools": _tools_without_strict(CITY_PARAMETERS)})


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_strict_flag_cohere_cannot_take_is_dropped_alone_with_drop_params(
    respx_mock: respx.MockRouter,
) -> None:
    tools: Final = [
        _tool("get_weather", CITY_PARAMETERS, strict=True),
        _tool("get_time", CITY_PARAMETERS, strict="true"),
    ]

    body: Final = _cohere_v2_request_body(respx_mock, TOOL_CHOICE_MODEL, {"tools": tools, "drop_params": True})

    assert body == _cohere_v2_body(
        TOOL_CHOICE_MODEL, {"tools": _tools_without_strict(CITY_PARAMETERS), "strict_tools": True}
    )


WEATHER_CALL: Final = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "tool_call",
    [
        {**WEATHER_CALL, "index": 0},
        WEATHER_CALL,
        {**WEATHER_CALL, "function": {**WEATHER_CALL["function"], "provider_specific_fields": {"thought_signature": "sig"}}},
    ],
    ids=["litellm-response-call", "hand-written-call", "gemini-signed-call"],
)
def test_cohere_v2_tool_result_turn_reaches_cohere_with_only_the_tool_call_fields_cohere_takes(
    respx_mock: respx.MockRouter, tool_call: Mapping[str, object]
) -> None:
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "ok"}]}))
    )
    tool_result: Final = {"role": "tool", "tool_call_id": "call_1", "content": "18C, sunny"}

    litellm.completion(
        model=f"cohere_chat/{TOOL_CHOICE_MODEL}",
        messages=[
            WEATHER_QUESTION,
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            tool_result,
        ],
        tools=[WEATHER_TOOL],
        api_key="cohere-test-key",
    )

    assert _sent_body(route)["messages"] == [
        WEATHER_QUESTION,
        {"role": "assistant", "tool_calls": [WEATHER_CALL]},
        tool_result,
    ]


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_responses_function_call_output_turn_reaches_cohere_without_tool_call_index(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "ok"}]}))
    )

    litellm.responses(
        model=f"cohere_chat/{TOOL_CHOICE_MODEL}",
        input=[
            {"role": "user", "content": "What is the weather in Paris?"},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city": "Paris"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": "18C, sunny"},
        ],
        tools=[{"type": "function", "name": "get_weather", "parameters": CITY_PARAMETERS}],
        api_key="cohere-test-key",
    )

    sent_tool_calls: Final = list(
        itertools.chain.from_iterable(message.get("tool_calls", []) for message in _sent_body(route)["messages"])
    )
    assert sent_tool_calls == [WEATHER_CALL]


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(_object_schema({"minimum": {"type": "integer"}}), id="property-named-like-a-keyword"),
        pytest.param(_object_schema({"code": {"type": "string", "pattern": "[^a-z]+"}}), id="negated-class"),
        pytest.param(_object_schema({"price": {"type": "string", "pattern": "\\$[0-9]+"}}), id="escaped-dollar"),
        pytest.param(
            {**_object_schema({"n": {"$ref": "#/$defs/n"}}), "$defs": {"n": {"type": "integer", "minimum": 1}}},
            id="keyword-inside-defs",
        ),
        pytest.param(
            _object_schema({"email": {"anyOf": [{"type": "string", "format": "email"}, {"type": "null"}]}}),
            id="nullable-format",
        ),
        pytest.param(
            _object_schema({"pair": {"type": "array", "prefixItems": [{"type": "integer", "minimum": 1}]}}),
            id="keyword-inside-prefix-items",
        ),
        pytest.param(
            _object_schema({"name": {"type": "string"}}, additionalProperties={"type": "integer", "minimum": 1}),
            id="keyword-inside-additional-properties",
        ),
        pytest.param(_nested_schema(64, {"type": "integer"}), id="nested-to-the-deepest-checked-level"),
    ],
)
def test_cohere_v2_json_schema_cohere_accepts_reaches_cohere_unchanged(
    respx_mock: respx.MockRouter, schema: Mapping[str, object]
) -> None:
    body: Final = _cohere_v2_request_body(
        respx_mock, JSON_SCHEMA_MODEL, {"response_format": _json_schema_format(schema)}
    )

    assert body == _cohere_v2_body(
        JSON_SCHEMA_MODEL, {"response_format": {"type": "json_object", "json_schema": schema}}
    )


def test_cohere_v2_tool_choice_400_shortens_a_long_value() -> None:
    long_choice: Final = "x" * 5000

    with pytest.raises(litellm.UnsupportedParamsError) as error:
        litellm.completion(
            model=f"cohere_chat/{TOOL_CHOICE_MODEL}",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            api_key="cohere-test-key",
            tools=[WEATHER_TOOL],
            tool_choice=long_choice,
        )

    assert long_choice not in str(error.value)


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_tool_choice_follows_a_later_model_registration(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    params: Final = {"tools": [WEATHER_TOOL], "tool_choice": "none"}
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.completion(
            model="cohere_chat/cohere-registered-later",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            api_key="cohere-test-key",
            **params,
        )

    litellm.register_model(
        {
            "cohere_chat/cohere-registered-later": {
                "litellm_provider": "cohere_chat",
                "mode": "chat",
                "supports_tool_choice": True,
            }
        }
    )
    body: Final = _cohere_v2_request_body(respx_mock, "cohere-registered-later", params)

    assert body == _cohere_v2_body("cohere-registered-later", {"tools": [WEATHER_TOOL], "tool_choice": "NONE"})


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("provider", ["cohere", "cohere_chat"])
def test_cohere_v2_tool_choice_follows_deployment_model_info(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "ok"}]}))
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "cohere-unlisted",
                "litellm_params": {"model": f"{provider}/cohere-unlisted-alias", "api_key": "cohere-test-key"},
                "model_info": {"supports_tool_choice": True},
            }
        ]
    )

    router.completion(
        model="cohere-unlisted", messages=[WEATHER_QUESTION], tools=[WEATHER_TOOL], tool_choice="required"
    )

    assert _sent_body(route) == _cohere_v2_body(
        "cohere-unlisted-alias", {"tools": [WEATHER_TOOL], "tool_choice": "REQUIRED"}
    )


SCHEMA_NOTE: Final = "internal-note-7f3a"
RESPONSE_FORMATS_WITH_CONTENTS: Final = [
    pytest.param(
        "command-r-08-2024",
        {
            "tools": [WEATHER_TOOL],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "city", "schema": {**CITY_SCHEMA, "description": SCHEMA_NOTE}},
            },
        },
        id="schema-beside-tools-on-command-r",
    ),
    pytest.param(
        JSON_SCHEMA_MODEL, {"response_format": {"type": "grammar", "grammar": SCHEMA_NOTE}}, id="unknown-type"
    ),
]


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(("model", "params"), RESPONSE_FORMATS_WITH_CONTENTS)
def test_cohere_v2_drop_warning_leaves_out_the_response_format_contents(
    respx_mock: respx.MockRouter, caplog: pytest.LogCaptureFixture, model: str, params: Mapping[str, object]
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        _cohere_v2_request_body(respx_mock, model, {**params, "drop_params": True})

    warnings: Final = [
        record.getMessage() for record in caplog.records if record.getMessage().startswith("Dropping response_format=")
    ]
    assert warnings
    assert not any(SCHEMA_NOTE in warning for warning in warnings)


@pytest.mark.parametrize(("model", "params"), RESPONSE_FORMATS_WITH_CONTENTS)
def test_cohere_v2_response_format_400_leaves_out_its_contents(model: str, params: Mapping[str, object]) -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as error:
        litellm.completion(
            model=f"cohere_chat/{model}",
            messages=[{"role": "user", "content": "Name one city and its country."}],
            api_key="cohere-test-key",
            **params,
        )

    assert "response_format" in str(error.value)
    assert SCHEMA_NOTE not in str(error.value)


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("model", "params", "allowed", "cohere_fields"),
    [
        pytest.param(
            NO_TOOL_CHOICE_MODEL,
            {"tools": [WEATHER_TOOL], "tool_choice": "none"},
            "tool_choice",
            {"tools": [WEATHER_TOOL], "tool_choice": "NONE"},
            id="model-without-tool-choice",
        ),
        pytest.param(
            TOOL_CHOICE_MODEL,
            {"tools": [WEATHER_TOOL, TIME_TOOL], "tool_choice": NAMED_WEATHER_CHOICE},
            "tool_choice",
            {"tools": [WEATHER_TOOL, TIME_TOOL], "tool_choice": NAMED_WEATHER_CHOICE},
            id="named-tool-choice-among-several",
        ),
        pytest.param(
            "cohere-fine-tune",
            {"response_format": {"type": "json_object"}},
            "response_format",
            {"response_format": {"type": "json_object"}},
            id="unmapped-model",
        ),
        pytest.param(
            "command-r-08-2024",
            {"tools": [WEATHER_TOOL], "response_format": {"type": "json_object"}},
            "response_format",
            {"tools": [WEATHER_TOOL], "response_format": {"type": "json_object"}},
            id="response-format-beside-tools-on-command-r",
        ),
        pytest.param(
            REASONING_MODEL,
            {"reasoning_effort": "extreme"},
            "reasoning_effort",
            {"reasoning_effort": "extreme"},
            id="unknown-effort",
        ),
        pytest.param(
            REASONING_MODEL,
            {"reasoning_effort": "low"},
            "reasoning_effort",
            {"thinking": LOW_THINKING},
            id="effort-cohere-takes-as-thinking",
        ),
        pytest.param(
            REASONING_MODEL,
            {"reasoning_effort": "default"},
            "reasoning_effort",
            {},
            id="default-effort",
        ),
    ],
)
@pytest.mark.parametrize(
    "allowlist_of",
    [pytest.param(lambda name: [name], id="list"), pytest.param(lambda name: name, id="string")],
)
def test_cohere_v2_allowed_openai_params_skip_the_unsupported_check(
    respx_mock: respx.MockRouter,
    model: str,
    params: Mapping[str, object],
    allowed: str,
    cohere_fields: Mapping[str, object],
    allowlist_of: Callable[[str], object],
) -> None:
    body: Final = _cohere_v2_request_body(respx_mock, model, {**params, "allowed_openai_params": allowlist_of(allowed)})

    assert body == _cohere_v2_body(model, cohere_fields)


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("deployment", "params", "cohere_body"),
    [
        pytest.param(
            {
                "litellm_params": {"model": "cohere_chat/v2/cohere-fine-tune-v2-route"},
                "model_info": {
                    "supports_tool_choice": True,
                    "supports_response_schema": True,
                    "supports_reasoning": True,
                },
            },
            {
                "tools": [WEATHER_TOOL],
                "tool_choice": "none",
                "response_format": {"type": "json_object"},
                "reasoning_effort": "low",
            },
            _cohere_v2_body(
                "cohere-fine-tune-v2-route",
                {
                    "tools": [WEATHER_TOOL],
                    "tool_choice": "NONE",
                    "response_format": {"type": "json_object"},
                    "thinking": LOW_THINKING,
                },
            ),
            id="v2-route-model-info-flags",
        ),
        pytest.param(
            {
                "litellm_params": {"model": "cohere_chat/cohere-fine-tune-on-command-a"},
                "model_info": {"base_model": "command-a-03-2025"},
            },
            {"tools": [WEATHER_TOOL], "tool_choice": "none", "response_format": {"type": "json_object"}},
            _cohere_v2_body(
                "cohere-fine-tune-on-command-a",
                {"tools": [WEATHER_TOOL], "tool_choice": "NONE", "response_format": {"type": "json_object"}},
            ),
            id="base-model-with-tool-choice-and-json",
        ),
        pytest.param(
            {
                "litellm_params": {"model": "cohere_chat/cohere-fine-tune-on-a-reasoning-model"},
                "model_info": {"base_model": REASONING_MODEL},
            },
            {"reasoning_effort": "low"},
            _cohere_v2_body("cohere-fine-tune-on-a-reasoning-model", {"thinking": LOW_THINKING}),
            id="base-model-with-reasoning",
        ),
    ],
)
def test_cohere_v2_deployment_model_info_unlocks_params(
    respx_mock: respx.MockRouter,
    deployment: Mapping[str, Mapping[str, object]],
    params: Mapping[str, object],
    cohere_body: Mapping[str, object],
) -> None:
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "ok"}]}))
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "cohere-fine-tune",
                "litellm_params": {**deployment["litellm_params"], "api_key": "cohere-test-key"},
                "model_info": deployment["model_info"],
            }
        ]
    )

    router.completion(model="cohere-fine-tune", messages=[WEATHER_QUESTION], **params)

    assert _sent_body(route) == cohere_body


def test_cohere_v2_pre_call_checks_skip_a_deployment_without_json_mode() -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "cohere-json",
                "litellm_params": {"model": f"cohere_chat/{model}", "api_key": "cohere-test-key", "order": order},
            }
            for order, model in ((1, NO_JSON_SCHEMA_MODEL), (2, JSON_SCHEMA_MODEL))
        ],
        enable_pre_call_checks=True,
    )

    picked: Final = router.get_available_deployment(
        model="cohere-json",
        messages=[{"role": "user", "content": "Name one city and its country."}],
        request_kwargs={
            "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": CITY_SCHEMA}}
        },
    )

    assert picked["litellm_params"]["model"] == f"cohere_chat/{JSON_SCHEMA_MODEL}"


ARITHMETIC_QUESTION: Final = {"role": "user", "content": "What is 17 * 23?"}
COHERE_THINKING_USAGE: Final = {
    "billed_units": {"input_tokens": 12, "output_tokens": 38},
    "tokens": {"input_tokens": 66, "output_tokens": 38, "reasoning_tokens": 35},
}


def _cohere_v2_ndjson(events: tuple[dict[str, object], ...]) -> httpx.Response:
    return httpx.Response(200, content="".join(json.dumps(event) + "\n" for event in events).encode())


def _cohere_v2_content_events(index: int, part_type: str, pieces: tuple[str, ...]) -> tuple[dict[str, object], ...]:
    return (
        {"type": "content-start", "index": index, "delta": {"message": {"content": {"type": part_type, part_type: ""}}}},
        *(
            {"type": "content-delta", "index": index, "delta": {"message": {"content": {part_type: piece}}}}
            for piece in pieces
        ),
        {"type": "content-end", "index": index},
    )


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_cohere_v2_response_returns_thinking_and_reasoning_tokens(
    respx_mock: respx.MockRouter, sync_mode: bool
) -> None:
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                **_cohere_v2_response(
                    {
                        "content": [
                            {"type": "thinking", "thinking": "17 * 20 is 340, "},
                            {"type": "thinking", "thinking": "plus 17 * 3 is 391."},
                            {"type": "text", "text": "391"},
                        ]
                    }
                ),
                "usage": COHERE_THINKING_USAGE,
            },
        )
    )
    kwargs: Final = {
        "model": f"cohere_chat/v2/{REASONING_MODEL}",
        "messages": [ARITHMETIC_QUESTION],
        "api_key": "cohere-test-key",
    }

    response: Final = litellm.completion(**kwargs) if sync_mode else await litellm.acompletion(**kwargs)

    assert response.choices[0].message.content == "391"
    assert response.choices[0].message.reasoning_content == "17 * 20 is 340, plus 17 * 3 is 391."
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (12, 38)
    assert response.usage.completion_tokens_details.reasoning_tokens == 35


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_reasoning_tokens_never_exceed_the_billed_output_tokens(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                **_cohere_v2_response({"content": [{"type": "text", "text": "391"}]}),
                "usage": {
                    "billed_units": {"input_tokens": 12, "output_tokens": 30},
                    "tokens": {"input_tokens": 66, "output_tokens": 38, "reasoning_tokens": 35},
                },
            },
        )
    )

    response: Final = litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}", messages=[ARITHMETIC_QUESTION], api_key="cohere-test-key"
    )

    assert response.usage.completion_tokens == 30
    assert response.usage.completion_tokens_details.reasoning_tokens == 30


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_tool_call_response_keeps_its_thinking(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json=_cohere_v2_response(
                {
                    "content": [{"type": "thinking", "thinking": "I need the weather for Paris."}],
                    "tool_calls": [
                        {
                            "id": "get_weather_0",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                        }
                    ],
                },
                finish_reason="TOOL_CALL",
            ),
        )
    )

    response: Final = litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}",
        messages=[WEATHER_QUESTION],
        tools=[WEATHER_TOOL],
        api_key="cohere-test-key",
    )

    message: Final = response.choices[0].message
    assert message.reasoning_content == "I need the weather for Paris."
    assert [(call.id, json.loads(call.function.arguments)) for call in message.tool_calls] == [
        ("get_weather_0", {"city": "Paris"})
    ]
    assert response.choices[0].finish_reason == "tool_calls"


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_cohere_v2_stream_returns_thinking_and_cohere_usage(respx_mock: respx.MockRouter, sync_mode: bool) -> None:
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=_cohere_v2_ndjson(
            (
                {"type": "message-start", "id": "7f3e", "delta": {"message": {"role": "assistant"}}},
                *_cohere_v2_content_events(0, "thinking", ("17 * 20 is 340, ", "plus 17 * 3 is 391.")),
                *_cohere_v2_content_events(1, "text", ("39", "1")),
                {"type": "message-end", "delta": {"finish_reason": "COMPLETE", "usage": COHERE_THINKING_USAGE}},
            )
        )
    )
    kwargs: Final = {
        "model": f"cohere_chat/v2/{REASONING_MODEL}",
        "messages": [ARITHMETIC_QUESTION],
        "stream": True,
        "stream_options": {"include_usage": True},
        "api_key": "cohere-test-key",
    }

    chunks: Final = (
        list(litellm.completion(**kwargs))
        if sync_mode
        else [chunk async for chunk in await litellm.acompletion(**kwargs)]
    )
    rebuilt: Final = litellm.stream_chunk_builder(chunks)

    assert rebuilt is not None
    assert rebuilt.choices[0].message.content == "391"
    assert rebuilt.choices[0].message.reasoning_content == "17 * 20 is 340, plus 17 * 3 is 391."
    assert rebuilt.choices[0].finish_reason == "stop"
    assert (rebuilt.usage.prompt_tokens, rebuilt.usage.completion_tokens) == (12, 38)
    assert rebuilt.usage.completion_tokens_details.reasoning_tokens == 35
    assert len({chunk.id for chunk in chunks}) == 1


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_cohere_v2_stream_returns_thinking_before_tool_calls(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=_cohere_v2_ndjson(
            (
                {"type": "message-start", "id": "9a1c", "delta": {"message": {"role": "assistant"}}},
                *_cohere_v2_content_events(0, "thinking", ("Two cities, ", "two calls.")),
                *_cohere_v2_tool_call_events(0, "get_weather_paris", "Paris"),
                *_cohere_v2_tool_call_events(1, "get_weather_tokyo", "Tokyo"),
                {"type": "message-end", "delta": {"finish_reason": "TOOL_CALL", "usage": COHERE_THINKING_USAGE}},
            )
        )
    )

    response: Final = await litellm.acompletion(
        model=f"cohere_chat/v2/{REASONING_MODEL}",
        messages=[{"role": "user", "content": "What is the weather in Paris and in Tokyo?"}],
        tools=[WEATHER_TOOL],
        stream=True,
        stream_options={"include_usage": True},
        api_key="cohere-test-key",
    )
    rebuilt: Final = litellm.stream_chunk_builder([chunk async for chunk in response])

    assert rebuilt is not None
    assert rebuilt.choices[0].message.reasoning_content == "Two cities, two calls."
    assert [call.id for call in rebuilt.choices[0].message.tool_calls] == ["get_weather_paris", "get_weather_tokyo"]
    assert rebuilt.choices[0].finish_reason == "tool_calls"
    assert rebuilt.usage.completion_tokens_details.reasoning_tokens == 35


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_stream_cut_off_at_max_tokens_finishes_with_length(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=_cohere_v2_ndjson(
            (
                {"type": "message-start", "id": "3c8e", "delta": {"message": {"role": "assistant"}}},
                *_cohere_v2_content_events(0, "thinking", ("17 * 20 is",)),
                {"type": "message-end", "delta": {"finish_reason": "MAX_TOKENS", "usage": COHERE_THINKING_USAGE}},
            )
        )
    )

    response: Final = litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}",
        messages=[ARITHMETIC_QUESTION],
        stream=True,
        max_tokens=40,
        api_key="cohere-test-key",
    )
    rebuilt: Final = litellm.stream_chunk_builder(list(response))

    assert rebuilt is not None
    assert rebuilt.choices[0].finish_reason == "length"


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_stream_cut_before_message_end_raises(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=_cohere_v2_ndjson(
            (
                {"type": "message-start", "id": "6d0a", "delta": {"message": {"role": "assistant"}}},
                *_cohere_v2_content_events(0, "text", ("Hello wor",)),
            )
        )
    )

    response: Final = litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}",
        messages=[ARITHMETIC_QUESTION],
        stream=True,
        api_key="cohere-test-key",
    )

    with pytest.raises(litellm.exceptions.MidStreamFallbackError, match="Stream ended before a finish_reason was received"):
        list(response)


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("stream", [True, False])
def test_cohere_v2_usage_without_billed_units_counts_cohere_tokens(respx_mock: respx.MockRouter, stream: bool) -> None:
    usage: Final = {"tokens": COHERE_THINKING_USAGE["tokens"]}
    respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=_cohere_v2_ndjson(
            (
                {"type": "message-start", "id": "5b2d", "delta": {"message": {"role": "assistant"}}},
                *_cohere_v2_content_events(0, "text", ("391",)),
                {"type": "message-end", "delta": {"finish_reason": "COMPLETE", "usage": usage}},
            )
        )
        if stream
        else httpx.Response(
            200, json={**_cohere_v2_response({"content": [{"type": "text", "text": "391"}]}), "usage": usage}
        )
    )

    response: Final = litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}",
        messages=[ARITHMETIC_QUESTION],
        stream=stream,
        **({"stream_options": {"include_usage": True}} if stream else {}),
        api_key="cohere-test-key",
    )
    final: Final = litellm.stream_chunk_builder(list(response)) if stream else response

    assert final is not None
    assert (final.usage.prompt_tokens, final.usage.completion_tokens, final.usage.total_tokens) == (66, 38, 104)
    assert final.usage.completion_tokens_details.reasoning_tokens == 35


PARIS_TOOL_CALL: Final = {
    "id": "get_weather_0",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("assistant_turn", "cohere_turn"),
    [
        (
            {"role": "assistant", "content": "391", "reasoning_content": "17 * 23 is 391."},
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "17 * 23 is 391."}, {"type": "text", "text": "391"}],
            },
        ),
        (
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "391"}],
                "thinking_blocks": [
                    {"type": "thinking", "thinking": "17 * 20 is 340.", "signature": ""},
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "thinking", "thinking": "Plus 51 is 391.", "signature": ""},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "17 * 20 is 340.\nPlus 51 is 391."},
                    {"type": "text", "text": "391"},
                ],
            },
        ),
        (
            {
                "role": "assistant",
                "content": "391",
                "reasoning_content": "17 * 23 is 391.",
                "thinking_blocks": [{"type": "thinking", "thinking": "23 * 17 is 391.", "signature": ""}],
            },
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "17 * 23 is 391."}, {"type": "text", "text": "391"}],
            },
        ),
        (
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "17 * 23 is 391."}, {"type": "text", "text": "391"}],
                "reasoning_content": "17 * 23 is 391.",
            },
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "17 * 23 is 391."}, {"type": "text", "text": "391"}],
            },
        ),
        (
            {"role": "assistant", "content": None, "tool_calls": [PARIS_TOOL_CALL], "reasoning_content": "Check Paris."},
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "Check Paris."}],
                "tool_calls": [PARIS_TOOL_CALL],
            },
        ),
        (
            {"role": "assistant", "content": "", "reasoning_content": "Nothing to say."},
            {"role": "assistant", "content": ""},
        ),
        (
            {"role": "assistant", "content": "391", "thinking_blocks": [{"type": "redacted_thinking", "data": "x"}]},
            {"role": "assistant", "content": "391"},
        ),
        (
            {
                "role": "assistant",
                "content": "391",
                "thinking_blocks": [{"type": "thinking", "thinking": "Claude worked it out.", "signature": "claude-signed"}],
            },
            {"role": "assistant", "content": "391"},
        ),
        (
            {
                "role": "assistant",
                "content": "391",
                "reasoning_content": "Claude worked it out.",
                "thinking_blocks": [{"type": "thinking", "thinking": "Claude worked it out.", "signature": "claude-signed"}],
            },
            {"role": "assistant", "content": "391"},
        ),
    ],
)
def test_cohere_v2_resent_assistant_thinking_becomes_cohere_thinking_content(
    respx_mock: respx.MockRouter, assistant_turn: Mapping[str, object], cohere_turn: Mapping[str, object]
) -> None:
    follow_up: Final = {"role": "user", "content": "Now divide that by 17."}
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "23"}]}))
    )

    litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}",
        messages=[ARITHMETIC_QUESTION, assistant_turn, follow_up],
        api_key="cohere-test-key",
    )

    assert _sent_body(route)["messages"] == [ARITHMETIC_QUESTION, cohere_turn, follow_up]


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_resent_history_sends_a_repeated_tool_call_once(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "18 C"}]}))
    )
    tool_result: Final = {"role": "tool", "tool_call_id": "get_weather_0", "content": "18 C and sunny"}

    litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}",
        messages=[
            WEATHER_QUESTION,
            {"role": "assistant", "content": None, "reasoning_content": "Check Paris.", "tool_calls": [PARIS_TOOL_CALL]},
            {"role": "assistant", "content": None, "tool_calls": [PARIS_TOOL_CALL]},
            tool_result,
        ],
        tools=[WEATHER_TOOL],
        api_key="cohere-test-key",
    )

    assert _sent_body(route)["messages"] == [
        WEATHER_QUESTION,
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "Check Paris."}], "tool_calls": [PARIS_TOOL_CALL]},
        tool_result,
    ]


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_resent_history_drops_a_repeated_tool_call_turn_left_with_only_thinking(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "18 C"}]}))
    )
    tool_result: Final = {"role": "tool", "tool_call_id": "get_weather_0", "content": "18 C and sunny"}

    litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}",
        messages=[
            WEATHER_QUESTION,
            {"role": "assistant", "content": None, "tool_calls": [PARIS_TOOL_CALL]},
            {"role": "assistant", "content": None, "reasoning_content": "Check Paris.", "tool_calls": [PARIS_TOOL_CALL]},
            tool_result,
        ],
        tools=[WEATHER_TOOL],
        api_key="cohere-test-key",
    )

    sent: Final = _sent_body(route)["messages"]
    assert [message["role"] for message in sent] == ["user", "assistant", "tool"]
    assert sent[1]["tool_calls"] == [PARIS_TOOL_CALL]


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    "history",
    [
        pytest.param(
            [
                WEATHER_QUESTION,
                {"role": "assistant", "tool_calls": [PARIS_TOOL_CALL]},
                {"role": "assistant", "tool_calls": [{"id": "get_weather_0", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Rome"}'}}]},
                {"role": "tool", "tool_call_id": "get_weather_0", "content": "18 C and sunny"},
            ],
            id="same-id-different-call",
        ),
        pytest.param(
            [
                WEATHER_QUESTION,
                {"role": "assistant", "tool_calls": [PARIS_TOOL_CALL]},
                {"role": "tool", "tool_call_id": "get_weather_0", "content": "18 C and sunny"},
                {"role": "assistant", "tool_calls": [PARIS_TOOL_CALL]},
                {"role": "tool", "tool_call_id": "get_weather_0", "content": "18 C and sunny"},
            ],
            id="whole-tool-turn-repeated",
        ),
    ],
)
def test_cohere_v2_resent_history_leaves_other_repeated_tool_ids_for_cohere_to_reject(
    respx_mock: respx.MockRouter, history: list[Mapping[str, object]]
) -> None:
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "18 C"}]}))
    )

    litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}", messages=history, tools=[WEATHER_TOOL], api_key="cohere-test-key"
    )

    assert _sent_body(route)["messages"] == history


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_drops_litellm_reply_fields_from_non_assistant_messages(respx_mock: respx.MockRouter) -> None:
    reply_fields: Final = {
        "provider_specific_fields": {"citations": None},
        "reasoning_items": [{"type": "reasoning", "id": "rs_1"}],
        "thinking_blocks": [{"type": "thinking", "thinking": "Recall the table.", "signature": ""}],
    }
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "391"}]}))
    )

    litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}",
        messages=[{**ARITHMETIC_QUESTION, **reply_fields}],
        api_key="cohere-test-key",
    )

    assert _sent_body(route)["messages"] == [ARITHMETIC_QUESTION]


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("deployment", "resends_thinking"),
    [
        pytest.param({"litellm_params": {"model": f"cohere_chat/v2/{NON_REASONING_MODEL}"}}, False, id="listed"),
        pytest.param({"litellm_params": {"model": "cohere_chat/v2/command-z-reasoning-unlisted"}}, False, id="unlisted"),
        pytest.param(
            {
                "litellm_params": {"model": "cohere_chat/cohere-fine-tune-that-reasons"},
                "model_info": {"supports_reasoning": True},
            },
            True,
            id="unlisted-deployment-declares-reasoning",
        ),
        pytest.param(
            {
                "litellm_params": {"model": "cohere_chat/cohere-fine-tune-on-command-a-reasoning"},
                "model_info": {"base_model": f"cohere_chat/{REASONING_MODEL}"},
            },
            True,
            id="unlisted-with-reasoning-base-model",
        ),
        pytest.param(
            {
                "litellm_params": {"model": "cohere_chat/cohere-fine-tune-on-command-a"},
                "model_info": {"base_model": f"cohere_chat/{NON_REASONING_MODEL}"},
            },
            False,
            id="prefixed-base-model",
        ),
        pytest.param(
            {
                "litellm_params": {"model": "cohere_chat/cohere-fine-tune-without-reasoning"},
                "model_info": {"supports_reasoning": False},
            },
            False,
            id="deployment-declares-no-reasoning",
        ),
        pytest.param(
            {
                "litellm_params": {"model": "cohere_chat/cohere-fine-tune-priced-as-reasoning"},
                "model_info": {"base_model": f"cohere_chat/{REASONING_MODEL}", "supports_reasoning": False},
            },
            False,
            id="deployment-declares-no-reasoning-over-reasoning-base-model",
        ),
    ],
)
def test_cohere_v2_resent_thinking_goes_only_to_models_that_reason(
    respx_mock: respx.MockRouter, deployment: Mapping[str, Mapping[str, object]], resends_thinking: bool
) -> None:
    follow_up: Final = {"role": "user", "content": "Now divide that by 17."}
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "23"}]}))
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "cohere-deployment",
                "litellm_params": {**deployment["litellm_params"], "api_key": "cohere-test-key"},
                "model_info": deployment.get("model_info", {}),
            }
        ]
    )
    assistant_turn: Final = {"role": "assistant", "content": "391", "reasoning_content": "17 * 23 is 391."}
    thinking_turn: Final = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "17 * 23 is 391."}, {"type": "text", "text": "391"}],
    }

    router.completion(model="cohere-deployment", messages=[ARITHMETIC_QUESTION, assistant_turn, follow_up])

    sent_turn: Final = thinking_turn if resends_thinking else {"role": "assistant", "content": "391"}
    assert _sent_body(route)["messages"] == [ARITHMETIC_QUESTION, sent_turn, follow_up]


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("alias", "resends_thinking"),
    [("command-z", False), ("command-z-reasoning", True), ("command-y", False), ("command-x", False)],
)
def test_cohere_v2_alias_resends_thinking_only_when_its_versioned_name_reasons(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, alias: str, resends_thinking: bool
) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    litellm.register_model(
        {
            "command-z-05-2026": {"litellm_provider": "cohere_chat", "mode": "chat", "supports_reasoning": False},
            "command-z-reasoning-05-2026": {
                "litellm_provider": "cohere_chat",
                "mode": "chat",
                "supports_reasoning": True,
            },
            "command-y-1.0": {"litellm_provider": "cohere_chat", "mode": "chat", "supports_reasoning": False},
            "command-x-01-2026": {"litellm_provider": "cohere_chat", "mode": "chat", "supports_reasoning": False},
            "command-x-05-2026": {"litellm_provider": "cohere_chat", "mode": "chat", "supports_reasoning": True},
        }
    )
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        return_value=httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "23"}]}))
    )
    follow_up: Final = {"role": "user", "content": "Now divide that by 17."}
    assistant_turn: Final = {"role": "assistant", "content": "391", "reasoning_content": "17 * 23 is 391."}
    thinking_turn: Final = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "17 * 23 is 391."}, {"type": "text", "text": "391"}],
    }

    litellm.completion(
        model=f"cohere_chat/v2/{alias}",
        messages=[ARITHMETIC_QUESTION, assistant_turn, follow_up],
        api_key="cohere-test-key",
    )

    sent_turn: Final = thinking_turn if resends_thinking else {"role": "assistant", "content": "391"}
    assert _sent_body(route)["messages"] == [ARITHMETIC_QUESTION, sent_turn, follow_up]


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_conversation_resending_the_returned_message_keeps_its_thinking(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json=_cohere_v2_response(
                    {"content": [{"type": "thinking", "thinking": "17 * 23 is 391."}, {"type": "text", "text": "391"}]}
                ),
            ),
            httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "23"}]})),
        ]
    )
    follow_up: Final = {"role": "user", "content": "Now divide that by 17."}
    first: Final = litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}", messages=[ARITHMETIC_QUESTION], api_key="cohere-test-key"
    )

    litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}",
        messages=[ARITHMETIC_QUESTION, first.choices[0].message, follow_up],
        api_key="cohere-test-key",
    )

    assert _sent_body(route)["messages"][1] == {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "17 * 23 is 391."}, {"type": "text", "text": "391"}],
    }


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_conversation_resending_a_cited_answer_sends_cohere_only_its_text(
    respx_mock: respx.MockRouter,
) -> None:
    citation: Final = {
        "start": 0,
        "end": 3,
        "text": "391",
        "type": "TEXT_CONTENT",
        "sources": [{"type": "document", "id": "doc:0", "document": {"id": "doc:0", "title": "Times table"}}],
    }
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        side_effect=[
            httpx.Response(
                200, json=_cohere_v2_response({"content": [{"type": "text", "text": "391"}], "citations": [citation]})
            ),
            httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "23"}]})),
        ]
    )
    follow_up: Final = {"role": "user", "content": "Now divide that by 17."}
    documents: Final = [{"data": {"title": "Times table", "snippet": "17 * 23 = 391"}}]
    first: Final = litellm.completion(
        model=f"cohere_chat/v2/{NON_REASONING_MODEL}",
        messages=[ARITHMETIC_QUESTION],
        documents=documents,
        api_key="cohere-test-key",
    )

    litellm.completion(
        model=f"cohere_chat/v2/{NON_REASONING_MODEL}",
        messages=[ARITHMETIC_QUESTION, first.choices[0].message, follow_up],
        documents=documents,
        api_key="cohere-test-key",
    )

    assert first.choices[0].message.annotations
    assert _sent_body(route)["messages"][1] == {"role": "assistant", "content": "391"}


@pytest.mark.usefixtures("_cohere_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
def test_cohere_v2_tool_conversation_resending_the_returned_message_keeps_its_thinking(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(COHERE_V2_CHAT_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json=_cohere_v2_response(
                    {"content": [{"type": "thinking", "thinking": "Check Paris."}], "tool_calls": [PARIS_TOOL_CALL]},
                    finish_reason="TOOL_CALL",
                ),
            ),
            httpx.Response(200, json=_cohere_v2_response({"content": [{"type": "text", "text": "Sunny, 18 C."}]})),
        ]
    )
    first: Final = litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}", messages=[WEATHER_QUESTION], tools=[WEATHER_TOOL], api_key="cohere-test-key"
    )
    tool_result: Final = {"role": "tool", "tool_call_id": "get_weather_0", "content": "18 C and sunny"}

    litellm.completion(
        model=f"cohere_chat/v2/{REASONING_MODEL}",
        messages=[WEATHER_QUESTION, first.choices[0].message, tool_result],
        tools=[WEATHER_TOOL],
        api_key="cohere-test-key",
    )

    assert _sent_body(route)["messages"][1] == {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "Check Paris."}],
        "tool_calls": [PARIS_TOOL_CALL],
    }


_WEATHER_TOOLS: Final = [
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}
]
_COHERE_V1_ROUTES: Final = [("v1/command-r", "cohere_chat"), ("cohere.command-r-v1:0", "bedrock")]


_UNSENDABLE_TOOL_CHOICES: Final = ["required", "none", {"type": "function", "function": {"name": "get_weather"}}]


@pytest.mark.parametrize("tool_choice", _UNSENDABLE_TOOL_CHOICES)
def test_cohere_v1_tool_choice_it_cannot_send_is_a_400_without_drop_params(tool_choice: object) -> None:
    with pytest.raises(litellm.UnsupportedParamsError) as error:
        litellm.utils.get_optional_params(
            model="v1/command-r", custom_llm_provider="cohere_chat", tools=_WEATHER_TOOLS, tool_choice=tool_choice
        )

    assert error.value.status_code == 400


@pytest.mark.parametrize("tool_choice", _UNSENDABLE_TOOL_CHOICES)
def test_bedrock_cohere_still_sends_the_tools_and_leaves_tool_choice_out(tool_choice: object) -> None:
    mapped: Final = litellm.utils.get_optional_params(
        model="cohere.command-r-v1:0", custom_llm_provider="bedrock", tools=_WEATHER_TOOLS, tool_choice=tool_choice
    )

    assert mapped == {"stream": False, "tools": _WEATHER_TOOLS}


@pytest.mark.parametrize(("model", "provider"), _COHERE_V1_ROUTES)
@pytest.mark.parametrize("drop_via", ["request", "global"])
def test_cohere_v1_tool_choice_it_cannot_send_is_dropped_with_drop_params(
    monkeypatch: pytest.MonkeyPatch, model: str, provider: str, drop_via: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", drop_via == "global")

    mapped: Final = litellm.utils.get_optional_params(
        model=model,
        custom_llm_provider=provider,
        tools=_WEATHER_TOOLS,
        tool_choice="required",
        **({"drop_params": True} if drop_via == "request" else {}),
    )

    assert mapped.get("tools") == _WEATHER_TOOLS
    assert "tool_choice" not in mapped


@pytest.mark.parametrize(("model", "provider"), _COHERE_V1_ROUTES)
def test_cohere_v1_tool_choice_auto_keeps_the_tools_and_sends_no_tool_choice(model: str, provider: str) -> None:
    mapped: Final = litellm.utils.get_optional_params(
        model=model, custom_llm_provider=provider, tools=_WEATHER_TOOLS, tool_choice="auto"
    )

    assert mapped.get("tools") == _WEATHER_TOOLS
    assert "tool_choice" not in mapped


@pytest.mark.parametrize(("model", "provider"), _COHERE_V1_ROUTES)
def test_cohere_v1_tool_choice_named_in_allowed_openai_params_is_sent_as_is(model: str, provider: str) -> None:
    mapped: Final = litellm.utils.get_optional_params(
        model=model,
        custom_llm_provider=provider,
        tools=_WEATHER_TOOLS,
        tool_choice="required",
        allowed_openai_params=["tool_choice"],
    )

    assert mapped.get("tool_choice") == "required"


@pytest.mark.parametrize(("model", "provider"), _COHERE_V1_ROUTES)
@pytest.mark.parametrize("tool_choice", ["none", "required"])
def test_cohere_v1_tool_choice_without_tools_is_accepted_and_not_sent(
    model: str, provider: str, tool_choice: str
) -> None:
    mapped: Final = litellm.utils.get_optional_params(
        model=model,
        custom_llm_provider=provider,
        tool_choice=tool_choice,
    )

    assert "tool_choice" not in mapped


def test_translate_openai_tool_to_cohere_null_required_marks_params_optional() -> None:
    config: Final = CohereChatConfig()
    openai_tool: Final = {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state",
                    },
                },
                "required": None,
            },
        },
    }

    result: Final = config._translate_openai_tool_to_cohere(openai_tool)

    assert result == {
        "name": "get_current_weather",
        "description": "Get the current weather",
        "parameter_definitions": {
            "location": {
                "description": "The city and state",
                "type": "string",
                "required": False,
            },
        },
    }


@pytest.mark.parametrize(
    "function_def",
    [
        {"name": "get_time", "description": "Get the current time", "parameters": None},
        {"name": "get_time", "description": "Get the current time"},
        {"name": "get_time", "description": "Get the current time", "parameters": {"type": "object"}},
        {
            "name": "get_time",
            "description": "Get the current time",
            "parameters": {"type": "object", "properties": None},
        },
    ],
)
def test_translate_openai_tool_to_cohere_missing_or_null_parameters_returns_empty_defs(
    function_def: dict[str, object],
) -> None:
    config: Final = CohereChatConfig()

    result: Final = config._translate_openai_tool_to_cohere({"type": "function", "function": function_def})

    assert result == {
        "name": "get_time",
        "description": "Get the current time",
        "parameter_definitions": {},
    }


def test_translate_openai_tool_to_cohere_missing_description_defaults_to_empty() -> None:
    config: Final = CohereChatConfig()
    openai_tool: Final = {
        "type": "function",
        "function": {
            "name": "ping",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    result: Final = config._translate_openai_tool_to_cohere(openai_tool)

    assert result == {
        "name": "ping",
        "description": "",
        "parameter_definitions": {},
    }


def test_translate_openai_tool_to_cohere_marks_required_and_optional_params() -> None:
    config: Final = CohereChatConfig()
    openai_tool: Final = {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                    },
                },
                "required": ["location"],
            },
        },
    }

    result: Final = config._translate_openai_tool_to_cohere(openai_tool)

    assert result == {
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameter_definitions": {
            "location": {
                "description": "The city and state, e.g. San Francisco, CA",
                "type": "string",
                "required": True,
            },
            "unit": {
                "description": "",
                "type": "string",
                "required": False,
            },
        },
    }
