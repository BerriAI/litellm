import copy
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
import respx
from openai.types.responses.response_compaction_item import ResponseCompactionItem
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import CONVERTED_SYSTEM_NOTE
from litellm.llms.azure.responses.transformation import AzureOpenAIResponsesAPIConfig
from litellm.llms.azure_ai.responses.transformation import AzureAIResponsesAPIConfig
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.llms.bedrock.responses.transformation import BedrockOpenAIResponsesConfig
from litellm.llms.bedrock_mantle.responses.transformation import BedrockMantleResponsesAPIConfig
from litellm.llms.chatgpt.responses.transformation import ChatGPTResponsesAPIConfig
from litellm.llms.databricks.responses.transformation import DatabricksResponsesAPIConfig
from litellm.llms.fireworks_ai.responses.transformation import FireworksAIResponsesAPIConfig
from litellm.llms.github_copilot.responses.transformation import GithubCopilotResponsesAPIConfig
from litellm.llms.hosted_vllm.responses.transformation import HostedVLLMResponsesAPIConfig
from litellm.llms.litellm_proxy.responses.transformation import LiteLLMProxyResponsesAPIConfig
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.llms.openai_like.responses.transformation import OpenAILikeResponsesConfig
from litellm.llms.openrouter.responses.transformation import OpenRouterResponsesAPIConfig
from litellm.llms.vertex_ai.gemini.web_search_calls import gemini_web_search_calls
from litellm.llms.xai.responses.transformation import XAIResponsesAPIConfig
from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import (
    ImageGenerationPartialImageEvent,
    IncompleteDetails,
    OutputTextDeltaEvent,
    ResponseAPIUsage,
    ResponseCompletedEvent,
    ResponseInputParam,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem
from litellm.types.utils import Choices, Message, ModelResponse
from tests.unit.proxy.conftest import httpx_transport

_ARTIFACT_FIELD_PATTERN: Final = r'^(?!__.*__$)[^\p{Cc}\p{Cf}\p{Zl}\p{Zp}"\\./[\]]{1,200}$'


class _StoredSecrets(CustomSecretManager):
    def __init__(self, secrets: Mapping[str, str]) -> None:
        super().__init__(secret_manager_name="stored-secrets")
        self.secrets: Final = secrets

    async def async_read_secret(
        self, secret_name: str, optional_params: Mapping[str, object] | None = None, timeout: object = None
    ) -> str | None:
        return self.secrets.get(secret_name)

    def sync_read_secret(
        self, secret_name: str, optional_params: Mapping[str, object] | None = None, timeout: object = None
    ) -> str | None:
        return self.secrets.get(secret_name)


@pytest.fixture
def restore_litellm_set_verbose(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "set_verbose", litellm.set_verbose)


def validate_responses_api_response(response: ResponsesAPIResponse, final_chunk: bool = False) -> bool:
    response_fields: Final = cast(Mapping[str, object], response)
    assert isinstance(response, ResponsesAPIResponse)
    assert "id" in response_fields and isinstance(response_fields["id"], str)
    assert "created_at" in response_fields and isinstance(response_fields["created_at"], int)

    response_status: Final = response_fields.get("status")
    if response_status == "completed":
        assert "output" in response_fields and isinstance(response_fields["output"], list)

    optional_fields: Final = (
        ("error", (dict, type(None))),
        ("incomplete_details", (IncompleteDetails, type(None))),
        ("instructions", (str, type(None))),
        ("metadata", dict),
        ("model", str),
        ("object", str),
        ("parallel_tool_calls", (bool, type(None))),
        ("temperature", (int, float, type(None))),
        ("tool_choice", (dict, str, type(None))),
        ("tools", (list, type(None))),
        ("top_p", (int, float, type(None))),
        ("max_output_tokens", (int, type(None))),
        ("previous_response_id", (str, type(None))),
        ("reasoning", (dict, type(None))),
        ("status", str),
        ("text", dict),
        ("truncation", (str, type(None))),
        ("usage", ResponseAPIUsage if final_chunk else type(None)),
        ("user", (str, type(None))),
        ("store", (bool, type(None))),
    )
    for field, expected_type in optional_fields:
        if field in response_fields:
            assert isinstance(response_fields[field], expected_type)

    if final_chunk and response_status == "completed":
        assert len(cast(list[object], response_fields["output"])) > 0

    return True


_CLAUDE_SEARCH_CALL: Final = {
    "type": "function_call",
    "call_id": "srvtoolu_01Search",
    "name": "tool_search_tool_bm25",
    "arguments": '{"query": "weather"}',
}


_BM25_TOOL: Final = {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}
_DEFERRED_WEATHER: Final = {"type": "function", "name": "get_weather", "parameters": {"type": "object"}, "defer_loading": True}
_CLIENT_TOOL_SEARCH: Final = {
    "type": "tool_search",
    "execution": "client",
    "description": "Search the tool catalog",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
}


def _undeferred(tool: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in tool.items() if key != "defer_loading"}


def _openai_model(supports_tool_search: bool) -> str:
    return next(
        name
        for name, info in litellm.model_cost.items()
        if info.get("litellm_provider") == "openai" and info.get("supports_tool_search", False) is supports_tool_search
    )


class TestOpenAIResponsesAPIConfig:
    def setup_method(self):
        self.config = OpenAIResponsesAPIConfig()
        self.model = "gpt-4o"
        self.logging_obj = MagicMock()

    def test_map_openai_params(self):
        """Test that parameters are correctly mapped"""
        test_params = {"input": "Hello world", "temperature": 0.7, "stream": True}

        result = self.config.map_openai_params(
            response_api_optional_params=test_params,
            model=self.model,
            drop_params=False,
        )

        # The function should return the params unchanged
        assert result == test_params

    @pytest.mark.parametrize("max_output_tokens", [1, 15])
    def test_map_openai_params_clamps_max_output_tokens_below_minimum(self, max_output_tokens):
        """OpenAI's Responses API rejects max_output_tokens < 16.

        Claude Code (via the Anthropic Messages -> Responses adapter) sends a
        max_tokens=1 warmup probe when running `/model`, which produced:
            "Invalid 'max_output_tokens': integer below minimum value.
             Expected a value >= 16, but got 1 instead."
        Clamp anything below the minimum up to 16 instead of erroring.
        """
        result = self.config.map_openai_params(
            response_api_optional_params={"max_output_tokens": max_output_tokens},
            model=self.model,
            drop_params=False,
        )

        assert result["max_output_tokens"] == 16

    def test_map_openai_params_preserves_max_output_tokens_at_or_above_minimum(self):
        """Values already >= 16 must pass through untouched."""
        result = self.config.map_openai_params(
            response_api_optional_params={"max_output_tokens": 256},
            model=self.model,
            drop_params=False,
        )

        assert result["max_output_tokens"] == 256

    def test_map_openai_params_leaves_max_output_tokens_absent(self):
        """A request without max_output_tokens must not gain the key."""
        result = self.config.map_openai_params(
            response_api_optional_params={"input": "hi"},
            model=self.model,
            drop_params=False,
        )

        assert "max_output_tokens" not in result

    @pytest.mark.parametrize(
        "value, expected",
        [
            (1, 16),
            (15, 16),
            (16, 16),
            (17, 17),
            (256, 256),
            (None, None),
            (0, 0),
            (-1, -1),
        ],
    )
    def test_enforce_min_max_output_tokens(self, value, expected):
        """Positive values below the minimum clamp to 16; the boundary, larger values,
        None, and non-positive values are returned unchanged so the provider rejects
        an invalid value instead of the proxy silently rewriting it."""
        assert self.config._enforce_min_max_output_tokens(value) == expected

    def validate_responses_api_request_params(self, params, expected_fields):
        """
        Validate that the params dict has the expected structure of ResponsesAPIRequestParams

        Args:
            params: The dict to validate
            expected_fields: Dict of field names and their expected values
        """
        # Check that it's a dict
        assert isinstance(params, dict), "Result should be a dict"

        # Check expected fields have correct values
        for field, value in expected_fields.items():
            assert field in params, f"Missing expected field: {field}"
            assert (
                params[field] == value
            ), f"Field {field} has value {params[field]}, expected {value}"

    def test_transform_responses_api_request(self):
        """Test request transformation"""
        input_text = "What is the capital of France?"
        optional_params = {"temperature": 0.7, "stream": True, "background": True}

        result = self.config.transform_responses_api_request(
            model=self.model,
            input=input_text,
            response_api_optional_request_params=optional_params,
            litellm_params={},
            headers={},
        )

        # Validate the result has the expected structure and values
        expected_fields = {
            "model": self.model,
            "input": input_text,
            "temperature": 0.7,
            "stream": True,
            "background": True,
        }

        self.validate_responses_api_request_params(result, expected_fields)

    @pytest.mark.parametrize(
        "tool_type",
        ["tool_search_tool_bm25_20251119", "tool_search_tool_regex_20251119"],
    )
    def test_transform_maps_anthropic_search_tool_and_preserves_deferred_functions(self, tool_type: str) -> None:
        tools: Final = [
            {
                "type": "function",
                "name": "get_weather",
                "parameters": {"type": "object"},
                "defer_loading": True,
            },
            {"type": tool_type, "name": "tool_search"},
            {
                "type": "function",
                "name": "get_stock_price",
                "parameters": {"type": "object"},
                "defer_loading": True,
            },
        ]

        result: Final = self.config.transform_responses_api_request(
            model=self.model,
            input="Find a tool",
            response_api_optional_request_params={"tools": tools},
            litellm_params=_OPENAI_API,
            headers={},
        )

        assert result["tools"] == [
            tools[0],
            {"type": "tool_search", "execution": "server"},
            tools[2],
        ]

    def test_transform_deduplicates_anthropic_search_tools(self) -> None:
        tools: Final = [
            {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
            {"type": "function", "name": "get_stock_price", "parameters": {"type": "object"}},
            {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
        ]

        result: Final = self.config.transform_responses_api_request(
            model=self.model,
            input="Find a tool",
            response_api_optional_request_params={"tools": tools},
            litellm_params=_OPENAI_API,
            headers={},
        )

        assert result["tools"] == [
            tools[0],
            {"type": "tool_search", "execution": "server"},
            tools[2],
        ]

    @pytest.mark.parametrize("execution", [None, "client", "server"])
    def test_transform_keeps_caller_tool_search_and_drops_anthropic_search_tools(
        self, execution: str | None
    ) -> None:
        caller_tool_search: Final[dict[str, object]] = {
            "type": "tool_search",
            **({"execution": execution} if execution is not None else {}),
        }
        tools: Final = [
            {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
            {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            caller_tool_search,
            {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
        ]

        result: Final = self.config.transform_responses_api_request(
            model=self.model,
            input="Find a tool",
            response_api_optional_request_params={"tools": tools},
            litellm_params=_OPENAI_API,
            headers={},
        )

        assert result["tools"] == [tools[1], caller_tool_search]

    def test_transform_leaves_tools_without_anthropic_search_unchanged(self) -> None:
        tools: Final = [
            {"type": "function", "name": "get_weather", "parameters": {"type": "object"}},
            {"type": "tool_search", "execution": "client"},
        ]

        result: Final = self.config.transform_responses_api_request(
            model=self.model,
            input="Find a tool",
            response_api_optional_request_params={"tools": tools},
            litellm_params=_OPENAI_API,
            headers={},
        )

        assert result["tools"] == tools

    def test_transform_forwards_anthropic_search_tool_and_history_unchanged_to_another_gateway(self) -> None:
        tools: Final = [
            {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
            {"type": "function", "name": "get_weather", "parameters": {"type": "object"}, "defer_loading": True},
        ]
        history: Final = [{"role": "user", "content": "What is the weather in Paris?"}, _CLAUDE_SEARCH_CALL]

        result: Final = self.config.transform_responses_api_request(
            model=self.model,
            input=history,
            response_api_optional_request_params={"tools": tools},
            litellm_params=_OTHER_HOST,
            headers={},
        )

        assert result["tools"] == tools
        assert result["input"] == history

    @pytest.mark.parametrize(
        "stored_api_base, expected_search_tool",
        [
            pytest.param(
                "https://gateway.example/v1",
                {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
                id="another gateway",
            ),
            pytest.param("https://api.openai.com/v1", {"type": "tool_search", "execution": "server"}, id="openai"),
        ],
    )
    def test_maps_anthropic_search_tool_only_for_an_openai_api_base_kept_in_a_secret_manager(
        self, monkeypatch: pytest.MonkeyPatch, stored_api_base: str, expected_search_tool: dict[str, object]
    ) -> None:
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.setattr(litellm, "api_base", None)
        monkeypatch.setattr(litellm, "secret_manager_client", _StoredSecrets({"OPENAI_BASE_URL": stored_api_base}))
        monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
        monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
        deferred: Final = {"type": "function", "name": "get_weather", "parameters": {"type": "object"}, "defer_loading": True}

        result: Final = self.config.transform_responses_api_request(
            model=self.model,
            input="Find a tool",
            response_api_optional_request_params={
                "tools": [{"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}, deferred]
            },
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert result["tools"] == [expected_search_tool, deferred]

    def _transform_tools(self, model: str, tools: list[dict[str, object]], drop_params: bool) -> object:
        return self.config.transform_responses_api_request(
            model=model,
            input="Find a tool",
            response_api_optional_request_params={"tools": tools},
            litellm_params=GenericLiteLLMParams(api_base="https://api.openai.com/v1", drop_params=drop_params),
            headers={},
        )["tools"]

    def test_drop_params_drops_tool_search_for_a_model_that_cannot_run_it(self) -> None:
        eager: Final = {"type": "function", "name": "get_stock_price", "parameters": {"type": "object"}}
        namespace: Final = {
            "type": "namespace",
            "name": "finance",
            "description": "Finance tools",
            "tools": [{**_DEFERRED_WEATHER, "name": "get_quote"}],
        }

        tools: Final = self._transform_tools(
            _openai_model(supports_tool_search=False), [_BM25_TOOL, _DEFERRED_WEATHER, eager, namespace], True
        )

        assert tools == [
            _undeferred(_DEFERRED_WEATHER),
            eager,
            {**namespace, "tools": [_undeferred({**_DEFERRED_WEATHER, "name": "get_quote"})]},
        ]

    def test_drop_params_drops_tool_search_when_no_tool_is_deferred(self) -> None:
        tools: Final = self._transform_tools(
            _openai_model(supports_tool_search=True), [_BM25_TOOL, _undeferred(_DEFERRED_WEATHER)], True
        )

        assert tools == [_undeferred(_DEFERRED_WEATHER)]

    @pytest.mark.parametrize(
        ("sent", "expected"),
        [
            pytest.param(
                [{"type": "tool_search"}, _DEFERRED_WEATHER], [{"type": "tool_search"}, _DEFERRED_WEATHER], id="alone"
            ),
            pytest.param(
                [_CLIENT_TOOL_SEARCH, _BM25_TOOL, _undeferred(_DEFERRED_WEATHER)],
                [_CLIENT_TOOL_SEARCH, _undeferred(_DEFERRED_WEATHER)],
                id="beside-anthropic-search",
            ),
        ],
    )
    def test_drop_params_keeps_a_callers_own_tool_search_unchanged(
        self, sent: list[dict[str, object]], expected: list[dict[str, object]]
    ) -> None:
        tools: Final = self._transform_tools(_openai_model(supports_tool_search=False), sent, True)

        assert tools == expected

    @pytest.mark.parametrize("drop_params", [False, True])
    @pytest.mark.parametrize(
        "malformed",
        [
            pytest.param({"type": None, "name": "x"}, id="null-type"),
            pytest.param({"type": "namespace", "name": "ns", "description": "d", "tools": "oops"}, id="string-members"),
            pytest.param({"type": "namespace", "name": "ns", "description": "d", "tools": ["x"]}, id="string-member"),
        ],
    )
    def test_malformed_tool_beside_the_search_tool_reaches_openai_as_sent(
        self, malformed: dict[str, object], drop_params: bool
    ) -> None:
        model: Final = _openai_model(supports_tool_search=True)

        tools: Final = self._transform_tools(model, [_BM25_TOOL, malformed], drop_params)

        assert malformed in tools

    @pytest.mark.parametrize(
        "deferred",
        [
            pytest.param(_DEFERRED_WEATHER, id="function"),
            pytest.param(
                {"type": "namespace", "name": "weather", "description": "Weather", "tools": [_DEFERRED_WEATHER]},
                id="namespace-member",
            ),
        ],
    )
    def test_drop_params_keeps_tool_search_for_a_model_that_runs_it(self, deferred: dict[str, object]) -> None:
        tools: Final = self._transform_tools(_openai_model(supports_tool_search=True), [_BM25_TOOL, deferred], True)

        assert tools == [{"type": "tool_search", "execution": "server"}, deferred]

    def test_transform_drops_claude_search_calls_openai_cannot_answer_from_history(self) -> None:
        answered_search_call: Final = {
            **_CLAUDE_SEARCH_CALL,
            "call_id": "srvtoolu_02Answered",
            "name": "tool_search_tool_regex",
        }
        history: Final = [
            {"role": "user", "content": "What is the weather in Paris?"},
            _CLAUDE_SEARCH_CALL,
            answered_search_call,
            {"type": "function_call_output", "call_id": "srvtoolu_02Answered", "output": "get_weather"},
            {"type": "function_call", "call_id": "toolu_01Weather", "name": "get_weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "toolu_01Weather", "output": "18C and sunny"},
        ]

        result: Final = self.config.transform_responses_api_request(
            model=self.model,
            input=history,
            response_api_optional_request_params={"tools": [_BM25_TOOL, _DEFERRED_WEATHER]},
            litellm_params=_OPENAI_API,
            headers={},
        )

        assert result["input"] == [item for item in history if item is not _CLAUDE_SEARCH_CALL]

    def test_transform_keeps_history_as_sent_when_no_anthropic_search_tool_is_mapped(self) -> None:
        history: Final = [{"role": "user", "content": "What is the weather in Paris?"}, _CLAUDE_SEARCH_CALL]

        result: Final = self.config.transform_responses_api_request(
            model=self.model,
            input=history,
            response_api_optional_request_params={"tools": [_undeferred(_DEFERRED_WEATHER)]},
            litellm_params=_OPENAI_API,
            headers={},
        )

        assert result["input"] == history

    def test_transform_strips_cache_control_from_input_content_blocks(self):
        """`cache_control` markers (Anthropic-only) must be stripped from
        Responses API input content blocks before sending to OpenAI.

        OpenAI rejects unknown params on input content blocks with HTTP 400:
            "Unknown parameter: 'input[0].content[0].cache_control'"
        Chat Completions strips these via
        `remove_cache_control_flag_from_messages_and_tools`; the Responses
        path must do the same.
        """
        input_with_cache_control = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Hello",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        ]

        result = self.config.transform_responses_api_request(
            model=self.model,
            input=input_with_cache_control,
            response_api_optional_request_params={},
            litellm_params={},
            headers={},
        )

        assert "cache_control" not in result["input"][0]["content"][0]
        assert result["input"][0]["content"][0]["type"] == "input_text"
        assert result["input"][0]["content"][0]["text"] == "Hello"

    def test_transform_strips_cache_control_from_tools(self):
        """`cache_control` markers must also be stripped from tools for
        symmetry with the Chat Completions path. OpenAI currently accepts
        cache_control on tools silently but stripping keeps the wire payload
        clean and matches `remove_cache_control_flag_from_messages_and_tools`.
        """
        tools_with_cache_control = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
                "cache_control": {"type": "ephemeral"},
            }
        ]

        result = self.config.transform_responses_api_request(
            model=self.model,
            input="hi",
            response_api_optional_request_params={"tools": tools_with_cache_control},
            litellm_params={},
            headers={},
        )

        assert "cache_control" not in result["tools"][0]
        assert result["tools"][0]["name"] == "get_weather"

    def test_transform_does_not_strip_cache_control_from_the_callers_input(self):
        """Stripping for OpenAI must not reach back into the caller's own objects.

        `filter_value_from_dict` deletes the key in place and recurses, and
        `_validate_input_param` passes plain dict items through by reference, so
        the caller's input list used to lose its cache breakpoints. Reusing that
        list on Anthropic or Bedrock afterwards then silently lost prompt caching.
        Same defect as the Chat Completions path.
        """
        input_with_cache_control = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": "a long cached system prompt",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        ]
        tools_with_cache_control = [
            {
                "type": "function",
                "name": "get_weather",
                "parameters": {"type": "object"},
                "cache_control": {"type": "ephemeral"},
            }
        ]
        input_before = copy.deepcopy(input_with_cache_control)
        tools_before = copy.deepcopy(tools_with_cache_control)

        result = self.config.transform_responses_api_request(
            model=self.model,
            input=input_with_cache_control,
            response_api_optional_request_params={"tools": tools_with_cache_control},
            litellm_params={},
            headers={},
        )

        assert "cache_control" not in json.dumps(result)
        assert input_with_cache_control == input_before
        assert tools_with_cache_control == tools_before

    def test_transform_preserves_input_without_cache_control(self):
        """Inputs without cache_control must pass through unmodified."""
        input_clean = [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "Hello"}],
            }
        ]

        result = self.config.transform_responses_api_request(
            model=self.model,
            input=input_clean,
            response_api_optional_request_params={},
            litellm_params={},
            headers={},
        )

        assert result["input"] == input_clean

    def test_transform_drops_foreign_tool_call_item_ids(self):
        """Replayed tool call items whose ids are not OpenAI-shaped (e.g.
        Anthropic toolu_/srvtoolu_ ids after a router fallback) must be sent
        without an id: OpenAI 400s foreign ids ("Expected an ID that begins
        with 'fc'") but accepts the items with no id at all. Genuine fc_/ctc_
        ids and non-tool-call items pass through untouched."""
        replayed_input = [
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {
                "type": "function_call",
                "id": "toolu_01Foreign",
                "call_id": "toolu_01Foreign",
                "name": "get_weather",
                "arguments": '{"city": "SF"}',
            },
            {"type": "function_call_output", "call_id": "toolu_01Foreign", "output": "sunny"},
            {
                "type": "custom_tool_call",
                "id": "srvtoolu_01Foreign",
                "call_id": "srvtoolu_01Foreign",
                "name": "apply_patch",
                "input": "patch",
            },
            {
                "type": "function_call",
                "id": "fc_genuine",
                "call_id": "call_genuine",
                "name": "get_weather",
                "arguments": "{}",
            },
            {"type": "message", "id": "msg_1", "role": "assistant", "content": []},
        ]

        result = self.config.transform_responses_api_request(
            model=self.model,
            input=replayed_input,
            response_api_optional_request_params={},
            litellm_params={},
            headers={},
        )

        assert "id" not in result["input"][1]
        assert result["input"][1]["call_id"] == "toolu_01Foreign"
        assert "id" not in result["input"][3]
        assert result["input"][3]["call_id"] == "srvtoolu_01Foreign"
        assert result["input"][4]["id"] == "fc_genuine"
        assert result["input"][5]["id"] == "msg_1"
        assert replayed_input[1]["id"] == "toolu_01Foreign"
        assert replayed_input[3]["id"] == "srvtoolu_01Foreign"

    def test_transform_keeps_foreign_tool_call_item_ids_for_other_providers(self):
        """Providers reusing this config that do not enforce OpenAI's id
        shapes must keep replayed ids untouched."""
        from litellm.types.utils import LlmProviders

        class _OpenRouterLikeConfig(OpenAIResponsesAPIConfig):
            @property
            def custom_llm_provider(self) -> LlmProviders:
                return LlmProviders.OPENROUTER

        replayed_input = [
            {
                "type": "function_call",
                "id": "toolu_01Foreign",
                "call_id": "toolu_01Foreign",
                "name": "get_weather",
                "arguments": "{}",
            }
        ]

        result = _OpenRouterLikeConfig().transform_responses_api_request(
            model="openrouter/some-model",
            input=replayed_input,
            response_api_optional_request_params={},
            litellm_params={},
            headers={},
        )

        assert result["input"][0]["id"] == "toolu_01Foreign"

    @pytest.mark.parametrize(
        "raw_parameters",
        [
            '{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}',
            '{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}',
        ],
    )
    def test_transform_decodes_json_string_tool_parameters(self, raw_parameters: str):
        """A JSON-encoded schema must reach the provider as an object."""
        result = self.config.transform_responses_api_request(
            model=self.model,
            input="weather in Paris",
            response_api_optional_request_params={
                "tools": [{"type": "function", "name": "get_weather", "parameters": raw_parameters}]
            },
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert result["tools"][0]["parameters"] == {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        }

    def test_transform_decodes_json_string_tool_parameters_on_compact_request(self):
        """The compact request path builds the same wire body, so it must decode too."""
        _url, data = self.config.transform_compact_response_api_request(
            model=self.model,
            input="weather in Paris",
            response_api_optional_request_params={
                "tools": [{"type": "function", "name": "get_weather", "parameters": '{"type": "object"}'}]
            },
            api_base="https://api.openai.com/v1/responses",
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert data["tools"][0]["parameters"] == {"type": "object"}

    @pytest.mark.parametrize("raw_parameters", ['"just a string"', "not json at all", "[1, 2, 3]", 42])
    def test_transform_rejects_tool_parameters_that_are_not_an_object(self, raw_parameters: object):
        """Neither an object nor a string encoding one is a client error naming the tool index."""
        with pytest.raises(litellm.BadRequestError) as exc_info:
            self.config.transform_responses_api_request(
                model=self.model,
                input="weather in Paris",
                response_api_optional_request_params={
                    "tools": [
                        {"type": "web_search_preview"},
                        {"type": "function", "name": "get_weather", "parameters": raw_parameters},
                    ]
                },
                litellm_params=GenericLiteLLMParams(),
                headers={},
            )

        assert "tools[1].parameters" in str(exc_info.value)

    def test_transform_leaves_object_null_and_absent_tool_parameters_untouched(self):
        """The API accepts an object schema, an explicit null, an omitted schema and a built-in
        tool, so decoding must forward all four unchanged rather than raising."""
        schema = {"type": "object", "properties": {"city": {"type": "string"}}}
        tools = [
            {"type": "function", "name": "get_weather", "parameters": schema},
            {"type": "function", "name": "null_args", "parameters": None},
            {"type": "function", "name": "no_args"},
            {"type": "web_search_preview"},
        ]

        result = self.config.transform_responses_api_request(
            model=self.model,
            input="weather in Paris",
            response_api_optional_request_params={"tools": tools},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert result["tools"][0]["parameters"] == schema
        assert result["tools"][1]["parameters"] is None
        assert "parameters" not in result["tools"][2]
        assert result["tools"][3] == {"type": "web_search_preview"}

    def test_transform_compact_drops_foreign_tool_call_item_ids(self):
        """The compact request path replays input the same way, so it must
        apply the same id drop."""
        replayed_input = [
            {
                "type": "function_call",
                "id": "toolu_01Foreign",
                "call_id": "toolu_01Foreign",
                "name": "get_weather",
                "arguments": "{}",
            }
        ]

        _url, data = self.config.transform_compact_response_api_request(
            model=self.model,
            input=replayed_input,
            response_api_optional_request_params={},
            api_base="https://api.openai.com/v1/responses",
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert "id" not in data["input"][0]
        assert data["input"][0]["call_id"] == "toolu_01Foreign"

    def test_transform_streaming_response(self):
        """Test streaming response transformation"""
        # Test with a text delta event
        chunk = {
            "type": "response.output_text.delta",
            "item_id": "item_123",
            "output_index": 0,
            "content_index": 0,
            "delta": "Hello",
        }

        result = self.config.transform_streaming_response(
            model=self.model, parsed_chunk=chunk, logging_obj=self.logging_obj
        )

        assert isinstance(result, OutputTextDeltaEvent)
        assert result.type == ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA
        assert result.delta == "Hello"
        assert result.item_id == "item_123"

        # Test with a completed event - providing all required fields
        completed_chunk = {
            "type": "response.completed",
            "response": {
                "id": "resp_123",
                "created_at": 1234567890,
                "model": "gpt-4o",
                "object": "response",
                "output": [],
                "parallel_tool_calls": False,
                "error": None,
                "incomplete_details": None,
                "instructions": None,
                "metadata": None,
                "temperature": 0.7,
                "tool_choice": "auto",
                "tools": [],
                "top_p": 1.0,
                "max_output_tokens": None,
                "previous_response_id": None,
                "reasoning": None,
                "status": "completed",
                "text": None,
                "truncation": "auto",
                "usage": None,
                "user": None,
            },
        }

        # Mock the get_event_model_class to avoid validation issues in tests
        with patch.object(
            OpenAIResponsesAPIConfig, "get_event_model_class"
        ) as mock_get_class:
            mock_get_class.return_value = ResponseCompletedEvent

            result = self.config.transform_streaming_response(
                model=self.model,
                parsed_chunk=completed_chunk,
                logging_obj=self.logging_obj,
            )

            assert result.type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
            assert result.response.id == "resp_123"

    @pytest.mark.serial
    def test_validate_environment(self):
        """Test that validate_environment correctly sets the Authorization header"""
        # Test with provided API key
        headers = {}
        api_key = "test_api_key"
        litellm_params = GenericLiteLLMParams(api_key=api_key)
        result = self.config.validate_environment(
            headers=headers, model=self.model, litellm_params=litellm_params
        )

        assert "Authorization" in result
        assert result["Authorization"] == f"Bearer {api_key}"
        assert result["Content-Type"] == "application/json"

        # Test with empty headers
        headers = {}

        with patch("litellm.api_key", "litellm_api_key"):
            litellm_params = GenericLiteLLMParams()
            result = self.config.validate_environment(
                headers=headers, model=self.model, litellm_params=litellm_params
            )

            assert "Authorization" in result
            assert result["Authorization"] == "Bearer litellm_api_key"

        # Test with existing headers
        headers = {"Content-Type": "application/json"}

        with patch("litellm.openai_key", "openai_key"):
            with patch("litellm.api_key", None):
                litellm_params = GenericLiteLLMParams()
                result = self.config.validate_environment(
                    headers=headers, model=self.model, litellm_params=litellm_params
                )

                assert "Authorization" in result
                assert result["Authorization"] == "Bearer openai_key"
                assert "Content-Type" in result
                assert result["Content-Type"] == "application/json"

        # Test with environment variable
        headers = {}

        with patch("litellm.api_key", None):
            with patch("litellm.openai_key", None):
                with patch(
                    "litellm.llms.openai.responses.transformation.get_secret_str",
                    return_value="env_api_key",
                ):
                    litellm_params = GenericLiteLLMParams()
                    result = self.config.validate_environment(
                        headers=headers, model=self.model, litellm_params=litellm_params
                    )

                    assert "Authorization" in result
                    assert result["Authorization"] == "Bearer env_api_key"

    def test_get_complete_url(self):
        """Test that get_complete_url returns the correct URL"""
        # Test with provided API base
        api_base = "https://custom-openai.example.com/v1"

        result = self.config.get_complete_url(
            api_base=api_base,
            litellm_params={},
        )

        assert result == "https://custom-openai.example.com/v1/responses"

        # Test with litellm.api_base
        with patch("litellm.api_base", "https://litellm-api-base.example.com/v1"):
            result = self.config.get_complete_url(
                api_base=None,
                litellm_params={},
            )

            assert result == "https://litellm-api-base.example.com/v1/responses"

        # Test with environment variable
        with patch("litellm.api_base", None):
            with patch(
                "litellm.llms.openai.responses.transformation.get_secret_str",
                return_value="https://env-api-base.example.com/v1",
            ):
                result = self.config.get_complete_url(
                    api_base=None,
                    litellm_params={},
                )

                assert result == "https://env-api-base.example.com/v1/responses"

        # Test with default API base
        with patch("litellm.api_base", None):
            with patch(
                "litellm.llms.openai.responses.transformation.get_secret_str",
                return_value=None,
            ):
                result = self.config.get_complete_url(
                    api_base=None,
                    litellm_params={},
                )

                assert result == "https://api.openai.com/v1/responses"

        # Test with trailing slash in API base
        api_base = "https://custom-openai.example.com/v1/"

        result = self.config.get_complete_url(
            api_base=api_base,
            litellm_params={},
        )

        assert result == "https://custom-openai.example.com/v1/responses"

    def test_response_id_path_requests_encode_response_id(self):
        """Test response_id is treated as one upstream URL path segment."""
        api_base = "https://custom-openai.example.com/v1/responses"
        response_id = "../../files?x=1#frag"

        url, data = self.config.transform_list_input_items_request(
            response_id=response_id,
            api_base=api_base,
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert (
            url
            == "https://custom-openai.example.com/v1/responses/..%2F..%2Ffiles%3Fx%3D1%23frag/input_items"
        )
        assert data["limit"] == 20

    def test_get_event_model_class_generic_event(self):
        """Test that get_event_model_class returns the correct event model class"""
        from litellm.types.llms.openai import GenericEvent

        event_type = "test"
        result = self.config.get_event_model_class(event_type)
        assert result == GenericEvent

    def test_transform_streaming_response_generic_event(self):
        """Test that transform_streaming_response returns the correct event model class"""
        from litellm.types.llms.openai import GenericEvent

        chunk = {"type": "test", "test": "test"}
        result = self.config.transform_streaming_response(
            model=self.model, parsed_chunk=chunk, logging_obj=self.logging_obj
        )
        assert isinstance(result, GenericEvent)
        assert result.type == "test"

    def test_get_event_model_class_image_generation_partial_image(self):
        """Test that get_event_model_class returns ImageGenerationPartialImageEvent for image generation events"""
        event_type = ResponsesAPIStreamEvents.IMAGE_GENERATION_PARTIAL_IMAGE
        result = self.config.get_event_model_class(event_type)
        assert result == ImageGenerationPartialImageEvent

    def test_transform_streaming_response_image_generation_partial_image(self):
        """Test streaming response transformation for image generation partial image events"""
        # Test with a partial image event - simulating OpenAI's streaming image generation
        chunk = {
            "type": "image_generation.partial_image",
            "partial_image_index": 0,
            "b64_json": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",  # 1x1 red pixel PNG
        }

        result = self.config.transform_streaming_response(
            model=self.model, parsed_chunk=chunk, logging_obj=self.logging_obj
        )

        # Verify the result is the correct event type
        assert isinstance(result, ImageGenerationPartialImageEvent)
        assert result.type == ResponsesAPIStreamEvents.IMAGE_GENERATION_PARTIAL_IMAGE
        assert result.partial_image_index == 0
        assert result.b64_json == chunk["b64_json"]
        assert len(result.b64_json) > 0  # Verify we have image data

    def test_transform_streaming_response_multiple_partial_images(self):
        """Test streaming response with multiple partial images (simulating progressive image generation)"""
        # Test with multiple partial images (as would happen with partial_images=2 or 3)
        test_cases = [
            {
                "type": "image_generation.partial_image",
                "partial_image_index": 0,
                "b64_json": "base64data_partial_0",
            },
            {
                "type": "image_generation.partial_image",
                "partial_image_index": 1,
                "b64_json": "base64data_partial_1",
            },
            {
                "type": "image_generation.partial_image",
                "partial_image_index": 2,
                "b64_json": "base64data_partial_2",
            },
        ]

        for idx, chunk in enumerate(test_cases):
            result = self.config.transform_streaming_response(
                model=self.model, parsed_chunk=chunk, logging_obj=self.logging_obj
            )

            assert isinstance(result, ImageGenerationPartialImageEvent)
            assert (
                result.type == ResponsesAPIStreamEvents.IMAGE_GENERATION_PARTIAL_IMAGE
            )
            assert result.partial_image_index == idx
            assert result.b64_json == chunk["b64_json"]

    def test_transform_responses_api_request_with_partial_images_param(self):
        """Test request transformation with partial_images parameter for streaming image generation"""
        input_text = "Generate a beautiful landscape"
        optional_params = {
            "temperature": 0.7,
            "stream": True,
            "partial_images": 2,  # Request 2 partial images during generation
        }

        result = self.config.transform_responses_api_request(
            model=self.model,
            input=input_text,
            response_api_optional_request_params=optional_params,
            litellm_params={},
            headers={},
        )

        # Validate the result includes partial_images parameter
        expected_fields = {
            "model": self.model,
            "input": input_text,
            "temperature": 0.7,
            "stream": True,
            "partial_images": 2,
        }

        self.validate_responses_api_request_params(result, expected_fields)

    def test_partial_images_parameter_validation(self):
        """Test that partial_images parameter accepts valid values (1-3)"""
        input_text = "Generate an image"

        # Test with different valid partial_images values
        for partial_images_value in [1, 2, 3]:
            optional_params = {
                "stream": True,
                "partial_images": partial_images_value,
            }

            result = self.config.transform_responses_api_request(
                model=self.model,
                input=input_text,
                response_api_optional_request_params=optional_params,
                litellm_params={},
                headers={},
            )

            assert result["partial_images"] == partial_images_value
            assert result["stream"] is True

    def test_transform_streaming_response_coalesces_null_error_code(self):
        """Ensure that when a streaming error event contains error.code=None,
        transform_streaming_response coalesces it to 'unknown_error' and returns
        an ErrorEvent instance without raising a ValidationError.
        """
        from litellm.types.llms.openai import ErrorEvent

        parsed_chunk = {
            "type": "error",
            "sequence_number": 1,
            "error": {
                "type": "invalid_request_error",
                "code": None,
                "message": "Something went wrong",
                "param": None,
            },
        }

        event = self.config.transform_streaming_response(
            model=self.model, parsed_chunk=parsed_chunk, logging_obj=self.logging_obj
        )

        # Validate returned type and coalesced code
        assert isinstance(event, ErrorEvent)
        assert event.error.code == "unknown_error"
        assert event.error.message == "Something went wrong"

    def test_transform_streaming_response_missing_required_fields_response_created(
        self,
    ):
        """Test that ResponseCreatedEvent with missing required fields (created_at,
        output) does not crash but falls back to model_construct.

        Reproduces https://github.com/BerriAI/litellm/issues/20570
        """
        from litellm.types.llms.openai import ResponseCreatedEvent

        # Minimal payload an OpenAI-compatible provider might send,
        # omitting `created_at` and `output` inside the response object.
        parsed_chunk = {
            "type": "response.created",
            "response": {
                "id": "resp_q7BOLpck7clq",
                "model": "gpt-oss-120b",
                "status": "in_progress",
            },
        }

        result = self.config.transform_streaming_response(
            model=self.model, parsed_chunk=parsed_chunk, logging_obj=self.logging_obj
        )

        assert isinstance(result, ResponseCreatedEvent)
        assert result.type == ResponsesAPIStreamEvents.RESPONSE_CREATED
        assert result.response["id"] == "resp_q7BOLpck7clq"

    def test_transform_streaming_response_missing_required_fields_output_text_delta(
        self,
    ):
        """Test that OutputTextDeltaEvent with missing output_index and
        content_index falls back to model_construct without crashing.

        Reproduces https://github.com/BerriAI/litellm/issues/20570
        """
        from litellm.types.llms.openai import OutputTextDeltaEvent

        # Provider omits output_index and content_index
        parsed_chunk = {
            "type": "response.output_text.delta",
            "item_id": "item_456",
            "delta": "Hello",
        }

        result = self.config.transform_streaming_response(
            model=self.model, parsed_chunk=parsed_chunk, logging_obj=self.logging_obj
        )

        assert isinstance(result, OutputTextDeltaEvent)
        assert result.type == ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA
        assert result.delta == "Hello"
        assert result.item_id == "item_456"

    def test_transform_streaming_response_missing_required_fields_content_part_added(
        self,
    ):
        """Test that ContentPartAddedEvent with missing output_index and
        content_index falls back to model_construct without crashing.

        Reproduces https://github.com/BerriAI/litellm/issues/20570
        """
        from litellm.types.llms.openai import ContentPartAddedEvent

        # Provider omits output_index and content_index
        parsed_chunk = {
            "type": "response.content_part.added",
            "item_id": "item_789",
            "part": {"type": "output_text", "text": ""},
        }

        result = self.config.transform_streaming_response(
            model=self.model, parsed_chunk=parsed_chunk, logging_obj=self.logging_obj
        )

        assert isinstance(result, ContentPartAddedEvent)
        assert result.type == ResponsesAPIStreamEvents.CONTENT_PART_ADDED
        assert result.item_id == "item_789"

    def test_transform_streaming_response_missing_required_fields_output_item_added(
        self,
    ):
        """Test that OutputItemAddedEvent with missing output_index falls back
        to model_construct without crashing.

        Reproduces https://github.com/BerriAI/litellm/issues/20570
        """
        from litellm.types.llms.openai import OutputItemAddedEvent

        # Provider omits output_index
        parsed_chunk = {
            "type": "response.output_item.added",
            "item": {"type": "message", "id": "msg_001", "role": "assistant"},
        }

        result = self.config.transform_streaming_response(
            model=self.model, parsed_chunk=parsed_chunk, logging_obj=self.logging_obj
        )

        assert isinstance(result, OutputItemAddedEvent)
        assert result.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED

    def test_transform_streaming_response_valid_chunk_still_works(self):
        """Ensure that fully valid chunks still go through normal Pydantic
        validation (not model_construct) and work correctly."""
        parsed_chunk = {
            "type": "response.output_text.delta",
            "item_id": "item_123",
            "output_index": 0,
            "content_index": 0,
            "delta": "World",
        }

        result = self.config.transform_streaming_response(
            model=self.model, parsed_chunk=parsed_chunk, logging_obj=self.logging_obj
        )

        assert isinstance(result, OutputTextDeltaEvent)
        assert result.delta == "World"
        assert result.output_index == 0
        assert result.content_index == 0

    def test_base_strip_custom_tool_call_namespace_all_providers(self):
        """Base helper strips ``namespace`` from custom_tool_call for every provider path."""
        inp = [
            {"type": "function_call", "call_id": "a", "name": "f", "namespace": "keep"},
            {
                "type": "custom_tool_call",
                "call_id": "b",
                "name": "c",
                "namespace": "drop",
            },
        ]
        out = BaseResponsesAPIConfig.strip_custom_tool_call_namespace_from_responses_input(
            inp
        )
        assert out[0]["namespace"] == "keep"
        assert "namespace" not in out[1]

        body = {"model": "x", "input": inp}
        norm = BaseResponsesAPIConfig.normalize_responses_api_request_dict(body)
        assert norm["input"][0]["namespace"] == "keep"
        assert "namespace" not in norm["input"][1]

    def test_openai_transform_then_normalize_strips_custom_tool_call_namespace(self):
        """``transform_responses_api_request`` leaves input as validated; HTTP layer ``normalize_*`` strips."""
        input_items = [
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "t",
                "arguments": "{}",
                "namespace": "my_tools",
            },
            {
                "type": "custom_tool_call",
                "call_id": "c2",
                "name": "agent",
                "input": "x",
                "namespace": "None",
                "status": "completed",
            },
        ]
        body = self.config.transform_responses_api_request(
            model=self.model,
            input=input_items,
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["input"][0].get("namespace") == "my_tools"
        assert body["input"][1].get("namespace") == "None"

        norm = BaseResponsesAPIConfig.normalize_responses_api_request_dict(body)
        assert norm["input"][0].get("namespace") == "my_tools"
        assert norm["input"][1]["type"] == "custom_tool_call"
        assert "namespace" not in norm["input"][1]

    @staticmethod
    def _claude_turn_bridged_to_responses_output() -> list:
        claude_turn = ModelResponse(
            id="chatcmpl-claude",
            model="claude-sonnet-4-5",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(
                        role="assistant",
                        content="Paris is 22C and sunny.",
                        reasoning_content="Check Paris first.",
                        thinking_blocks=[
                            {"type": "thinking", "thinking": "Check Paris first.", "signature": "sig-paris"}
                        ],
                    ),
                )
            ],
        )
        bridged = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
            request_input="Weather in Paris?", responses_api_request={}, chat_completion_response=claude_turn
        )
        return list(bridged.output)

    @pytest.mark.parametrize(
        "config",
        [
            OpenAIResponsesAPIConfig(),
            AzureOpenAIResponsesAPIConfig(),
            BedrockOpenAIResponsesConfig(),
            BedrockMantleResponsesAPIConfig(),
        ],
    )
    def test_claude_reasoning_minted_by_the_bridge_is_dropped_before_the_history_reaches_openai(self, config):
        saved_claude_turn = json.loads(
            json.dumps([item.model_dump() for item in self._claude_turn_bridged_to_responses_output()])
        )
        bridge_reasoning = [item for item in saved_claude_turn if item["type"] == "reasoning"]
        assert len(bridge_reasoning) == 1
        openai_reasoning = {
            "id": "rs_08d3a89dbb92277a006abf04f4266087d0b4eedacd7848f306",
            "type": "reasoning",
            "summary": [],
            "encrypted_content": "gAAAAABo-opaque-openai-blob",
        }
        history = [
            {"role": "user", "content": "Weather in Paris?"},
            *saved_claude_turn,
            openai_reasoning,
            {"role": "user", "content": "And Berlin?"},
        ]

        request = config.transform_responses_api_request(
            model="gpt-5.6",
            input=history,
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        outbound = request["input"]
        assert len(outbound) == len(history) - 1
        assert [item["id"] for item in outbound if item.get("type") == "reasoning"] == [openai_reasoning["id"]]
        assert LiteLLMCompletionResponsesConfig._decode_thinking_blocks_from_input_item(bridge_reasoning[0]) == (
            {"type": "thinking", "thinking": "Check Paris first.", "signature": "sig-paris"},
        )

    def test_bridge_minted_reasoning_is_dropped_when_handed_back_as_pydantic_output_items(self):
        history = [*self._claude_turn_bridged_to_responses_output(), {"role": "user", "content": "And Berlin?"}]

        request = self.config.transform_responses_api_request(
            model="gpt-5.6",
            input=history,
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert len(request["input"]) == len(history) - 1
        assert all(item.get("type") != "reasoning" for item in request["input"])

    @pytest.mark.parametrize(
        ("config", "model", "keeps_bridge_reasoning", "as_json"),
        [
            pytest.param(OpenAIResponsesAPIConfig(), "gpt-6.2-sol", False, True, id="openai"),
            pytest.param(OpenAIResponsesAPIConfig(), "gpt-6.2-sol", False, False, id="openai-pydantic-items"),
            pytest.param(AzureOpenAIResponsesAPIConfig(), "gpt-6.2-sol", False, True, id="azure"),
            pytest.param(AzureAIResponsesAPIConfig(), "gpt-6.2-sol", True, True, id="azure_ai"),
            pytest.param(OpenRouterResponsesAPIConfig(), "openai/gpt-6.2-sol", True, True, id="openrouter"),
            pytest.param(XAIResponsesAPIConfig(), "grok-5", True, True, id="xai"),
            pytest.param(ChatGPTResponsesAPIConfig(), "gpt-6.2-sol", True, True, id="chatgpt"),
            pytest.param(DatabricksResponsesAPIConfig(), "databricks-gpt-6", True, True, id="databricks"),
            pytest.param(HostedVLLMResponsesAPIConfig(), "qwen3-coder", True, True, id="hosted_vllm"),
            pytest.param(FireworksAIResponsesAPIConfig(), "kimi-k3", True, True, id="fireworks_ai"),
            pytest.param(LiteLLMProxyResponsesAPIConfig(), "team-fast", True, True, id="litellm_proxy"),
        ],
    )
    def test_every_native_route_drops_gemini_web_searches_and_only_openai_hosts_drop_bridge_reasoning(
        self, config: OpenAIResponsesAPIConfig, model: str, keeps_bridge_reasoning: bool, as_json: bool
    ) -> None:
        gemini_searches: Final = gemini_web_search_calls("resp_1", ["persimmon tree"])
        bridge_reasoning: Final = [
            item.model_dump() for item in self._claude_turn_bridged_to_responses_output() if item.type == "reasoning"
        ]
        native_search: Final = {
            "id": "ws_08d3a89dbb92277a006abf04f4266087d0b4eedacd7848f306",
            "type": "web_search_call",
            "status": "completed",
            "action": {"type": "search", "query": "fig tree"},
        }
        history: Final = [
            {"role": "user", "content": "Find a fruit tree"},
            *(search.model_dump() if as_json else search for search in gemini_searches),
            *bridge_reasoning,
            native_search,
            {"role": "user", "content": "Thanks"},
        ]

        request: Final = config.transform_responses_api_request(
            model=model,
            input=history,
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        kept_reasoning_ids: Final = [item["id"] for item in bridge_reasoning] if keeps_bridge_reasoning else []
        assert [item.get("id") for item in request["input"]] == [None, *kept_reasoning_ids, native_search["id"], None]

    @pytest.mark.parametrize(
        ("reasoning_item", "expected"),
        [
            (
                {"id": "rs_1", "type": "reasoning", "summary": [], "status": None, "note": None},
                {"id": "rs_1", "type": "reasoning", "summary": []},
            ),
            (
                {"id": "rs_1", "type": "reasoning", "summary": "not a list", "status": None, "note": None},
                {"id": "rs_1", "type": "reasoning", "summary": "not a list", "note": None},
            ),
        ],
    )
    def test_a_reasoning_input_item_loses_its_null_status_whether_or_not_it_fits_the_openai_model(
        self, reasoning_item: dict[str, object], expected: dict[str, object]
    ):
        request: Final = self.config.transform_responses_api_request(
            model="gpt-5.6",
            input=[reasoning_item, {"role": "user", "content": "And Berlin?"}],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert request["input"] == [expected, {"role": "user", "content": "And Berlin?"}]

    @pytest.mark.parametrize(
        ("item", "expected"),
        [
            (
                {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA", "created_by": None},
                {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA"},
            ),
            (
                {
                    "type": "shell_call_output",
                    "call_id": "call_1",
                    "created_by": None,
                    "output": [{"stdout": "a.py", "stderr": "", "created_by": None}],
                },
                {"type": "shell_call_output", "call_id": "call_1", "output": [{"stdout": "a.py", "stderr": ""}]},
            ),
            (
                {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA", "created_by": "user_1"},
                {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA", "created_by": "user_1"},
            ),
        ],
        ids=("compaction", "shell-call-output-entries", "sent-created-by"),
    )
    def test_an_input_item_saved_with_a_null_created_by_replays_without_it(
        self, item: dict[str, object], expected: dict[str, object]
    ):
        request: Final = self.config.transform_responses_api_request(
            model="gpt-5.6",
            input=[item, {"role": "user", "content": "And Berlin?"}],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert request["input"] == [expected, {"role": "user", "content": "And Berlin?"}]

    @pytest.mark.parametrize(
        ("item", "expected"),
        [
            (
                {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA", "created_by": "user_1"},
                {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA"},
            ),
            (
                ResponseCompactionItem(id="cmp_1", type="compaction", encrypted_content="gAAAA", created_by="user_1"),
                {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA"},
            ),
            (
                {
                    "type": "shell_call_output",
                    "call_id": "call_1",
                    "created_by": "user_1",
                    "output": [{"stdout": "a.py", "stderr": "", "created_by": "user_1"}],
                },
                {"type": "shell_call_output", "call_id": "call_1", "output": [{"stdout": "a.py", "stderr": ""}]},
            ),
            (
                {"id": "rs_1", "type": "reasoning", "summary": [], "created_by": "user_1"},
                {"id": "rs_1", "type": "reasoning", "summary": []},
            ),
        ],
        ids=("compaction", "sdk-compaction-item", "shell-call-output-entries", "reasoning"),
    )
    def test_a_set_created_by_is_dropped_under_drop_params(self, item: object, expected: dict[str, object]):
        request: Final = self.config.transform_responses_api_request(
            model="gpt-5.6",
            input=cast("list[dict[str, object]]", [item]),  # cast-ok: an SDK item stands in for its JSON shape
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(drop_params=True),
            headers={},
        )

        assert request["input"] == [expected]


class TestAzureResponsesAPIConfig:
    def setup_method(self):
        self.config = AzureOpenAIResponsesAPIConfig()
        self.model = "gpt-4o"
        self.logging_obj = MagicMock()

    def test_azure_drops_a_set_created_by_under_drop_params(self):
        compaction: Final = {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA"}

        request: Final = self.config.transform_responses_api_request(
            model=self.model,
            input=[{**compaction, "created_by": "user_1"}],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(drop_params=True),
            headers={},
        )

        assert request["input"] == [compaction]

    def test_azure_decodes_json_string_tool_parameters(self):
        """Azure reaches the same wire through `super()`, after un-nesting a chat-shaped tool."""
        result = self.config.transform_responses_api_request(
            model=self.model,
            input="weather in Paris",
            response_api_optional_request_params={
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": '{"type":"object"}'}}]
            },
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert result["tools"][0]["parameters"] == {"type": "object"}

    def test_azure_leaves_anthropic_search_tool_unchanged(self) -> None:
        tool: Final = {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}

        result: Final = self.config.transform_responses_api_request(
            model=self.model,
            input="Find a tool",
            response_api_optional_request_params={"tools": [tool]},
            litellm_params={},
            headers={},
        )

        assert result["tools"] == [tool]

    def test_azure_get_complete_url_with_version_types(self):
        """Test Azure get_complete_url with different API version types"""
        base_url = "https://litellm8397336933.openai.azure.com"

        # Test with preview version - should use openai/v1/responses
        result_preview = self.config.get_complete_url(
            api_base=base_url,
            litellm_params={"api_version": "preview"},
        )
        assert (
            result_preview
            == "https://litellm8397336933.openai.azure.com/openai/v1/responses?api-version=preview"
        )

        # Test with latest version - should use openai/v1/responses
        result_latest = self.config.get_complete_url(
            api_base=base_url,
            litellm_params={"api_version": "latest"},
        )
        assert (
            result_latest
            == "https://litellm8397336933.openai.azure.com/openai/v1/responses?api-version=latest"
        )

        # Test with date-based version - should use openai/responses
        result_date = self.config.get_complete_url(
            api_base=base_url,
            litellm_params={"api_version": "2025-04-01-preview"},
        )
        assert (
            result_date
            == "https://litellm8397336933.openai.azure.com/openai/responses?api-version=2025-04-01-preview"
        )

    def test_azure_transform_then_normalize_strips_custom_tool_call_namespace(self):
        """Same as OpenAI path: ``normalize_responses_api_request_dict`` strips custom_tool_call only."""
        input_items = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Hi"}],
            },
            {
                "type": "custom_tool_call",
                "call_id": "call_1",
                "input": "do thing",
                "name": "my_tool",
                "id": "ctc_1",
                "namespace": "None",
                "status": "completed",
            },
            {
                "type": "function_call",
                "call_id": "call_2",
                "name": "get_weather",
                "arguments": "{}",
                "id": "fc_1",
                "namespace": "tools",
                "status": "completed",
            },
        ]
        body = self.config.transform_responses_api_request(
            model=self.model,
            input=input_items,
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["input"][1].get("namespace") == "None"
        assert body["input"][2].get("namespace") == "tools"

        norm = BaseResponsesAPIConfig.normalize_responses_api_request_dict(body)
        assert norm["input"][1]["type"] == "custom_tool_call"
        assert "namespace" not in norm["input"][1]
        assert norm["input"][2]["type"] == "function_call"
        assert norm["input"][2].get("namespace") == "tools"
        assert norm["input"][2]["name"] == "get_weather"


class TestTransformListInputItemsRequest:
    """Test suite for transform_list_input_items_request function"""

    def setup_method(self):
        """Setup test fixtures"""
        self.openai_config = OpenAIResponsesAPIConfig()
        self.azure_config = AzureOpenAIResponsesAPIConfig()
        self.response_id = "resp_abc123"
        self.api_base = "https://api.openai.com/v1/responses"
        self.litellm_params = GenericLiteLLMParams()
        self.headers = {"Authorization": "Bearer test-key"}

    def test_openai_transform_list_input_items_request_minimal(self):
        """Test OpenAI implementation with minimal parameters"""
        # Execute
        url, params = self.openai_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=self.api_base,
            litellm_params=self.litellm_params,
            headers=self.headers,
        )

        # Assert
        expected_url = f"{self.api_base}/{self.response_id}/input_items"
        assert url == expected_url
        assert params == {"limit": 20, "order": "desc"}

    def test_openai_transform_list_input_items_request_all_params(self):
        """Test OpenAI implementation with all optional parameters"""
        # Execute
        url, params = self.openai_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=self.api_base,
            litellm_params=self.litellm_params,
            headers=self.headers,
            after="cursor_after_123",
            before="cursor_before_456",
            include=["metadata", "content"],
            limit=50,
            order="asc",
        )

        # Assert
        expected_url = f"{self.api_base}/{self.response_id}/input_items"
        expected_params = {
            "after": "cursor_after_123",
            "before": "cursor_before_456",
            "include[]": ["metadata", "content"],
            "limit": 50,
            "order": "asc",
        }
        assert url == expected_url
        assert params == expected_params

    def test_openai_transform_list_input_items_request_sends_include_as_a_repeated_array_param(self):
        url, params = self.openai_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=self.api_base,
            litellm_params=self.litellm_params,
            headers=self.headers,
            include=["metadata", "content", "annotations"],
        )

        assert params["include[]"] == ["metadata", "content", "annotations"]
        assert "include" not in params

    def test_openai_transform_list_input_items_request_none_values(self):
        """Test OpenAI implementation with None values for optional parameters"""
        # Execute - pass only required parameters and explicit None for truly optional params
        url, params = self.openai_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=self.api_base,
            litellm_params=self.litellm_params,
            headers=self.headers,
            after=None,
            before=None,
            include=None,
        )

        # Assert
        expected_url = f"{self.api_base}/{self.response_id}/input_items"
        expected_params = {
            "limit": 20,
            "order": "desc",
        }  # Default values should be present
        assert url == expected_url
        assert params == expected_params

    def test_openai_transform_list_input_items_request_empty_include_list(self):
        """Test OpenAI implementation with empty include list"""
        # Execute
        url, params = self.openai_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=self.api_base,
            litellm_params=self.litellm_params,
            headers=self.headers,
            include=[],
        )

        assert "include" not in params
        assert "include[]" not in params

    def test_openai_transform_compact_response_api_request_query_params_preserved(self):
        """Test compact URL construction preserves query params and appends path."""
        # Setup
        azure_style_api_base = "https://test.openai.azure.com/openai/responses?api-version=2024-05-01-preview"

        # Execute
        url, data = self.openai_config.transform_compact_response_api_request(
            model="gpt-5.2-codex",
            input="hello",
            response_api_optional_request_params={},
            api_base=azure_style_api_base,
            litellm_params=self.litellm_params,
            headers=self.headers,
        )

        # Assert
        assert (
            url
            == "https://test.openai.azure.com/openai/responses/compact?api-version=2024-05-01-preview"
        )
        assert data["model"] == "gpt-5.2-codex"
        assert data["input"] == "hello"

    def test_openai_transform_compact_response_api_request_path_without_query(self):
        """Test compact URL construction for base URL without query params."""
        # Execute
        url, data = self.openai_config.transform_compact_response_api_request(
            model="gpt-4o",
            input="hello",
            response_api_optional_request_params={},
            api_base="https://api.openai.com/v1/responses",
            litellm_params=self.litellm_params,
            headers=self.headers,
        )

        # Assert
        assert url == "https://api.openai.com/v1/responses/compact"
        assert data["model"] == "gpt-4o"
        assert data["input"] == "hello"

    def test_azure_transform_list_input_items_request_minimal(self):
        """Test Azure implementation with minimal parameters"""
        # Setup
        AZURE_AI_API_BASE = "https://test.openai.azure.com/openai/responses?api-version=2024-05-01-preview"

        # Execute
        url, params = self.azure_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=AZURE_AI_API_BASE,
            litellm_params=self.litellm_params,
            headers=self.headers,
        )

        # Assert
        assert self.response_id in url
        assert "/input_items" in url
        assert params == {"limit": 20, "order": "desc"}

    def test_azure_transform_list_input_items_request_url_construction(self):
        """Test Azure implementation URL construction with response_id in path"""
        # Setup
        AZURE_AI_API_BASE = "https://test.openai.azure.com/openai/responses?api-version=2024-05-01-preview"

        # Execute
        url, params = self.azure_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=AZURE_AI_API_BASE,
            litellm_params=self.litellm_params,
            headers=self.headers,
        )

        # Assert
        # The Azure implementation should construct URL with response_id in path
        assert self.response_id in url
        assert "/input_items" in url
        assert "api-version=2024-05-01-preview" in url

    def test_azure_transform_list_input_items_request_with_all_params(self):
        """Test Azure implementation with all optional parameters"""
        # Setup
        AZURE_AI_API_BASE = "https://test.openai.azure.com/openai/responses?api-version=2024-05-01-preview"

        # Execute
        url, params = self.azure_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=AZURE_AI_API_BASE,
            litellm_params=self.litellm_params,
            headers=self.headers,
            after="cursor_after_123",
            before="cursor_before_456",
            include=["metadata", "content"],
            limit=100,
            order="asc",
        )

        # Assert
        expected_params = {
            "after": "cursor_after_123",
            "before": "cursor_before_456",
            "include[]": ["metadata", "content"],
            "limit": 100,
            "order": "asc",
        }
        assert params == expected_params

    @patch("litellm.router.Router")
    def test_mock_litellm_router_with_transform_list_input_items_request(
        self, mock_router
    ):
        """Mock test using litellm.router for transform_list_input_items_request"""
        # Setup mock router
        mock_router_instance = Mock()
        mock_router.return_value = mock_router_instance

        # Mock the provider config
        mock_provider_config = Mock(spec=OpenAIResponsesAPIConfig)
        mock_provider_config.transform_list_input_items_request.return_value = (
            "https://api.openai.com/v1/responses/resp_123/input_items",
            {"limit": 20, "order": "desc"},
        )

        # Setup router mock
        mock_router_instance.get_provider_responses_api_config.return_value = (
            mock_provider_config
        )

        # Test parameters
        response_id = "resp_test123"

        # Execute
        url, params = mock_provider_config.transform_list_input_items_request(
            response_id=response_id,
            api_base="https://api.openai.com/v1/responses",
            litellm_params=GenericLiteLLMParams(),
            headers={"Authorization": "Bearer test"},
            after="cursor_123",
            include=["metadata"],
            limit=30,
        )

        # Assert
        mock_provider_config.transform_list_input_items_request.assert_called_once_with(
            response_id=response_id,
            api_base="https://api.openai.com/v1/responses",
            litellm_params=GenericLiteLLMParams(),
            headers={"Authorization": "Bearer test"},
            after="cursor_123",
            include=["metadata"],
            limit=30,
        )
        assert url == "https://api.openai.com/v1/responses/resp_123/input_items"
        assert params == {"limit": 20, "order": "desc"}

    def test_parameter_validation_edge_cases(self):
        """Test edge cases for parameter validation"""
        # Test with limit=0
        url, params = self.openai_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=self.api_base,
            litellm_params=self.litellm_params,
            headers=self.headers,
            limit=0,
        )
        assert params["limit"] == 0

        # Test with very large limit
        url, params = self.openai_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=self.api_base,
            litellm_params=self.litellm_params,
            headers=self.headers,
            limit=1000,
        )
        assert params["limit"] == 1000

        # Test with single item in include list
        url, params = self.openai_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=self.api_base,
            litellm_params=self.litellm_params,
            headers=self.headers,
            include=["metadata"],
        )
        assert params["include[]"] == ["metadata"]

    def test_url_construction_with_different_api_bases(self):
        """Test URL construction with different API base formats"""
        test_cases = [
            {
                "api_base": "https://api.openai.com/v1/responses",
                "expected_suffix": "/resp_abc123/input_items",
            },
            {
                "api_base": "https://api.openai.com/v1/responses/",  # with trailing slash
                "expected_suffix": "/resp_abc123/input_items",
            },
            {
                "api_base": "https://custom-api.example.com/v1/responses",
                "expected_suffix": "/resp_abc123/input_items",
            },
        ]

        for case in test_cases:
            url, params = self.openai_config.transform_list_input_items_request(
                response_id=self.response_id,
                api_base=case["api_base"],
                litellm_params=self.litellm_params,
                headers=self.headers,
            )
            assert url.endswith(case["expected_suffix"])

    def test_return_type_validation(self):
        """Test that function returns correct types"""
        url, params = self.openai_config.transform_list_input_items_request(
            response_id=self.response_id,
            api_base=self.api_base,
            litellm_params=self.litellm_params,
            headers=self.headers,
        )

        # Assert return types
        assert isinstance(url, str)
        assert isinstance(params, dict)

        # Assert URL is properly formatted
        assert url.startswith("http")
        assert "input_items" in url

        # Assert params contains expected keys with correct types
        for key, value in params.items():
            assert isinstance(key, str)
            assert value is not None


def test_get_supported_openai_params():
    config = OpenAIResponsesAPIConfig()
    params = config.get_supported_openai_params("gpt-4o")
    assert "temperature" in params
    assert "stream" in params
    assert "background" in params
    assert "stream" in params


class TestPhaseParameter:
    """Tests for the `phase` parameter on assistant output items (gpt-5.3-codex)."""

    def setup_method(self):
        self.config = OpenAIResponsesAPIConfig()
        self.model = "gpt-5.3-codex"
        self.logging_obj = MagicMock()

    @staticmethod
    def _make_output_text(text: str):
        from litellm.types.responses.main import OutputText

        return OutputText(type="output_text", text=text, annotations=[])

    def test_generic_response_output_item_accepts_phase_commentary(self):
        from litellm.types.responses.main import GenericResponseOutputItem

        item = GenericResponseOutputItem(
            type="message",
            id="msg_001",
            status="completed",
            role="assistant",
            content=[self._make_output_text("Thinking...")],
            phase="commentary",
        )
        assert item.phase == "commentary"

    def test_generic_response_output_item_accepts_phase_final_answer(self):
        from litellm.types.responses.main import GenericResponseOutputItem

        item = GenericResponseOutputItem(
            type="message",
            id="msg_002",
            status="completed",
            role="assistant",
            content=[self._make_output_text("The answer is 42.")],
            phase="final_answer",
        )
        assert item.phase == "final_answer"

    def test_generic_response_output_item_phase_defaults_to_none(self):
        from litellm.types.responses.main import GenericResponseOutputItem

        item = GenericResponseOutputItem(
            type="message",
            id="msg_003",
            status="completed",
            role="assistant",
            content=[self._make_output_text("Hello")],
        )
        assert item.phase is None

    def test_output_function_tool_call_accepts_phase(self):
        from litellm.types.responses.main import OutputFunctionToolCall

        item = OutputFunctionToolCall(
            type="function_call",
            id="fc_001",
            arguments='{"query": "test"}',
            call_id="call_001",
            name="search",
            status="completed",
            phase="commentary",
        )
        assert item.phase == "commentary"

    def test_input_passthrough_dict_preserves_phase(self):
        """Dict input items (the normal HTTP flow) must preserve phase verbatim."""
        input_items = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Hi"}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Preamble..."}],
                "phase": "commentary",
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Done."}],
                "phase": "final_answer",
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Neutral."}],
                "phase": None,
            },
        ]

        result = self.config._validate_input_param(input_items)
        assert isinstance(result, list)

        assert "phase" not in result[0]
        assert result[1]["phase"] == "commentary"
        assert result[2]["phase"] == "final_answer"
        assert result[3]["phase"] is None

    def test_input_passthrough_pydantic_preserves_non_null_phase(self):
        """Pydantic input items must preserve non-null phase values."""
        from litellm.types.responses.main import GenericResponseOutputItem

        item = GenericResponseOutputItem(
            type="message",
            id="msg_010",
            status="completed",
            role="assistant",
            content=[self._make_output_text("commentary")],
            phase="commentary",
        )

        result = self.config._validate_input_param([item])
        assert isinstance(result, list)
        assert result[0]["phase"] == "commentary"

    def test_response_parsing_preserves_phase_on_output(self):
        """Non-streaming response must preserve phase on output items."""
        raw_json = {
            "id": "resp_001",
            "created_at": 1700000000,
            "model": "gpt-5.3-codex",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_001",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "preamble"}],
                    "phase": "commentary",
                },
                {
                    "type": "message",
                    "id": "msg_002",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "answer"}],
                    "phase": "final_answer",
                },
            ],
            "usage": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
        }

        response = ResponsesAPIResponse(**raw_json)
        assert len(response.output) == 2

        for idx, output_item in enumerate(response.output):
            if isinstance(output_item, dict):
                phase = output_item.get("phase")
            else:
                phase = getattr(output_item, "phase", None)

            expected = "commentary" if idx == 0 else "final_answer"
            assert (
                phase == expected
            ), f"output[{idx}] phase={phase!r}, expected {expected!r}"

    def test_streaming_output_item_done_preserves_phase(self):
        """OutputItemDoneEvent must preserve phase on its item."""
        from litellm.types.llms.openai import (
            OutputItemDoneEvent,
            ResponsesAPIStreamEvents,
        )

        chunk = {
            "type": "response.output_item.done",
            "output_index": 0,
            "sequence_number": 3,
            "item": {
                "type": "message",
                "id": "msg_100",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "done"}],
                "phase": "final_answer",
            },
        }

        result = self.config.transform_streaming_response(
            model=self.model, parsed_chunk=chunk, logging_obj=self.logging_obj
        )

        assert isinstance(result, OutputItemDoneEvent)
        assert result.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE
        assert getattr(result.item, "phase", None) == "final_answer"

    def test_streaming_output_item_added_preserves_phase(self):
        """OutputItemAddedEvent must preserve phase on its item."""
        from litellm.types.llms.openai import (
            OutputItemAddedEvent,
            ResponsesAPIStreamEvents,
        )

        chunk = {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "type": "message",
                "id": "msg_200",
                "role": "assistant",
                "phase": "commentary",
            },
        }

        result = self.config.transform_streaming_response(
            model=self.model, parsed_chunk=chunk, logging_obj=self.logging_obj
        )

        assert isinstance(result, OutputItemAddedEvent)
        assert result.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
        assert getattr(result.item, "phase", None) == "commentary"

    def test_streaming_response_completed_preserves_phase(self):
        """ResponseCompletedEvent must preserve phase on output items inside the response."""
        completed_chunk = {
            "type": "response.completed",
            "response": {
                "id": "resp_300",
                "created_at": 1700000000,
                "model": "gpt-5.3-codex",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "id": "msg_300",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "final"}],
                        "phase": "final_answer",
                    }
                ],
                "usage": {
                    "input_tokens": 5,
                    "output_tokens": 10,
                    "total_tokens": 15,
                },
            },
        }

        result = self.config.transform_streaming_response(
            model=self.model,
            parsed_chunk=completed_chunk,
            logging_obj=self.logging_obj,
        )

        assert result.type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
        output_item = result.response.output[0]
        if isinstance(output_item, dict):
            assert output_item["phase"] == "final_answer"
        else:
            assert getattr(output_item, "phase", None) == "final_answer"

    def test_phase_roundtrip_output_to_input(self):
        """Simulate full round-trip: parse response output, then send items back as input."""
        raw_json = {
            "id": "resp_rt",
            "created_at": 1700000000,
            "model": "gpt-5.3-codex",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_rt1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "preamble"}],
                    "phase": "commentary",
                },
                {
                    "type": "message",
                    "id": "msg_rt2",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "answer"}],
                    "phase": "final_answer",
                },
            ],
            "usage": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
        }

        response = ResponsesAPIResponse(**raw_json)

        input_items = []
        for item in response.output:
            if isinstance(item, dict):
                input_items.append(item)
            else:
                input_items.append(
                    item.model_dump() if hasattr(item, "model_dump") else dict(item)
                )

        input_items.append(
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "next question"}],
            }
        )

        validated = self.config._validate_input_param(input_items)
        assert isinstance(validated, list)

        assert validated[0]["phase"] == "commentary"
        assert validated[1]["phase"] == "final_answer"
        assert "phase" not in validated[2]


class TestPromptCacheOptionsOnResponsesPath:
    """`prompt_cache_options` and block-level `prompt_cache_breakpoint` survive the Responses transformation (#37509)."""

    OPTIONS = {"mode": "explicit", "ttl": "30m"}

    def test_prompt_cache_options_survives_optional_param_filter(self):
        from litellm.responses.utils import ResponsesAPIRequestUtils

        result = ResponsesAPIRequestUtils.get_requested_response_api_optional_param(
            {"prompt_cache_options": dict(self.OPTIONS), "temperature": 0.2, "not_a_responses_param": 1}
        )
        assert result["prompt_cache_options"] == self.OPTIONS
        assert result["temperature"] == 0.2
        assert "not_a_responses_param" not in result

    def test_prompt_cache_options_reaches_transformed_request(self):
        config = OpenAIResponsesAPIConfig()
        mapped = config.map_openai_params(
            response_api_optional_params={"prompt_cache_options": dict(self.OPTIONS)},
            model="gpt-5.6",
            drop_params=False,
        )
        result = config.transform_responses_api_request(
            model="gpt-5.6",
            input="hi",
            response_api_optional_request_params=mapped,
            litellm_params={},
            headers={},
        )
        assert result["prompt_cache_options"] == self.OPTIONS

    def test_prompt_cache_breakpoint_survives_cache_control_strip(self):
        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model="gpt-5.6",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "hi",
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            ],
            response_api_optional_request_params={},
            litellm_params={},
            headers={},
        )
        assert result["input"][0]["content"][0] == {
            "type": "input_text",
            "text": "hi",
            "prompt_cache_breakpoint": {"mode": "explicit"},
        }


class TestResponsesSurfaceSharesTheEffortRule:
    """The Responses API reaches the same gpt-5 models over a different wire, and the default
    /v1/messages bridge for openai models routes through it. It carried its own copy of the
    temperature rule, so fixing chat completions alone left this surface still forwarding
    temperature to a model that rejects it.
    """

    @pytest.mark.parametrize(
        "model, effort, temperature_survives",
        [
            ("gpt-5.1", None, True),
            ("gpt-5.4", None, True),
            ("gpt-5.5", None, False),
            ("gpt-5.6-terra", None, False),
            ("gpt-5.6-sol", None, False),
            ("gpt-5.6-terra", "none", True),
            ("gpt-5.6-terra", "medium", False),
            ("gpt-6-astra", None, False),
            ("gpt-6-astra", "low", False),
        ],
    )
    def test_temperature_follows_the_resolved_effort(
        self, local_model_cost_map, model, effort, temperature_survives
    ):
        params = {"temperature": 0}
        if effort is not None:
            params["reasoning"] = {"effort": effort}
        mapped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params=params,
            model=model,
            drop_params=True,
        )
        assert ("temperature" in mapped) is temperature_survives

    @pytest.mark.parametrize(
        "model, effort, top_p_survives",
        [
            ("gpt-5.1", None, True),
            ("gpt-5.4", None, True),
            ("gpt-5.5", None, False),
            ("gpt-5.6-terra", None, False),
            ("gpt-5.6-sol", None, False),
            ("gpt-5.6-terra", "none", True),
            ("gpt-5.6-terra", "medium", False),
            ("gpt-6-astra", None, False),
            ("gpt-6-astra", "low", False),
        ],
    )
    def test_top_p_follows_the_resolved_effort(self, local_model_cost_map, model, effort, top_p_survives):
        params = {"top_p": 0.9}
        if effort is not None:
            params["reasoning"] = {"effort": effort}
        mapped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params=params,
            model=model,
            drop_params=True,
        )
        assert ("top_p" in mapped) is top_p_survives

    @pytest.mark.parametrize("level", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
    def test_effort_levels_the_map_row_turns_off_are_dropped_or_refused(self, local_model_cost_map, level):
        """Same row as the chat gate, read opt-out for every level but max. gpt-6.1-sol's row turns
        none and minimal off: OpenAI lists low, medium, high, xhigh and max for it
        (https://developers.openai.com/api/docs/models/gpt-6.1-sol, via #43910), and a local proxy
        got OpenAI's 400 for none and minimal through /v1/responses on 2026-09-30."""
        forwarded = (
            level == "max" or litellm.model_cost["gpt-6.1-sol"].get(f"supports_{level}_reasoning_effort") is not False
        )
        dropped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": level}},
            model="gpt-6.1-sol",
            drop_params=True,
        )
        assert ("reasoning" in dropped) is forwarded
        if forwarded:
            kept = OpenAIResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"reasoning": {"effort": level}},
                model="gpt-6.1-sol",
                drop_params=False,
            )
            assert kept["reasoning"] == {"effort": level}
        else:
            with pytest.raises(litellm.UnsupportedParamsError):
                OpenAIResponsesAPIConfig().map_openai_params(
                    response_api_optional_params={"reasoning": {"effort": level}},
                    model="gpt-6.1-sol",
                    drop_params=False,
                )

    @pytest.mark.parametrize(
        ("flags", "level", "forwarded"),
        [
            ({}, "none", True),
            ({"supports_none_reasoning_effort": False}, "none", False),
            ({"supports_none_reasoning_effort": True}, "none", True),
            ({"supports_minimal_reasoning_effort": False}, "minimal", False),
            ({"supports_max_reasoning_effort": False}, "max", True),
            ({}, "xhigh", True),
            ({"supports_xhigh_reasoning_effort": False}, "xhigh", False),
            ({"supports_none_reasoning_effort": False}, "medium", True),
        ],
    )
    def test_the_row_flags_alone_decide_whether_a_level_is_forwarded(
        self, local_model_cost_map, monkeypatch, flags, level, forwarded
    ):
        """Same model name, rewritten row: this surface reads every level opt-out, xhigh included,
        so the gate flips with the flags alone. max is the one level no flag can turn off here,
        since the same model honors it on this route and refuses it on chat. The chat test module
        pins the real row's facts."""
        real_row = litellm.model_cost["gpt-6.1-sol"]
        without_flags = {
            field: value
            for field, value in real_row.items()
            if not (field.startswith("supports_") and field.endswith("_reasoning_effort"))
        }
        monkeypatch.setitem(litellm.model_cost, "gpt-6.1-sol", {**without_flags, **flags})
        dropped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": level}},
            model="gpt-6.1-sol",
            drop_params=True,
        )
        assert ("reasoning" in dropped) is forwarded
        if not forwarded:
            with pytest.raises(litellm.UnsupportedParamsError):
                OpenAIResponsesAPIConfig().map_openai_params(
                    response_api_optional_params={"reasoning": {"effort": level}},
                    model="gpt-6.1-sol",
                    drop_params=False,
                )

    def test_dropping_a_refused_effort_keeps_the_rest_of_the_reasoning_object(self, local_model_cost_map):
        refused = next(
            level
            for level in ("none", "minimal", "low")
            if litellm.model_cost["gpt-6.1-sol"].get(f"supports_{level}_reasoning_effort") is False
        )
        mapped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": refused, "summary": "auto"}},
            model="gpt-6.1-sol",
            drop_params=True,
        )
        assert mapped["reasoning"] == {"summary": "auto"}

    @pytest.mark.parametrize("level", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
    def test_a_row_that_lists_its_effort_levels_forwards_only_those(self, local_model_cost_map: None, level: str):
        model: Final = "chat-latest"
        forwarded: Final = level in litellm.model_cost["chat-latest"]["reasoning_effort_levels"]
        dropped: Final = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": level, "summary": "auto"}},
            model=model,
            drop_params=True,
        )
        assert dropped["reasoning"] == ({"effort": level, "summary": "auto"} if forwarded else {"summary": "auto"})
        if forwarded:
            return
        with pytest.raises(litellm.UnsupportedParamsError):
            OpenAIResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"reasoning": {"effort": level}},
                model=model,
                drop_params=False,
            )

    @pytest.mark.parametrize(
        ("config", "model"),
        [
            (LiteLLMProxyResponsesAPIConfig, "chat-latest"),
            (OpenAIResponsesAPIConfig, "gpt-chat-latest"),
            (OpenAIResponsesAPIConfig, "my-gpt-chat-latest"),
        ],
    )
    def test_a_chat_latest_name_openai_does_not_serve_forwards_the_effort_it_was_sent(
        self, local_model_cost_map: None, config: type[OpenAIResponsesAPIConfig], model: str
    ):
        mapped: Final = config().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "high"}},
            model=model,
            drop_params=False,
        )
        assert mapped["reasoning"] == {"effort": "high"}

    @pytest.mark.parametrize(
        ("declared_reasoning_efforts", "suggests_declared_levels"),
        [((), True), (None, False)],
        ids=["responses route reads model_info levels", "compact route reads none"],
    )
    def test_dropping_a_refused_effort_logs_one_warning_naming_only_the_fix_its_route_honors(
        self,
        local_model_cost_map: None,
        caplog: pytest.LogCaptureFixture,
        declared_reasoning_efforts: tuple[str, ...] | None,
        suggests_declared_levels: bool,
    ) -> None:
        refused: Final = next(
            level
            for level in ("none", "minimal", "low")
            if litellm.model_cost["gpt-6.1-sol"].get(f"supports_{level}_reasoning_effort") is False
        )
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            mapped: Final = ResponsesAPIRequestUtils.get_optional_params_responses_api(
                model="gpt-6.1-sol",
                responses_api_provider_config=OpenAIResponsesAPIConfig(),
                response_api_optional_params={"reasoning": {"effort": refused}},
                drop_params=True,
                declared_reasoning_efforts=declared_reasoning_efforts,
            )

        assert "reasoning" not in mapped
        drop_warnings: Final = [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()]
        assert len(drop_warnings) == 1
        assert repr(refused) in drop_warnings[0] and "gpt-6.1-sol" in drop_warnings[0]
        assert ("model_info.reasoning_effort_levels" in drop_warnings[0]) is suggests_declared_levels
        assert "model_info.base_model" not in drop_warnings[0]

    def test_dropping_reasoning_for_a_model_without_supports_reasoning_logs_one_warning(
        self, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            mapped: Final = OpenAIResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"reasoning": {"effort": "medium"}},
                model="gpt-4o",
                drop_params=True,
            )

        assert "reasoning" not in mapped
        drop_warnings: Final = [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()]
        assert len(drop_warnings) == 1
        assert all(fragment in drop_warnings[0] for fragment in ("'medium'", "gpt-4o", "supports_reasoning"))

    def test_turning_reasoning_off_for_a_model_without_supports_reasoning_drops_it_silently(
        self, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            mapped: Final = OpenAIResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"reasoning": {"effort": "none", "summary": "auto"}},
                model="gpt-4o",
                drop_params=True,
            )

        assert "reasoning" not in mapped
        assert not [record for record in caplog.records if "Dropping" in record.getMessage()]

    def test_turning_reasoning_off_warns_when_only_custom_pricing_describes_the_model(
        self, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        litellm.register_model(
            {
                "pricing-only-test-model": {
                    "litellm_provider": "openai",
                    "mode": "responses",
                    "input_cost_per_token": 0.000001,
                    "output_cost_per_token": 0.000002,
                }
            }
        )
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            mapped: Final = OpenAIResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"reasoning": {"effort": "none"}},
                model="pricing-only-test-model",
                drop_params=True,
            )

        assert "reasoning" not in mapped
        drop_warnings: Final = [record.getMessage() for record in caplog.records if "Dropping" in record.getMessage()]
        assert len(drop_warnings) == 1
        assert all(fragment in drop_warnings[0] for fragment in ("'none'", "pricing-only-test-model"))

    def test_a_forwarded_effort_logs_no_drop_warning(
        self, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            mapped: Final = OpenAIResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"reasoning": {"effort": "medium"}},
                model="gpt-6.1-sol",
                drop_params=True,
            )

        assert mapped["reasoning"] == {"effort": "medium"}
        assert not [record for record in caplog.records if "Dropping" in record.getMessage()]

    @pytest.mark.parametrize("level", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
    def test_gpt5_3_codex_forwards_exactly_the_effort_levels_its_map_row_allows(self, local_model_cost_map, level):
        """The gate turns a stale false into a local refusal, so the Responses-only codex row has to
        say what the route does. On 2026-10-01 /v1/responses answered gpt-5.3-codex none and xhigh
        with 200 (effort echoed back) and minimal and max with 400 unsupported_value naming none,
        low, medium, high and xhigh, so the row takes none and xhigh and turns minimal off."""
        forwarded = (
            level == "max" or litellm.model_cost["gpt-5.3-codex"].get(f"supports_{level}_reasoning_effort") is not False
        )
        mapped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": level}},
            model="gpt-5.3-codex",
            drop_params=True,
        )
        assert ("reasoning" in mapped) is forwarded

    def test_gpt5_3_codex_row_takes_none_and_xhigh(self, local_model_cost_map):
        """Pinned on purpose so the row-derived test above cannot go vacuous: the live answers of
        2026-10-01 listed above. When OpenAI changes the set, flip the row and this assertion
        together."""
        row = litellm.model_cost["gpt-5.3-codex"]
        assert row["supports_none_reasoning_effort"] is True
        assert row["supports_xhigh_reasoning_effort"] is True
        assert row["supports_minimal_reasoning_effort"] is False

    def test_top_p_raises_without_drop_params(self, local_model_cost_map):
        with pytest.raises(litellm.UnsupportedParamsError):
            OpenAIResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"top_p": 0.9},
                model="gpt-5.5",
                drop_params=False,
            )

        mapped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"top_p": 0.9, "reasoning": {"effort": "none"}},
            model="gpt-5.6-terra",
            drop_params=False,
        )
        assert mapped["top_p"] == 0.9


class TestOSeriesTemperatureMatchesChat:
    @pytest.mark.parametrize("model", ["o1", "o3", "o3-mini", "o4-mini", "openai/o3-mini"])
    def test_drop_params_argument_drops_only_a_non_default_temperature(
        self, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, model: str
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        mapped: Final = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"temperature": 0.5, "top_p": 0.9, "max_output_tokens": 100},
            model=model,
            drop_params=True,
        )
        assert mapped == {"top_p": 0.9, "max_output_tokens": 100}

    def test_global_drop_params_drops_a_non_default_temperature(
        self, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", True)
        mapped: Final = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"temperature": 0.5, "max_output_tokens": 100},
            model="o3-mini",
            drop_params=False,
        )
        assert mapped == {"max_output_tokens": 100}

    @pytest.mark.parametrize(
        "params",
        [
            {"temperature": 1, "max_output_tokens": 100},
            {"temperature": None, "max_output_tokens": 100},
            {"max_output_tokens": 100},
        ],
    )
    def test_default_or_omitted_temperature_is_forwarded_as_sent(
        self, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, params: ResponsesAPIOptionalRequestParams
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", True)
        mapped: Final = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params=params,
            model="o3-mini",
            drop_params=True,
        )
        assert mapped == params

    def test_without_drop_params_a_non_default_temperature_is_still_forwarded(
        self, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        mapped: Final = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"temperature": 0.5},
            model="o3-mini",
            drop_params=False,
        )
        assert mapped == {"temperature": 0.5}

    @pytest.mark.parametrize(
        "config, model",
        [
            (OpenAIResponsesAPIConfig(), "gpt-4o"),
            (OpenAIResponsesAPIConfig(), "gpt-4.1"),
            (AzureOpenAIResponsesAPIConfig(), "o3-mini"),
            (HostedVLLMResponsesAPIConfig(), "o3-mini"),
        ],
    )
    def test_temperature_is_kept_for_non_o_series_models_and_other_providers(
        self,
        local_model_cost_map: None,
        monkeypatch: pytest.MonkeyPatch,
        config: OpenAIResponsesAPIConfig,
        model: str,
    ) -> None:
        monkeypatch.setattr(litellm, "drop_params", False)
        mapped: Final = config.map_openai_params(
            response_api_optional_params={"temperature": 0.5},
            model=model,
            drop_params=True,
        )
        assert mapped == {"temperature": 0.5}


class TestFlattenToolSchemaCombinatorsWiring:
    """Regression tests for MCP tools with a top-level anyOf schema (Codex Desktop).

    OpenAI's /v1/responses rejects function tool parameters carrying
    'oneOf'/'anyOf'/'allOf'/'enum'/'const'/'not' at the top level, while the
    ChatGPT backend Codex uses natively accepts them, so those tools 400'd
    through the proxy with "Invalid schema for function ...".
    """

    def _anyof_parameters(self):
        return {
            "type": "object",
            "anyOf": [
                {
                    "properties": {"id": {"type": "string"}, "enabled": {"type": "boolean"}},
                    "required": ["id", "enabled"],
                },
                {
                    "properties": {"id": {"type": "string"}, "schedule": {"type": "string"}},
                    "required": ["id", "schedule"],
                },
            ],
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        }

    def _flat_function_tool(self):
        return {
            "type": "function",
            "name": "mcp__codex_app__automation_update",
            "description": "Update an automation",
            "parameters": self._anyof_parameters(),
            "strict": False,
        }

    def _codex_namespace_tool(self):
        return {
            "type": "namespace",
            "name": "mcp__codex_app",
            "tools": [
                {
                    "name": "automation_update",
                    "description": "Update an automation",
                    "parameters": self._anyof_parameters(),
                    "strict": False,
                }
            ],
        }

    def test_openai_flattens_top_level_anyof_on_flat_function_tool(self):
        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model="gpt-4o",
            input="hi",
            response_api_optional_request_params={"tools": [self._flat_function_tool()]},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        parameters = result["tools"][0]["parameters"]
        assert "anyOf" not in parameters
        assert parameters["type"] == "object"
        assert set(parameters["properties"]) == {"id", "enabled", "schedule"}
        assert parameters["required"] == ["id"]
        assert json.loads(json.dumps(result["tools"])) == result["tools"]

    def test_openai_flattens_anyof_inside_codex_namespace_tools(self):
        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model="gpt-4o",
            input="hi",
            response_api_optional_request_params={"tools": [self._codex_namespace_tool()]},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        nested_parameters = result["tools"][0]["tools"][0]["parameters"]
        assert "anyOf" not in nested_parameters
        assert set(nested_parameters["properties"]) == {"id", "enabled", "schedule"}
        assert json.loads(json.dumps(result["tools"])) == result["tools"]

    def test_openai_compact_request_flattens_top_level_anyof(self):
        _, data = OpenAIResponsesAPIConfig().transform_compact_response_api_request(
            model="gpt-4o",
            input="hi",
            response_api_optional_request_params={"tools": [self._flat_function_tool()]},
            api_base="https://api.openai.com/v1/responses",
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert "anyOf" not in data["tools"][0]["parameters"]

    def test_openai_leaves_tools_without_rejected_keys_alone(self):
        clean_tool = {
            "type": "function",
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }

        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model="gpt-4o",
            input="hi",
            response_api_optional_request_params={"tools": [clean_tool]},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert result["tools"][0]["parameters"] == {"type": "object", "properties": {"city": {"type": "string"}}}

    def test_openai_does_not_mutate_caller_tool_dicts(self):
        tool = self._flat_function_tool()

        OpenAIResponsesAPIConfig().transform_responses_api_request(
            model="gpt-4o",
            input="hi",
            response_api_optional_request_params={"tools": [tool]},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert "anyOf" in tool["parameters"]

    def test_non_openai_subclass_does_not_flatten(self):
        from litellm.llms.hosted_vllm.responses.transformation import HostedVLLMResponsesAPIConfig

        result = HostedVLLMResponsesAPIConfig().transform_responses_api_request(
            model="hosted_vllm/qwen",
            input="hi",
            response_api_optional_request_params={"tools": [self._flat_function_tool()]},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert "anyOf" in result["tools"][0]["parameters"]

    @pytest.mark.parametrize(
        "model",
        [
            "gpt-4o",
            "gpt-4.1-mini",
            "gpt-4-turbo",
            "o1",
            "o3-pro",
            "o4-mini",
            "openai/gpt-4o",
            "ft:gpt-4o-2024-08-06:org::abc",
        ],
    )
    def test_openai_flattens_for_models_whose_validator_rejects_combinators(self, model):
        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model=model,
            input="hi",
            response_api_optional_request_params={"tools": [self._flat_function_tool()]},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert "anyOf" not in result["tools"][0]["parameters"]

    @pytest.mark.parametrize(
        "model", ["gpt-5", "gpt-5-nano", "gpt-5.4-mini", "gpt-5.4-codex", "gpt-5.5", "openai/gpt-5.2"]
    )
    def test_openai_keeps_combinators_for_models_that_accept_them(self, model):
        tool = self._flat_function_tool()

        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model=model,
            input="hi",
            response_api_optional_request_params={"tools": [tool]},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert result["tools"][0] is tool

    def test_openai_leaves_non_dict_tool_entries_alone(self):
        opaque_tool = SimpleNamespace(type="function", name="automation_update")

        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model="gpt-4o",
            input="hi",
            response_api_optional_request_params={"tools": [opaque_tool, self._flat_function_tool()]},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert result["tools"][0] is opaque_tool
        assert "anyOf" not in result["tools"][1]["parameters"]


class TestToolSchemaRegexPatternWiring:
    """Claude Code's Artifact tool reaches /v1/responses (the /v1/messages bridge) with an
    ECMA-262 ``pattern``; OpenAI compiles patterns with Python ``re`` and 400s
    "'...' is not a 'regex'" for every model family, so the keyword is dropped.
    """

    def _artifact_tool(self):
        return {
            "type": "function",
            "name": "Artifact",
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {"type": "string", "pattern": _ARTIFACT_FIELD_PATTERN},
                    "doc_id": {"type": "string", "pattern": r"^(?!\.\.?(?:/|$))[A-Za-z0-9_\-.~:@+]{1,200}$"},
                },
                "required": ["field"],
            },
        }

    @pytest.mark.parametrize("model", ["gpt-5.6", "gpt-4o", "o3"])
    def test_openai_drops_only_the_pattern_python_re_rejects_for_every_family(self, model):
        tool = self._artifact_tool()

        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model=model,
            input="hi",
            response_api_optional_request_params={"tools": [tool]},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        properties = result["tools"][0]["parameters"]["properties"]
        assert properties["field"] == {"type": "string"}
        assert properties["doc_id"] == tool["parameters"]["properties"]["doc_id"]
        assert result["tools"][0]["parameters"]["required"] == ["field"]
        assert tool["parameters"]["properties"]["field"]["pattern"] == _ARTIFACT_FIELD_PATTERN
        assert json.loads(json.dumps(result["tools"])) == result["tools"]

    def test_openai_drops_patterns_inside_codex_namespace_tools(self):
        namespace = {"type": "namespace", "name": "mcp__claude", "tools": [self._artifact_tool()]}

        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model="gpt-5.6",
            input="hi",
            response_api_optional_request_params={"tools": [namespace]},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert result["tools"][0]["tools"][0]["parameters"]["properties"]["field"] == {"type": "string"}

    def test_openai_compact_request_drops_patterns(self):
        _, data = OpenAIResponsesAPIConfig().transform_compact_response_api_request(
            model="gpt-5.6",
            input="hi",
            response_api_optional_request_params={"tools": [self._artifact_tool()]},
            api_base="https://api.openai.com/v1/responses",
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert data["tools"][0]["parameters"]["properties"]["field"] == {"type": "string"}

    def test_non_openai_subclass_keeps_patterns(self):
        from litellm.llms.hosted_vllm.responses.transformation import HostedVLLMResponsesAPIConfig

        tool = self._artifact_tool()

        result = HostedVLLMResponsesAPIConfig().transform_responses_api_request(
            model="hosted_vllm/qwen",
            input="hi",
            response_api_optional_request_params={"tools": [tool]},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

        assert result["tools"][0] is tool


_OPENAI_API: Final = GenericLiteLLMParams(api_base="https://api.openai.com/v1")
_OTHER_HOST: Final = GenericLiteLLMParams(api_base="https://gateway.example/v1")
_EXPLICIT_OPT_IN: Final = {"prompt_cache_options": {"mode": "explicit"}}
_EPHEMERAL: Final = {"type": "ephemeral"}
_EXPLICIT_BREAKPOINT: Final = {"mode": "explicit"}


def _marked_input(cache_control: dict[str, str] | None) -> list[dict[str, object]]:
    mark: Final = {} if cache_control is None else {"cache_control": cache_control}
    return [
        {
            "role": "developer",
            "content": [
                {"type": "input_text", "text": "Be concise."},
                {"type": "input_text", "text": "Be helpful.", **mark},
            ],
        },
        {"type": "message", "role": "user", "content": "look", **mark},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "looking", **mark}]},
        {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_1", "output": "found", **mark},
        {"type": "function_call", "call_id": "call_2", "name": "lookup", "arguments": "{}"},
        {
            "type": "function_call_output",
            "call_id": "call_2",
            "output": [{"type": "input_text", "text": "first"}, {"type": "input_text", "text": "last"}],
            **mark,
        },
    ]


def _marked_tool(cache_control: dict[str, str] | None) -> dict[str, object]:
    mark: Final = {} if cache_control is None else {"cache_control": cache_control}
    return {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}, **mark}


def _openai_like_responses_config() -> OpenAIResponsesAPIConfig:
    from litellm.llms.openai_like.responses.transformation import OpenAILikeResponsesConfig

    return OpenAILikeResponsesConfig()


def _generated_sail_responses_config() -> OpenAIResponsesAPIConfig:
    from litellm.llms.openai_like.dynamic_config import create_responses_config_class
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    sail = JSONProviderRegistry.get("sail")
    assert sail is not None
    return create_responses_config_class(sail)()


class TestCacheControlBecomesPromptCacheBreakpoint:
    """Clients that speak Anthropic's dialect mark blocks with `cache_control`. On a deployment that
    reads OpenAI's `prompt_cache_breakpoint` the mark moves onto the same block instead of being
    stripped, so explicit-mode prompt caching keeps working through the proxy."""

    @pytest.fixture(autouse=True)
    def _no_openai_api_base_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        monkeypatch.setattr(litellm, "api_base", None)

    def _transform(
        self,
        model: str,
        litellm_params: GenericLiteLLMParams,
        cache_control: dict[str, str] | None,
        extra_params: dict[str, object] | None = None,
        config: OpenAIResponsesAPIConfig | None = None,
    ) -> dict[str, object]:
        return (config or OpenAIResponsesAPIConfig()).transform_responses_api_request(
            model=model,
            input=_marked_input(cache_control),
            response_api_optional_request_params={"tools": [_marked_tool(cache_control)], **(extra_params or {})},
            litellm_params=litellm_params,
            headers={},
        )

    @pytest.mark.parametrize(
        ("cache_control", "breakpoint"),
        [
            pytest.param({**_EPHEMERAL, "ttl": "1h"}, {**_EXPLICIT_BREAKPOINT, "ttl": "12h"}, id="1h-asks-for-12h"),
            pytest.param({**_EPHEMERAL, "ttl": "5m"}, _EXPLICIT_BREAKPOINT, id="5m-keeps-the-request-ttl"),
            pytest.param(_EPHEMERAL, _EXPLICIT_BREAKPOINT, id="no-ttl-keeps-the-request-ttl"),
        ],
    )
    @pytest.mark.parametrize(
        ("litellm_params", "extra_params"),
        [
            pytest.param(_OPENAI_API, {}, id="api.openai.com"),
            pytest.param(
                GenericLiteLLMParams(base_url="https://api.openai.com/v1"), {}, id="api.openai.com-as-base_url"
            ),
            pytest.param(GenericLiteLLMParams(), {}, id="default-host"),
            pytest.param(_OTHER_HOST, _EXPLICIT_OPT_IN, id="other-host-opted-in"),
        ],
    )
    def test_marks_reach_gpt_5_6_as_explicit_breakpoints_on_the_same_blocks(
        self,
        litellm_params: GenericLiteLLMParams,
        extra_params: dict[str, object],
        cache_control: dict[str, str],
        breakpoint: dict[str, str],
    ) -> None:
        result = self._transform("gpt-5.6", litellm_params, cache_control, extra_params)

        assert result["input"] == [
            {
                "role": "developer",
                "content": [
                    {"type": "input_text", "text": "Be concise."},
                    {"type": "input_text", "text": "Be helpful.", "prompt_cache_breakpoint": breakpoint},
                ],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "look", "prompt_cache_breakpoint": breakpoint}],
            },
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "looking"}]},
            {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [{"type": "input_text", "text": "found", "prompt_cache_breakpoint": breakpoint}],
            },
            {"type": "function_call", "call_id": "call_2", "name": "lookup", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "call_2",
                "output": [
                    {"type": "input_text", "text": "first"},
                    {"type": "input_text", "text": "last", "prompt_cache_breakpoint": breakpoint},
                ],
            },
        ]
        assert result["tools"] == [_marked_tool(None)]
        assert result.get("prompt_cache_options") == extra_params.get("prompt_cache_options")

    def test_per_part_marks_win_over_the_item_mark_and_keep_their_own_block(self) -> None:
        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model="gpt-5.6",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "a", "cache_control": _EPHEMERAL},
                        {"type": "input_image", "image_url": "https://img.example/x.png", "detail": "auto"},
                        {"type": "input_text", "text": "b"},
                    ],
                    "cache_control": _EPHEMERAL,
                }
            ],
            response_api_optional_request_params={},
            litellm_params=_OPENAI_API,
            headers={},
        )

        assert result["input"] == [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "a", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT},
                    {"type": "input_image", "image_url": "https://img.example/x.png", "detail": "auto"},
                    {"type": "input_text", "text": "b", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT},
                ],
            }
        ]

    @pytest.mark.parametrize(
        ("model", "litellm_params"),
        [
            pytest.param("gpt-4o", _OPENAI_API, id="model-older-than-gpt-5.6"),
            pytest.param("gpt-5.6", _OTHER_HOST, id="other-host-not-opted-in"),
            pytest.param(
                "gpt-5.6", GenericLiteLLMParams(base_url="https://gateway.example/v1"), id="other-host-as-base_url"
            ),
        ],
    )
    def test_marks_are_still_stripped_where_the_deployment_does_not_read_breakpoints(
        self, model: str, litellm_params: GenericLiteLLMParams
    ) -> None:
        marked = self._transform(model, litellm_params, _EPHEMERAL)
        unmarked = self._transform(model, litellm_params, None)

        assert marked == unmarked
        assert "prompt_cache_breakpoint" not in json.dumps(marked)

    def test_non_openai_subclass_still_strips_on_a_gpt_5_6_deployment(self) -> None:
        from litellm.llms.hosted_vllm.responses.transformation import HostedVLLMResponsesAPIConfig

        config = HostedVLLMResponsesAPIConfig()
        marked = self._transform("gpt-5.6", _OPENAI_API, _EPHEMERAL, _EXPLICIT_OPT_IN, config=config)
        unmarked = self._transform("gpt-5.6", _OPENAI_API, None, _EXPLICIT_OPT_IN, config=config)

        assert marked == unmarked
        assert "prompt_cache_breakpoint" not in json.dumps(marked["input"])

    @pytest.mark.parametrize(
        "make_config", [_openai_like_responses_config, _generated_sail_responses_config], ids=["openai_like", "sail"]
    )
    def test_a_config_naming_its_provider_as_a_plain_str_still_strips_on_a_gpt_5_6_deployment(
        self, make_config: Callable[[], OpenAIResponsesAPIConfig]
    ) -> None:
        config = make_config()
        assert type(config.custom_llm_provider) is str

        marked = self._transform("gpt-5.6", _OPENAI_API, _EPHEMERAL, _EXPLICIT_OPT_IN, config=config)
        unmarked = self._transform("gpt-5.6", _OPENAI_API, None, _EXPLICIT_OPT_IN, config=config)

        assert marked == unmarked
        assert "prompt_cache_breakpoint" not in json.dumps(marked["input"])

    def test_a_breakpoint_the_client_wrote_on_the_same_block_wins_over_the_mark_ttl_included(self) -> None:
        kept = {"mode": "explicit", "ttl": "30m"}
        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model="gpt-5.6",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "a",
                            "prompt_cache_breakpoint": kept,
                            "cache_control": _EPHEMERAL,
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "b", "prompt_cache_breakpoint": kept}],
                    "cache_control": _EPHEMERAL,
                },
            ],
            response_api_optional_request_params={},
            litellm_params=_OPENAI_API,
            headers={},
        )

        assert result["input"] == [
            {"role": "user", "content": [{"type": "input_text", "text": "a", "prompt_cache_breakpoint": kept}]},
            {"role": "user", "content": [{"type": "input_text", "text": "b", "prompt_cache_breakpoint": kept}]},
        ]

    def test_marks_on_parts_openai_does_not_cache_are_dropped_and_the_item_mark_skips_them(self) -> None:
        audio = {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model="gpt-5.6",
            input=[
                {"role": "user", "content": [{**audio, "cache_control": _EPHEMERAL}], "cache_control": _EPHEMERAL},
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "a"}, {**audio, "cache_control": _EPHEMERAL}],
                    "cache_control": _EPHEMERAL,
                },
            ],
            response_api_optional_request_params={},
            litellm_params=_OPENAI_API,
            headers={},
        )

        assert result["input"] == [
            {"role": "user", "content": [audio]},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "a", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT},
                    audio,
                ],
            },
        ]

    def test_items_and_content_of_a_shape_openai_will_reject_pass_through_to_the_strip(self) -> None:
        """Validating the body is upstream's job. The swap leaves what it cannot read alone, so the
        caller gets OpenAI's 400 for it instead of a failure inside the proxy."""
        result = OpenAIResponsesAPIConfig().transform_responses_api_request(
            model="gpt-5.6",
            input=[
                "a bare string where an item belongs",
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": {"result": 1},
                    "cache_control": _EPHEMERAL,
                },
                {"role": "user", "content": "look", "cache_control": _EPHEMERAL},
            ],
            response_api_optional_request_params={},
            litellm_params=_OPENAI_API,
            headers={},
        )

        assert result["input"] == [
            "a bare string where an item belongs",
            {"type": "function_call_output", "call_id": "call_1", "output": {"result": 1}},
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "look", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT}],
            },
        ]

    def test_compact_request_swaps_marks_the_same_way(self) -> None:
        _, data = OpenAIResponsesAPIConfig().transform_compact_response_api_request(
            model="gpt-5.6",
            input=[{"role": "user", "content": "look", "cache_control": _EPHEMERAL}],
            response_api_optional_request_params=dict(_EXPLICIT_OPT_IN),
            litellm_params=_OTHER_HOST,
            headers={},
            api_base="https://gateway.example/v1/responses",
        )

        assert data["input"] == [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "look", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT}],
            }
        ]


class TestReasoningFollowsModelSupport:
    """Responses API clients like Codex send `reasoning` on every request, and OpenAI 400s it
    on non-reasoning models like gpt-4o. drop_params must strip it there, the same way the
    chat completions surface already strips reasoning_effort for those models.
    """

    @pytest.mark.parametrize(
        "model, reasoning_survives",
        [
            ("gpt-4o", False),
            ("gpt-4.1", False),
            ("gpt-4o-mini", False),
            ("ft:gpt-4o-2024-08-06:my-org::abc123", False),
            ("chat-latest", True),
            ("gpt-5.6", True),
            ("o3", True),
            ("o3-deep-research", True),
            ("o4-mini-deep-research", True),
            ("codex-mini-latest", True),
            ("ft:o4-mini-2025-04-16:my-org::abc123", True),
            ("computer-use-preview", True),
        ],
    )
    def test_drop_params_strips_reasoning_by_model(self, local_model_cost_map, model, reasoning_survives):
        mapped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "medium", "summary": "auto"}},
            model=model,
            drop_params=True,
        )
        assert ("reasoning" in mapped) is reasoning_survives

    @pytest.mark.parametrize(
        "model, reasoning_survives",
        [
            ("gpt-4o", False),
            ("chat-latest", True),
            ("o3", True),
            ("o3-deep-research", True),
        ],
    )
    def test_a_cost_map_older_than_this_release_never_strips_a_known_reasoning_model(
        self, local_model_cost_map, monkeypatch, model, reasoning_survives
    ):
        lagging = {
            name: {field: value for field, value in entry.items() if field != "supports_reasoning"}
            for name, entry in litellm.model_cost.items()
        }
        monkeypatch.setattr(litellm, "model_cost", lagging)
        mapped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "medium"}},
            model=model,
            drop_params=True,
        )
        assert ("reasoning" in mapped) is reasoning_survives

    def test_without_drop_params_the_error_is_litellms_400(self, local_model_cost_map, monkeypatch):
        monkeypatch.setattr(litellm, "drop_params", False)
        with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
            OpenAIResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"reasoning": {"effort": "medium"}},
                model="gpt-4o",
                drop_params=False,
            )
        assert excinfo.value.status_code == 400
        assert "reasoning.effort" in str(excinfo.value)
        assert "cost map" in str(excinfo.value)

    @pytest.mark.parametrize("drop_params", [True, False])
    @pytest.mark.parametrize(
        "reasoning",
        [{"summary": "auto"}, {"effort": None, "summary": "auto"}, {}],
    )
    def test_reasoning_without_an_effort_passes_through_on_non_reasoning_models(
        self, local_model_cost_map, monkeypatch, drop_params, reasoning
    ):
        monkeypatch.setattr(litellm, "drop_params", drop_params)
        mapped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": dict(reasoning)},
            model="gpt-4o",
            drop_params=drop_params,
        )
        assert mapped["reasoning"] == reasoning

    def test_an_explicit_supports_reasoning_false_beats_the_bundled_floor(self, local_model_cost_map, monkeypatch):
        overridden = {
            name: ({**entry, "supports_reasoning": False} if name == "o3" else entry)
            for name, entry in litellm.model_cost.items()
        }
        monkeypatch.setattr(litellm, "model_cost", overridden)
        mapped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "medium"}},
            model="o3",
            drop_params=True,
        )
        assert "reasoning" not in mapped

    @pytest.mark.parametrize(
        "deployments",
        [
            (("my-custom-reasoning-model", {}),),
            (("my-custom-reasoning-model", {"model_info": {"max_input_tokens": 200000}}),),
            (("first-alias", {}), ("second-alias", {})),
        ],
    )
    def test_a_router_deployment_of_an_unlisted_model_keeps_reasoning(
        self, local_model_cost_map, monkeypatch, deployments
    ):
        monkeypatch.setattr(litellm, "drop_params", False)
        model: Final = "my-custom-reasoning-model"
        litellm.Router(
            model_list=[
                {
                    "model_name": model_name,
                    "litellm_params": {"model": f"openai/{model}", "api_key": "x", "api_base": "http://127.0.0.1:9"},
                    **fields,
                }
                for model_name, fields in deployments
            ]
        )
        mapped = OpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "medium"}},
            model=model,
            drop_params=False,
        )
        assert mapped["reasoning"] == {"effort": "medium"}

    def test_a_router_deployment_of_a_listed_non_reasoning_model_still_refuses_reasoning(
        self, local_model_cost_map, monkeypatch
    ):
        monkeypatch.setattr(litellm, "drop_params", False)
        litellm.Router(
            model_list=[{"model_name": "gpt-4o", "litellm_params": {"model": "openai/gpt-4o", "api_key": "x"}}]
        )
        with pytest.raises(litellm.UnsupportedParamsError):
            OpenAIResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"reasoning": {"effort": "medium"}},
                model="gpt-4o",
                drop_params=False,
            )

    def test_azure_deployments_keep_reasoning_even_on_a_non_reasoning_model_name(self, local_model_cost_map):
        mapped = AzureOpenAIResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "medium"}},
            model="gpt-4o",
            drop_params=True,
        )
        assert mapped["reasoning"] == {"effort": "medium"}


@pytest.mark.asyncio
async def test_openai_responses_litellm_router_no_metadata():
    """
    Test that metadata is not passed through when using the Router for responses API
    """
    mock_response = {
        "id": "resp_123",
        "object": "response",
        "created_at": 1741476542,
        "status": "completed",
        "model": "gpt-5.5",
        "output": [
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Hello world!", "annotations": []}
                ],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30,
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "text": {"format": {"type": "text"}},
        # Adding all required fields
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "max_output_tokens": None,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "truncation": "disabled",
        "user": None,
    }

    class MockResponse:
        def __init__(self, json_data, status_code):
            self._json_data = json_data
            self.status_code = status_code
            self.text = str(json_data)
            self.headers = httpx.Headers({})

        def json(self):  # Changed from async to sync
            return self._json_data

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        # Configure the mock to return our response
        mock_post.return_value = MockResponse(mock_response, 200)

        litellm.turn_on_debug()
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "gpt4o-special-alias",
                    "litellm_params": {
                        "model": "gpt-5.5",
                        "api_key": "fake-key",
                    },
                }
            ]
        )

        # Call the handler with metadata
        await router.aresponses(
            model="gpt4o-special-alias",
            input="Hello, can you tell me a short joke?",
        )

        # Check the request body
        request_body = mock_post.call_args.kwargs["json"]
        print("Request body:", json.dumps(request_body, indent=4))

        # Assert metadata is not in the request
        assert (
            "metadata" not in request_body
        ), "metadata should not be in the request body"
        mock_post.assert_called_once()


@pytest.mark.asyncio
async def test_openai_responses_litellm_router_with_metadata():
    """
    Test that metadata is correctly passed through when explicitly provided to the Router for responses API
    """
    test_metadata = {
        "user_id": "123",
        "conversation_id": "abc",
        "custom_field": "test_value",
    }

    mock_response = {
        "id": "resp_123",
        "object": "response",
        "created_at": 1741476542,
        "status": "completed",
        "model": "gpt-5.5",
        "output": [
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Hello world!", "annotations": []}
                ],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 20,
            "total_tokens": 30,
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "text": {"format": {"type": "text"}},
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": test_metadata,  # Include the test metadata in response
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "max_output_tokens": None,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "truncation": "disabled",
        "user": None,
    }

    class MockResponse:
        def __init__(self, json_data, status_code):
            self._json_data = json_data
            self.status_code = status_code
            self.text = str(json_data)
            self.headers = httpx.Headers({})

        def json(self):
            return self._json_data

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        # Configure the mock to return our response
        mock_post.return_value = MockResponse(mock_response, 200)

        litellm.turn_on_debug()
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "gpt4o-special-alias",
                    "litellm_params": {
                        "model": "gpt-5.5",
                        "api_key": "fake-key",
                    },
                }
            ]
        )

        # Call the handler with metadata
        await router.aresponses(
            model="gpt4o-special-alias",
            input="Hello, can you tell me a short joke?",
            metadata=test_metadata,
        )

        # Check the request body
        request_body = mock_post.call_args.kwargs["json"]
        print("Request body:", json.dumps(request_body, indent=4))

        # Assert metadata matches exactly what was passed
        assert (
            request_body["metadata"] == test_metadata
        ), "metadata in request body should match what was passed"
        mock_post.assert_called_once()


@pytest.mark.asyncio
async def test_openai_responses_litellm_router_with_prompt():
    """Test that prompt object is passed through the Router for responses API"""

    prompt_obj = {
        "id": "pmpt_abc123",
        "version": "2",
        "variables": {"random_variable": "ishaan_from_litellm"},
    }

    mock_response = {
        "id": "resp_123",
        "object": "response",
        "created_at": 1741476542,
        "status": "completed",
        "model": "gpt-5.5",
        "output": [],
        "parallel_tool_calls": True,
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "text": {"format": {"type": "text"}},
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "max_output_tokens": None,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "truncation": "disabled",
        "user": None,
    }

    class MockResponse:
        def __init__(self, json_data, status_code):
            self._json_data = json_data
            self.status_code = status_code
            self.text = str(json_data)
            self.headers = httpx.Headers({})

        def json(self):
            return self._json_data

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(mock_response, 200)

        litellm.turn_on_debug()
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "gpt4o-special-alias",
                    "litellm_params": {
                        "model": "gpt-5.5",
                        "api_key": "fake-key",
                    },
                }
            ]
        )

        await router.aresponses(
            model="gpt4o-special-alias",
            input="Hello",
            prompt=prompt_obj,
        )

        request_body = mock_post.call_args.kwargs["json"]
        assert request_body["prompt"] == prompt_obj
        mock_post.assert_called_once()


def test_bad_request_bad_param_error():
    """Raise a BadRequestError when an invalid parameter value is provided"""
    try:
        litellm.responses(model="gpt-5.5", input="This should fail", temperature=2000)
        pytest.fail("Expected BadRequestError but no exception was raised")
    except litellm.BadRequestError as e:
        print(f"Exception raised: {e}")
        print(f"Exception type: {type(e)}")
        print(f"Exception args: {e.args}")
        print(f"Exception details: {e.__dict__}")
    except Exception as e:
        pytest.fail(f"Unexpected exception raised: {e}")


@pytest.mark.asyncio()
async def test_async_bad_request_bad_param_error():
    """Raise a BadRequestError when an invalid parameter value is provided"""
    try:
        await litellm.aresponses(
            model="gpt-5.5", input="This should fail", temperature=2000
        )
        pytest.fail("Expected BadRequestError but no exception was raised")
    except litellm.BadRequestError as e:
        print(f"Exception raised: {e}")
        print(f"Exception type: {type(e)}")
        print(f"Exception args: {e.args}")
        print(f"Exception details: {e.__dict__}")
    except Exception as e:
        pytest.fail(f"Unexpected exception raised: {e}")


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_openai_o1_pro_response_api(sync_mode):
    """
    Test that LiteLLM correctly handles an incomplete response from OpenAI's o1-pro model
    due to reaching max_output_tokens limit.
    """
    # Mock response from o1-pro
    mock_response = {
        "id": "resp_67dc3dd77b388190822443a85252da5a0e13d8bdc0e28d88",
        "object": "response",
        "created_at": 1742486999,
        "status": "incomplete",
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"},
        "instructions": None,
        "max_output_tokens": 20,
        "model": "o1-pro-2025-03-19",
        "output": [
            {
                "type": "reasoning",
                "id": "rs_67dc3de50f64819097450ed50a33d5f90e13d8bdc0e28d88",
                "summary": [],
            }
        ],
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": {"effort": "medium", "generate_summary": None},
        "store": True,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 73,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 93,
        },
        "user": None,
        "metadata": {},
    }

    class MockResponse:
        def __init__(self, json_data, status_code):
            self._json_data = json_data
            self.status_code = status_code
            self.text = json.dumps(json_data)
            self.headers = httpx.Headers({})

        def json(self):  # Changed from async to sync
            return self._json_data

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        # Configure the mock to return our response
        mock_post.return_value = MockResponse(mock_response, 200)

        litellm.turn_on_debug()
        litellm.set_verbose = True

        # Call o1-pro with max_output_tokens=20
        response = await litellm.aresponses(
            model="openai/o1-pro",
            input="Write a detailed essay about artificial intelligence and its impact on society",
            max_output_tokens=20,
        )

        # Verify the request was made correctly
        mock_post.assert_called_once()
        request_body = mock_post.call_args.kwargs["json"]
        assert request_body["model"] == "o1-pro"
        assert request_body["max_output_tokens"] == 20

        # Validate the response
        print("Response:", json.dumps(response, indent=4, default=str))

        # Check that the response has the expected structure
        assert response["id"] is not None
        assert response["status"] == "incomplete"
        assert response["incomplete_details"].reason == "max_output_tokens"
        assert response["max_output_tokens"] == 20

        # Validate usage information
        assert response["usage"]["input_tokens"] == 73
        assert response["usage"]["output_tokens"] == 20
        assert response["usage"]["total_tokens"] == 93

        # Validate that the response is properly identified as incomplete
        validate_responses_api_response(response, final_chunk=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_openai_o1_pro_response_api_streaming(sync_mode):
    """
    Test that LiteLLM correctly handles an incomplete response from OpenAI's o1-pro model
    due to reaching max_output_tokens limit in both sync and async streaming modes.
    """
    # Mock response from o1-pro
    mock_response = {
        "id": "resp_67dc3dd77b388190822443a85252da5a0e13d8bdc0e28d88",
        "object": "response",
        "created_at": 1742486999,
        "status": "incomplete",
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"},
        "instructions": None,
        "max_output_tokens": 20,
        "model": "o1-pro-2025-03-19",
        "output": [
            {
                "type": "reasoning",
                "id": "rs_67dc3de50f64819097450ed50a33d5f90e13d8bdc0e28d88",
                "summary": [],
            }
        ],
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": {"effort": "medium", "generate_summary": None},
        "store": True,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 73,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 93,
        },
        "user": None,
        "metadata": {},
    }

    class MockResponse:
        def __init__(self, json_data, status_code):
            self._json_data = json_data
            self.status_code = status_code
            self.text = json.dumps(json_data)
            self.headers = httpx.Headers({})

        def json(self):
            return self._json_data

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        # Configure the mock to return our response
        mock_post.return_value = MockResponse(mock_response, 200)

        litellm.turn_on_debug()
        litellm.set_verbose = True

        # Verify the request was made correctly
        if sync_mode:
            # For sync mode, we need to patch the sync HTTP handler
            with patch(
                "litellm.llms.custom_httpx.http_handler.HTTPHandler.post",
                return_value=MockResponse(mock_response, 200),
            ) as mock_sync_post:
                response = litellm.responses(
                    model="openai/o1-pro",
                    input="Write a detailed essay about artificial intelligence and its impact on society",
                    max_output_tokens=20,
                    stream=True,
                )

                # Process the sync stream
                event_count = 0
                for event in response:
                    print(
                        f"Sync litellm response #{event_count}:",
                        json.dumps(event, indent=4, default=str),
                    )
                    event_count += 1

                # Verify the sync request was made correctly
                mock_sync_post.assert_called_once()
                request_body = mock_sync_post.call_args.kwargs["json"]
                assert request_body["model"] == "o1-pro"
                assert request_body["max_output_tokens"] == 20
                assert "stream" not in request_body
        else:
            # For async mode
            response = await litellm.aresponses(
                model="openai/o1-pro",
                input="Write a detailed essay about artificial intelligence and its impact on society",
                max_output_tokens=20,
                stream=True,
            )

            # Process the async stream
            event_count = 0
            async for event in response:
                print(
                    f"Async litellm response #{event_count}:",
                    json.dumps(event, indent=4, default=str),
                )
                event_count += 1

            # Verify the async request was made correctly
            mock_post.assert_called_once()
            request_body = mock_post.call_args.kwargs["json"]
            assert request_body["model"] == "o1-pro"
            assert request_body["max_output_tokens"] == 20
            assert "stream" not in request_body


def test_basic_computer_use_preview_tool_call():
    """
    Test that LiteLLM correctly handles a computer_use_preview tool call where the environment is set to "linux"

    linux is an unsupported environment for the computer_use_preview tool, but litellm users should still be able to pass it to openai
    """
    # Mock response from OpenAI

    mock_response = {
        "id": "resp_67dc3dd77b388190822443a85252da5a0e13d8bdc0e28d88",
        "object": "response",
        "created_at": 1742486999,
        "status": "incomplete",
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"},
        "instructions": None,
        "max_output_tokens": 20,
        "model": "o1-pro-2025-03-19",
        "output": [
            {
                "type": "reasoning",
                "id": "rs_67dc3de50f64819097450ed50a33d5f90e13d8bdc0e28d88",
                "summary": [],
            }
        ],
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": {"effort": "medium", "generate_summary": None},
        "store": True,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 73,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 93,
        },
        "user": None,
        "metadata": {},
    }

    class MockResponse:
        def __init__(self, json_data, status_code):
            self._json_data = json_data
            self.status_code = status_code
            self.text = json.dumps(json_data)
            self.headers = httpx.Headers({})

        def json(self):
            return self._json_data

    with patch(
        "litellm.llms.custom_httpx.http_handler.HTTPHandler.post",
        return_value=MockResponse(mock_response, 200),
    ) as mock_post:
        litellm.turn_on_debug()
        litellm.set_verbose = True

        # Call the responses API with computer_use_preview tool
        response = litellm.responses(
            model="openai/computer-use-preview",
            tools=[
                {
                    "type": "computer_use_preview",
                    "display_width": 1024,
                    "display_height": 768,
                    "environment": "linux",  # other possible values: "mac", "windows", "ubuntu"
                }
            ],
            input="Check the latest OpenAI news on bing.com.",
            reasoning={"summary": "concise"},
            truncation="auto",
        )

        # Verify the request was made correctly
        mock_post.assert_called_once()
        request_body = mock_post.call_args.kwargs["json"]

        # Validate the request structure
        assert request_body["model"] == "computer-use-preview"
        assert len(request_body["tools"]) == 1
        assert request_body["tools"][0]["type"] == "computer_use_preview"
        assert request_body["tools"][0]["display_width"] == 1024
        assert request_body["tools"][0]["display_height"] == 768
        assert request_body["tools"][0]["environment"] == "linux"

        # Check that reasoning was passed correctly
        assert request_body["reasoning"]["summary"] == "concise"
        assert request_body["truncation"] == "auto"

        # Validate the input format
        assert isinstance(request_body["input"], str)
        assert request_body["input"] == "Check the latest OpenAI news on bing.com."


@pytest.mark.asyncio
async def test_store_field_transformation():
    """Test store field transformation with mocked API responses"""
    config = OpenAIResponsesAPIConfig()

    # Initialize logging object with required parameters
    logging_obj = LiteLLMLoggingObj(
        model="gpt-5.5",
        messages=[],
        stream=False,
        call_type="aresponses",
        start_time=time.time(),
        litellm_call_id="test-call-id",
        function_id="test-function-id",
    )

    # Base response data with all required fields
    base_response = {
        "id": "test_id",
        "created_at": 1751443898,
        "model": "gpt-5.5",
        "object": "response",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Hello", "annotations": []}
                ],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "error": None,
        "incomplete_details": None,
        "instructions": "test instructions",
        "metadata": {},
        "temperature": 0.7,
        "top_p": 1.0,
        "max_output_tokens": 100,
        "previous_response_id": None,
        "reasoning": None,
        "status": "completed",
        "text": None,
        "truncation": "auto",
        "usage": {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
        "user": "test_user",
    }

    # Test case 1: API returns store=True
    mock_response_store_true = httpx.Response(
        status_code=200, content=json.dumps({**base_response, "store": True}).encode()
    )

    # Test case 2: API returns store=False
    mock_response_store_false = httpx.Response(
        status_code=200, content=json.dumps({**base_response, "store": False}).encode()
    )

    # Test case 3: API returns store=null
    mock_response_store_null = httpx.Response(
        status_code=200, content=json.dumps({**base_response, "store": None}).encode()
    )

    # Test case 4: API omits store field
    mock_response_no_store = httpx.Response(
        status_code=200, content=json.dumps(base_response).encode()
    )

    # Test when store=True in request
    logging_obj.optional_params = {"store": True}
    response = config.transform_response_api_response(
        model="gpt-5.5", raw_response=mock_response_store_true, logging_obj=logging_obj
    )
    assert (
        response.store is True
    ), "store should be True when specified in request and API returns True"

    # Test when store=False in request
    logging_obj.optional_params = {"store": False}
    response = config.transform_response_api_response(
        model="gpt-5.5", raw_response=mock_response_store_false, logging_obj=logging_obj
    )
    assert (
        response.store is False
    ), "store should be False when specified in request and API returns False"

    # Test when store not in request but API returns null
    response = config.transform_response_api_response(
        model="gpt-5.5", raw_response=mock_response_store_null, logging_obj=logging_obj
    )
    assert (
        response.store is None
    ), "store should be None when not specified in request and API returns null"

    # Test when store not in request and API omits store field
    response = config.transform_response_api_response(
        model="gpt-5.5", raw_response=mock_response_no_store, logging_obj=logging_obj
    )
    assert (
        response.store is None
    ), "store should be None when not specified in request and API omits store"

    # Verify created_at is always converted to integer
    assert isinstance(
        response.created_at, int
    ), "created_at should always be converted to integer"
    assert (
        response.created_at == 1751443898
    ), "created_at should maintain the same value after conversion"


@pytest.mark.asyncio
async def test_aresponses_service_tier_and_safety_identifier():
    """
    Test that service_tier and safety_identifier parameters are correctly sent in the request body
    when using litellm.aresponses.
    """
    mock_response = {
        "id": "resp_01234567890abcdef",
        "object": "response",
        "created_at": 1753060947,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": "gpt-4o-2024-05-13",
        "output": [
            {
                "type": "text",
                "id": "out_01234567890abcdef",
                "text": "This is a test response with service tier and safety identifier.",
            }
        ],
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": None,
        "store": True,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 15,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 25,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 40,
        },
        "user": None,
        "metadata": {},
    }

    class MockResponse:
        def __init__(self, json_data, status_code):
            self._json_data = json_data
            self.status_code = status_code
            self.text = json.dumps(json_data)
            self.headers = httpx.Headers({})

        def json(self):
            return self._json_data

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        # Configure the mock to return our response
        mock_post.return_value = MockResponse(mock_response, 200)

        litellm.turn_on_debug()
        litellm.set_verbose = True

        # Call aresponses with service_tier and safety_identifier
        response = await litellm.aresponses(
            model="openai/gpt-5.5",
            input="Test with service tier and safety identifier",
            service_tier="flex",
            safety_identifier="123",
        )

        # Verify the request was made correctly
        mock_post.assert_called_once()
        request_body = mock_post.call_args.kwargs["json"]
        print("request_body=", json.dumps(request_body, indent=4, default=str))

        # Validate that both parameters are present in the request body
        assert (
            request_body["service_tier"] == "flex"
        ), "service_tier should be 'flex' in request body"
        assert (
            request_body["safety_identifier"] == "123"
        ), "safety_identifier should be '123' in request body"
        assert request_body["model"] == "gpt-5.5"
        assert request_body["input"] == "Test with service tier and safety identifier"

        # Validate the response
        print("Response:", json.dumps(response, indent=4, default=str))


@pytest.mark.asyncio
async def test_openai_gpt5_reasoning_effort_parameter():
    """Test that reasoning_effort parameter is properly sent in the HTTP request for GPT-5 models."""

    # Mock response for GPT-5 responses API (correct format)
    mock_response = {
        "id": "resp_01ABC123",
        "object": "response",
        "created_at": 1729621667,
        "status": "completed",
        "model": "gpt-5-mini",
        "output": [
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "The capital of France is Paris.",
                        "annotations": [],
                    }
                ],
            }
        ],
        "parallel_tool_calls": True,
        "usage": {
            "input_tokens": 15,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 8,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 23,
        },
        "text": {"format": {"type": "text"}},
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "temperature": 1.0,
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "max_output_tokens": None,
        "previous_response_id": None,
        "reasoning": {"effort": "low", "summary": None},
        "truncation": "disabled",
        "user": None,
    }

    class MockResponse:
        def __init__(self, json_data, status_code):
            self._json_data = json_data
            self.status_code = status_code
            self.text = json.dumps(json_data)
            self.headers = httpx.Headers({})

        def json(self):
            return self._json_data

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        # Configure the mock to return our response
        mock_post.return_value = MockResponse(mock_response, 200)

        litellm.turn_on_debug()
        litellm.set_verbose = True

        # Call aresponses with reasoning_effort parameter
        response = await litellm.aresponses(
            model="openai/gpt-5-mini",
            input="What is the capital of France?",
            reasoning={"effort": "minimal"},
        )

        # Verify the request was made correctly
        mock_post.assert_called_once()
        request_body = mock_post.call_args.kwargs["json"]
        print("request_body=", json.dumps(request_body, indent=4, default=str))
        print("reasoning=", request_body["reasoning"])
        # Validate that reasoning_effort is present in the request body
        assert (
            "reasoning" in request_body
        ), "reasoning should be present in request body"
        assert (
            request_body["reasoning"]["effort"] == "minimal"
        ), "reasoning_effort should be 'minimal' in request body"
        assert request_body["model"] == "gpt-5-mini"
        assert request_body["input"] == "What is the capital of France?"

        # Validate the response
        print("Response:", json.dumps(response, indent=4, default=str))


class MockResponse:
    def __init__(self, json_data, status_code):
        self._json_data = json_data
        self.status_code = status_code
        self.text = str(json_data)
        self.headers = httpx.Headers({})

    def json(self):
        return self._json_data


@pytest.fixture
def extra_body_mock_response_data():
    return {
        "id": "resp_test123",
        "object": "response",
        "created_at": 1234567890,
        "status": "completed",
        "model": "gpt-5.5",
        "output": [
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello!", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        "parallel_tool_calls": True,
        "text": {"format": {"type": "text"}},
        "error": None,
        "metadata": {},
        "temperature": 1.0,
        "reasoning": {"effort": None, "summary": None},
    }


@pytest.mark.asyncio
async def test_aresponses_extra_body_params_passed(extra_body_mock_response_data):
    """Test that extra_body parameters are passed in async mode."""
    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(extra_body_mock_response_data, 200)

        response = await litellm.aresponses(
            model="gpt-5.5",
            input="Test input",
            max_output_tokens=20,
            extra_body={
                "custom_param_1": "value1",
                "custom_param_2": {"nested": "value2"},
                "experimental_feature": True,
            },
        )

        assert response is not None
        assert response.id is not None

        request_body = mock_post.call_args.kwargs["json"]

        assert "custom_param_1" in request_body
        assert request_body["custom_param_1"] == "value1"
        assert "custom_param_2" in request_body
        assert request_body["custom_param_2"]["nested"] == "value2"
        assert "experimental_feature" in request_body
        assert request_body["experimental_feature"] is True
        assert request_body["model"] == "gpt-5.5"
        assert request_body["input"] == "Test input"


def test_responses_extra_body_params_passed_sync(extra_body_mock_response_data):
    """Test that extra_body parameters are passed in sync mode."""
    with patch(
        "litellm.llms.custom_httpx.http_handler.HTTPHandler.post",
        return_value=MockResponse(extra_body_mock_response_data, 200),
    ) as mock_post:
        response = litellm.responses(
            model="gpt-5.5",
            input="Sync test",
            max_output_tokens=20,
            extra_body={
                "sync_custom_param": "sync_value",
                "another_param": 42,
            },
        )

        assert response is not None
        assert response.id is not None

        request_body = mock_post.call_args.kwargs["json"]

        assert "sync_custom_param" in request_body
        assert request_body["sync_custom_param"] == "sync_value"
        assert "another_param" in request_body
        assert request_body["another_param"] == 42
        assert request_body["model"] == "gpt-5.5"


@pytest.mark.asyncio
async def test_extra_body_merges_with_request_data(extra_body_mock_response_data):
    """Test that extra_body is merged into the request data."""
    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new_callable=AsyncMock,
    ) as mock_post:
        mock_post.return_value = MockResponse(extra_body_mock_response_data, 200)

        await litellm.aresponses(
            model="gpt-5.5",
            input="Test",
            temperature=1,
            max_output_tokens=20,
            extra_body={
                "custom_field": "custom_value",
            },
        )

        request_body = mock_post.call_args.kwargs["json"]

        assert "temperature" in request_body
        assert "custom_field" in request_body
        assert request_body["custom_field"] == "custom_value"


_MALFORMED_MARKERS: Final = ("yes", 1, {"mode": "bogus"}, {"mode": "bogus", "ttl": "30m"})
_MALFORMED_MARKER_IDS: Final = ("string", "int", "bogus-mode", "bogus-mode-with-ttl")
_UNSUPPORTED_TTL_MARKER: Final = {"mode": "explicit", "ttl": "1h"}
_VALID_MARKERS: Final = ({"mode": "explicit"}, {"mode": "explicit", "ttl": "30m"})
_VALID_MARKER_IDS: Final = ("explicit", "explicit-30m")
_PARTS: Final[Mapping[str, Mapping[str, object]]] = {
    "input_text": {"type": "input_text", "text": "Say ok"},
    "input_image": {"type": "input_image", "image_url": "https://example.com/a.png"},
    "input_file": {"type": "input_file", "file_id": "file-abc"},
}
_CONFIGS: Final = (OpenAIResponsesAPIConfig(), AzureOpenAIResponsesAPIConfig())
_CONFIG_IDS: Final = ("openai", "azure")


def _marked_message(part_type: str, marker: object) -> list[dict[str, object]]:
    return [{"type": "message", "role": "user", "content": [{**_PARTS[part_type], "prompt_cache_breakpoint": marker}]}]


def _transformed_input(
    config: BaseResponsesAPIConfig, input: str | list[dict[str, object]], litellm_params: GenericLiteLLMParams
) -> object:
    request: Final = config.transform_responses_api_request(
        model="gpt-6.1-sol",
        input=cast("ResponseInputParam", input),  # cast-ok: plain dicts shaped like the SDK's input items
        response_api_optional_request_params={},
        litellm_params=litellm_params,
        headers={},
    )
    return request["input"]


def _single_part(transformed_input: object) -> Mapping[str, object]:
    (item,) = cast(list[Mapping[str, object]], transformed_input)
    (part,) = cast(list[Mapping[str, object]], item["content"])
    return part


@pytest.mark.parametrize("config", _CONFIGS, ids=_CONFIG_IDS)
@pytest.mark.parametrize("part_type", tuple(_PARTS))
@pytest.mark.parametrize("marker", _MALFORMED_MARKERS, ids=_MALFORMED_MARKER_IDS)
def test_malformed_prompt_cache_breakpoint_is_dropped_under_deployment_drop_params(
    monkeypatch: pytest.MonkeyPatch, config: BaseResponsesAPIConfig, part_type: str, marker: object
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    transformed: Final = _transformed_input(
        config, _marked_message(part_type, marker), GenericLiteLLMParams(drop_params=True)
    )
    assert _single_part(transformed) == _PARTS[part_type]


@pytest.mark.parametrize("marker", _MALFORMED_MARKERS, ids=_MALFORMED_MARKER_IDS)
def test_malformed_prompt_cache_breakpoint_is_dropped_under_global_drop_params(
    monkeypatch: pytest.MonkeyPatch, marker: object
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    transformed: Final = _transformed_input(_CONFIGS[0], _marked_message("input_text", marker), GenericLiteLLMParams())
    assert _single_part(transformed) == _PARTS["input_text"]


@pytest.mark.parametrize("drop_params", (False, None), ids=("false", "null"))
@pytest.mark.parametrize("marker", _MALFORMED_MARKERS, ids=_MALFORMED_MARKER_IDS)
def test_malformed_prompt_cache_breakpoint_is_forwarded_verbatim_without_drop_params(
    monkeypatch: pytest.MonkeyPatch, marker: object, drop_params: bool | None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    input: Final = _marked_message("input_text", marker)
    assert _transformed_input(_CONFIGS[0], input, GenericLiteLLMParams(drop_params=drop_params)) == input


@pytest.mark.parametrize("marker", _MALFORMED_MARKERS, ids=_MALFORMED_MARKER_IDS)
def test_a_non_flag_deployment_drop_params_keeps_the_marker_like_the_param_mapper_does(
    monkeypatch: pytest.MonkeyPatch, marker: object
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    input: Final = _marked_message("input_text", marker)
    assert _transformed_input(_CONFIGS[0], input, GenericLiteLLMParams(drop_params="maybe")) == input


@pytest.mark.parametrize("drop_params", (True, False), ids=("drop", "keep"))
@pytest.mark.parametrize("marker", _VALID_MARKERS, ids=_VALID_MARKER_IDS)
def test_valid_prompt_cache_breakpoint_reaches_the_wire_under_both_settings(
    monkeypatch: pytest.MonkeyPatch, marker: Mapping[str, str], drop_params: bool
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    input: Final = _marked_message("input_text", marker)
    assert _transformed_input(_CONFIGS[0], input, GenericLiteLLMParams(drop_params=drop_params)) == input


@pytest.mark.parametrize("config", _CONFIGS, ids=_CONFIG_IDS)
@pytest.mark.parametrize("part_type", tuple(_PARTS))
def test_an_unsupported_ttl_is_dropped_and_the_explicit_mode_kept_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, config: BaseResponsesAPIConfig, part_type: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    input: Final = _marked_message(part_type, _UNSUPPORTED_TTL_MARKER)
    trimmed: Final = _transformed_input(config, input, GenericLiteLLMParams(drop_params=True))
    assert _single_part(trimmed) == {**_PARTS[part_type], "prompt_cache_breakpoint": {"mode": "explicit"}}
    assert _transformed_input(config, input, GenericLiteLLMParams(drop_params=False)) == input


@pytest.mark.parametrize(
    "config, marker, wire_marker",
    [
        (OpenAIResponsesAPIConfig(), {"mode": "explicit", "ttl": "12h"}, {"mode": "explicit", "ttl": "12h"}),
        (AzureOpenAIResponsesAPIConfig(), {"mode": "explicit", "ttl": "30m"}, {"mode": "explicit", "ttl": "30m"}),
        (AzureOpenAIResponsesAPIConfig(), {"mode": "explicit", "ttl": "12h"}, {"mode": "explicit"}),
        (AzureAIResponsesAPIConfig(), {"mode": "explicit", "ttl": "12h"}, {"mode": "explicit"}),
    ],
    ids=("openai-keeps-12h", "azure-keeps-30m", "azure-drops-12h", "azure-ai-drops-12h"),
)
def test_drop_params_keeps_only_a_ttl_the_target_responses_api_accepts(
    monkeypatch: pytest.MonkeyPatch,
    config: BaseResponsesAPIConfig,
    marker: Mapping[str, str],
    wire_marker: Mapping[str, str],
) -> None:
    """Azure OpenAI Responses answered 400 for a 12h breakpoint ttl and 200 for 30m on 2026-10-29, and Azure AI
    Foundry Responses did the same on 2026-10-30."""
    monkeypatch.setattr(litellm, "drop_params", False)
    input: Final = _marked_message("input_text", marker)
    trimmed: Final = _transformed_input(config, input, GenericLiteLLMParams(drop_params=True))
    assert _single_part(trimmed) == {**_PARTS["input_text"], "prompt_cache_breakpoint": wire_marker}
    assert _transformed_input(config, input, GenericLiteLLMParams(drop_params=False)) == input


@pytest.mark.parametrize(
    "config, breakpoint",
    [
        (OpenAIResponsesAPIConfig(), {"mode": "explicit", "ttl": "12h"}),
        (AzureAIResponsesAPIConfig(), {"mode": "explicit"}),
    ],
    ids=("openai-asks-for-12h", "azure-ai-takes-no-12h"),
)
def test_a_1h_cache_control_asks_for_12h_only_where_the_responses_api_takes_it(
    monkeypatch: pytest.MonkeyPatch, config: BaseResponsesAPIConfig, breakpoint: Mapping[str, str]
) -> None:
    """Azure AI Foundry Responses answered 400 for a 12h breakpoint ttl on 2026-10-30."""
    monkeypatch.setattr(litellm, "drop_params", False)
    one_hour_mark: Final = [
        {
            "type": "message",
            "role": "user",
            "content": [{**_PARTS["input_text"], "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        }
    ]
    transformed: Final = _transformed_input(config, one_hour_mark, GenericLiteLLMParams())
    assert _single_part(transformed) == {**_PARTS["input_text"], "prompt_cache_breakpoint": breakpoint}


@pytest.mark.parametrize(
    "config, litellm_params",
    [
        (XAIResponsesAPIConfig(), GenericLiteLLMParams(drop_params=True)),
        (HostedVLLMResponsesAPIConfig(), GenericLiteLLMParams(drop_params=True, api_base="http://localhost:8000/v1")),
        (OpenAIResponsesAPIConfig(), GenericLiteLLMParams(drop_params=True, api_base="http://localhost:8000/v1")),
    ],
    ids=("xai", "hosted-vllm", "openai-compatible-host"),
)
def test_a_responses_api_not_known_to_take_breakpoints_gets_a_marker_whole_or_not_at_all(
    monkeypatch: pytest.MonkeyPatch, config: BaseResponsesAPIConfig, litellm_params: GenericLiteLLMParams
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    unsupported_ttl: Final = _marked_message("input_text", _UNSUPPORTED_TTL_MARKER)
    assert _single_part(_transformed_input(config, unsupported_ttl, litellm_params)) == _PARTS["input_text"]
    openai_ttl: Final = _marked_message("input_text", {"mode": "explicit", "ttl": "12h"})
    assert _transformed_input(config, openai_ttl, litellm_params) == openai_ttl


def test_a_custom_host_opted_in_with_prompt_cache_options_keeps_the_mode_of_a_marker_with_an_unsupported_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    request: Final = OpenAIResponsesAPIConfig().transform_responses_api_request(
        model="gpt-6.1-sol",
        input=cast("ResponseInputParam", _marked_message("input_text", _UNSUPPORTED_TTL_MARKER)),
        response_api_optional_request_params={"prompt_cache_options": {"mode": "explicit"}},
        litellm_params=GenericLiteLLMParams(drop_params=True, api_base="https://gateway.example/v1"),
        headers={},
    )
    assert _single_part(request["input"]) == {**_PARTS["input_text"], "prompt_cache_breakpoint": {"mode": "explicit"}}


def test_prompt_cache_breakpoint_unknown_key_is_trimmed_under_drop_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    input: Final = _marked_message("input_text", {"mode": "explicit", "note": "kept"})
    dropped: Final = _transformed_input(_CONFIGS[0], input, GenericLiteLLMParams(drop_params=True))
    assert _single_part(dropped)["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert _transformed_input(_CONFIGS[0], input, GenericLiteLLMParams(drop_params=False)) == input


def test_malformed_prompt_cache_breakpoint_on_a_tool_output_part_is_dropped_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    marked_output: Final = [{"type": "input_text", "text": "42", "prompt_cache_breakpoint": "yes"}]
    input: Final[list[dict[str, object]]] = [{"type": "function_call_output", "call_id": "call_1", "output": marked_output}]
    (item,) = cast(
        list[Mapping[str, object]], _transformed_input(_CONFIGS[0], input, GenericLiteLLMParams(drop_params=True))
    )
    assert item["output"] == [{"type": "input_text", "text": "42"}]


@pytest.mark.parametrize("input", ("hi", [{"type": "message", "role": "user", "content": "hi"}]), ids=("string", "unmarked"))
def test_input_without_a_marker_is_untouched_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, input: str | list[dict[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    assert _transformed_input(_CONFIGS[0], input, GenericLiteLLMParams(drop_params=True)) == input


def _transformed_input_for(
    model: str,
    input: list[dict[str, object]],
    litellm_params: GenericLiteLLMParams,
    config: BaseResponsesAPIConfig = _CONFIGS[0],
) -> object:
    request: Final = config.transform_responses_api_request(
        model=model,
        input=cast("ResponseInputParam", input),  # cast-ok: plain dicts shaped like the SDK's input items
        response_api_optional_request_params={},
        litellm_params=litellm_params,
        headers={},
    )
    return request["input"]


@pytest.mark.parametrize(
    "marker", (*_VALID_MARKERS, *_MALFORMED_MARKERS), ids=(*_VALID_MARKER_IDS, *_MALFORMED_MARKER_IDS)
)
def test_every_prompt_cache_breakpoint_is_dropped_under_drop_params_for_a_model_without_breakpoints(
    monkeypatch: pytest.MonkeyPatch, marker: object
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    input: Final = _marked_message("input_text", marker)
    dropped: Final = _transformed_input_for("gpt-5.4-mini", input, GenericLiteLLMParams(drop_params=True))
    assert _single_part(dropped) == _PARTS["input_text"]
    assert _transformed_input_for("gpt-5.4-mini", input, GenericLiteLLMParams(drop_params=False)) == input


@pytest.mark.parametrize(
    "model",
    ("o4-mini", "ft:gpt-4o-mini-2024-07-18:my-org::abc123", "ft:o4-mini-2025-04-16:my-org::abc123"),
    ids=("o-series", "fine-tune-of-older-gpt", "fine-tune-of-o-series"),
)
def test_a_valid_marker_is_dropped_under_drop_params_on_a_model_known_to_lack_breakpoints(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    input: Final = _marked_message("input_text", {"mode": "explicit"})
    dropped: Final = _transformed_input_for(model, input, GenericLiteLLMParams(drop_params=True))
    assert _single_part(dropped) == _PARTS["input_text"]


@pytest.mark.parametrize("config", _CONFIGS, ids=_CONFIG_IDS)
def test_a_cost_map_entry_registered_under_the_deployment_name_keeps_a_valid_marker_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, config: BaseResponsesAPIConfig
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    registered: Final = {"id": "litellm-qa-sol-alias", "supports_vision": True, "input_cost_per_token": 1e-6}
    monkeypatch.setitem(litellm.model_cost, "litellm-qa-sol-alias", registered)
    valid: Final = _marked_message("input_text", {"mode": "explicit"})
    assert _transformed_input_for("litellm-qa-sol-alias", valid, GenericLiteLLMParams(drop_params=True), config) == valid


@pytest.mark.parametrize("config", _CONFIGS, ids=_CONFIG_IDS)
def test_a_valid_marker_survives_drop_params_on_a_deployment_name_with_unknown_breakpoint_support(
    monkeypatch: pytest.MonkeyPatch, config: BaseResponsesAPIConfig
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    litellm_params: Final = GenericLiteLLMParams(drop_params=True)
    valid: Final = _marked_message("input_text", {"mode": "explicit"})
    malformed: Final = _marked_message("input_text", {"mode": "bogus"})
    assert _transformed_input_for("litellm-qa-sol-alias", valid, litellm_params, config) == valid
    dropped: Final = _transformed_input_for("litellm-qa-sol-alias", malformed, litellm_params, config)
    assert _single_part(dropped) == _PARTS["input_text"]


@pytest.mark.parametrize("ttl", ("30m", "12h"))
@pytest.mark.parametrize(
    "config",
    (OpenAIResponsesAPIConfig(), AzureOpenAIResponsesAPIConfig(), AzureAIResponsesAPIConfig()),
    ids=("openai", "azure", "azure_ai"),
)
def test_a_deployment_with_unknown_breakpoint_support_gets_a_marker_whole_or_not_at_all(
    monkeypatch: pytest.MonkeyPatch, config: BaseResponsesAPIConfig, ttl: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    litellm_params: Final = GenericLiteLLMParams(drop_params=True)
    supported_ttl: Final = _marked_message("input_text", {"mode": "explicit", "ttl": ttl})
    unsupported_ttl: Final = _marked_message("input_text", _UNSUPPORTED_TTL_MARKER)
    assert _transformed_input_for("litellm-qa-sol-alias", supported_ttl, litellm_params, config) == supported_ttl
    dropped: Final = _transformed_input_for("litellm-qa-sol-alias", unsupported_ttl, litellm_params, config)
    assert _single_part(dropped) == _PARTS["input_text"]


@pytest.mark.parametrize(
    "config", (AzureOpenAIResponsesAPIConfig(), AzureAIResponsesAPIConfig()), ids=("azure", "azure_ai")
)
def test_an_azure_deployment_declaring_a_breakpoint_reader_keeps_the_mode_of_a_marker_with_an_unsupported_ttl(
    monkeypatch: pytest.MonkeyPatch, config: BaseResponsesAPIConfig
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    litellm_params: Final = GenericLiteLLMParams(drop_params=True, base_model="gpt-6.1-sol")
    unsupported_ttl: Final = _marked_message("input_text", _UNSUPPORTED_TTL_MARKER)
    trimmed: Final = _transformed_input_for("litellm-qa-sol-alias", unsupported_ttl, litellm_params, config)
    assert _single_part(trimmed) == {**_PARTS["input_text"], "prompt_cache_breakpoint": {"mode": "explicit"}}


def _declaring_base_model(where: str, base_model: str) -> GenericLiteLLMParams:
    if where == "litellm_params":
        return GenericLiteLLMParams(drop_params=True, base_model=base_model)
    return GenericLiteLLMParams(drop_params=True, model_info={"base_model": base_model})


@pytest.mark.parametrize("where", ("litellm_params", "model_info"))
def test_a_declared_base_model_decides_whether_a_valid_marker_survives_drop_params(
    monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    input: Final = _marked_message("input_text", {"mode": "explicit"})
    kept: Final = _transformed_input_for("gpt-5.4-mini-prod", input, _declaring_base_model(where, "gpt-6.1-sol"))
    assert kept == input
    dropped: Final = _transformed_input_for("prod-deployment", input, _declaring_base_model(where, "gpt-5.4-mini"))
    assert _single_part(dropped) == _PARTS["input_text"]


def test_a_deployment_that_marks_cache_control_keeps_the_callers_own_marker_whatever_its_base_model_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    cached: Final = {"type": "input_text", "text": "a", "cache_control": {"type": "ephemeral"}}
    marked: Final = {"type": "input_text", "text": "b", "prompt_cache_breakpoint": {"mode": "explicit"}}
    input: Final = [{"type": "message", "role": "user", "content": [cached, marked]}]
    transformed: Final = _transformed_input_for("gpt-6.1-sol", input, _declaring_base_model("model_info", "gpt-5.5"))
    (item,) = cast(list[Mapping[str, object]], transformed)
    parts: Final = cast(list[Mapping[str, object]], item["content"])
    assert [part.get("prompt_cache_breakpoint") for part in parts] == [{"mode": "explicit"}, {"mode": "explicit"}]


def test_a_model_that_takes_markers_sends_kept_parts_byte_for_byte_and_drops_only_the_rejected_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    kept: Final = [
        {"type": "input_text", "text": "a", "prompt_cache_breakpoint": None},
        {"prompt_cache_breakpoint": {"mode": "explicit"}, "type": "input_text", "text": "b"},
    ]
    rejected: Final = {"type": "input_text", "text": "c"}
    bogus_mode: Final = {"prompt_cache_breakpoint": {"mode": "bogus"}}
    input: Final = [
        {"type": "message", "role": "user", "content": kept},
        {"type": "message", "role": "user", "content": [{**bogus_mode, **rejected}]},
    ]
    transformed: Final = _transformed_input_for("gpt-6.1-sol", input, GenericLiteLLMParams(drop_params=True))
    assert json.dumps(transformed) == json.dumps(
        [{"type": "message", "role": "user", "content": kept}, {"type": "message", "role": "user", "content": [rejected]}]
    )


@pytest.mark.parametrize("content", ("Say ok", [{"type": "input_text", "text": "Say ok"}]), ids=("string", "parts"))
@pytest.mark.parametrize("marker", (_VALID_MARKERS[0], "yes"), ids=("explicit", "string"))
def test_a_prompt_cache_breakpoint_on_the_message_item_is_dropped_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, content: object, marker: object
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    unmarked: Final[dict[str, object]] = {"type": "message", "role": "user", "content": content}
    input: Final = [{**unmarked, "prompt_cache_breakpoint": marker}]
    assert _transformed_input(_CONFIGS[0], input, GenericLiteLLMParams(drop_params=True)) == [unmarked]
    assert _transformed_input(_CONFIGS[0], input, GenericLiteLLMParams(drop_params=False)) == input


def test_cache_control_still_marks_a_part_whose_own_marker_is_malformed_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    part: Final = {"type": "input_text", "text": "Say ok", "cache_control": {"type": "ephemeral"}}
    input: Final = [{"type": "message", "role": "user", "content": [{**part, "prompt_cache_breakpoint": "yes"}]}]
    transformed: Final = _transformed_input(_CONFIGS[0], input, GenericLiteLLMParams(drop_params=True))
    assert _single_part(transformed) == {
        "type": "input_text",
        "text": "Say ok",
        "prompt_cache_breakpoint": {"mode": "explicit"},
    }


def _hinted_caller_input(marker: object) -> list[dict[str, object]]:
    hint: Final = {"type": "ephemeral"}
    marked: Final = {} if marker is None else {"prompt_cache_breakpoint": marker}
    return [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Say ok", "cache_control": hint, **marked},
                {"type": "input_text", "text": "Thanks", "cache_control": hint},
            ],
            "cache_control": hint,
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok", "cache_control": hint, **marked}],
        },
    ]


def _caller_input_after_transform(model: str, marker: object) -> str:
    input: Final = _hinted_caller_input(marker)
    _CONFIGS[0].transform_responses_api_request(
        model=model,
        input=cast("ResponseInputParam", input),  # cast-ok: plain dicts shaped like the SDK's input items
        response_api_optional_request_params={},
        litellm_params=GenericLiteLLMParams(drop_params=True),
        headers={},
    )
    return json.dumps(input)


@pytest.mark.parametrize("model", ("gpt-4.1", "gpt-6.1-sol"))
@pytest.mark.parametrize("marker", (_VALID_MARKERS[0], "yes"), ids=("explicit", "malformed"))
def test_a_marker_leaves_the_caller_request_that_fallbacks_and_logs_read_as_an_unmarked_one_would(
    monkeypatch: pytest.MonkeyPatch, model: str, marker: object
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    marker_json: Final = f', "prompt_cache_breakpoint": {json.dumps(marker)}'
    unmarked: Final = _caller_input_after_transform(model, None)
    assert _caller_input_after_transform(model, marker).replace(marker_json, "") == unmarked


@pytest.mark.parametrize("model", ("gpt-4.1", "gpt-6.1-sol"))
@pytest.mark.parametrize("marker", (None, _VALID_MARKERS[0], "yes"), ids=("unmarked", "explicit", "malformed"))
def test_the_caller_input_keeps_its_cache_control_hints_for_a_fallback_deployment(
    monkeypatch: pytest.MonkeyPatch, model: str, marker: object
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    assert _caller_input_after_transform(model, marker) == json.dumps(_hinted_caller_input(marker))


@pytest.mark.asyncio
@pytest.mark.usefixtures(httpx_transport.__name__)
async def test_aresponses_forwards_previous_response_id_to_openai() -> None:
    first_input: Final = "remember the first turn"
    second_input: Final = "continue the conversation"
    first_id: Final = "resp_previous_turn"
    second_id: Final = "resp_follow_up"
    response_payloads: Final = (
        {
            "id": first_id,
            "object": "response",
            "created_at": 1734366691,
            "status": "completed",
            "model": "gpt-4o",
            "output": [
                {
                    "type": "message",
                    "id": "msg_first",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "first answer", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
        {
            "id": second_id,
            "object": "response",
            "created_at": 1734366692,
            "status": "completed",
            "model": "gpt-4o",
            "output": [
                {
                    "type": "message",
                    "id": "msg_second",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "second answer", "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        },
    )
    provider_url: Final = "https://api.openai.com/v1/responses"

    with respx.mock() as router:
        route: Final = router.post(provider_url).mock(
            side_effect=[
                httpx.Response(status_code=200, json=response_payloads[0]),
                httpx.Response(status_code=200, json=response_payloads[1]),
            ]
        )
        first_response: Final = await litellm.aresponses(
            model="openai/gpt-4o",
            api_key="sk-test",
            input=first_input,
        )
        assert isinstance(first_response, ResponsesAPIResponse)
        second_response: Final = await litellm.aresponses(
            model="openai/gpt-4o",
            api_key="sk-test",
            input=second_input,
            previous_response_id=first_response.id,
        )
        calls: Final = route.calls

    assert isinstance(second_response, ResponsesAPIResponse)
    assert first_response.output[0].content[0].text == "first answer"
    assert second_response.output[0].content[0].text == "second answer"
    assert len(calls) == 2
    request_adapter: Final = TypeAdapter(dict[str, JsonValue])
    request_bodies: Final = tuple(request_adapter.validate_json(call.request.content) for call in calls)
    assert request_bodies[0]["input"] == first_input
    assert request_bodies[1]["input"] == second_input
    assert request_bodies[1]["previous_response_id"] == first_id


def test_dict_responses_input_filters_unset_reasoning_fields() -> None:
    test_input: Final = [
        {"role": "user", "content": "test"},
        {
            "id": "rs_123",
            "summary": [{"text": "test", "type": "summary_text"}],
            "type": "reasoning",
            "content": None,
            "encrypted_content": None,
            "status": None,
        },
        {
            "arguments": "{}",
            "call_id": "call_123",
            "name": "get_today",
            "type": "function_call",
            "id": "fc_123",
            "status": "completed",
        },
    ]

    validated_input: Final = OpenAIResponsesAPIConfig()._validate_input_param(test_input)

    assert len(validated_input) == 3
    reasoning_item: Final = validated_input[1]
    assert reasoning_item["type"] == "reasoning"
    assert "status" not in reasoning_item
    assert "content" not in reasoning_item
    assert "encrypted_content" not in reasoning_item
    assert reasoning_item["id"] == "rs_123"
    assert reasoning_item["summary"] == [{"text": "test", "type": "summary_text"}]

    function_call_item: Final = validated_input[2]
    assert function_call_item["type"] == "function_call"
    assert function_call_item["status"] == "completed"


_COMPACT_CONFIGS: Final = (
    pytest.param(OpenAIResponsesAPIConfig(), "https://api.openai.com/v1/responses", id="openai"),
    pytest.param(
        AzureOpenAIResponsesAPIConfig(),
        "https://x.openai.azure.com/openai/responses?api-version=2025-04-01-preview",
        id="azure",
    ),
    pytest.param(AzureAIResponsesAPIConfig(), "https://x.services.ai.azure.com/openai/v1/responses", id="azure_ai"),
)


@pytest.mark.parametrize(("config", "api_base"), _COMPACT_CONFIGS)
def test_compact_request_omits_metadata_and_user_and_keeps_the_rest_without_drop_params(
    config: OpenAIResponsesAPIConfig, api_base: str
) -> None:
    _, data = config.transform_compact_response_api_request(
        model="gpt-5.4-mini",
        input="hi",
        response_api_optional_request_params={
            "metadata": {"ticket": "qa-1"},
            "user": "end-user-1",
            "instructions": "be brief",
            "previous_response_id": "resp_1",
            "reasoning": {"effort": "low"},
            "temperature": 0.2,
        },
        api_base=api_base,
        litellm_params=GenericLiteLLMParams(drop_params=False),
        headers={},
    )

    assert {key: data[key] for key in data if key != "input"} == {
        "model": "gpt-5.4-mini",
        "instructions": "be brief",
        "previous_response_id": "resp_1",
        "reasoning": {"effort": "low"},
        "temperature": 0.2,
    }


@pytest.mark.parametrize(("config", "api_base"), _COMPACT_CONFIGS)
def test_compact_request_drops_params_compact_rejects_under_drop_params(
    config: OpenAIResponsesAPIConfig, api_base: str
) -> None:
    _, data = config.transform_compact_response_api_request(
        model="gpt-5.4-mini",
        input="hi",
        response_api_optional_request_params={
            "metadata": {"ticket": "qa-1"},
            "user": "end-user-1",
            "temperature": 0.2,
            "store": False,
            "truncation": "auto",
            "max_output_tokens": 100,
            "background_options": {"completion_window": "2h"},
            "storage_routing": {"routing_key": "tenant-a"},
            "tool_choice": "auto",
            "reasoning": {"effort": "low"},
            "include": ["reasoning.encrypted_content"],
            "text": {"format": {"type": "text"}},
        },
        api_base=api_base,
        litellm_params=GenericLiteLLMParams(drop_params=True),
        headers={},
    )

    assert {key: data[key] for key in data if key != "input"} == {
        "model": "gpt-5.4-mini",
        "reasoning": {"effort": "low"},
        "include": ["reasoning.encrypted_content"],
        "text": {"format": {"type": "text"}},
    }


@pytest.mark.parametrize(
    ("config", "api_base"),
    (
        pytest.param(XAIResponsesAPIConfig(), "https://api.x.ai/v1/responses", id="xai"),
        pytest.param(HostedVLLMResponsesAPIConfig(), "http://vllm.example.com/v1/responses", id="hosted_vllm"),
    ),
)
def test_compact_request_forwards_every_param_for_providers_not_known_to_reject_them(
    config: OpenAIResponsesAPIConfig, api_base: str
) -> None:
    _, data = config.transform_compact_response_api_request(
        model="some-model",
        input="hi",
        response_api_optional_request_params={"metadata": {"ticket": "qa-1"}, "user": "end-user-1", "temperature": 0.2},
        api_base=api_base,
        litellm_params=GenericLiteLLMParams(drop_params=True),
        headers={},
    )

    assert {key: data[key] for key in data if key != "input"} == {
        "model": "some-model",
        "metadata": {"ticket": "qa-1"},
        "user": "end-user-1",
        "temperature": 0.2,
    }


@pytest.mark.parametrize(("config", "api_base"), _COMPACT_CONFIGS)
def test_compact_request_keeps_stream_under_drop_params(config: OpenAIResponsesAPIConfig, api_base: str) -> None:
    _, data = config.transform_compact_response_api_request(
        model="gpt-5.4-mini",
        input="hi",
        response_api_optional_request_params={"stream": True, "stream_options": {"include_obfuscation": False}},
        api_base=api_base,
        litellm_params=GenericLiteLLMParams(drop_params=True),
        headers={},
    )

    assert {key: data[key] for key in data if key != "input"} == {"model": "gpt-5.4-mini", "stream": True}


_FIREWORKS_API_BASE: Final = "https://api.fireworks.ai/inference/v1"
_SYSTEM_FIRST_DEPLOYMENT: Final = {"id": "system-first-deployment", "supports_mid_conversation_system": False}
_LATER_SYSTEM_INPUT: Final = (
    {"role": "user", "content": "Hi there"},
    {"type": "message", "role": "assistant", "content": "Hello!"},
    {"role": "system", "content": "Reply in French."},
    {"role": "user", "content": "What is the capital of France?"},
)


_CONTINUED_TURN_INPUT: Final = (
    {"role": "system", "content": "Reply in French."},
    {"role": "user", "content": "What is the capital of France?"},
)


def _responses_request_sent(
    api_base: str,
    model_info: Mapping[str, object] | None,
    input: Sequence[Mapping[str, str]],
    previous_response_id: str | None = None,
    instructions: str | None = None,
    tools: Sequence[Mapping[str, JsonValue]] = (),
) -> Mapping[str, JsonValue]:
    with respx.mock() as router:
        route: Final = router.post(f"{api_base}/responses").mock(
            return_value=httpx.Response(
                status_code=200,
                json={
                    "id": "resp_system_first",
                    "object": "response",
                    "created_at": 1734366691,
                    "status": "completed",
                    "model": "qwen3p8-2p4t-a95b",
                    "output": [],
                    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                },
            )
        )
        litellm.responses(
            model="openai/accounts/fireworks/models/qwen3p8-2p4t-a95b",
            api_key="sk-test",
            api_base=api_base,
            input=[dict(item) for item in input],
            model_info=model_info,
            previous_response_id=previous_response_id,
            instructions=instructions,
            tools=[dict(tool) for tool in tools] or None,
        )
    return TypeAdapter(dict[str, JsonValue]).validate_json(route.calls.last.request.content)


def _input_sent_for_a_later_system_item(api_base: str, model_info: Mapping[str, object] | None) -> JsonValue:
    return _responses_request_sent(api_base, model_info, _LATER_SYSTEM_INPUT)["input"]


def test_a_system_first_openai_compatible_deployment_gets_a_later_system_item_as_a_user_turn() -> None:
    assert _input_sent_for_a_later_system_item(_FIREWORKS_API_BASE, _SYSTEM_FIRST_DEPLOYMENT) == [
        *_LATER_SYSTEM_INPUT[:2],
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": CONVERTED_SYSTEM_NOTE},
                {"type": "input_text", "text": "Reply in French."},
            ],
        },
        _LATER_SYSTEM_INPUT[3],
    ]


@pytest.mark.parametrize(
    ("api_base", "model_info"),
    [
        pytest.param(_FIREWORKS_API_BASE, None, id="undeclared"),
        pytest.param(
            _FIREWORKS_API_BASE,
            {"id": "system-anywhere-deployment", "supports_mid_conversation_system": True},
            id="declared-true",
        ),
        pytest.param("https://api.openai.com/v1", _SYSTEM_FIRST_DEPLOYMENT, id="openai-hosted"),
    ],
)
def test_an_openai_deployment_keeps_a_later_system_item_in_place_unless_a_compatible_host_declares_system_first(
    api_base: str, model_info: Mapping[str, object] | None
) -> None:
    assert _input_sent_for_a_later_system_item(api_base, model_info) == list(_LATER_SYSTEM_INPUT)


def test_an_openai_compatible_deployment_forwards_an_input_that_is_one_object_unchanged() -> None:
    config: Final = OpenAIResponsesAPIConfig()
    object_input: Final = {"role": "system", "content": "Reply in French."}

    request: Final = config.transform_responses_api_request(
        model="accounts/fireworks/models/qwen3p8-2p4t-a95b",
        input=object_input,  # pyright: ignore[reportArgumentType]  # a caller's malformed input, which the provider rejects
        response_api_optional_request_params={},
        litellm_params=GenericLiteLLMParams(api_base=_FIREWORKS_API_BASE, model_info=_SYSTEM_FIRST_DEPLOYMENT),
        headers={},
    )

    assert request["input"] == object_input


@pytest.mark.parametrize("role", ["system", "developer"])
def test_a_system_first_openai_compatible_deployment_sends_a_continued_turns_instruction_item_as_a_user_turn(
    role: str,
) -> None:
    request: Final = _responses_request_sent(
        _FIREWORKS_API_BASE,
        _SYSTEM_FIRST_DEPLOYMENT,
        ({"role": role, "content": "Reply in French."}, _CONTINUED_TURN_INPUT[1]),
        previous_response_id="resp_turn_1",
    )

    assert ("instructions" in request, request["input"]) == (
        False,
        [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": CONVERTED_SYSTEM_NOTE},
                    {"type": "input_text", "text": "Reply in French."},
                ],
            },
            _CONTINUED_TURN_INPUT[1],
        ],
    )


def test_a_system_first_openai_compatible_deployment_keeps_a_first_turns_leading_system_item_in_input() -> None:
    request: Final = _responses_request_sent(_FIREWORKS_API_BASE, _SYSTEM_FIRST_DEPLOYMENT, _CONTINUED_TURN_INPUT)

    assert ("instructions" in request, request["input"]) == (False, list(_CONTINUED_TURN_INPUT))


_LATER_SYSTEM_ITEM_AS_USER: Final = {
    "type": "message",
    "role": "user",
    "content": [
        {"type": "input_text", "text": CONVERTED_SYSTEM_NOTE},
        {"type": "input_text", "text": "Reply in French."},
    ],
}


def test_a_system_first_openai_compatible_deployment_stores_a_first_turns_leading_system_prompt_beside_a_later_one() -> (
    None
):
    request: Final = _responses_request_sent(
        _FIREWORKS_API_BASE,
        _SYSTEM_FIRST_DEPLOYMENT,
        ({"role": "system", "content": "You are a geography tutor."}, *_LATER_SYSTEM_INPUT),
    )

    assert ("instructions" in request, request["input"]) == (
        False,
        [
            {"type": "message", "role": "system", "content": "You are a geography tutor."},
            *_LATER_SYSTEM_INPUT[:2],
            _LATER_SYSTEM_ITEM_AS_USER,
            _LATER_SYSTEM_INPUT[3],
        ],
    )


def test_a_system_first_openai_compatible_deployment_folds_a_first_turns_leading_system_prompt_into_caller_instructions() -> (
    None
):
    request: Final = _responses_request_sent(
        _FIREWORKS_API_BASE,
        _SYSTEM_FIRST_DEPLOYMENT,
        ({"role": "system", "content": "You are a geography tutor."}, *_LATER_SYSTEM_INPUT),
        instructions="Answer in one word.",
    )

    assert (request["instructions"], request["input"]) == (
        "Answer in one word.\n\nYou are a geography tutor.",
        [*_LATER_SYSTEM_INPUT[:2], _LATER_SYSTEM_ITEM_AS_USER, _LATER_SYSTEM_INPUT[3]],
    )


def test_a_system_first_openai_compatible_deployment_sends_a_first_turns_leading_block_as_one_system_item() -> None:
    request: Final = _responses_request_sent(
        _FIREWORKS_API_BASE,
        _SYSTEM_FIRST_DEPLOYMENT,
        (
            {"role": "system", "content": "You are a geography tutor."},
            {"role": "developer", "content": "Keep answers short."},
            *_LATER_SYSTEM_INPUT,
        ),
    )

    assert ("instructions" in request, request["input"]) == (
        False,
        [
            {
                "type": "message",
                "role": "system",
                "content": "You are a geography tutor.\n\nKeep answers short.",
            },
            *_LATER_SYSTEM_INPUT[:2],
            _LATER_SYSTEM_ITEM_AS_USER,
            _LATER_SYSTEM_INPUT[3],
        ],
    )


_GEOGRAPHY_TUTOR_SYSTEM_ITEM: Final = {"type": "message", "role": "system", "content": "You are a geography tutor."}


@pytest.mark.parametrize(
    ("instructions", "instructions_sent", "leading_items_sent"),
    [
        pytest.param(None, None, [_GEOGRAPHY_TUTOR_SYSTEM_ITEM], id="stored-system-item"),
        pytest.param("Answer in one word.", "Answer in one word.\n\nYou are a geography tutor.", [], id="instructions"),
    ],
)
def test_a_system_first_openai_compatible_deployment_keeps_a_first_turns_later_developer_item_in_place(
    instructions: str | None, instructions_sent: str | None, leading_items_sent: list[Mapping[str, str]]
) -> None:
    request: Final = _responses_request_sent(
        _FIREWORKS_API_BASE,
        _SYSTEM_FIRST_DEPLOYMENT,
        (
            {"role": "system", "content": "You are a geography tutor."},
            *_LATER_SYSTEM_INPUT[:2],
            {"role": "developer", "content": "Reply in French."},
            _LATER_SYSTEM_INPUT[3],
        ),
        instructions=instructions,
    )

    assert (request.get("instructions"), request["input"]) == (
        instructions_sent,
        [*leading_items_sent, *_LATER_SYSTEM_INPUT[:2], _LATER_SYSTEM_ITEM_AS_USER, _LATER_SYSTEM_INPUT[3]],
    )


def test_a_system_first_openai_compatible_deployment_folds_a_lone_leading_system_item_into_caller_instructions() -> (
    None
):
    request: Final = _responses_request_sent(
        _FIREWORKS_API_BASE, _SYSTEM_FIRST_DEPLOYMENT, _CONTINUED_TURN_INPUT, instructions="Answer in one word."
    )

    assert (request["instructions"], request["input"]) == (
        "Answer in one word.\n\nReply in French.",
        [_CONTINUED_TURN_INPUT[1]],
    )


def test_a_system_first_openai_compatible_deployment_sends_sanitized_tools_beside_folded_instructions() -> None:
    lookup_capital: Final = {
        "type": "function",
        "name": "lookup_capital",
        "parameters": {"type": "object", "properties": {}},
    }
    request: Final = _responses_request_sent(
        _FIREWORKS_API_BASE,
        _SYSTEM_FIRST_DEPLOYMENT,
        _CONTINUED_TURN_INPUT,
        instructions="Answer in one word.",
        tools=({**lookup_capital, "cache_control": {"type": "ephemeral"}},),
    )

    assert (request["instructions"], request["tools"]) == ("Answer in one word.\n\nReply in French.", [lookup_capital])


def _additional_tools_user_item() -> dict[str, JsonValue]:
    return {"role": "user", "content": "Run ls"}


def _exec_tool(*, description: str = "old") -> dict[str, JsonValue]:
    return {
        "type": "function",
        "name": "exec",
        "description": description,
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
    }


def _wait_tool() -> dict[str, JsonValue]:
    return {
        "type": "function",
        "name": "wait",
        "parameters": {"type": "object", "properties": {"ms": {"type": "integer"}}},
    }


def _existing_tool() -> dict[str, JsonValue]:
    return {
        "type": "function",
        "name": "lookup_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }


def _additional_tools_item(*tools: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {"type": "additional_tools", "role": "developer", "tools": list(tools)}


@pytest.mark.parametrize(
    ("config_factory", "model", "litellm_params"),
    [
        pytest.param(
            OpenAILikeResponsesConfig,
            "my-model",
            GenericLiteLLMParams(api_base="https://compat.example.com/v1"),
            id="openai-like",
        ),
        pytest.param(
            HostedVLLMResponsesAPIConfig,
            "hosted_vllm/qwen3",
            GenericLiteLLMParams(api_base="http://localhost:8000/v1"),
            id="hosted-vllm",
        ),
        pytest.param(
            OpenRouterResponsesAPIConfig,
            "openrouter/openai/gpt-5.4",
            GenericLiteLLMParams(),
            id="openrouter",
        ),
        pytest.param(
            XAIResponsesAPIConfig,
            "xai/grok-4",
            GenericLiteLLMParams(),
            id="xai",
        ),
        pytest.param(
            OpenAIResponsesAPIConfig,
            "gpt-5.4",
            GenericLiteLLMParams(api_base="https://custom-gateway.example.com/v1"),
            id="openai-custom-api-base",
        ),
    ],
)
def test_non_openai_responses_configs_hoist_additional_tools_into_top_level_tools(
    config_factory: Callable[[], OpenAIResponsesAPIConfig],
    model: str,
    litellm_params: GenericLiteLLMParams,
) -> None:
    user_item: Final = _additional_tools_user_item()
    existing_tool: Final = _existing_tool()
    exec_tool: Final = _exec_tool()
    wait_tool: Final = _wait_tool()
    request_input: Final[list[dict[str, JsonValue]]] = [
        _additional_tools_item(exec_tool),
        user_item,
        _additional_tools_item(wait_tool),
    ]
    caller_tools: Final[list[dict[str, JsonValue]]] = [existing_tool]
    request: Final = config_factory().transform_responses_api_request(
        model=model,
        input=cast(ResponseInputParam, request_input),
        response_api_optional_request_params={"tools": caller_tools},
        litellm_params=litellm_params,
        headers={},
    )

    assert request["input"] == [user_item]
    assert isinstance(request["tools"], list)
    assert request["tools"] == [existing_tool, exec_tool, wait_tool]
    assert request_input == [_additional_tools_item(exec_tool), user_item, _additional_tools_item(wait_tool)]
    assert caller_tools == [existing_tool]


@pytest.mark.parametrize(
    ("drop_params", "expected_tools"),
    [
        pytest.param(True, [_existing_tool(), _exec_tool(description="new")], id="deduped-under-drop-params"),
        pytest.param(
            False,
            [_existing_tool(), _exec_tool(description="old"), _exec_tool(description="new")],
            id="raw-order-without-drop-params",
        ),
    ],
)
def test_non_openai_responses_config_deduplicates_hoisted_additional_tools_only_under_drop_params(
    drop_params: bool,
    expected_tools: list[dict[str, JsonValue]],
) -> None:
    user_item: Final = _additional_tools_user_item()
    request: Final = OpenAILikeResponsesConfig().transform_responses_api_request(
        model="my-model",
        input=cast(
            ResponseInputParam,
            [
                _additional_tools_item(_exec_tool(description="old")),
                user_item,
                _additional_tools_item(_exec_tool(description="new")),
            ],
        ),
        response_api_optional_request_params={"tools": (_existing_tool(),)},
        litellm_params=GenericLiteLLMParams(api_base="https://compat.example.com/v1", drop_params=drop_params),
        headers={},
    )

    assert request["input"] == [user_item]
    assert isinstance(request["tools"], list)
    assert request["tools"] == expected_tools


@pytest.mark.parametrize(
    "malformed_item",
    [
        pytest.param({"type": "additional_tools", "role": "developer"}, id="missing-tools"),
        pytest.param({"type": "additional_tools", "role": "developer", "tools": "exec"}, id="non-list-tools"),
        pytest.param({"type": "additional_tools", "role": "developer", "tools": []}, id="empty-tools"),
    ],
)
def test_non_openai_responses_config_strips_empty_or_malformed_additional_tools_without_setting_tools(
    malformed_item: dict[str, JsonValue],
) -> None:
    user_item: Final = _additional_tools_user_item()
    request: Final = HostedVLLMResponsesAPIConfig().transform_responses_api_request(
        model="hosted_vllm/qwen3",
        input=cast(ResponseInputParam, [malformed_item, user_item]),
        response_api_optional_request_params={},
        litellm_params=GenericLiteLLMParams(api_base="http://localhost:8000/v1"),
        headers={},
    )

    assert request["input"] == [user_item]
    assert "tools" not in request


@pytest.mark.parametrize(
    "malformed_tools",
    [
        pytest.param({"type": "function", "name": "broken"}, id="dict-tools"),
        pytest.param([None], id="list-with-none"),
        pytest.param(["function"], id="list-with-string"),
        pytest.param([_existing_tool(), "broken"], id="list-with-mixed-entries"),
    ],
)
def test_non_openai_responses_config_leaves_additional_tools_in_input_when_top_level_tools_is_malformed(
    malformed_tools: object,
) -> None:
    user_item: Final = _additional_tools_user_item()
    additional_item: Final = _additional_tools_item(_exec_tool())
    request: Final = OpenAILikeResponsesConfig().transform_responses_api_request(
        model="my-model",
        input=cast(ResponseInputParam, [additional_item, user_item]),
        response_api_optional_request_params={"tools": malformed_tools},
        litellm_params=GenericLiteLLMParams(api_base="https://compat.example.com/v1", drop_params=True),
        headers={},
    )

    assert request["input"] == [additional_item, user_item]


def test_openai_custom_api_base_runs_hoisted_additional_tools_through_schema_sanitization() -> None:
    user_item: Final = _additional_tools_user_item()
    combinator_tool: Final[dict[str, JsonValue]] = {
        "type": "function",
        "name": "query_items",
        "parameters": {
            "anyOf": [
                {"type": "object", "properties": {"id": {"type": "string", "pattern": _ARTIFACT_FIELD_PATTERN}}},
                {"type": "object", "properties": {"tag": {"type": "string"}}},
            ]
        },
    }
    request: Final = OpenAIResponsesAPIConfig().transform_responses_api_request(
        model="gpt-4o",
        input=cast(ResponseInputParam, [_additional_tools_item(combinator_tool), user_item]),
        response_api_optional_request_params={},
        litellm_params=GenericLiteLLMParams(api_base="https://custom-gateway.example.com/v1"),
        headers={},
    )

    assert request["input"] == [user_item]
    assert isinstance(request["tools"], list)
    sanitized_parameters: Final = cast(Mapping[str, object], request["tools"][0]["parameters"])
    assert "anyOf" not in sanitized_parameters
    properties: Final = cast(Mapping[str, Mapping[str, object]], sanitized_parameters["properties"])
    assert "pattern" not in properties["id"]


def test_openai_custom_api_base_hoists_additional_tools_into_json_body_without_triggering_system_first() -> None:
    exec_tool: Final = _exec_tool()
    request: Final = _responses_request_sent(
        _FIREWORKS_API_BASE,
        _SYSTEM_FIRST_DEPLOYMENT,
        [{"role": "user", "content": "first"}, _additional_tools_item(exec_tool), {"role": "user", "content": "next"}],
    )

    assert "instructions" not in request
    assert request["input"] == [{"role": "user", "content": "first"}, {"role": "user", "content": "next"}]
    assert request["tools"] == [exec_tool]


@pytest.mark.parametrize(
    ("config_factory", "model", "litellm_params"),
    [
        pytest.param(
            OpenAIResponsesAPIConfig,
            "gpt-5.4",
            GenericLiteLLMParams(api_base="https://api.openai.com/v1"),
            id="openai-explicit-official-base",
        ),
        pytest.param(
            OpenAIResponsesAPIConfig,
            "gpt-5.4",
            GenericLiteLLMParams(api_base="https://API.OPENAI.COM:443/v1"),
            id="openai-uppercase-host-and-explicit-port",
        ),
        pytest.param(
            OpenAIResponsesAPIConfig,
            "gpt-5.4",
            GenericLiteLLMParams(),
            id="openai-default-base",
        ),
        pytest.param(
            ChatGPTResponsesAPIConfig,
            "chatgpt/gpt-5.3-codex",
            GenericLiteLLMParams(),
            id="chatgpt",
        ),
        pytest.param(
            LiteLLMProxyResponsesAPIConfig,
            "litellm_proxy/gpt-5.4",
            GenericLiteLLMParams(api_base="https://proxy.example.com"),
            id="litellm-proxy",
        ),
        pytest.param(
            AzureOpenAIResponsesAPIConfig,
            "azure/gpt-5.4",
            GenericLiteLLMParams(api_base="https://example.openai.azure.com"),
            id="azure",
        ),
        pytest.param(
            AzureAIResponsesAPIConfig,
            "azure_ai/gpt-5.4",
            GenericLiteLLMParams(api_base="https://example.services.ai.azure.com"),
            id="azure-ai",
        ),
        pytest.param(
            GithubCopilotResponsesAPIConfig,
            "github_copilot/gpt-5.3-codex",
            GenericLiteLLMParams(),
            id="github-copilot",
        ),
        pytest.param(
            BedrockOpenAIResponsesConfig,
            "us.openai.gpt-5.6-sol",
            GenericLiteLLMParams(),
            id="bedrock-runtime",
        ),
    ],
)
def test_native_responses_configs_preserve_additional_tools_in_input(
    config_factory: Callable[[], OpenAIResponsesAPIConfig],
    model: str,
    litellm_params: GenericLiteLLMParams,
) -> None:
    user_item: Final = _additional_tools_user_item()
    additional_item: Final = _additional_tools_item(_exec_tool())
    request: Final = config_factory().transform_responses_api_request(
        model=model,
        input=cast(ResponseInputParam, [additional_item, user_item]),
        response_api_optional_request_params={},
        litellm_params=litellm_params,
        headers={},
    )

    assert request["input"] == [additional_item, user_item]
    assert "tools" not in request
