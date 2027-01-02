import asyncio
import copy
import importlib
import json
import os
import sys
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
from pydantic import TypeAdapter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

from datetime import datetime
from unittest.mock import AsyncMock

from openai.types.chat import ChatCompletionMessage
from openai.types.chat.chat_completion import ChatCompletion, Choice
from requests_mock import Mocker
from respx import MockRouter

import litellm
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.prompt_templates.common_utils import TOOL_RESULT_IMAGE_BOUNDARY
from litellm.llms.azure.chat.gpt_reasoning_transformation import AzureOpenAIGPT5Config
from litellm.llms.azure.chat.gpt_transformation import AzureOpenAIConfig
from litellm.router import Router
from litellm.types.llms.openai import AllMessageValues
from litellm.utils import get_optional_params
from litellm.litellm_core_utils.model_cost_table import publish
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome
from tests.thinking_after_text import FIRST, SECOND, TURN, assistant_turn_sent_upstream

_MAPPED_PARAMS: Final = TypeAdapter(dict[str, object])
_SUPPORTED_PARAMS: Final = TypeAdapter(list[str])


class TestAzureOpenAIConfig:
    def test_is_response_format_supported_model(self):
        config = AzureOpenAIConfig()
        # New logic: Azure deployment names with suffixes and prefixes
        assert config._is_response_format_supported_model("azure/gpt-4.1-suffix")
        assert config._is_response_format_supported_model("gpt-4.1-suffix")
        assert config._is_response_format_supported_model("azure/gpt-4-1-suffix")
        assert config._is_response_format_supported_model("gpt-4-1-suffix")
        # 4o models (should always be supported)
        assert config._is_response_format_supported_model("gpt-4o")
        assert config._is_response_format_supported_model("azure/gpt-4o-custom")
        # Backwards compatibility: base names
        assert config._is_response_format_supported_model("gpt-4.1")
        assert config._is_response_format_supported_model("gpt-4-1")
        # Negative test: clearly unsupported model
        assert not config._is_response_format_supported_model("gpt-3.5-turbo")
        assert not config._is_response_format_supported_model("gpt-3-5-turbo")
        assert not config._is_response_format_supported_model("gpt-3-5-turbo-suffix")
        assert not config._is_response_format_supported_model("gpt-35-turbo-suffix")
        assert not config._is_response_format_supported_model("gpt-35-turbo")

    def test_prompt_cache_key_supported(self):
        """Test that 'prompt_cache_key' is in supported params for Azure OpenAI chat completion models.

        OpenAI's Chat Completions API supports prompt_cache_key for cache routing optimization.
        """
        config = AzureOpenAIConfig()
        supported_params = config.get_supported_openai_params("gpt-4.1-nano")
        assert "prompt_cache_key" in supported_params

        supported_params = config.get_supported_openai_params("gpt-4.1")
        assert "prompt_cache_key" in supported_params


def test_map_openai_params_with_preview_api_version():
    config = AzureOpenAIConfig()
    non_default_params = {
        "response_format": {"type": "json_object"},
    }
    optional_params = {}
    model = "azure/gpt-4-1"
    drop_params = False
    api_version = "preview"
    assert config.map_openai_params(non_default_params, optional_params, model, drop_params, api_version)


def _map_tool_choice_on_pre_tool_choice_api_version(tool_choice: dict[str, object]) -> dict[str, object]:
    return AzureOpenAIConfig().map_openai_params(
        {"tool_choice": tool_choice, "tools": [{"type": "function", "function": {"name": "get_time"}}]},
        {},
        "gpt-4o",
        drop_params=True,
        api_version="2023-07-01-preview",
    )


def test_map_openai_params_drop_params_still_drops_a_named_tool_choice_on_old_api_version():
    mapped: Final = _map_tool_choice_on_pre_tool_choice_api_version(
        {"type": "function", "function": {"name": "get_time"}}
    )
    assert "tool_choice" not in mapped


def test_map_openai_params_drop_params_drops_allowed_tools_on_old_api_version():
    mapped: Final = _map_tool_choice_on_pre_tool_choice_api_version(
        {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "function"}]}}
    )
    assert "tool_choice" not in mapped


def test_map_openai_params_allowed_tools_on_old_api_version_is_a_400_without_drop_params():
    with pytest.raises(litellm.UnsupportedParamsError, match="2023-12-01-preview") as exc:
        AzureOpenAIConfig().map_openai_params(
            {
                "tool_choice": {
                    "type": "allowed_tools",
                    "allowed_tools": {"mode": "auto", "tools": [{"type": "function"}]},
                }
            },
            {},
            "gpt-4o",
            drop_params=False,
            api_version="2023-07-01-preview",
        )
    assert exc.value.status_code == 400


def test_map_openai_params_forwards_allowed_tools_on_current_api_version():
    tool_choice: Final[dict[str, object]] = {
        "type": "allowed_tools",
        "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": "get_time"}}]},
    }
    mapped: Final = AzureOpenAIConfig().map_openai_params(
        {"tool_choice": tool_choice}, {}, "gpt-4o", drop_params=True, api_version="2025-04-01-preview"
    )
    assert mapped["tool_choice"] == tool_choice


def test_transform_request_hoists_tool_message_image():
    """Azure builds its request via convert_to_azure_openai_messages without the
    OpenAIGPTConfig._transform_messages pipeline, so transform_request must hoist
    tool-message images itself; Azure rejects non-text tool content."""
    data_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="
    messages = [
        {"role": "user", "content": "read the screenshot"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "image_url", "image_url": {"url": data_uri}}],
        },
    ]

    request = AzureOpenAIConfig().transform_request(
        model="gpt-4o",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    transformed = request["messages"]
    assert [m.get("role") for m in transformed] == ["user", "assistant", "tool", "user"]
    assert isinstance(transformed[2]["content"], str)
    assert transformed[3]["content"] == [
        {"type": "text", "text": TOOL_RESULT_IMAGE_BOUNDARY},
        {"type": "image_url", "image_url": {"url": data_uri}},
    ]


@pytest.mark.parametrize(
    ("provider_specific_fields", "expected_fields"),
    [
        pytest.param({"references": [{"type": "reference", "reference_ids": [1], "text_offset": 6}]}, None, id="references"),
        pytest.param(
            {"citations": [[{"type": "char_location", "text_offset": 0, "text_length": 6}]], "content_filter_results": {}},
            {"content_filter_results": {}},
            id="citations-beside-other-fields",
        ),
    ],
)
def test_transform_request_sends_a_replayed_reply_without_its_references_and_citations(
    provider_specific_fields: dict[str, object], expected_fields: dict[str, object] | None
) -> None:
    request = AzureOpenAIConfig().transform_request(
        model="mistral-medium",
        messages=[
            {"role": "user", "content": "What is the weather in Barcelona?"},
            {"role": "assistant", "content": "Sunny.", "provider_specific_fields": provider_specific_fields},
            {"role": "user", "content": "And tomorrow?"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert request["messages"][1] == {
        "role": "assistant",
        "content": "Sunny.",
        **({"provider_specific_fields": expected_fields} if expected_fields else {}),
    }


def test_transform_request_drops_tool_reference_parts():
    """Azure's transform_request shares the tool-message sanitizing with OpenAI:
    tool_reference parts are dropped, a reference-only result keeps its tool
    message with empty text (#37462 round trip)."""
    messages = [
        {"role": "user", "content": "load the WebFetch tool"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "ToolSearch", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "tool_reference", "tool_name": "WebFetch"}],
        },
    ]

    request = AzureOpenAIConfig().transform_request(
        model="gpt-4o",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert request["messages"][2]["content"] == ""


def test_transform_request_leaves_the_caller_messages_untouched() -> None:
    city_arguments: Final = json.dumps({"city": "Copenhagen"})
    messages: Final[list[AllMessageValues]] = [
        {"role": "user", "content": "What is the weather where I am?"},
        {"role": "assistant", "content": None, "function_call": {"name": "get_current_city", "arguments": None}},
        {"role": "function", "name": "get_current_city", "content": "Copenhagen"},
        {"role": "assistant", "content": None, "function_call": {"name": "get_weather", "arguments": city_arguments}},
        {"role": "function", "name": "get_weather", "content": "Sunny"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these with the attached report"},
                {"type": "image_url", "image_url": "https://example.com/forecast.png"},
                {"type": "image_url", "image_url": {"url": "https://example.com/radar.png", "format": "image/png"}},
                {"type": "file", "file": {"file_id": "assistant-report", "format": "application/pdf"}},
            ],
        },
    ]
    snapshot: Final = copy.deepcopy(messages)

    request: Final = AzureOpenAIConfig().transform_request(
        model="gpt-4o",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert request["messages"] == [
        {"role": "user", "content": "What is the weather where I am?"},
        {"role": "assistant", "content": None, "function_call": {"name": "get_current_city", "arguments": ""}},
        {"role": "function", "name": "get_current_city", "content": "Copenhagen"},
        {"role": "assistant", "content": None, "function_call": {"name": "get_weather", "arguments": city_arguments}},
        {"role": "function", "name": "get_weather", "content": "Sunny"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare these with the attached report"},
                {"type": "image_url", "image_url": {"url": "https://example.com/forecast.png"}},
                {"type": "image_url", "image_url": {"url": "https://example.com/radar.png"}},
                {"type": "file", "file": {"file_id": "assistant-report"}},
            ],
        },
    ]
    assert messages == snapshot


@pytest.mark.parametrize(
    "enabled, expected", [(False, ("hi", "sys", "reply", "more")), (True, ("sys", "hi", "reply", "more"))]
)
def test_transform_request_system_messages_first_follows_global_flag(monkeypatch, enabled, expected):
    """Azure OpenAI shares OpenAI's prefix-matched prompt cache, so the same flag moves
    system messages ahead of the conversation on the Azure request body."""
    monkeypatch.setattr(litellm, "openai_system_messages_first", enabled)
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "more"},
    ]

    request = AzureOpenAIConfig().transform_request(
        model="gpt-4o",
        messages=messages,
        optional_params={},
        litellm_params={"custom_llm_provider": "azure"},
        headers={},
    )

    assert tuple(m["content"] for m in request["messages"]) == expected
    assert [m["content"] for m in messages] == ["hi", "sys", "reply", "more"]


@pytest.mark.parametrize(
    "model, emitted_key, absent_key",
    [
        ("gpt-5-chat", "max_completion_tokens", "max_tokens"),
        ("gpt-5-chat-latest", "max_completion_tokens", "max_tokens"),
        ("gpt-5-chat-2025-08-07", "max_completion_tokens", "max_tokens"),
        ("gpt-5", "max_completion_tokens", "max_tokens"),
        ("o3-mini", "max_completion_tokens", "max_tokens"),
        ("gpt-4o", "max_tokens", "max_completion_tokens"),
    ],
)
def test_azure_max_tokens_rename_covers_gpt_5_chat_family(model: str, emitted_key: str, absent_key: str) -> None:
    """Azure rejects `max_tokens` for the whole gpt-5 name family, gpt-5-chat* included."""
    mapped: Final = _MAPPED_PARAMS.validate_python(
        get_optional_params(model=model, custom_llm_provider="azure", max_tokens=5)
    )
    assert mapped[emitted_key] == 5
    assert absent_key not in mapped


@pytest.mark.parametrize("model", ["chat-latest", "gpt-chat-latest", "us/gpt-chat-latest", "gpt-chat-latest-gs"])
def test_azure_base_config_renames_max_tokens_for_chat_latest_deployments(model: str) -> None:
    mapped: Final = _MAPPED_PARAMS.validate_python(
        AzureOpenAIConfig().map_openai_params(
            non_default_params={"max_tokens": 5}, optional_params={}, model=model, drop_params=False
        )
    )
    assert mapped == {"max_completion_tokens": 5}


@pytest.mark.parametrize("model", ["gpt-5-chat", "gpt-5-chat-latest"])
def test_azure_gpt_5_chat_stays_off_the_reasoning_path(model: str) -> None:
    """https://github.com/BerriAI/litellm/issues/13781: gpt-5-chat* is a regular chat model."""
    mapped: Final = _MAPPED_PARAMS.validate_python(
        get_optional_params(
            model=model,
            custom_llm_provider="azure",
            max_tokens=5,
            temperature=0.3,
            presence_penalty=0.1,
            frequency_penalty=0.2,
            stop=["stop"],
            logit_bias={"1": 1},
        )
    )
    supported: Final = _SUPPORTED_PARAMS.validate_python(
        litellm.get_supported_openai_params(model=model, custom_llm_provider="azure")
    )
    assert mapped["temperature"] == 0.3
    assert mapped["presence_penalty"] == 0.1
    assert mapped["frequency_penalty"] == 0.2
    assert mapped["stop"] == ["stop"]
    assert mapped["logit_bias"] == {"1": 1}
    assert "reasoning_effort" not in mapped
    assert "reasoning_effort" not in supported


def test_azure_gpt_5_takes_the_reasoning_path() -> None:
    """Positive control for the predicate split: gpt-5 still drops chat-only params."""
    mapped: Final = _MAPPED_PARAMS.validate_python(
        get_optional_params(
            model="gpt-5",
            custom_llm_provider="azure",
            presence_penalty=0.1,
            logit_bias={"1": 1},
            drop_params=True,
        )
    )
    supported: Final = _SUPPORTED_PARAMS.validate_python(
        litellm.get_supported_openai_params(model="gpt-5", custom_llm_provider="azure")
    )
    assert "presence_penalty" not in mapped
    assert "logit_bias" not in mapped
    assert "reasoning_effort" in supported


_ARTIFACT_FIELD_PATTERN: Final = r'^(?!__.*__$)[^\p{Cc}\p{Cf}\p{Zl}\p{Zp}"\\./[\]]{1,200}$'


class TestAzureToolSchemaCombinatorFlattening:
    """
    Regression tests for LIT-6510: Azure's chat completions validator rejects
    tool parameters carrying a top-level anyOf/oneOf/allOf for every model
    family, so AzureOpenAIConfig.transform_request must flatten them.
    """

    @staticmethod
    def _anyof_tool():
        return {
            "type": "function",
            "function": {
                "name": "automation_update",
                "description": "Update an automation",
                "parameters": {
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
                },
            },
        }

    def _transform(self, config, model, tools):
        return config.transform_request(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            optional_params={"tools": tools},
            litellm_params={"custom_llm_provider": "azure"},
            headers={},
        )

    def test_transform_request_flattens_top_level_anyof(self):
        request = self._transform(AzureOpenAIConfig(), "gpt-4o", [self._anyof_tool()])
        parameters = request["tools"][0]["function"]["parameters"]
        assert "anyOf" not in parameters
        assert parameters["type"] == "object"
        assert set(parameters["properties"]) == {"id", "enabled", "schedule"}
        assert parameters["required"] == ["id"]
        assert request["tools"][0]["function"]["name"] == "automation_update"

    def test_gpt5_config_flattens_via_shared_transform(self):
        request = self._transform(AzureOpenAIGPT5Config(), "gpt-5.4-mini", [self._anyof_tool()])
        parameters = request["tools"][0]["function"]["parameters"]
        assert "anyOf" not in parameters
        assert set(parameters["properties"]) == {"id", "enabled", "schedule"}

    def test_caller_tool_dict_is_not_mutated(self):
        tool = self._anyof_tool()
        self._transform(AzureOpenAIConfig(), "gpt-4o", [tool])
        assert tool == self._anyof_tool()

    def test_transform_request_drops_non_python_regex_pattern(self):
        tool = {
            "type": "function",
            "function": {
                "name": "Artifact",
                "parameters": {
                    "type": "object",
                    "properties": {"field": {"type": "string", "pattern": _ARTIFACT_FIELD_PATTERN}},
                },
            },
        }

        request = self._transform(AzureOpenAIConfig(), "gpt-4o", [tool])

        assert request["tools"][0]["function"]["parameters"] == {
            "type": "object",
            "properties": {"field": {"type": "string"}},
        }
        assert tool["function"]["parameters"]["properties"]["field"]["pattern"] == _ARTIFACT_FIELD_PATTERN

    def test_clean_object_schema_passes_through_as_same_object(self):
        tool = {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
            },
        }
        request = self._transform(AzureOpenAIConfig(), "gpt-4o", [tool])
        assert request["tools"][0] is tool

    def test_non_dict_tool_entries_pass_through_unchanged(self):
        request = self._transform(AzureOpenAIConfig(), "gpt-4o", ["not-a-tool"])
        assert request["tools"] == ["not-a-tool"]

    def test_request_without_tools_is_unchanged(self):
        request = AzureOpenAIConfig().transform_request(
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            optional_params={"temperature": 0.2},
            litellm_params={"custom_llm_provider": "azure"},
            headers={},
        )
        assert "tools" not in request
        assert request["temperature"] == 0.2


@pytest.mark.parametrize(
    ("model", "base_model", "forwarded_tier"),
    [
        ("gpt-4.1", None, "priority"),
        ("tier-flagged-model", None, "priority"),
        ("my-deployment", "tier-flagged-model", "priority"),
        ("my-deployment", "azure/tier-flagged-model", "priority"),
        ("tier-unflagged-model", None, None),
        ("tier-flagged-model", "tier-unflagged-model", None),
        ("my-deployment", None, None),
    ],
)
def test_azure_chat_forwards_service_tier_only_for_models_flagged_in_cost_map(
    monkeypatch: pytest.MonkeyPatch, model: str, base_model: str | None, forwarded_tier: str | None
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/tier-flagged-model",
        {"litellm_provider": "azure", "mode": "chat", "supports_service_tier": True},
    )
    monkeypatch.setitem(litellm.model_cost, "azure/tier-unflagged-model", {"litellm_provider": "azure", "mode": "chat"})

    optional_params: Final = get_optional_params(
        model=model,
        custom_llm_provider="azure",
        service_tier="priority",
        drop_params=True,
        base_model=base_model,
    )

    assert optional_params.get("service_tier") == forwarded_tier, optional_params


@pytest.mark.parametrize("tool_choice", ["none", "auto"])
def test_azure_drops_tool_choice_without_tools_or_functions(tool_choice: str) -> None:
    optional_params = {"tool_choice": tool_choice, "temperature": 0.2}
    request = AzureOpenAIConfig().transform_request(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={"custom_llm_provider": "azure"},
        headers={},
    )

    assert "tool_choice" not in request
    assert request["temperature"] == 0.2
    assert optional_params["tool_choice"] == tool_choice


def test_azure_tools_empty_drops_tool_choice() -> None:
    request = AzureOpenAIConfig().transform_request(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"tools": [], "tool_choice": "auto"},
        litellm_params={"custom_llm_provider": "azure"},
        headers={},
    )

    assert request["tools"] == []
    assert "tool_choice" not in request


def test_azure_functions_empty_drops_tool_choice() -> None:
    request = AzureOpenAIConfig().transform_request(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"functions": [], "tool_choice": "none"},
        litellm_params={"custom_llm_provider": "azure"},
        headers={},
    )

    assert request["functions"] == []
    assert "tool_choice" not in request


def test_azure_preserves_tool_choice_with_tools() -> None:
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]
    request = AzureOpenAIConfig().transform_request(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"tools": tools, "tool_choice": "auto"},
        litellm_params={"custom_llm_provider": "azure"},
        headers={},
    )

    assert request["tools"] == tools
    assert request["tool_choice"] == "auto"


def test_azure_preserves_tool_choice_with_legacy_functions() -> None:
    functions = [{"name": "get_weather", "parameters": {}}]
    request = AzureOpenAIConfig().transform_request(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"functions": functions, "tool_choice": "auto"},
        litellm_params={"custom_llm_provider": "azure"},
        headers={},
    )

    assert request["functions"] == functions
    assert request["tool_choice"] == "auto"


def test_azure_preserves_function_call_without_tools() -> None:
    request = AzureOpenAIConfig().transform_request(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"function_call": "none", "tool_choice": "auto"},
        litellm_params={"custom_llm_provider": "azure"},
        headers={},
    )

    assert request["function_call"] == "none"
    assert "tool_choice" not in request


def test_azure_gpt5_drops_tool_choice_without_tools() -> None:
    request = AzureOpenAIGPT5Config().transform_request(
        model="gpt5_series/gpt-5.6-sol",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"tool_choice": "none"},
        litellm_params={"custom_llm_provider": "azure"},
        headers={},
    )

    assert request["model"] == "gpt-5.6-sol"
    assert "tool_choice" not in request


@pytest.mark.asyncio
async def test_azure_async_transform_drops_tool_choice_without_tools() -> None:
    request = await AzureOpenAIConfig().async_transform_request(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"tool_choice": "none"},
        litellm_params={"custom_llm_provider": "azure"},
        headers={},
    )

    assert "tool_choice" not in request


@pytest.mark.asyncio
async def test_azure_gpt5_async_transform_drops_tool_choice_without_tools() -> None:
    request = await AzureOpenAIGPT5Config().async_transform_request(
        model="gpt5_series/gpt-5.6-sol",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"tool_choice": "auto"},
        litellm_params={"custom_llm_provider": "azure"},
        headers={},
    )

    assert request["model"] == "gpt-5.6-sol"
    assert "tool_choice" not in request


def test_transform_request_strips_litellm_format_from_managed_file_id():
    import base64

    from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
        update_messages_with_model_file_ids,
    )

    managed_file_id: Final = base64.b64encode(
        b"litellm_proxy:application/pdf;unified_id,abc123;llm_output_file_id,assistant-xyz;target_model_names,azure-gpt"
    ).decode()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this file"},
                {"type": "file", "file": {"file_id": managed_file_id}},
            ],
        }
    ]
    updated_messages = update_messages_with_model_file_ids(messages, None, {})

    request = AzureOpenAIConfig().transform_request(
        model="gpt-5.4",
        messages=updated_messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    file_part = request["messages"][0]["content"][1]["file"]
    assert "format" not in file_part
    assert file_part["file_id"] == "assistant-xyz"


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm globals to their true defaults before each test and
    restores them afterward, so tests don't leak side effects.
    Works safely under pytest-xdist parallel execution.
    """
    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in ("pre_call_rules", "post_call_rules"):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "pre_call_rules",
        "post_call_rules",
    ):
        if hasattr(litellm, attr):
            setattr(litellm, attr, [])
    for attr, default_val in _SCALAR_DEFAULTS.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, default_val)
    yield
    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    publish(litellm.model_cost)


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "num_retries_per_request": getattr(litellm, "num_retries_per_request", None),
    "request_timeout": getattr(litellm, "request_timeout", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "default_fallbacks": getattr(litellm, "default_fallbacks", None),
    "enable_azure_ad_token_refresh": getattr(litellm, "enable_azure_ad_token_refresh", None),
    "tag_budget_config": getattr(litellm, "tag_budget_config", None),
    "model_cost": getattr(litellm, "model_cost", None),
    "token_counter": getattr(litellm, "token_counter", None),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
}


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


@pytest.fixture
def _pr4_azure_openai_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_AUTHORITY_HOST", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "pr4-test-azure-openai-key")
    monkeypatch.setenv("AZURE_AI_API_BASE", "https://azure-openai.example.invalid")
    monkeypatch.setenv("AZURE_TENANT_ID", "pr4-test-tenant-id")
    monkeypatch.setenv("AZURE_CLIENT_ID", "pr4-test-client-id")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "pr4-test-client-secret")


@pytest.mark.usefixtures(
    "_pr4_azure_openai_env",
    "_vcr_outcome_gate",
    "isolate_litellm_state",
    "setup_and_teardown",
)
@pytest.mark.asyncio()
@pytest.mark.respx()
async def test_aaaaazure_tenant_id_auth(respx_mock: MockRouter, requests_mock: Mocker):
    """

    Tests when we set  tenant_id, client_id, client_secret they don't get sent with the request

    PROD Test
    """
    litellm.disable_aiohttp_transport = True  # since this uses respx, we need to set use_aiohttp_transport to False

    # Clear the HTTP client cache to ensure respx mocking works
    # This is critical because respx only intercepts clients created AFTER mocking is active
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()

    router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {  # params for litellm completion/embedding call
                    "model": "azure/gpt-4.1-mini",
                    "api_base": os.getenv("AZURE_AI_API_BASE"),
                    "tenant_id": os.getenv("AZURE_TENANT_ID"),
                    "client_id": os.getenv("AZURE_CLIENT_ID"),
                    "client_secret": os.getenv("AZURE_CLIENT_SECRET"),
                },
            },
        ],
    )

    mock_response = AsyncMock()
    obj = ChatCompletion(
        id="foo",
        model="gpt-4",
        object="chat.completion",
        choices=[
            Choice(
                finish_reason="stop",
                index=0,
                message=ChatCompletionMessage(
                    content="Hello world!",
                    role="assistant",
                ),
            )
        ],
        created=int(datetime.now().timestamp()),
    )
    litellm.set_verbose = True

    mock_request = respx_mock.post(url__regex=r".*/chat/completions.*").mock(
        return_value=httpx.Response(200, json=obj.model_dump(mode="json"))
    )

    authority: Final = f"https://login.microsoftonline.com/{os.environ['AZURE_TENANT_ID']}"
    token_url: Final = f"{authority}/oauth2/v2.0/token"
    requests_mock.get(
        f"{authority}/v2.0/.well-known/openid-configuration",
        json={
            "token_endpoint": token_url,
            "authorization_endpoint": f"{authority}/oauth2/v2.0/authorize",
            "issuer": f"{authority}/v2.0",
        },
    )
    token_route: Final = requests_mock.post(
        token_url, json={"access_token": "fixture-entra-token", "expires_in": 3600, "token_type": "Bearer"}
    )
    await router.acompletion(model="gpt-3.5-turbo", messages=[{"role": "user", "content": "Hello world!"}])

    # Ensure all mocks were called
    respx_mock.assert_all_called()
    assert mock_request.calls.last.request.headers["Authorization"] == "Bearer fixture-entra-token"
    assert token_route.call_count == 1

    for call in mock_request.calls:
        print(call)
        print(call.request.content)

        json_body = json.loads(call.request.content)
        print(json_body)

        assert json_body == {
            "messages": [{"role": "user", "content": "Hello world!"}],
            "model": "gpt-4.1-mini",
            "stream": False,
        }


@pytest.mark.respx(assert_all_called=True)
def test_azure_chat_completion_preserves_safety_result(respx_mock: MockRouter) -> None:
    url: Final = "https://example-resource.openai.azure.com/openai/deployments/gpt-4.1-mini/chat/completions"
    content_filter_results: Final = {
        "hate": {"filtered": False, "severity": "safe"},
        "violence": {"filtered": False, "severity": "safe"},
    }
    payload: Final = {
        "id": "chatcmpl-safety",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-4.1-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
                "content_filter_results": content_filter_results,
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }
    route: Final = respx_mock.post(url__startswith=url).mock(return_value=httpx.Response(200, json=payload))
    response: Final = litellm.completion(
        model="azure/gpt-4.1-mini",
        messages=[{"role": "user", "content": "Hello"}],
        api_base="https://example-resource.openai.azure.com",
        api_key="azure-test-key",
        api_version="2024-12-01-preview",
    )

    assert route.call_count == 1
    assert response.choices[0].message.content == "Hello"
    assert response.choices[0].provider_specific_fields == {"content_filter_results": content_filter_results}


@pytest.mark.respx(assert_all_called=True)
def test_azure_deployment_id_selects_chat_completions_endpoint(respx_mock: MockRouter) -> None:
    url: Final = "https://example-resource.openai.azure.com/openai/deployments/deployment-gpt-4o/chat/completions"
    payload: Final = {
        "id": "chatcmpl-deployment",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "deployment-gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }
    route: Final = respx_mock.post(url__startswith=url).mock(return_value=httpx.Response(200, json=payload))
    response: Final = litellm.completion(
        model="gpt-3.5-turbo",
        deployment_id="deployment-gpt-4o",
        messages=[{"role": "user", "content": "Hello"}],
        api_base="https://example-resource.openai.azure.com",
        api_key="azure-test-key",
        api_version="2024-12-01-preview",
    )

    assert route.call_count == 1
    assert route.calls[0].request.url.path == "/openai/deployments/deployment-gpt-4o/chat/completions"
    assert response.choices[0].message.content == "Hello"


@pytest.mark.respx(assert_all_called=True)
def test_responses_api_version_leaves_the_chat_route_and_body_untouched(respx_mock: MockRouter) -> None:
    url: Final = "https://example-resource.openai.azure.com/openai/deployments/gpt-5.4-nano/chat/completions"
    payload: Final = {
        "id": "chatcmpl-dated",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "gpt-5.4-nano",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }
    route: Final = respx_mock.post(url__startswith=url).mock(return_value=httpx.Response(200, json=payload))
    messages: Final = [{"role": "user", "content": "Hello"}]

    response: Final = litellm.completion(
        model="azure/gpt-5.4-nano",
        messages=messages,
        api_base="https://example-resource.openai.azure.com",
        api_key="azure-test-key",
        api_version="2024-12-01-preview",
        responses_api_version="preview",
    )
    request: Final = route.calls[0].request

    assert route.call_count == 1
    assert request.url.params["api-version"] == "2024-12-01-preview"
    assert json.loads(request.content) == {"model": "gpt-5.4-nano", "messages": messages}
    assert response.choices[0].message.content == "Hello"


def _developer_message_after_a_user_turn() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "developer", "content": "Answer with exactly one word."},
        {"role": "user", "content": "What is the capital of France?"},
    ]


@pytest.mark.parametrize("config", [AzureOpenAIConfig(), AzureOpenAIGPT5Config()])
def test_azure_keeps_a_later_developer_message_in_place_as_system(config: AzureOpenAIConfig) -> None:
    messages: Final = config.translate_developer_role_to_system_role(
        messages=_developer_message_after_a_user_turn(),
        model="my-deployment",
        custom_llm_provider="azure",
        api_base="https://example-resource.openai.azure.com",
        model_info=None,
    )
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "system", "user"]
    assert messages[3]["content"] == "Answer with exactly one word."


_MARKED_AZURE_PARTS: Final = (
    {"type": "text", "text": "Stable prefix", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"}},
    {"type": "text", "text": "Implicit", "prompt_cache_breakpoint": {"mode": "implicit"}},
)
_TRIMMED_AZURE_PARTS: Final = [
    {"type": "text", "text": "Stable prefix", "prompt_cache_breakpoint": {"mode": "explicit"}},
    {"type": "text", "text": "Implicit"},
]


@pytest.fixture
def registered_azure_breakpoint_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/unit-breakpoint-reader",
        {"litellm_provider": "azure", "mode": "chat", "supports_prompt_cache_breakpoint": True},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "azure/unit-breakpoint-ignorer",
        {"litellm_provider": "azure", "mode": "chat", "supports_prompt_cache_breakpoint": False},
    )


def _azure_request_parts(config: AzureOpenAIConfig, model: str, litellm_params: dict[str, object]) -> object:
    request: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": list(_MARKED_AZURE_PARTS)}],
        optional_params={},
        litellm_params=litellm_params,
        headers={},
    )
    return request["messages"][0]["content"]


@pytest.mark.parametrize("config", [AzureOpenAIConfig(), AzureOpenAIGPT5Config()])
@pytest.mark.parametrize(
    "model, litellm_params",
    [
        ("unit-breakpoint-reader", {"drop_params": True}),
        ("my-azure-alias", {"drop_params": True, "base_model": "azure/unit-breakpoint-reader"}),
        ("my-azure-alias", {"drop_params": True, "model_info": {"base_model": "azure/unit-breakpoint-reader"}}),
        ("my-azure-alias", {"drop_params": True}),
    ],
    ids=("deployment-name", "litellm-params-base-model", "model-info-base-model", "unknown-deployment"),
)
def test_azure_drop_params_cuts_part_breakpoints_down_to_what_azure_chat_accepts(
    registered_azure_breakpoint_reader: None,
    config: AzureOpenAIConfig,
    model: str,
    litellm_params: dict[str, object],
) -> None:
    """Azure OpenAI chat answered 400 for a content part's breakpoint ttl and for implicit mode on 2026-10-29,
    the same as OpenAI chat completions."""
    assert _azure_request_parts(config, model, litellm_params) == _TRIMMED_AZURE_PARTS


def _azure_request_messages_for_cache_control_mark(
    config: AzureOpenAIConfig, model: str, litellm_params: dict[str, object]
) -> object:
    return config.transform_request(
        model=model,
        messages=[
            {
                "role": "system",
                "content": [{"type": "text", "text": "Stable prefix", "cache_control": {"type": "ephemeral"}}],
            },
            {"role": "user", "content": "Hello"},
        ],
        optional_params={},
        litellm_params=litellm_params,
        headers={},
    )["messages"]


@pytest.mark.parametrize("config", [AzureOpenAIConfig(), AzureOpenAIGPT5Config()])
@pytest.mark.parametrize(
    "model, litellm_params",
    [
        ("unit-breakpoint-reader", {}),
        ("unit-breakpoint-reader", {"drop_params": True}),
        ("my-azure-alias", {"base_model": "azure/unit-breakpoint-reader"}),
        ("my-azure-alias", {"model_info": {"supports_prompt_cache_breakpoint": True}}),
    ],
    ids=("deployment-name", "deployment-name-drop-params", "litellm-params-base-model", "model-info-declares-support"),
)
def test_azure_sends_cache_control_as_prompt_cache_breakpoint_to_a_deployment_that_reads_breakpoints(
    registered_azure_breakpoint_reader: None,
    config: AzureOpenAIConfig,
    model: str,
    litellm_params: dict[str, object],
) -> None:
    assert _azure_request_messages_for_cache_control_mark(config, model, litellm_params) == [
        {
            "role": "system",
            "content": [{"type": "text", "text": "Stable prefix", "prompt_cache_breakpoint": {"mode": "explicit"}}],
        },
        {"role": "user", "content": "Hello"},
    ]


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    "model", ["unit-breakpoint-ignorer", "my-azure-alias", "gpt-35-turbo", "gpt-41-mini", "gpt-5-10", "gpt-5-50-ptu"]
)
def test_azure_keeps_cache_control_as_written_for_a_deployment_not_known_to_read_breakpoints(
    registered_azure_breakpoint_reader: None, model: str, drop_params: bool
) -> None:
    assert _azure_request_messages_for_cache_control_mark(AzureOpenAIConfig(), model, {"drop_params": drop_params}) == [
        {
            "role": "system",
            "content": [{"type": "text", "text": "Stable prefix", "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "user", "content": "Hello"},
    ]


@pytest.mark.parametrize("litellm_params", [{}, {"drop_params": False}], ids=("no-drop-params", "drop-params-false"))
def test_azure_sends_part_breakpoints_as_written_without_drop_params(
    registered_azure_breakpoint_reader: None, litellm_params: dict[str, object]
) -> None:
    assert _azure_request_parts(AzureOpenAIConfig(), "unit-breakpoint-reader", litellm_params) == list(
        _MARKED_AZURE_PARTS
    )


@pytest.mark.parametrize(
    "model, litellm_params",
    [
        ("unit-breakpoint-ignorer", {"drop_params": True}),
        ("unit-breakpoint-reader", {"drop_params": True, "base_model": "azure/unit-breakpoint-ignorer"}),
        ("my-azure-alias", {"drop_params": True, "model_info": {"base_model": "azure/gpt-4.1"}}),
    ],
    ids=("known-non-reader", "base-model-known-non-reader", "model-info-base-model-known-non-reader"),
)
def test_azure_drop_params_strips_part_breakpoints_from_a_known_non_reader(
    registered_azure_breakpoint_reader: None, model: str, litellm_params: dict[str, object]
) -> None:
    assert _azure_request_parts(AzureOpenAIConfig(), model, litellm_params) == [
        {"type": "text", "text": "Stable prefix"},
        {"type": "text", "text": "Implicit"},
    ]


_REPLAYED_REASONING: Final = "The user asks a simple sum."
_AZURE_CHAT_CONFIGS: Final = pytest.mark.parametrize(
    "config", [AzureOpenAIConfig(), AzureOpenAIGPT5Config()], ids=("gpt", "gpt5-series")
)


def _azure_assistant_message_sent_for(config: AzureOpenAIConfig, assistant_message: dict[str, object]) -> object:
    request: Final = config.transform_request(
        model="unit-deployment",
        messages=[
            {"role": "user", "content": "What is 2+2?"},
            assistant_message,
            {"role": "user", "content": "Answer in one word."},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )
    return request["messages"][1]


@_AZURE_CHAT_CONFIGS
@pytest.mark.parametrize(
    "assistant_message",
    [
        pytest.param(
            {"role": "assistant", "content": None, "reasoning_content": _REPLAYED_REASONING}, id="null-content"
        ),
        pytest.param({"role": "assistant", "reasoning_content": _REPLAYED_REASONING}, id="no-content"),
        pytest.param(
            {
                "role": "assistant",
                "content": None,
                "thinking_blocks": [{"type": "thinking", "thinking": _REPLAYED_REASONING, "signature": "sig-one"}],
            },
            id="thinking-blocks",
        ),
    ],
)
def test_azure_sends_empty_content_for_a_reasoning_only_assistant_turn(
    config: AzureOpenAIConfig, assistant_message: dict[str, object]
) -> None:
    assert _azure_assistant_message_sent_for(config, assistant_message) == {**assistant_message, "content": ""}


@_AZURE_CHAT_CONFIGS
@pytest.mark.parametrize(
    "assistant_message",
    [
        pytest.param(
            {
                "role": "assistant",
                "reasoning_content": _REPLAYED_REASONING,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": '{"a": 2, "b": 2}'}}
                ],
            },
            id="tool-call",
        ),
        pytest.param({"role": "assistant", "content": "4", "reasoning_content": _REPLAYED_REASONING}, id="answer-text"),
        pytest.param({"role": "assistant", "content": None}, id="null-content-and-no-reasoning"),
        pytest.param({"role": "assistant"}, id="no-content-and-no-reasoning"),
    ],
)
def test_azure_sends_an_assistant_turn_with_an_answer_or_tool_call_as_written(
    config: AzureOpenAIConfig, assistant_message: dict[str, object]
) -> None:
    assert _azure_assistant_message_sent_for(config, assistant_message) == assistant_message


def test_azure_gateway_path_naming_gpt5_keeps_another_models_max_tokens() -> None:
    params: Final = AzureOpenAIConfig().map_openai_params(
        non_default_params={"temperature": 0.2, "max_tokens": 10},
        optional_params={},
        model="gpt-5-gateway/claude-3-5-sonnet",
        drop_params=False,
        api_version="2024-10-21",
    )
    assert params == {"temperature": 0.2, "max_tokens": 10}


def test_azure_gets_replayed_thinking_blocks_without_text_offset() -> None:
    sent: Final = assistant_turn_sent_upstream("azure/claude", api_version="2024-10-21")

    assert sent == {**TURN, "thinking_blocks": [FIRST, SECOND]}


_DESCRIBED_REF_SCHEMA: Final = {
    "type": "object",
    "properties": {"address": {"$ref": "#/$defs/Address", "description": "Head office"}},
    "$defs": {"Address": {"type": "object", "properties": {"city": {"type": "string"}}}},
}


def _strict_described_ref_params() -> dict[str, object]:
    return {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "company", "strict": True, "schema": copy.deepcopy(_DESCRIBED_REF_SCHEMA)},
        }
    }


def _sent_address_schema(request: Mapping[str, object]) -> object:
    node: object = request
    for key in ("response_format", "json_schema", "schema", "properties", "address"):
        assert isinstance(node, Mapping)
        node = node[key]
    return node


@pytest.mark.parametrize("config", [AzureOpenAIConfig(), AzureOpenAIGPT5Config()])
def test_azure_moves_a_strict_described_ref_under_any_of(config: AzureOpenAIConfig) -> None:
    request: Final = config.transform_request(
        model="gpt-5",
        messages=[{"role": "user", "content": "hi"}],
        optional_params=_strict_described_ref_params(),
        litellm_params={"custom_llm_provider": "azure"},
        headers={},
    )

    assert _sent_address_schema(request) == {"anyOf": [{"$ref": "#/$defs/Address"}], "description": "Head office"}


@pytest.mark.parametrize(
    "model, litellm_params, expected",
    [
        (
            "my-deployment",
            {"base_model": "azure/gpt-4o"},
            {"anyOf": [{"$ref": "#/$defs/Address"}], "description": "Head office"},
        ),
        ("DeepSeek-V3.2", {}, {"$ref": "#/$defs/Address", "description": "Head office"}),
        ("my-deployment", {}, {"$ref": "#/$defs/Address", "description": "Head office"}),
        ("gpt-4o", {"base_model": "DeepSeek-V3.2"}, {"$ref": "#/$defs/Address", "description": "Head office"}),
        ("gpt-4o", {"base_model": "azure/o3-mini"}, {"$ref": "#/$defs/Address", "description": "Head office"}),
    ],
    ids=(
        "base-model-names-openai",
        "other-model",
        "unknown-deployment",
        "base-model-names-other-model",
        "base-model-names-o-series",
    ),
)
def test_azure_moves_a_strict_described_ref_only_for_a_deployment_known_to_serve_an_openai_model(
    model: str, litellm_params: dict[str, object], expected: dict[str, object]
) -> None:
    request: Final = AzureOpenAIConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=_strict_described_ref_params(),
        litellm_params=litellm_params,
        headers={},
    )

    assert _sent_address_schema(request) == expected
