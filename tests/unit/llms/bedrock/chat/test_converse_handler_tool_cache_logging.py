from types import SimpleNamespace
from typing import cast

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObject
from litellm.llms.bedrock.chat.converse_handler import _record_applied_tool_cache_points


def _make_logging_obj(tools: list[dict[str, object]]) -> LiteLLMLoggingObject:
    optional_params: dict[str, object] = {"tools": tools}
    return cast(
        LiteLLMLoggingObject,
        SimpleNamespace(
            optional_params=optional_params,
            model_call_details={"optional_params": optional_params, "tools": tools},
        ),
    )


def test_records_trailing_cache_point_with_ttl_without_mutating_caller_tools() -> None:
    original_tools = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "get_forecast", "parameters": {"type": "object"}}},
    ]
    logging_obj = _make_logging_obj(original_tools)
    request_data = {
        "toolConfig": {
            "tools": [
                {"toolSpec": {"name": "get_weather"}},
                {"toolSpec": {"name": "get_forecast"}},
                {"cachePoint": {"type": "default", "ttl": "1h"}},
            ]
        }
    }

    _record_applied_tool_cache_points(logging_obj, request_data)

    logged_tools = logging_obj.model_call_details["optional_params"]["tools"]
    assert "cache_control" not in logged_tools[0]
    assert logged_tools[1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert logging_obj.optional_params["tools"] == logged_tools
    assert logging_obj.model_call_details["tools"] == logged_tools
    assert "cache_control" not in original_tools[1]


def test_records_cache_point_for_preformatted_system_tool_block() -> None:
    original_tools = [{"systemTool": {"name": "nova_grounding"}}]
    logging_obj = _make_logging_obj(original_tools)
    request_data = {
        "toolConfig": {
            "tools": [
                {"systemTool": {"name": "nova_grounding"}},
                {"cachePoint": {"type": "default"}},
            ]
        }
    }

    _record_applied_tool_cache_points(logging_obj, request_data)

    logged_tools = logging_obj.model_call_details["optional_params"]["tools"]
    assert logged_tools[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in original_tools[0]


def test_preserves_existing_tool_cache_control_and_matches_renamed_tools_by_index() -> None:
    original_tools = [
        {
            "type": "function",
            "function": {"name": "tool.one", "parameters": {"type": "object"}},
            "cache_control": {"type": "ephemeral", "ttl": "5m"},
        },
        {"type": "function", "function": {"name": "tool.two", "parameters": {"type": "object"}}},
    ]
    logging_obj = _make_logging_obj(original_tools)
    request_data = {
        "toolConfig": {
            "tools": [
                {"toolSpec": {"name": "tool_one"}},
                {"cachePoint": {"type": "default", "ttl": "1h"}},
                {"toolSpec": {"name": "tool_two"}},
                {"cachePoint": {"type": "default"}},
            ]
        }
    }

    _record_applied_tool_cache_points(logging_obj, request_data)

    logged_tools = logging_obj.model_call_details["optional_params"]["tools"]
    assert logged_tools[0]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    assert logged_tools[1]["cache_control"] == {"type": "ephemeral"}


def test_noop_when_tool_config_has_no_cache_point() -> None:
    original_tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    logging_obj = _make_logging_obj(original_tools)
    request_data = {"toolConfig": {"tools": [{"toolSpec": {"name": "get_weather"}}]}}

    _record_applied_tool_cache_points(logging_obj, request_data)

    assert logging_obj.model_call_details["optional_params"]["tools"] is original_tools
