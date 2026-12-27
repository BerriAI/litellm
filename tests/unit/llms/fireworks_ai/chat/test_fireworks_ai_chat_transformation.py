import copy
import json
import logging
from collections.abc import Callable
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from pydantic import ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.constants import SESSION_ID_GENERATED_METADATA_KEY
from litellm.cost_calculator import response_cost_calculator
from litellm.litellm_core_utils.get_supported_openai_params import get_supported_openai_params
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.fireworks_ai.chat.transformation import (
    FireworksAIChatCompletionStreamingHandler,
    FireworksAIConfig,
)
from litellm.llms.fireworks_ai.common_utils import get_fireworks_session_id
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    Function,
    Message,
    ModelResponse,
)
from tests.unit.llms.fireworks_ai.latest_router_aliases import LATEST_ROUTER_ALIAS_TARGETS


def test_validate_environment_sets_session_affinity_from_litellm_session_id():
    config = FireworksAIConfig()

    headers = config.validate_environment(
        headers={},
        model="accounts/fireworks/models/test-model",
        messages=[],
        optional_params={},
        litellm_params={"litellm_session_id": "session-123"},
        api_key="test-key",
    )

    assert headers["x-session-affinity"] == "session-123"


def test_validate_environment_sets_session_affinity_from_metadata_session_id():
    config = FireworksAIConfig()

    headers = config.validate_environment(
        headers={},
        model="accounts/fireworks/models/test-model",
        messages=[],
        optional_params={},
        litellm_params={"metadata": {"session_id": "metadata-session-123"}},
        api_key="test-key",
    )

    assert headers["x-session-affinity"] == "metadata-session-123"


def test_validate_environment_sets_session_affinity_from_session_id():
    config = FireworksAIConfig()

    headers = config.validate_environment(
        headers={},
        model="accounts/fireworks/models/test-model",
        messages=[],
        optional_params={},
        litellm_params={"session_id": "session-id-123"},
        api_key="test-key",
    )

    assert headers["x-session-affinity"] == "session-id-123"


def test_validate_environment_ignores_trace_id_for_session_affinity():
    """A trace id must not become the session id.

    litellm_trace_id defaults to a fresh uuid4 per request, so pinning
    x-session-affinity to it sent every request to a different Fireworks node and
    prompt caching never hit (cached_tokens stayed 0 across identical prompts).
    """
    config = FireworksAIConfig()

    headers = config.validate_environment(
        headers={},
        model="accounts/fireworks/models/test-model",
        messages=[],
        optional_params={},
        litellm_params={"litellm_trace_id": "trace-id-123"},
        api_key="test-key",
    )

    assert "x-session-affinity" not in headers


def test_validate_environment_prefers_session_id_over_trace_id():
    config = FireworksAIConfig()

    headers = config.validate_environment(
        headers={},
        model="accounts/fireworks/models/test-model",
        messages=[],
        optional_params={},
        litellm_params={
            "litellm_session_id": "session-123",
            "litellm_trace_id": "trace-id-123",
        },
        api_key="test-key",
    )

    assert headers["x-session-affinity"] == "session-123"


def test_validate_environment_does_not_set_session_affinity_without_session_id():
    config = FireworksAIConfig()

    headers = config.validate_environment(
        headers={},
        model="accounts/fireworks/models/test-model",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key="test-key",
    )

    assert "x-session-affinity" not in headers


def test_validate_environment_preserves_explicit_session_affinity_header():
    config = FireworksAIConfig()

    headers = config.validate_environment(
        headers={"x-session-affinity": "explicit-session"},
        model="accounts/fireworks/models/test-model",
        messages=[],
        optional_params={},
        litellm_params={"litellm_session_id": "session-123"},
        api_key="test-key",
    )

    assert headers["x-session-affinity"] == "explicit-session"


def test_validate_environment_sets_json_content_type():
    config = FireworksAIConfig()

    headers = config.validate_environment(
        headers={},
        model="accounts/fireworks/models/test-model",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key="test-key",
    )

    assert headers["Content-Type"] == "application/json"


def test_validate_environment_preserves_explicit_content_type():
    config = FireworksAIConfig()

    headers = config.validate_environment(
        headers={"content-type": "multipart/form-data"},
        model="accounts/fireworks/models/test-model",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key="test-key",
    )

    assert headers["content-type"] == "multipart/form-data"
    assert "Content-Type" not in headers


def test_validate_environment_sets_json_content_type_with_session_affinity():
    config = FireworksAIConfig()

    headers = config.validate_environment(
        headers={},
        model="accounts/fireworks/models/test-model",
        messages=[],
        optional_params={},
        litellm_params={"litellm_session_id": "session-123"},
        api_key="test-key",
    )

    assert headers["Content-Type"] == "application/json"
    assert headers["Authorization"] == "Bearer test-key"
    assert headers["x-session-affinity"] == "session-123"


def test_validate_environment_resolves_api_key_from_env_and_sets_content_type(monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-env-key")
    config = FireworksAIConfig()

    headers = config.validate_environment(
        headers={},
        model="accounts/fireworks/models/test-model",
        messages=[],
        optional_params={},
        litellm_params={},
    )

    assert headers["Authorization"] == "Bearer fw-env-key"
    assert headers["Content-Type"] == "application/json"


def test_validate_environment_raises_without_api_key(monkeypatch):
    for env_var in (
        "FIREWORKS_API_KEY",
        "FIREWORKS_AI_API_KEY",
        "FIREWORKSAI_API_KEY",
        "FIREWORKS_AI_TOKEN",
    ):
        monkeypatch.delenv(env_var, raising=False)
    config = FireworksAIConfig()

    with pytest.raises(ValueError, match="FIREWORKS_API_KEY is not set"):
        config.validate_environment(
            headers={},
            model="accounts/fireworks/models/test-model",
            messages=[],
            optional_params={},
            litellm_params={},
        )


def test_get_fireworks_session_id_prefers_litellm_session_id_over_trace_id():
    assert (
        get_fireworks_session_id(
            {"litellm_session_id": "session-123", "litellm_trace_id": "trace-123"}
        )
        == "session-123"
    )


def test_get_fireworks_session_id_ignores_proxy_generated_session_id():
    """general_settings.missing_session_id: generate stamps a fresh id per request; sending it
    as x-session-affinity would pin every request to a different node."""
    assert (
        get_fireworks_session_id(
            {
                "litellm_session_id": "generated-1",
                "litellm_trace_id": "generated-1",
                "metadata": {"session_id": "generated-1", SESSION_ID_GENERATED_METADATA_KEY: True},
            }
        )
        is None
    )


def test_handle_message_content_with_tool_calls():
    config = FireworksAIConfig()
    message = Message(
        content='{"type": "function", "name": "get_current_weather", "parameters": {"location": "Boston, MA", "unit": "fahrenheit"}}',
        role="assistant",
        tool_calls=None,
        function_call=None,
        provider_specific_fields=None,
    )
    expected_tool_call = ChatCompletionMessageToolCall(
        function=Function(**json.loads(message.content)), id=None, type=None
    )
    tool_calls = [
        {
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
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
        }
    ]
    updated_message = config._handle_message_content_with_tool_calls(
        message, tool_calls
    )
    assert updated_message.tool_calls is not None
    assert len(updated_message.tool_calls) == 1
    assert updated_message.tool_calls[0].function.name == "get_current_weather"
    assert (
        updated_message.tool_calls[0].function.arguments
        == expected_tool_call.function.arguments
    )


def test_get_supported_openai_params_reasoning_effort():
    """Test that reasoning_effort is only included in supported params for models that support it."""
    config = FireworksAIConfig()

    supported_params = config.get_supported_openai_params(
        "fireworks_ai/accounts/fireworks/models/glm-5p1"
    )
    assert "reasoning_effort" in supported_params
    assert "thinking" in supported_params

    unsupported_params = config.get_supported_openai_params(
        "fireworks_ai/accounts/fireworks/models/llama-v3-70b-instruct"
    )
    assert "reasoning_effort" not in unsupported_params
    assert "thinking" not in unsupported_params


def test_get_supported_openai_params_parallel_tool_calls():
    """Test that parallel_tool_calls is included for models that support function calling."""
    config = FireworksAIConfig()

    supported_params = config.get_supported_openai_params(
        "fireworks_ai/accounts/fireworks/models/glm-5p1"
    )
    assert "parallel_tool_calls" in supported_params
    assert "tools" in supported_params
    assert "tool_choice" in supported_params

    unsupported_params = config.get_supported_openai_params(
        "fireworks_ai/accounts/fireworks/models/llama-v3p1-8b-instruct"
    )
    assert "parallel_tool_calls" not in unsupported_params


def test_get_supported_openai_params_short_model_name_resolves_account_prefixed_entry():
    config = FireworksAIConfig()

    supported_params = config.get_supported_openai_params(
        "fireworks_ai/deepseek-v4-pro-0813"
    )

    assert "tool_choice" in supported_params
    assert "reasoning_effort" in supported_params


def test_get_supported_openai_params_preserves_generic_reasoning_fallback():
    config = FireworksAIConfig()

    supported_params = config.get_supported_openai_params(
        "fireworks_ai/accounts/fireworks/models/glm-5p3-flash"
    )

    assert "reasoning_effort" in supported_params


def test_get_supported_openai_params_parallel_tool_calls_without_tool_choice(
    monkeypatch,
):
    """Test that parallel_tool_calls is gated on tools, not tool_choice."""
    config = FireworksAIConfig()
    model = "fireworks_ai/test-tools-without-tool-choice"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {
            "supports_function_calling": True,
            "supports_tool_choice": False,
        },
    )

    supported_params = config.get_supported_openai_params(model)

    assert "tools" in supported_params
    assert "parallel_tool_calls" in supported_params
    assert "tool_choice" not in supported_params


@pytest.mark.parametrize(("alias", "target"), LATEST_ROUTER_ALIAS_TARGETS)
def test_latest_router_alias_accepts_the_same_params_as_the_model_it_points_to(alias: str, target: str) -> None:
    config: Final = FireworksAIConfig()
    alias_params: Final = set(config.get_supported_openai_params(alias))
    target_params: Final = set(config.get_supported_openai_params(target))
    excluded_params: Final = (
        {"reasoning_effort", "reasoning_history", "thinking"}
        if alias == "accounts/fireworks/routers/glm-flash-latest"
        else set()
    )

    assert alias_params - excluded_params == target_params - excluded_params
    assert "tool_choice" in alias_params


def test_get_provider_info_omits_false_supports_reasoning(monkeypatch):
    """Test that Fireworks only overrides supports_reasoning for supported models."""
    config = FireworksAIConfig()
    model = "fireworks_ai/test-reasoning-false"
    monkeypatch.setitem(litellm.model_cost, model, {"supports_reasoning": False})

    info = config.get_provider_info(model)

    assert "supports_reasoning" not in info


@pytest.mark.parametrize(
    "api_base, expected_url_prefix",
    [
        (
            "https://api.fireworks.ai/inference/v1",
            "https://api.fireworks.ai/inference/v1/accounts/",
        ),
        (
            "https://api.fireworks.ai/inference/v1/",
            "https://api.fireworks.ai/inference/v1/accounts/",
        ),
        (
            "https://custom-host.example.com/v1",
            "https://custom-host.example.com/v1/accounts/",
        ),
        (
            "https://custom-host.example.com/api",
            "https://custom-host.example.com/api/v1/accounts/",
        ),
    ],
    ids=["default", "trailing-slash", "custom-with-v1", "custom-without-v1"],
)
def test_get_models_url_no_double_v1(api_base, expected_url_prefix):
    """Ensure get_models never produces a /v1/v1/ URL segment (fixes #23106)."""
    config = FireworksAIConfig()
    account_id = "fireworks"

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "models": [{"name": "accounts/fireworks/models/llama-v3-70b"}]
    }

    with (
        patch(
            "litellm.module_level_client.get", return_value=mock_response
        ) as mock_get,
        patch(
            "litellm.llms.fireworks_ai.chat.transformation.get_secret_str",
            side_effect=lambda key: {
                "FIREWORKS_API_KEY": "test-key",
                "FIREWORKS_API_BASE": api_base,
                "FIREWORKS_ACCOUNT_ID": account_id,
            }.get(key),
        ),
    ):
        result = config.get_models(api_key="test-key", api_base=api_base)

        called_url = mock_get.call_args.kwargs.get("url") or mock_get.call_args[1].get(
            "url", ""
        )
        assert "/v1/v1/" not in called_url, f"Double /v1/ detected in URL: {called_url}"
        assert called_url.startswith(
            expected_url_prefix
        ), f"URL {called_url} does not start with {expected_url_prefix}"
        assert result == ["fireworks_ai/accounts/fireworks/models/llama-v3-70b"]


def test_transform_messages_helper_removes_provider_specific_fields():
    """
    Test that _transform_messages_helper removes provider_specific_fields from messages.
    """
    config = FireworksAIConfig()
    # Simulated messages, as dicts, including provider_specific_fields
    messages = [
        {
            "role": "user",
            "content": "Hello!",
            "provider_specific_fields": {"extra": "should be removed"},
        },
        {
            "role": "assistant",
            "content": "Hi there!",
            "provider_specific_fields": {"more": "remove this"},
        },
        {
            "role": "user",
            "content": "How are you?",
            # no provider_specific_fields
        },
    ]
    # Call helper
    out = config._transform_messages_helper(
        messages, model="fireworks/test", litellm_params={}
    )
    for msg in out:
        assert "provider_specific_fields" not in msg


def test_unmapped_model_fallback_function_calling():
    """Test that a model not in model_cost still defaults to supporting function calling for Fireworks."""
    config = FireworksAIConfig()
    model = "fireworks_ai/unmapped-future-model"
    info = config.get_provider_info(model)
    assert info["supports_function_calling"] is True


def test_transform_messages_helper_strips_thinking_blocks_but_keeps_reasoning_content():
    """Fireworks rejects thinking_blocks but requires reasoning_content to be replayed for reasoning_history."""
    config = FireworksAIConfig()
    messages = [
        {"role": "user", "content": "Translate a poem."},
        {
            "role": "assistant",
            "content": "I can help.",
            "thinking_blocks": [
                {"type": "thinking", "thinking": "internal", "signature": ""}
            ],
            "reasoning_content": "internal",
        },
    ]
    out = config._transform_messages_helper(
        messages, model="accounts/fireworks/models/glm-5p1", litellm_params={}
    )
    assert "thinking_blocks" not in out[1]
    assert out[1]["reasoning_content"] == "internal"
    assert out[1]["content"] == "I can help."


def test_tool_search_reply_sent_to_fireworks_drops_litellm_response_fields():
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
    request = FireworksAIConfig().transform_request(
        model="accounts/fireworks/models/gpt-oss-120b",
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


def test_cache_control_is_stripped_from_the_request_but_kept_on_the_callers_messages():
    hint: Final = {"type": "ephemeral"}
    messages: Final = [
        {"role": "system", "content": [{"type": "text", "text": "a long cached prompt", "cache_control": hint}]},
        {"role": "user", "content": "hi", "cache_control": hint},
    ]
    caller_messages_before: Final = json.dumps(messages)

    request: Final = FireworksAIConfig().transform_request(
        model="accounts/fireworks/models/gpt-oss-120b",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert "cache_control" not in json.dumps(request["messages"])
    assert json.dumps(messages) == caller_messages_before


# -----------------------------------------------------------------------------
# Regression tests for legacy / OpenAPI $ref defs in tool parameters.
#
# Fireworks (like Anthropic) only resolves `$defs` (JSON Schema 2020-12). Tools
# coming from MCP servers (legacy `definitions`) or OpenAPI-derived gateways
# such as AWS AgentCore (`components.schemas`) used to leave dangling `$ref`
# pointers, causing upstream "Error resolving schema reference" failures. See
# https://github.com/BerriAI/litellm/issues/26692.
# -----------------------------------------------------------------------------


def _assert_no_unresolved_refs(parameters: dict) -> None:
    blob = json.dumps(parameters)
    assert "$ref" not in blob, f"unresolved $ref in transformed parameters: {blob}"


def test_transform_tools_inlines_components_schemas_refs():
    """OpenAPI `components.schemas` $refs (AgentCore-style) must be inlined."""
    config = FireworksAIConfig()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "slides_presentations_create",
                "description": "Create a Google Slides presentation",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "body": {"$ref": "#/components/schemas/Presentation"},
                    },
                    "required": ["body"],
                    "components": {
                        "schemas": {
                            "Presentation": {
                                "type": "object",
                                "properties": {
                                    "title": {"type": "string"},
                                    "presentationId": {"type": "string"},
                                },
                            }
                        }
                    },
                },
            },
        }
    ]

    out = config._transform_tools(tools)

    params = out[0]["function"]["parameters"]
    _assert_no_unresolved_refs(params)
    assert params["properties"]["body"] == {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "presentationId": {"type": "string"},
        },
    }
    assert "components" not in params


def test_transform_tools_inlines_legacy_definitions_refs():
    """Legacy draft-04 `definitions` $refs must be inlined."""
    config = FireworksAIConfig()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "create_thing",
                "description": "Create a thing",
                "parameters": {
                    "type": "object",
                    "properties": {"thing": {"$ref": "#/definitions/Thing"}},
                    "definitions": {
                        "Thing": {
                            "type": "object",
                            "properties": {"id": {"type": "string"}},
                        }
                    },
                },
            },
        }
    ]

    out = config._transform_tools(tools)

    params = out[0]["function"]["parameters"]
    _assert_no_unresolved_refs(params)
    assert params["properties"]["thing"] == {
        "type": "object",
        "properties": {"id": {"type": "string"}},
    }
    assert "definitions" not in params


def test_transform_tools_preserves_native_dollar_defs():
    """`$defs` is JSON Schema 2020-12 native; Fireworks resolves it itself."""
    config = FireworksAIConfig()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "native_defs_tool",
                "description": "",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"$ref": "#/$defs/A"}},
                    "$defs": {"A": {"type": "string"}},
                },
            },
        }
    ]

    out = config._transform_tools(tools)

    params = out[0]["function"]["parameters"]
    assert params["$defs"] == {"A": {"type": "string"}}
    assert params["properties"]["a"] == {"$ref": "#/$defs/A"}


def test_transform_tools_skips_non_function_tools():
    """Non-``function`` tools (e.g. provider-native tool types) must pass
    through ``_transform_tools`` untouched -- no ``strict`` pop, no $ref
    inlining, no error.
    """
    config = FireworksAIConfig()
    non_function_tool = {
        "type": "code_interpreter",
        "code_interpreter": {"some": "config"},
    }
    function_tool = {
        "type": "function",
        "function": {
            "name": "create_thing",
            "description": "Create a thing",
            "parameters": {
                "type": "object",
                "properties": {"thing": {"$ref": "#/definitions/Thing"}},
                "definitions": {
                    "Thing": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}},
                    }
                },
            },
            "strict": True,
        },
    }

    out = config._transform_tools([non_function_tool, function_tool])

    # Non-function tool is preserved verbatim.
    assert out[0] == {
        "type": "code_interpreter",
        "code_interpreter": {"some": "config"},
    }
    # Function tool still goes through both transformations: `strict` popped
    # and the legacy $ref inlined.
    assert "strict" not in out[1]["function"]
    inlined = out[1]["function"]["parameters"]
    assert "definitions" not in inlined
    assert inlined["properties"]["thing"] == {
        "type": "object",
        "properties": {"id": {"type": "string"}},
    }


def test_map_response_format_passes_json_schema_through_unchanged():
    """
    json_schema response_format must reach Fireworks unchanged.

    Regression guard for the prior downgrade to {type: json_object, schema: ...}
    which silently dropped `strict` and `name` and disabled grammar-guided
    decoding on the Fireworks side.
    """
    config = FireworksAIConfig()
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "priority_classification",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "priority": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                    }
                },
                "required": ["priority"],
                "additionalProperties": False,
            },
        },
    }

    result = config.map_openai_params(
        {"response_format": response_format},
        {},
        "fireworks_ai/accounts/fireworks/models/qwen3-32b",
        drop_params=False,
    )

    rf = result["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "priority_classification"
    assert rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"] == response_format["json_schema"]["schema"]


def test_map_response_format_json_object_unchanged():
    """
    The plain json_object form keeps working as before.
    """
    config = FireworksAIConfig()
    result = config.map_openai_params(
        {"response_format": {"type": "json_object"}},
        {},
        "fireworks_ai/accounts/fireworks/models/qwen3-32b",
        drop_params=False,
    )
    assert result == {"response_format": {"type": "json_object"}}


def test_transform_request_routes_short_form_router_to_routers_path():
    """A bare router model name ending in -fast must be rewritten to the
    ``accounts/fireworks/routers/`` path, not the default ``models/`` path."""
    config = FireworksAIConfig()
    result = config.transform_request(
        model="glm-5p1-fast",
        messages=[{"role": "user", "content": "Hi"}],
        optional_params={},
        litellm_params={},
        headers={},
    )
    assert result["model"] == "accounts/fireworks/routers/glm-5p1-fast"


def test_transform_request_routes_short_form_model_to_models_path():
    """A bare direct-model name must still be rewritten to the
    ``accounts/fireworks/models/`` path."""
    config = FireworksAIConfig()
    result = config.transform_request(
        model="glm-5p2",
        messages=[{"role": "user", "content": "Hi"}],
        optional_params={},
        litellm_params={},
        headers={},
    )
    assert result["model"] == "accounts/fireworks/models/glm-5p2"


def _make_fireworks_raw_response(body: dict) -> MagicMock:
    mock = MagicMock()
    mock.status_code = 200
    mock.json.return_value = body
    mock.text = json.dumps(body)
    mock.headers = {}
    return mock


_BASE_CHAT_COMPLETION_RESPONSE: dict = {
    "id": "resp-test",
    "object": "chat.completion",
    "created": 1234567890,
    "model": "glm-5p1",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}


def _run_transform_response(response_body: dict) -> ModelResponse:
    config = FireworksAIConfig()
    raw_response = _make_fireworks_raw_response(response_body)
    logging_obj = MagicMock()
    return config.transform_response(
        model="accounts/fireworks/models/glm-5p1",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=logging_obj,
        request_data={},
        messages=[{"role": "user", "content": "Hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
        api_key="test-key",
    )


_REASONING_MODEL = "fireworks_ai/accounts/fireworks/models/glm-5p1"
_NON_REASONING_MODEL = "fireworks_ai/accounts/fireworks/models/llama-v3-70b-instruct"


def test_get_supported_openai_params_includes_all_fireworks_params():
    config = FireworksAIConfig()
    params = config.get_supported_openai_params(_REASONING_MODEL)

    required = [
        "seed",
        "top_logprobs",
        "min_p",
        "typical_p",
        "repetition_penalty",
        "mirostat_target",
        "mirostat_lr",
        "logit_bias",
        "echo",
        "echo_last",
        "ignore_eos",
        "prompt_cache_key",
        "prompt_cache_isolation_key",
        "raw_output",
        "perf_metrics_in_response",
        "return_token_ids",
        "safe_tokenization",
        "service_tier",
        "speculation",
        "prediction",
        "stream_options",
        "sampling_mask",
        "thinking",
        "reasoning_history",
    ]
    missing = [p for p in required if p not in params]
    assert missing == [], f"Missing params: {missing}"


def test_native_openai_params_flow_end_to_end_with_drop_params_false():
    """
    The OpenAI-native params Fireworks supports (seed, top_logprobs, logit_bias,
    prompt_cache_key, service_tier, prediction) previously hit
    ``UnsupportedParamsError`` with ``drop_params=False`` because they were absent
    from ``get_supported_openai_params``. Listing them must let them survive the
    ``get_optional_params`` gate and reach the request, not just appear in the
    supported list. Asserting via ``get_optional_params`` (the real gate) rather
    than ``map_openai_params`` catches a revert of the supported-params additions,
    which a list-membership check would not.
    """
    native = {
        "seed": 42,
        "top_logprobs": 3,
        "logit_bias": {"1": 1},
        "prompt_cache_key": "cache-key",
        "service_tier": "auto",
        "prediction": {"type": "content", "content": "x"},
    }
    optional_params = litellm.get_optional_params(
        model="accounts/fireworks/models/llama-v3-70b-instruct",
        custom_llm_provider="fireworks_ai",
        drop_params=False,
        **native,
    )
    for key, value in native.items():
        assert optional_params.get(key) == value


def test_prompt_truncate_len_correct_name():
    config = FireworksAIConfig()
    params = config.get_supported_openai_params(_REASONING_MODEL)
    assert "prompt_truncate_len" in params
    assert "prompt_truncate_length" not in params

    result = config.map_openai_params(
        {"prompt_truncate_len": 4096},
        {},
        _REASONING_MODEL,
        drop_params=False,
    )
    assert result == {"prompt_truncate_len": 4096}


def test_stream_options_include_usage_auto_injected():
    config = FireworksAIConfig()
    result = config.transform_request(
        model="accounts/fireworks/models/glm-5p1",
        messages=[{"role": "user", "content": "Hi"}],
        optional_params={"stream": True},
        litellm_params={},
        headers={},
    )
    assert result["stream_options"] == {"include_usage": True}


def test_stream_options_not_injected_when_not_streaming():
    config = FireworksAIConfig()
    result = config.transform_request(
        model="accounts/fireworks/models/glm-5p1",
        messages=[{"role": "user", "content": "Hi"}],
        optional_params={},
        litellm_params={},
        headers={},
    )
    assert "stream_options" not in result


def test_stream_options_preserves_user_override():
    config = FireworksAIConfig()
    result = config.transform_request(
        model="accounts/fireworks/models/glm-5p1",
        messages=[{"role": "user", "content": "Hi"}],
        optional_params={"stream": True, "stream_options": {"include_usage": False}},
        litellm_params={},
        headers={},
    )
    assert result["stream_options"]["include_usage"] is False


def test_reasoning_history_in_supported_params():
    config = FireworksAIConfig()
    reasoning_params = config.get_supported_openai_params(_REASONING_MODEL)
    assert "reasoning_history" in reasoning_params

    non_reasoning_params = config.get_supported_openai_params(_NON_REASONING_MODEL)
    assert "reasoning_history" not in non_reasoning_params


def test_thinking_param_passthrough():
    config = FireworksAIConfig()
    thinking = {"type": "disabled"}
    result = config.map_openai_params(
        {"thinking": thinking},
        {},
        _REASONING_MODEL,
        drop_params=False,
    )
    assert result == {"thinking": thinking}


def test_thinking_and_reasoning_effort_conflict_rejected():
    config = FireworksAIConfig()
    with pytest.raises(
        litellm.BadRequestError,
        match="does not support specifying both `thinking` and `reasoning_effort`",
    ):
        config.map_openai_params(
            {
                "thinking": {"type": "enabled", "budget_tokens": 4096},
                "reasoning_effort": "medium",
            },
            {},
            _REASONING_MODEL,
            drop_params=False,
        )


def test_transform_messages_helper_rejects_file_blocks():
    config = FireworksAIConfig()
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_data": "data:application/pdf;base64,JVBERi0xLjQKJSVFT0YK",
                        "filename": "tiny.pdf",
                    },
                },
                {"type": "text", "text": "Describe this"},
            ],
        }
    ]

    with pytest.raises(
        litellm.BadRequestError,
        match="Fireworks AI chat completions does not support file content blocks",
    ):
        config._transform_messages_helper(
            messages, model="accounts/fireworks/models/kimi-k2p6", litellm_params={}
        )


def test_transform_messages_helper_rejects_non_vision_image_inputs():
    config = FireworksAIConfig()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAE="
                    },
                },
            ],
        }
    ]

    with pytest.raises(litellm.BadRequestError, match="does not support image inputs"):
        config._transform_messages_helper(
            messages, model="accounts/fireworks/models/glm-5p2", litellm_params={}
        )


def test_transform_messages_helper_allows_vision_image_inputs():
    config = FireworksAIConfig()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAE="
                    },
                },
            ],
        }
    ]

    out = config._transform_messages_helper(
        messages, model="accounts/fireworks/models/llama-v3p2-11b-vision-instruct", litellm_params={}
    )
    assert out == messages


def test_image_inputs_not_rejected_for_fuzzy_non_vision_match():
    """
    A custom/fine-tuned model id that hyphen-matches a known non-vision model
    (glm-5p2 has supports_vision=False) must not inherit that False via the
    substring fallback and hard-reject valid image_url blocks. The capability
    gate for rejection uses an exact cost-map match; the fuzzy fallback stays a
    soft signal only, so an unmapped vision-capable deployment is not blocked.
    """
    config = FireworksAIConfig()
    custom_model = "accounts/myorg/models/custom-glm-5p2"

    assert config._get_model_cost_capability(custom_model, "supports_vision") is False
    assert (
        config._get_model_cost_capability_exact(custom_model, "supports_vision") is None
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAE="
                    },
                },
            ],
        }
    ]
    out = config._transform_messages_helper(
        messages, model=custom_model, litellm_params={}
    )
    assert out == messages


def test_transform_messages_helper_skips_non_dict_content():
    config = FireworksAIConfig()
    messages = [
        {
            "role": "user",
            "content": ["just a string", {"type": "text", "text": "hello"}],
        }
    ]

    out = config._transform_messages_helper(
        messages, model="accounts/fireworks/models/glm-5p2", litellm_params={}
    )
    assert out == messages


def test_transform_messages_helper_no_transform_inline():
    config = FireworksAIConfig()
    url = "https://example.com/image.jpg"
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": url}],
        }
    ]
    out = config._transform_messages_helper(
        messages, model="accounts/fireworks/models/llama-v3p2-11b-vision-instruct", litellm_params={}
    )
    block = out[0]["content"][0]
    assert block["image_url"] == url
    assert "#transform=inline" not in block["image_url"]


def test_get_provider_info_vision_from_model_cost(monkeypatch):
    config = FireworksAIConfig()

    vision_model = "fireworks_ai/test-vision-from-cost"
    monkeypatch.setitem(
        litellm.model_cost,
        vision_model,
        {"supports_vision": True, "supports_pdf_input": True},
    )
    info = config.get_provider_info(vision_model)
    assert info["supports_vision"] is True
    assert info["supports_pdf_input"] is True

    no_vision_model = "fireworks_ai/test-no-vision-from-cost"
    monkeypatch.setitem(litellm.model_cost, no_vision_model, {})
    info_no_vision = config.get_provider_info(no_vision_model)
    assert info_no_vision.get("supports_vision") is not True
    assert "supports_pdf_input" not in info_no_vision


def test_reasoning_effort_boolean_true_to_medium():
    config = FireworksAIConfig()
    result = config.map_openai_params(
        {"reasoning_effort": True},
        {},
        _REASONING_MODEL,
        drop_params=False,
    )
    assert result["reasoning_effort"] == "medium"


def test_reasoning_effort_boolean_false_to_none():
    config = FireworksAIConfig()
    result = config.map_openai_params(
        {"reasoning_effort": False},
        {},
        _REASONING_MODEL,
        drop_params=False,
    )
    assert result["reasoning_effort"] == "none"


def test_reasoning_effort_string_passthrough():
    config = FireworksAIConfig()
    result = config.map_openai_params(
        {"reasoning_effort": "high"},
        {},
        _REASONING_MODEL,
        drop_params=False,
    )
    assert result["reasoning_effort"] == "high"


def test_reasoning_effort_integer_passthrough():
    config = FireworksAIConfig()
    result = config.map_openai_params(
        {"reasoning_effort": 1000},
        {},
        _REASONING_MODEL,
        drop_params=False,
    )
    assert result["reasoning_effort"] == 1000
    assert isinstance(result["reasoning_effort"], int)


def test_reasoning_effort_dict_from_anthropic_adapter_flattened_to_effort_string():
    config = FireworksAIConfig()
    result = config.map_openai_params(
        {"reasoning_effort": {"effort": "medium", "summary": "detailed"}},
        {},
        _REASONING_MODEL,
        drop_params=False,
    )
    assert result["reasoning_effort"] == "medium"


def test_reasoning_effort_dict_without_effort_key_dropped():
    config = FireworksAIConfig()
    result = config.map_openai_params(
        {"reasoning_effort": {"summary": "detailed"}},
        {},
        _REASONING_MODEL,
        drop_params=False,
    )
    assert "reasoning_effort" not in result


def test_reasoning_effort_auto_dropped_to_model_default():
    config = FireworksAIConfig()
    result = config.map_openai_params(
        {"reasoning_effort": "auto"},
        {},
        _REASONING_MODEL,
        drop_params=False,
    )
    assert "reasoning_effort" not in result


def test_transform_response_captures_perf_metrics():
    body = {
        **_BASE_CHAT_COMPLETION_RESPONSE,
        "perf_metrics": {"prompt-tokens": 10},
    }
    result = _run_transform_response(body)
    assert result._hidden_params["fireworks_perf_metrics"] == {"prompt-tokens": 10}


def test_transform_response_captures_prompt_token_ids():
    body = {
        **_BASE_CHAT_COMPLETION_RESPONSE,
        "prompt_token_ids": [1, 2, 3],
    }
    result = _run_transform_response(body)
    assert result._hidden_params["fireworks_prompt_token_ids"] == [1, 2, 3]


def test_transform_response_captures_raw_output():
    raw_output = {
        "prompt_fragments": [],
        "prompt_token_ids": [],
        "completion": "test",
    }
    body = {
        **_BASE_CHAT_COMPLETION_RESPONSE,
        "choices": [
            {
                **_BASE_CHAT_COMPLETION_RESPONSE["choices"][0],
                "raw_output": raw_output,
            }
        ],
    }
    result = _run_transform_response(body)
    assert result._hidden_params["fireworks_raw_outputs"] == [raw_output]


def test_transform_response_captures_token_ids():
    body = {
        **_BASE_CHAT_COMPLETION_RESPONSE,
        "choices": [
            {
                **_BASE_CHAT_COMPLETION_RESPONSE["choices"][0],
                "token_ids": [4, 5, 6],
            }
        ],
    }
    result = _run_transform_response(body)
    assert result._hidden_params["fireworks_token_ids"] == [[4, 5, 6]]


def test_streaming_surfaces_fireworks_response_fields():
    """
    The Fireworks-specific response fields captured into _hidden_params for
    non-streaming calls must also reach streamed responses. They ride the
    streamed chunks' provider_specific_fields (litellm rebuilds each streamed
    chunk, so per-chunk _hidden_params does not survive): per-choice
    token_ids/raw_output on the content chunk, response-level
    perf_metrics/prompt_token_ids on the final usage chunk. Driving the real
    litellm.completion(stream=True) path also covers the get_model_response_iterator
    wiring; dropping the Fireworks iterator would leave these fields unset.
    """
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    model = "accounts/fireworks/models/llama-v3p1-8b-instruct"
    raw_output = {"completion": "Hi"}
    sse_lines = [
        "data: "
        + json.dumps(
            {
                "id": "stream-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "Hi"},
                        "token_ids": [123],
                        "raw_output": raw_output,
                    }
                ],
            }
        ),
        "data: "
        + json.dumps(
            {
                "id": "stream-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "total_tokens": 6,
                },
                "perf_metrics": {"prompt-tokens": 5},
                "prompt_token_ids": [1, 2, 3],
            }
        ),
        "data: [DONE]",
    ]

    raw_response = MagicMock()
    raw_response.status_code = 200
    raw_response.headers = {}
    raw_response.iter_text = lambda: iter(f"{line}\n" for line in sse_lines)

    client = HTTPHandler()
    with patch.object(client, "post", return_value=raw_response):
        stream = litellm.completion(
            model=f"fireworks_ai/{model}",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            api_key="fw-test-key",
            client=client,
        )
        surfaced: dict = {}
        for chunk in stream:
            fields = getattr(chunk, "provider_specific_fields", None) or {}
            surfaced.update(
                {k: v for k, v in fields.items() if k.startswith("fireworks_")}
            )

    assert surfaced["fireworks_token_ids"] == [[123]]
    assert surfaced["fireworks_raw_outputs"] == [raw_output]
    assert surfaced["fireworks_perf_metrics"] == {"prompt-tokens": 5}
    assert surfaced["fireworks_prompt_token_ids"] == [1, 2, 3]


def test_transform_request_routes_router_slug():
    config = FireworksAIConfig()

    data = config.transform_request(
        model="routers/glm-latest",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert data["model"] == "accounts/fireworks/routers/glm-latest"


def test_transform_request_bare_slug_stays_model():
    config = FireworksAIConfig()

    data = config.transform_request(
        model="glm-4p6",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert data["model"] == "accounts/fireworks/models/glm-4p6"


def test_transform_request_direct_route_passthrough():
    config = FireworksAIConfig()
    model = "accounts/fireworks/models/qwen2p5-coder-7b#accounts/gitlab/deployments/2fb7764c"

    data = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert data["model"] == model


def test_map_extra_body_params_translates_truncate_prompt_tokens():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"truncate_prompt_tokens": 4096}}, _REASONING_MODEL
    )
    assert result == {"prompt_truncate_len": 4096}


def test_map_extra_body_params_truncate_prompt_tokens_native_wins():
    config = FireworksAIConfig()
    top_level = config.map_extra_body_params(
        {"prompt_truncate_len": 2048, "extra_body": {"truncate_prompt_tokens": 4096}},
        _REASONING_MODEL,
    )
    assert top_level == {"prompt_truncate_len": 2048}

    nested = config.map_extra_body_params(
        {"extra_body": {"truncate_prompt_tokens": 4096, "prompt_truncate_len": 2048}},
        _REASONING_MODEL,
    )
    assert nested == {"extra_body": {"prompt_truncate_len": 2048}}


def test_map_extra_body_params_chat_template_kwargs_enable_thinking():
    config = FireworksAIConfig()
    disabled = config.map_extra_body_params(
        {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        _REASONING_MODEL,
    )
    assert disabled == {"reasoning_effort": "none"}

    enabled = config.map_extra_body_params(
        {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
        _REASONING_MODEL,
    )
    assert enabled == {}


def test_map_extra_body_params_chat_template_kwargs_thinking_alias():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"chat_template_kwargs": {"thinking": False}}},
        _REASONING_MODEL,
    )
    assert result == {"reasoning_effort": "none"}


def test_map_extra_body_params_chat_template_kwargs_enable_thinking_wins_over_thinking():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"chat_template_kwargs": {"enable_thinking": True, "thinking": False}}},
        _REASONING_MODEL,
    )
    assert result == {}


def test_map_extra_body_params_chat_template_kwargs_reasoning_budget():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"chat_template_kwargs": {"reasoning_budget": 512}}},
        _REASONING_MODEL,
    )
    assert result == {"reasoning_effort": 512}


def test_map_extra_body_params_chat_template_kwargs_budget_ignored_when_thinking_off():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"chat_template_kwargs": {"enable_thinking": False, "reasoning_budget": 512}}},
        _REASONING_MODEL,
    )
    assert result == {"reasoning_effort": "none"}


def test_map_extra_body_params_chat_template_kwargs_low_effort():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"chat_template_kwargs": {"low_effort": True}}},
        _REASONING_MODEL,
    )
    assert result == {"reasoning_effort": "low"}

    budget_wins = config.map_extra_body_params(
        {"extra_body": {"chat_template_kwargs": {"low_effort": True, "reasoning_budget": 256}}},
        _REASONING_MODEL,
    )
    assert budget_wins == {"reasoning_effort": 256}


def test_map_extra_body_params_chat_template_kwargs_effort_keys_dropped_for_non_reasoning_model():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"chat_template_kwargs": {"reasoning_budget": 512, "low_effort": True}}},
        _NON_REASONING_MODEL,
    )
    assert result == {}


def test_map_extra_body_params_chat_template_kwargs_native_reasoning_effort_wins():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {
            "reasoning_effort": "high",
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        },
        _REASONING_MODEL,
    )
    assert result == {"reasoning_effort": "high"}


def test_map_extra_body_params_chat_template_kwargs_native_thinking_wins():
    config = FireworksAIConfig()
    thinking = {"type": "enabled", "budget_tokens": 4096}
    result = config.map_extra_body_params(
        {
            "thinking": thinking,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
        },
        _REASONING_MODEL,
    )
    assert result == {"thinking": thinking}


def test_map_extra_body_params_chat_template_kwargs_extra_body_thinking_wins():
    config = FireworksAIConfig()
    thinking = {"type": "enabled", "budget_tokens": 4096}
    result = config.map_extra_body_params(
        {"extra_body": {"thinking": thinking, "chat_template_kwargs": {"enable_thinking": False}}},
        _REASONING_MODEL,
    )
    assert result == {"extra_body": {"thinking": thinking}}


def test_map_extra_body_params_chat_template_kwargs_extra_body_reasoning_effort_wins():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}}},
        _REASONING_MODEL,
    )
    assert result == {"extra_body": {"reasoning_effort": "high"}}


def test_map_extra_body_params_chat_template_kwargs_dropped_for_non_reasoning_model():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"chat_template_kwargs": {"enable_thinking": False, "custom_flag": 1}}},
        _NON_REASONING_MODEL,
    )
    assert result == {}


def test_map_extra_body_params_non_dict_chat_template_kwargs_dropped():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"chat_template_kwargs": "enable_thinking"}},
        _REASONING_MODEL,
    )
    assert result == {}


def test_map_extra_body_params_guided_json():
    config = FireworksAIConfig()
    schema = {"type": "object", "properties": {"x": {"type": "string"}}}
    result = config.map_extra_body_params(
        {"extra_body": {"guided_json": schema}}, _REASONING_MODEL
    )
    assert result == {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": schema},
        }
    }


def test_map_extra_body_params_guided_grammar_and_choice():
    config = FireworksAIConfig()
    grammar = config.map_extra_body_params(
        {"extra_body": {"guided_grammar": "root ::= 'hello'"}}, _REASONING_MODEL
    )
    assert grammar == {
        "response_format": {"type": "grammar", "grammar": "root ::= 'hello'"}
    }

    choice = config.map_extra_body_params(
        {"extra_body": {"guided_choice": ["yes", "no"]}}, _REASONING_MODEL
    )
    assert choice == {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "choice",
                "schema": {"type": "string", "enum": ["yes", "no"]},
            },
        }
    }


def test_map_extra_body_params_guided_native_response_format_wins():
    config = FireworksAIConfig()
    top_level = config.map_extra_body_params(
        {
            "response_format": {"type": "json_object"},
            "extra_body": {"guided_json": {"type": "object"}},
        },
        _REASONING_MODEL,
    )
    assert top_level == {"response_format": {"type": "json_object"}}

    nested_format = {"type": "json_object"}
    nested = config.map_extra_body_params(
        {"extra_body": {"guided_json": {"type": "object"}, "response_format": nested_format}},
        _REASONING_MODEL,
    )
    assert nested == {"extra_body": {"response_format": nested_format}}


def test_map_extra_body_params_top_level_response_format_beats_nested():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {
            "response_format": {"type": "json_object"},
            "extra_body": {
                "guided_json": {"type": "object"},
                "response_format": {"type": "json_schema", "json_schema": {"schema": {}}},
            },
        },
        _REASONING_MODEL,
    )
    assert result == {"response_format": {"type": "json_object"}}


def test_map_extra_body_params_multiple_guided_params_priority_order():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"guided_grammar": "root ::= 'x'", "guided_json": {"type": "object"}}},
        _REASONING_MODEL,
    )
    assert result == {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": {"type": "object"}},
        }
    }


@pytest.mark.parametrize(
    "param,value",
    [
        ("stop_token_ids", [1, 2]),
        ("include_stop_str_in_output", True),
        ("skip_special_tokens", False),
        ("spaces_between_special_tokens", True),
        ("best_of", 2),
        ("use_beam_search", True),
        ("guided_decoding_backend", "outlines"),
        ("guided_regex", "[0-9]+"),
        ("add_generation_prompt", True),
        ("continue_final_message", True),
        ("add_special_tokens", False),
        ("detokenize", True),
        ("allowed_token_ids", [1]),
        ("bad_words", ["foo"]),
        ("include_reasoning", False),
        ("nvext", {"verbosity": 1}),
    ],
)
def test_map_extra_body_params_strips_unsupported_nim_vllm_params(param, value, caplog):
    import logging

    config = FireworksAIConfig()
    with caplog.at_level(logging.DEBUG):
        result = config.map_extra_body_params(
            {"extra_body": {param: value}}, _REASONING_MODEL
        )
    assert result == {}
    assert param in caplog.text


def test_map_extra_body_params_preserves_unknown_passthrough():
    config = FireworksAIConfig()
    result = config.map_extra_body_params(
        {"extra_body": {"top_k": 40, "some_future_param": "x", "truncate_prompt_tokens": 100}},
        _REASONING_MODEL,
    )
    assert result == {
        "prompt_truncate_len": 100,
        "extra_body": {"top_k": 40, "some_future_param": "x"},
    }


def test_map_extra_body_params_no_extra_body():
    config = FireworksAIConfig()
    assert config.map_extra_body_params({}, _REASONING_MODEL) == {}
    unchanged = {"temperature": 0.5, "extra_body": None}
    assert config.map_extra_body_params(unchanged, _REASONING_MODEL) == unchanged


def test_nim_vllm_extras_translated_end_to_end_in_request_body():
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    model = "accounts/fireworks/models/glm-5p1"
    body = {
        "id": "chat-1",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hi"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    raw_response = MagicMock()
    raw_response.status_code = 200
    raw_response.headers = {}
    raw_response.text = json.dumps(body)
    raw_response.json = lambda: body

    client = MagicMock(spec=HTTPHandler)
    client.post.return_value = raw_response
    litellm.completion(
        model=f"fireworks_ai/{model}",
        messages=[{"role": "user", "content": "hi"}],
        api_key="fw-test-key",
        client=client,
        truncate_prompt_tokens=4096,
        chat_template_kwargs={"enable_thinking": False},
        min_tokens=10,
        include_reasoning=False,
        top_k=40,
    )

    request_body = json.loads(client.post.call_args.kwargs["data"])
    assert request_body["prompt_truncate_len"] == 4096
    assert "truncate_prompt_tokens" not in request_body
    assert request_body["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in request_body
    assert "include_reasoning" not in request_body
    assert request_body["min_tokens"] == 10
    assert request_body["top_k"] == 40




def test_streaming_preserves_selected_model_for_private_accounting():
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    requested_route = (
        "accounts/fireworks/routers/firerouter/"
        "kimi-k3/deepseek-v4-pro-0813/deepseek-v4-flash-0731"
    )
    selected_model = "deepseek-v4-flash-0731"
    sse_lines = [
        "data: "
        + json.dumps(
            {
                "id": "stream-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": selected_model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "Hi"},
                    }
                ],
            }
        ),
        "data: "
        + json.dumps(
            {
                "id": "stream-1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": selected_model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "total_tokens": 6,
                },
            }
        ),
        "data: [DONE]",
    ]

    raw_response = MagicMock()
    raw_response.status_code = 200
    raw_response.headers = {}
    raw_response.iter_text = lambda: iter(f"{line}\n" for line in sse_lines)

    client = HTTPHandler()
    with patch.object(client, "post", return_value=raw_response):
        stream = litellm.completion(
            model=f"fireworks_ai/{requested_route}",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            api_key="test-key",
            client=client,
        )
        chunks = list(stream)

    assert chunks
    assert {chunk.model for chunk in chunks} == {requested_route}
    assert {
        chunk._hidden_params.get("provider_response_model") for chunk in chunks
    } == {selected_model}

    assembled = litellm.stream_chunk_builder(chunks=chunks)
    assert assembled is not None
    assert assembled.model == requested_route
    assert assembled._hidden_params["provider_response_model"] == selected_model
    selected_model_info = litellm.model_cost[f"fireworks_ai/{selected_model}"]
    expected_cost = (
        5 * selected_model_info["input_cost_per_token"]
        + selected_model_info["output_cost_per_token"]
    )
    assert litellm.completion_cost(
        completion_response=assembled,
        custom_llm_provider="fireworks_ai",
    ) == pytest.approx(expected_cost)


@pytest.mark.parametrize(
    "model, expected",
    [
        ("deepseek-r1", "fireworks_ai/accounts/fireworks/models/deepseek-r1"),
        ("glm-5p3-fast", "fireworks_ai/accounts/fireworks/routers/glm-5p3-fast"),
        ("auto", "fireworks_ai/accounts/fireworks/routers/auto"),
        ("accounts/fireworks/models/deepseek-r1", "fireworks_ai/accounts/fireworks/models/deepseek-r1"),
    ],
)
def test_get_model_cost_key_resolves_short_names_to_long_keys(model: str, expected: str) -> None:
    assert FireworksAIConfig().get_model_cost_key(model) == expected


_LISTED_ROUTERS = ("auto", "auto-instant", "firerouter")


@pytest.mark.parametrize("router", _LISTED_ROUTERS)
def test_listed_router_short_name_resolves_to_its_catalog_row_and_accepts_tool_choice_and_reasoning(
    router: str,
) -> None:
    info = litellm.get_model_info(model=f"fireworks_ai/{router}")
    params = FireworksAIConfig().get_supported_openai_params(router)

    assert info["key"] == f"fireworks_ai/accounts/fireworks/routers/{router}"
    assert {"tools", "tool_choice", "reasoning_effort"} <= set(params), params


@pytest.mark.parametrize(
    "router",
    [
        "firerouter/opus",
        "firerouter/auto",
        "firerouter/auto-instant",
        "firerouter/kimi-k3/glm-5p3",
        "fireworks_ai/firerouter/opus",
        "accounts/fireworks/routers/firerouter/opus",
    ],
)
def test_custom_firerouter_id_accepts_the_same_tool_choice_and_reasoning_params_as_firerouter(router: str) -> None:
    params: Final = FireworksAIConfig().get_supported_openai_params(router)

    assert {"tools", "tool_choice", "reasoning_effort"} <= set(params), params


@pytest.mark.parametrize("model", ["ultramarine-1-flash", "ultramarine-1-flash-us"])
def test_ultramarine_1_flash_accepts_tools_and_tool_choice(model: str) -> None:
    params: Final = litellm.get_optional_params(
        model=f"accounts/fireworks/models/{model}",
        custom_llm_provider="fireworks_ai",
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        tool_choice="auto",
    )

    assert [tool["function"]["name"] for tool in params["tools"]] == ["get_weather"]
    assert params["tool_choice"] == "auto"


@pytest.mark.parametrize("model", ["firerouter-v2", "models/firerouter-opus", "routers/firerouter-opus"])
def test_names_that_only_start_with_firerouter_do_not_inherit_the_firerouter_row(model: str) -> None:
    params: Final = FireworksAIConfig().get_supported_openai_params(model)

    assert "tool_choice" not in params, params


class _RecordingChatHandler:
    def __init__(self, reply: dict[str, object]) -> None:
        self.reply: Final = reply
        self.request_body: dict[str, object] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.request_body = json.loads(request.content)
        return httpx.Response(200, json=self.reply, request=request)


@pytest.mark.parametrize("router", _LISTED_ROUTERS)
def test_listed_router_request_is_sent_to_the_router_resource_and_billed_at_the_served_models_rate(router: str) -> None:
    served_model: Final = "glm-5p3-flash"
    handler: Final = _RecordingChatHandler(
        {
            "id": f"chat-{router}",
            "object": "chat.completion",
            "created": 1,
            "model": served_model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 23, "completion_tokens": 41, "total_tokens": 64},
        }
    )

    response: Final = litellm.completion(
        model=f"fireworks_ai/{router}",
        messages=[{"role": "user", "content": "ping"}],
        api_key="fw-test-key",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler))),
    )

    served_info: Final = litellm.model_cost[f"fireworks_ai/{served_model}"]
    expected_cost: Final = 23 * served_info["input_cost_per_token"] + 41 * served_info["output_cost_per_token"]
    assert handler.request_body is not None
    assert handler.request_body["model"] == f"accounts/fireworks/routers/{router}"
    assert expected_cost > 0
    assert response._hidden_params["response_cost"] == pytest.approx(expected_cost)


def test_map_openai_params_tool_choice():
    # Test case 1: tool_choice is "required"
    result = fireworks.map_openai_params(
        {"tool_choice": "required"}, {}, "some_model", drop_params=False
    )
    assert result == {"tool_choice": "any"}

    # Test case 2: tool_choice is "auto"
    result = fireworks.map_openai_params(
        {"tool_choice": "auto"}, {}, "some_model", drop_params=False
    )
    assert result == {"tool_choice": "auto"}

    # Test case 3: tool_choice is not present
    result = fireworks.map_openai_params(
        {"some_other_param": "value"}, {}, "some_model", drop_params=False
    )
    assert result == {}

    # Test case 4: tool_choice is None
    result = fireworks.map_openai_params(
        {"tool_choice": None}, {}, "some_model", drop_params=False
    )
    assert result == {"tool_choice": None}


def test_map_response_format():
    """
    json_schema response_format is passed through to Fireworks unchanged.

    Fireworks accepts the OpenAI strict json_schema shape natively. The earlier
    downgrade to {type: json_object, schema: ...} silently dropped `strict` and
    `name`, producing a request that Fireworks treats as "any valid JSON" per
    its docs, disabling grammar-guided decoding.

    Ref: https://docs.fireworks.ai/structured-responses/structured-response-formatting
    """
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "schema": {
                "properties": {"result": {"type": "boolean"}},
                "required": ["result"],
                "type": "object",
            },
            "name": "BooleanResponse",
            "strict": True,
        },
    }
    result = fireworks.map_openai_params(
        {"response_format": response_format}, {}, "some_model", drop_params=False
    )
    assert result == {"response_format": response_format}


def test_get_supported_openai_params_transcription_returns_none():
    # Fireworks AI deprecated audio transcription on 2026-06-10; the endpoint
    # is decommissioned. Returning None (not chat-completion params) signals
    # to callers that transcription is unsupported for this provider.
    result = get_supported_openai_params(
        model="fireworks_ai/accounts/fireworks/models/whisper-v3",
        custom_llm_provider="fireworks_ai",
        request_type="transcription",
    )
    assert result is None


@pytest.mark.parametrize(
    "content, expected_url",
    [
        (
            {"image_url": "http://example.com/image.png"},
            "http://example.com/image.png",
        ),
        (
            {"image_url": {"url": "http://example.com/image.png"}},
            {"url": "http://example.com/image.png"},
        ),
        (
            {"image_url": "data:image/png;base64,iVBORw0KGgo="},
            "data:image/png;base64,iVBORw0KGgo=",
        ),
        (
            {"image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ=="}},
            {"url": "data:image/jpeg;base64,/9j/4AAQ=="},
        ),
        (
            {"image_url": "Data:image/png;base64,iVBORw0KGgo="},
            "Data:image/png;base64,iVBORw0KGgo=",
        ),
    ],
)
def test_transform_inline_no_longer_added(content, expected_url):
    image_block = {"type": "image_url", **content}
    messages = [{"role": "user", "content": [image_block]}]

    result = litellm.FireworksAIConfig()._transform_messages_helper(
        messages=messages,
        model=VISION_MODEL,
        litellm_params={},
    )
    result_image_block = result[0]["content"][0]
    if isinstance(expected_url, str):
        assert result_image_block["image_url"] == expected_url
    else:
        assert result_image_block["image_url"]["url"] == expected_url["url"]


@pytest.mark.parametrize(
    "is_disabled",
    [True, False],
)
def test_global_disable_flag_no_longer_adds_transform_inline(is_disabled):
    url = "http://example.com/image.png"
    litellm.disable_add_transform_inline_image_block = is_disabled
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": url}],
        }
    ]
    result = litellm.FireworksAIConfig()._transform_messages_helper(
        messages=messages,
        model=VISION_MODEL,
        litellm_params={},
    )
    assert result[0]["content"][0]["image_url"] == url
    litellm.disable_add_transform_inline_image_block = False  # Reset for other tests


fireworks = FireworksAIConfig()


VISION_MODEL = next(
    key.removeprefix("fireworks_ai/")
    for key, info in litellm.model_cost.items()
    if key.startswith("fireworks_ai/accounts/fireworks/models/") and info.get("supports_vision") is True
)


_CHAT_REPLY: Final = {
    "id": "chat-1",
    "object": "chat.completion",
    "created": 1,
    "model": "accounts/fireworks/models/llama-v3p1-8b-instruct",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
}
_FIREWORKS_BASE: Final = "https://api.fireworks.ai/inference/v1"
_MODELS_URL: Final = f"{_FIREWORKS_BASE}/accounts/acct/models"


def _complete_against_reply(reply: object) -> ModelResponse:
    return litellm.completion(
        model="fireworks_ai/accounts/fireworks/models/llama-v3p1-8b-instruct",
        messages=[{"role": "user", "content": "ping"}],
        api_key="fw-test-key",
        client=HTTPHandler(
            client=httpx.Client(
                transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply, request=request))
            )
        ),
    )


def test_completion_keeps_unmodelled_reply_fields_and_nested_fireworks_metrics() -> None:
    perf_metrics: Final = {"ttft": 0.1, "per_stage": [{"name": "prefill", "ms": None}]}

    response: Final = _complete_against_reply(
        {
            **_CHAT_REPLY,
            "system_fingerprint": None,
            "service_tier": "default",
            "x-trace": {"spans": [1, 2]},
            "perf_metrics": perf_metrics,
            "prompt_token_ids": [7, 8, 9],
        }
    )

    assert response.model == "fireworks_ai/accounts/fireworks/models/llama-v3p1-8b-instruct"
    assert response.choices[0].message.content == "pong"
    assert response.model_dump()["service_tier"] == "default"
    assert response.model_dump()["x-trace"] == {"spans": [1, 2]}
    assert response._hidden_params["fireworks_perf_metrics"] == perf_metrics
    assert response._hidden_params["fireworks_prompt_token_ids"] == [7, 8, 9]


@pytest.mark.parametrize(
    "reply",
    [pytest.param([_CHAT_REPLY], id="list"), pytest.param("pong", id="string"), pytest.param(7, id="number")],
)
def test_completion_with_non_object_reply_raises_api_connection_error(reply: object) -> None:
    with pytest.raises(litellm.APIConnectionError):
        _complete_against_reply(reply)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param(
            {"models": [{"name": "accounts/acct/models/a", "state": {"ready": [True]}}, {"name": "b"}], "totalSize": 2},
            ["fireworks_ai/accounts/acct/models/a", "fireworks_ai/b"],
            id="listed-models",
        ),
        pytest.param({"models": []}, [], id="empty-list"),
        pytest.param({"models": ""}, [], id="models-empty-string"),
        pytest.param({"models": {}}, [], id="models-empty-object"),
        pytest.param({"models": [{"name": ""}]}, ["fireworks_ai/"], id="empty-name"),
    ],
)
def test_get_models_prefixes_each_listed_name(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, body: dict[str, object], expected: list[str]
) -> None:
    monkeypatch.setenv("FIREWORKS_ACCOUNT_ID", "acct")
    respx_mock.get(_MODELS_URL).respond(200, json=body)

    assert FireworksAIConfig().get_models(api_key="fw-test-key", api_base=_FIREWORKS_BASE) == expected


@pytest.mark.parametrize(
    ("body", "missing_key"),
    [
        pytest.param({"data": []}, "models", id="no-models-key"),
        pytest.param({"models": [{"name": "a"}, {"id": "b"}]}, "name", id="entry-without-name"),
    ],
)
def test_get_models_raises_key_error_for_missing_field(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, body: dict[str, object], missing_key: str
) -> None:
    monkeypatch.setenv("FIREWORKS_ACCOUNT_ID", "acct")
    respx_mock.get(_MODELS_URL).respond(200, json=body)

    with pytest.raises(KeyError, match=missing_key):
        FireworksAIConfig().get_models(api_key="fw-test-key", api_base=_FIREWORKS_BASE)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param([{"name": "a"}], id="top-level-list"),
        pytest.param({"models": None}, id="models-null"),
        pytest.param({"models": ["a"]}, id="entry-not-an-object"),
        pytest.param({"models": [{"name": 7}]}, id="name-not-a-string"),
    ],
)
def test_get_models_rejects_malformed_listing(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, body: object
) -> None:
    monkeypatch.setenv("FIREWORKS_ACCOUNT_ID", "acct")
    respx_mock.get(_MODELS_URL).respond(200, json=body)

    with pytest.raises(ValidationError):
        FireworksAIConfig().get_models(api_key="fw-test-key", api_base=_FIREWORKS_BASE)


def _fireworks_chat_client() -> MagicMock:
    body: Final = {
        "id": "chat-user-attribution",
        "object": "chat.completion",
        "created": 1,
        "model": "accounts/fireworks/models/kimi-k3",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    raw_response: Final = MagicMock()
    raw_response.status_code = 200
    raw_response.headers = {}
    raw_response.text = json.dumps(body)
    raw_response.json = lambda: body
    client: Final = MagicMock(spec=HTTPHandler)
    client.post.return_value = raw_response
    return client


@pytest.mark.parametrize(
    "call_kwargs, expected_user",
    [
        pytest.param(
            {"fireworks_forward_user_id": True, "metadata": {"user_api_key_user_id": "dev-alice"}},
            "dev-alice",
            id="opted-in-sends-litellm-user-id",
        ),
        pytest.param(
            {"fireworks_forward_user_id": True, "metadata": {"user_api_key_user_id": "dev-alice"}, "user": "caller"},
            "dev-alice",
            id="litellm-user-id-replaces-caller-user",
        ),
        pytest.param(
            {"fireworks_forward_user_id": True, "litellm_metadata": {"user_api_key_user_id": "dev-bob"}},
            "dev-bob",
            id="reads-litellm-metadata",
        ),
        pytest.param(
            {
                "fireworks_forward_user_id": True,
                "metadata": {"tags": ["caller-tag"]},
                "litellm_metadata": {"user_api_key_user_id": "dev-bob"},
            },
            "dev-bob",
            id="reads-litellm-metadata-next-to-caller-metadata",
        ),
        pytest.param(
            {"fireworks_forward_user_id": True, "metadata": {"user_api_key_user_id": ""}, "user": "caller"},
            "caller",
            id="empty-litellm-user-id-keeps-caller-user",
        ),
        pytest.param(
            {"fireworks_forward_user_id": True, "metadata": {"user_api_key_user_id": None}, "user": "caller"},
            "caller",
            id="no-litellm-user-id-keeps-caller-user",
        ),
        pytest.param(
            {"fireworks_forward_user_id": True, "metadata": {"user_api_key_user_id": None}},
            None,
            id="no-litellm-user-id-sends-no-user",
        ),
        pytest.param(
            {"metadata": {"user_api_key_user_id": "dev-alice"}, "user": "caller"},
            "caller",
            id="not-opted-in-keeps-caller-user",
        ),
        pytest.param(
            {"metadata": {"user_api_key_user_id": "dev-alice"}},
            None,
            id="not-opted-in-sends-no-user",
        ),
        pytest.param(
            {"fireworks_forward_user_id": "true", "metadata": {"user_api_key_user_id": "dev-alice"}},
            None,
            id="non-bool-flag-is-off",
        ),
        pytest.param(
            {
                "fireworks_forward_user_id": True,
                "metadata": {"user_api_key_user_id": "dev-alice"},
                "extra_body": {"user": "dev-bob", "prompt_cache_max_len": 1},
            },
            "dev-alice",
            id="litellm-user-id-replaces-extra-body-user",
        ),
        pytest.param(
            {"metadata": {"user_api_key_user_id": "dev-alice"}, "extra_body": {"user": "dev-bob"}},
            "dev-bob",
            id="not-opted-in-keeps-extra-body-user",
        ),
    ],
)
def test_completion_forwards_litellm_user_id_as_user(call_kwargs: dict[str, object], expected_user: str | None) -> None:
    client: Final = _fireworks_chat_client()
    litellm.completion(
        model="fireworks_ai/accounts/fireworks/models/kimi-k3",
        messages=[{"role": "user", "content": "hi"}],
        api_key="fw-test-key",
        client=client,
        **call_kwargs,
    )
    request_body: Final = json.loads(client.post.call_args.kwargs["data"])
    assert request_body.get("user") == expected_user
    assert "fireworks_forward_user_id" not in request_body


def test_completion_forwards_litellm_user_id_when_streaming() -> None:
    client: Final = _fireworks_chat_client()
    client.post.return_value.iter_text = lambda: iter(())
    litellm.completion(
        model="fireworks_ai/accounts/fireworks/models/kimi-k3",
        messages=[{"role": "user", "content": "hi"}],
        api_key="fw-test-key",
        client=client,
        stream=True,
        fireworks_forward_user_id=True,
        metadata={"user_api_key_user_id": "dev-alice"},
    )
    request_body: Final = json.loads(client.post.call_args.kwargs["data"])
    assert request_body["user"] == "dev-alice"
    assert request_body["stream"] is True


FIREWORKS_API_BASE: Final = "https://api.fireworks.ai/inference/v1"


def _mock_fireworks_vision_completion(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(f"{FIREWORKS_API_BASE}/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": VISION_MODEL,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("disable_add_transform_inline_image_block", [True, False])
def test_document_inlining_example(
    respx_mock: respx.MockRouter, disable_add_transform_inline_image_block: bool
) -> None:
    route: Final = _mock_fireworks_vision_completion(respx_mock)
    content: Final = [
        {
            "type": "image_url",
            "image_url": {"url": "https://storage.googleapis.com/fireworks-public/test/sample_resume.pdf"},
        },
        {"type": "text", "text": "What are the candidate's BA and MBA GPAs?"},
    ]

    litellm.completion(
        model=f"fireworks_ai/{VISION_MODEL}",
        messages=[{"role": "user", "content": json.loads(json.dumps(content))}],
        disable_add_transform_inline_image_block=disable_add_transform_inline_image_block,
        api_key="fireworks-test-key",
        api_base=FIREWORKS_API_BASE,
    )

    assert json.loads(route.calls.last.request.content)["messages"] == [{"role": "user", "content": content}]


@pytest.mark.respx(assert_all_called=True)
def test_global_disable_flag_with_transform_messages_helper(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_add_transform_inline_image_block", True)
    route: Final = _mock_fireworks_vision_completion(respx_mock)
    content: Final = [
        {"type": "text", "text": "What's in this image?"},
        {
            "type": "image_url",
            "image_url": {
                "url": "https://awsmp-logos.s3.amazonaws.com/seller-xw5kijmvmzasy/c233c9ade2ccb5491072ae232c814942.png"
            },
        },
    ]

    litellm.completion(
        model=f"fireworks_ai/{VISION_MODEL}",
        messages=[{"role": "user", "content": json.loads(json.dumps(content))}],
        api_key="fireworks-test-key",
        api_base=FIREWORKS_API_BASE,
    )

    assert json.loads(route.calls.last.request.content)["messages"] == [{"role": "user", "content": content}]


def _warnings_naming(caplog: pytest.LogCaptureFixture, param: str) -> tuple[str, ...]:
    return tuple(
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and f"Dropping {param}=" in r.getMessage()
    )


def test_chat_template_kwargs_effort_dropped_for_non_reasoning_model_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        FireworksAIConfig().map_extra_body_params(
            {"extra_body": {"chat_template_kwargs": {"reasoning_budget": 512}}},
            _NON_REASONING_MODEL,
        )

    warnings: Final = _warnings_naming(caplog, "chat_template_kwargs")
    assert len(warnings) == 1
    assert "'reasoning_budget': 512" in warnings[0]
    assert "llama-v3-70b-instruct" in warnings[0]


def test_chat_template_kwargs_thinking_off_for_non_reasoning_model_does_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        FireworksAIConfig().map_extra_body_params(
            {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
            _NON_REASONING_MODEL,
        )

    assert _warnings_naming(caplog, "chat_template_kwargs") == ()


_CODEX_DEVELOPER_MESSAGE_AFTER_A_USER_TURN: Final = (
    {"role": "system", "content": "You are Codex"},
    {"role": "user", "content": "Hi there"},
    {"role": "developer", "content": "Answer with exactly one word."},
    {"role": "user", "content": "What is the capital of France?"},
)


def test_translate_developer_role_keeps_a_later_developer_message_in_place_for_an_undeclared_fireworks_model() -> None:
    messages: Final = FireworksAIConfig().translate_developer_role_to_system_role(
        messages=_CODEX_DEVELOPER_MESSAGE_AFTER_A_USER_TURN,
        model="accounts/fireworks/models/unlisted-model",
        custom_llm_provider="fireworks_ai",
        api_base=None,
        model_info=None,
    )

    assert list(messages) == [
        {"role": "system", "content": "You are Codex"},
        {"role": "user", "content": "Hi there"},
        {"role": "system", "content": "Answer with exactly one word."},
        {"role": "user", "content": "What is the capital of France?"},
    ]


def test_translate_developer_role_leaves_a_leading_system_and_developer_pair_unmerged_for_an_undeclared_model() -> None:
    messages: Final = FireworksAIConfig().translate_developer_role_to_system_role(
        messages=[
            {"role": "system", "content": "You are Codex"},
            {"role": "developer", "content": "Answer with exactly one word."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        model="accounts/fireworks/models/unlisted-model",
        custom_llm_provider="fireworks_ai",
        api_base=None,
        model_info=None,
    )

    assert list(messages) == [
        {"role": "system", "content": "You are Codex"},
        {"role": "system", "content": "Answer with exactly one word."},
        {"role": "user", "content": "What is the capital of France?"},
    ]


@pytest.mark.parametrize("model", ["qwen3p8-max", "accounts/fireworks/models/qwen3p8-max"])
def test_translate_developer_role_hoists_a_later_developer_message_for_the_system_first_qwen3p8_model(
    local_model_cost_map: None, model: str
) -> None:
    messages: Final = FireworksAIConfig().translate_developer_role_to_system_role(
        messages=_CODEX_DEVELOPER_MESSAGE_AFTER_A_USER_TURN,
        model=model,
        custom_llm_provider="fireworks_ai",
        api_base=None,
        model_info=None,
    )

    assert list(messages) == [
        {"role": "system", "content": "You are Codex\n\nAnswer with exactly one word."},
        {"role": "user", "content": "Hi there"},
        {"role": "user", "content": "What is the capital of France?"},
    ]


@pytest.mark.parametrize(
    ("deployment_declared", "expected_roles"),
    [(False, ["system", "user", "user"]), (True, ["system", "user", "system", "user"])],
)
def test_translate_developer_role_follows_the_deployment_model_info_over_the_cost_map(
    declare_mid_conversation_system: Callable[[str, bool], None], deployment_declared: bool, expected_roles: list[str]
) -> None:
    declare_mid_conversation_system("fireworks_ai/accounts/fireworks/models/shared-backend", not deployment_declared)
    messages: Final = FireworksAIConfig().translate_developer_role_to_system_role(
        messages=_CODEX_DEVELOPER_MESSAGE_AFTER_A_USER_TURN,
        model="accounts/fireworks/models/shared-backend",
        custom_llm_provider="fireworks_ai",
        api_base=None,
        model_info={"id": "deployment-a", "supports_mid_conversation_system": deployment_declared},
    )

    assert [message["role"] for message in messages] == expected_roles


def test_fireworks_request_rewrites_tools_without_touching_the_callers_tool() -> None:
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "create_thing",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"thing": {"$ref": "#/definitions/Thing"}},
                    "definitions": {"Thing": {"type": "object", "properties": {"id": {"type": "string"}}}},
                },
            },
        }
    ]
    tools_before: Final = copy.deepcopy(tools)

    request: Final = FireworksAIConfig().transform_request(
        model="accounts/fireworks/models/gpt-oss-120b",
        messages=[{"role": "user", "content": "Make a thing"}],
        optional_params={"tools": tools},
        litellm_params={},
        headers={},
    )

    assert request["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "create_thing",
                "parameters": {
                    "type": "object",
                    "properties": {"thing": {"type": "object", "properties": {"id": {"type": "string"}}}},
                },
            },
        }
    ]
    assert tools == tools_before


def test_firerouter_reported_cost_is_billed_as_is_and_served_model_header_is_kept(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "cost_discount_config", {"fireworks_ai": 0.5})
    raw: Final = httpx.Response(
        status_code=200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "glm-5p3-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": 0.004},
        },
        headers={"x-firerouter-served-model": "glm-5p3-flash"},
        request=httpx.Request("POST", "https://api.fireworks.ai/inference/v1/chat/completions"),
    )
    response: Final = FireworksAIConfig().transform_response(
        model="accounts/fireworks/routers/auto",
        raw_response=raw,
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert response.hidden_params["additional_headers"]["llm_provider-x-firerouter-served-model"] == "glm-5p3-flash"
    assert (
        response_cost_calculator(
            response_object=response,
            model="accounts/fireworks/routers/auto",
            custom_llm_provider="fireworks_ai",
            call_type="completion",
            optional_params={},
        )
        == 0.004
    )


def _message_from_provider(message: dict[str, object]) -> Message:
    choice: Final = {"index": 0, "message": {"role": "assistant", **message}, "finish_reason": "stop"}
    return _run_transform_response({**_BASE_CHAT_COMPLETION_RESPONSE, "choices": [choice]}).choices[0].message


@pytest.mark.parametrize(
    ("content", "expected_content", "expected_reasoning"),
    [
        ("<think>The user is asking</think>**1,081**", "**1,081**", "The user is asking"),
        ("<think>line 1\nline 2</think>\n\nanswer", "\n\nanswer", "line 1\nline 2"),
        ("\n <think>a</think>b", "\n b", "a"),
        ("<think>a</think>b<think>c</think>d", "b<think>c</think>d", "a"),
        ("<think>a</think><think>b</think>c", "<think>b</think>c", "a"),
        ("<think>a<think>b</think>c</think>d", "c</think>d", "a<think>b"),
        ("<think>never closed", "", "never closed"),
        ("<think></think>answer", "answer", None),
    ],
)
def test_transform_response_moves_think_blocks_to_reasoning_content(
    content: str, expected_content: str, expected_reasoning: str | None
):
    message: Final = _message_from_provider({"content": content})

    assert message.content == expected_content
    assert message.get("reasoning_content") == expected_reasoning


@pytest.mark.parametrize(
    "provider_message",
    [
        {"content": "  plain answer, 1 < 2\n"},
        {"content": "plain answer", "reasoning_content": "provider reasoning"},
        {"content": "<think>inline</think>answer", "reasoning_content": "provider reasoning"},
        {"content": "answer <think>quoted</think> end"},
        {"content": "answer <think>never closed"},
        {"content": None},
    ],
)
def test_transform_response_leaves_other_messages_untouched(provider_message: dict[str, object]):
    message: Final = _message_from_provider(provider_message)

    assert message.model_dump() == Message(role="assistant", **provider_message).model_dump()


def test_transform_response_keeps_think_tags_inside_tool_call_arguments():
    arguments: Final = json.dumps({"text": "<think>a</think>b"})
    body: Final = {
        **_BASE_CHAT_COMPLETION_RESPONSE,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps({"name": "write", "arguments": arguments})},
                "finish_reason": "stop",
            }
        ],
    }
    response: Final = FireworksAIConfig().transform_response(
        model="accounts/fireworks/models/glm-5p1",
        raw_response=_make_fireworks_raw_response(body),
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "Hi"}],
        optional_params={"tools": [{"type": "function", "function": {"name": "write"}}]},
        litellm_params={},
        encoding=None,
    )

    assert response.choices[0].message.tool_calls[0].function.arguments == arguments


def _stream_deltas(deltas: list[dict[str, object]], indexes: list[int] | None = None) -> dict[int, tuple[str, str]]:
    choice_indexes: Final = indexes or [0] * len(deltas)
    choices: Final = [
        *({"index": i, "delta": delta, "finish_reason": None} for i, delta in zip(choice_indexes, deltas, strict=True)),
        *({"index": i, "delta": {}, "finish_reason": "stop"} for i in sorted(set(choice_indexes))),
    ]
    handler: Final = FireworksAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    parsed: Final = [
        handler.chunk_parser({"id": "s", "created": 1, "model": "m", "choices": [choice]}).choices[0]
        for choice in choices
    ]
    return {
        index: (
            "".join(c.delta.content or "" for c in parsed if c.index == index),
            "".join(getattr(c.delta, "reasoning_content", None) or "" for c in parsed if c.index == index),
        )
        for index in set(choice_indexes)
    }


@pytest.mark.parametrize(
    ("parts", "expected_content", "expected_reasoning"),
    [
        (["<think>The user", " is asking", "</think>", "**1,081**"], "**1,081**", "The user is asking"),
        (["<thi", "nk>a", "</thi", "nk>b"], "b", "a"),
        (list("\n <think>a < b</b></think>y<z"), "\n y<z", "a < b</b>"),
        (["\n", " <think>a", "</think>b"], "\n b", "a"),
        (["<think>a<", "</think>b"], "b", "a<"),
        (["answer <think>quoted</think> end"], "answer <think>quoted</think> end", ""),
        (["answer ", "<think>x</think>"], "answer <think>x</think>", ""),
        (["<<think>a", "</think>b"], "<<think>a</think>b", ""),
        (["<think>a</think>b<think>c</think>d"], "b<think>c</think>d", "a"),
        (["<think>a</think>", "<think>b</think>c"], "<think>b</think>c", "a"),
        (["<think>a<think>b</think>c</think>d"], "c</think>d", "a<think>b"),
        (list("<think>a<think>b</think>c</think>d"), "c</think>d", "a<think>b"),
        (["<think>never", " closed"], "", "never closed"),
        (["1 <", " 2 and <thi", "s>"], "1 < 2 and <this>", ""),
        (["ends with <thi"], "ends with <thi", ""),
        (["<think>cut off</thi"], "", "cut off</thi"),
        (["", "plain ", "answer"], "plain answer", ""),
    ],
)
def test_streaming_routes_think_blocks_to_reasoning_content(
    parts: list[str], expected_content: str, expected_reasoning: str
):
    assert _stream_deltas([{"content": part} for part in parts]) == {0: (expected_content, expected_reasoning)}


def test_streaming_tracks_think_blocks_separately_for_each_choice():
    deltas: Final = [{"content": part} for part in ("<thi", "plain", "nk>a", " answer", "</think>b")]

    assert _stream_deltas(deltas, indexes=[0, 1, 0, 1, 0]) == {0: ("b", "a"), 1: ("plain answer", "")}


def test_streaming_keeps_provider_reasoning_and_content_as_sent():
    deltas: Final = [{"reasoning_content": "provider"}, {"content": "<think>inline</think>"}, {"content": "answer"}]

    assert _stream_deltas(deltas) == {0: ("<think>inline</think>answer", "provider")}


def test_streaming_stops_handling_tags_once_provider_reasoning_arrives_inside_a_think_block():
    deltas: Final = [
        {"content": "<think>a"},
        {"reasoning_content": "p", "content": "b"},
        {"content": "</think>x<think>y</think>"},
    ]

    assert _stream_deltas(deltas) == {0: ("b</think>x<think>y</think>", "ap")}


def test_streaming_without_tags_leaves_each_delta_unchanged():
    handler: Final = FireworksAIChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    parts: Final = ["", "plain ", "answer"]

    deltas: Final = [
        handler.chunk_parser(
            {"id": "s", "created": 1, "model": "m", "choices": [{"index": 0, "delta": {"content": part}}]}
        )
        .choices[0]
        .delta
        for part in parts
    ]

    assert [delta.content for delta in deltas] == parts
    assert not any(hasattr(delta, "reasoning_content") for delta in deltas)
