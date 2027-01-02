
import base64
import copy
import json
from collections.abc import Mapping
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from google.oauth2.credentials import Credentials

import litellm
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.anthropic_beta_headers_manager import (
    update_headers_with_filtered_beta,
    update_request_with_filtered_beta,
)
from litellm.llms.anthropic.common_utils import AnthropicError
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import (
    VertexAIAnthropicConfig,
)
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.types.llms.vertex_ai import VertexPartnerProvider
from tests.unit.llms.anthropic.anthropic_docs_refusal import ANTHROPIC_DOCS_REFUSAL_MESSAGE


@pytest.mark.parametrize(
    "model, expected_thinking",
    [
        ("claude-sonnet-4@20250514", True),
    ],
)
def test_vertex_ai_anthropic_thinking_param(model, expected_thinking):
    supported_openai_params = VertexAIAnthropicConfig().get_supported_openai_params(
        model=model
    )

    if expected_thinking:
        assert "thinking" in supported_openai_params
    else:
        assert "thinking" not in supported_openai_params


@pytest.mark.parametrize(
    ("labels", "headers", "expected_header"),
    [
        ({"team": "triage", "env": "prod"}, {}, {"team": "triage", "env": "prod"}),
        ({"team": "triage", "cost": 3}, {}, {"team": "triage"}),
        ({"cost": 3}, {}, None),
        ("team=triage", {}, None),
        ({"team": "triage"}, {"x-vertex-ai-labels": "e30="}, {}),
    ],
    ids=["string_labels", "non_string_values_dropped", "no_string_values", "not_a_mapping", "caller_header_wins"],
)
def test_vertex_anthropic_labels_move_from_body_to_header(
    labels: object, headers: dict[str, str], expected_header: dict[str, str] | None
) -> None:
    body: Final = VertexAIAnthropicConfig().transform_request(
        model="claude-sonnet-5-5",
        messages=[{"role": "user", "content": "Hi"}],
        optional_params={"max_tokens": 16, "anthropic_version": "vertex-2023-10-16", "labels": labels},
        litellm_params={},
        headers=headers,
    )
    sent_labels: Final = next((value for name, value in headers.items() if name.lower() == "x-vertex-ai-labels"), None)

    assert "labels" not in body
    assert (None if sent_labels is None else json.loads(base64.b64decode(sent_labels))) == expected_header


def test_vertex_anthropic_turns_start_with_the_same_prompt_bytes() -> None:
    tools: Final = [{"name": "get_weather", "input_schema": {"type": "object", "properties": {}}}]
    first_turn: Final = [
        {"role": "system", "content": "You are an AI assistant."},
        {"role": "user", "content": "Hello"},
    ]
    second_turn: Final = [
        *first_turn,
        {"role": "assistant", "content": "Hi, how can I help?"},
        {"role": "user", "content": "What is the weather?"},
    ]
    sent: Final = tuple(
        json.dumps(
            VertexAIAnthropicConfig().transform_request(
                model="claude-sonnet-5-5",
                messages=messages,
                optional_params={
                    "max_tokens": max_tokens,
                    "tools": tools,
                    "anthropic_version": "vertex-2023-10-16",
                },
                litellm_params={},
                headers={},
            )
        )
        for messages, max_tokens in ((first_turn, 16), (second_turn, 32))
    )
    shared_prompt: Final = json.dumps(
        {
            "tools": tools,
            "system": [{"type": "text", "text": "You are an AI assistant."}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
        }
    ).removesuffix("]}")

    assert tuple(body.startswith(shared_prompt) for body in sent) == (True, True)
    assert tuple(json.loads(body)["max_tokens"] for body in sent) == (16, 32)


_CACHED_TEXT: Final = [{"type": "text", "text": "Très bref.", "cache_control": {"type": "ephemeral"}}]


def _caching_turn(turn: int) -> Mapping[str, object]:
    return {
        "messages": [{"role": "system", "content": _CACHED_TEXT}, {"role": "user", "content": f"Turn {turn}"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "max_tokens": 16 + turn,
    }


async def _sent_to_vertex(
    router: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    params: Mapping[str, object],
    *,
    stream: bool = False,
    sync_mode: bool = True,
) -> bytes:
    from litellm.main import vertex_partner_models_chat_completion

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(
        vertex_partner_models_chat_completion._credentials_project_mapping,
        ("test-vertex-credentials", "test-project"),
        (Credentials(token="test-vertex-token"), "test-project"),
    )
    reply: Final = {
        "id": "msg-pad",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 4, "output_tokens": 1},
    }
    route: Final = router.post(url__regex=r"/publishers/anthropic/").mock(
        return_value=httpx.Response(200, text='data: {"type": "message_stop"}\n\n')
        if stream
        else httpx.Response(200, json=reply)
    )
    call: Final = {
        **params,
        "model": "vertex_ai/claude-sonnet-5-5",
        "stream": stream,
        "vertex_project": "test-project",
        "vertex_location": "global",
        "vertex_credentials": "test-vertex-credentials",
        "max_retries": 0,
    }
    if sync_mode:
        litellm.completion(**call)
    else:
        await litellm.acompletion(**call)
    return route.calls.last.request.content


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_anthropic_small_cached_prompt_fills_the_routing_prefix(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, sync_mode: bool, stream: bool
) -> None:
    first, second = [
        await _sent_to_vertex(respx_mock, monkeypatch, _caching_turn(turn), stream=stream, sync_mode=sync_mode)
        for turn in (1, 2)
    ]

    assert first[:16_384] == second[:16_384]
    assert first.startswith(b" ") and first.lstrip(b" ").startswith(b'{"tools"')
    assert tuple(json.loads(first))[:3] == ("tools", "system", "messages")
    assert json.loads(first)["system"][0]["text"] == "Très bref."
    assert json.loads(second)["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Turn 2"}]}]
    assert b"Turn" not in first[:16_384]
    assert first[16_384:].startswith(b', "messages"')


@pytest.mark.parametrize(
    ("params", "min_bytes"),
    [
        (_caching_turn(1), 0),
        (_caching_turn(1), None),
        (_caching_turn(1), 64),
        ({**_caching_turn(1), "messages": [{"role": "user", "content": "Hi"}]}, 16_384),
        ({"messages": [{"role": "user", "content": _CACHED_TEXT}]}, 16_384),
    ],
    ids=["zero", "null", "already_long_enough", "not_cached", "no_static_fields"],
)
@pytest.mark.asyncio
async def test_vertex_anthropic_sends_no_padding_where_it_cannot_help(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    params: Mapping[str, object],
    min_bytes: int | None,
) -> None:
    monkeypatch.setattr(litellm, "vertex_claude_static_prefix_min_bytes", min_bytes)

    sent: Final = await _sent_to_vertex(respx_mock, monkeypatch, params)

    assert b"  " not in sent


@pytest.mark.parametrize(
    ("stream", "operation"),
    [(False, "rawPredict"), (True, "streamRawPredict")],
)
def test_vertex_anthropic_request_body_and_endpoint(stream: bool, operation: str) -> None:
    headers: Final[dict[str, str]] = {}
    body: Final = VertexAIAnthropicConfig().transform_request(
        model="claude-sonnet-4",
        messages=[{"role": "user", "content": "Hello, can you tell me a short joke?"}],
        optional_params={"max_tokens": 100, "anthropic_version": "vertex-2023-10-16"},
        litellm_params={},
        headers=headers,
    )
    url: Final = VertexBase.create_vertex_url(
        vertex_location="us-east5",
        vertex_project="scripted-project",
        partner=VertexPartnerProvider.claude,
        stream=stream,
        model="claude-sonnet-4",
    )

    assert body == {
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Hello, can you tell me a short joke?"}],
            }
        ],
        "max_tokens": 100,
        "anthropic_version": "vertex-2023-10-16",
    }
    assert headers == {}
    assert url == (
        "https://us-east5-aiplatform.googleapis.com/v1/projects/scripted-project/locations/us-east5/"
        f"publishers/anthropic/models/claude-sonnet-4:{operation}"
    )


def test_get_supported_params_thinking():
    config = VertexAIAnthropicConfig()
    params = config.get_supported_openai_params(model="claude-sonnet-4")
    assert "thinking" in params


def test_vertex_ai_anthropic_web_search_header_in_completion():
    """Test that web search tool adds the required beta header for Vertex AI completion requests"""

    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    # Create the config instance
    model_info = AnthropicModelInfo()

    # Test the header generation directly
    tools = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}]

    # Check if web search tool is detected
    web_search_detected = model_info.is_web_search_tool_used(tools=tools)
    assert web_search_detected is True, "Web search tool should be detected"

    # Generate headers with is_vertex_request=True
    headers = model_info.get_anthropic_headers(
        api_key="test-key",
        web_search_tool_used=web_search_detected,
        is_vertex_request=True,
    )

    # Assert that the anthropic-beta header with web-search is present
    assert "anthropic-beta" in headers, "anthropic-beta header should be present"
    assert (
        headers["anthropic-beta"] == "web-search-2025-03-05"
    ), f"anthropic-beta should be 'web-search-2025-03-05', got: {headers['anthropic-beta']}"

    # Test that header is NOT added for non-Vertex requests
    headers_non_vertex = model_info.get_anthropic_headers(
        api_key="test-key",
        web_search_tool_used=web_search_detected,
        is_vertex_request=False,
    )

    # For non-Vertex (Anthropic-hosted), the web search header should NOT be in anthropic-beta
    # because Anthropic doesn't require it
    assert (
        "anthropic-beta" not in headers_non_vertex
        or "web-search" not in headers_non_vertex.get("anthropic-beta", "")
    ), "anthropic-beta with web-search should not be present for non-Vertex requests"


def test_vertex_ai_anthropic_chat_adds_the_betas_for_bound_thinking_with_display_updates() -> None:
    thinking: Final = {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }
    result: Final = VertexAIAnthropicConfig().transform_request(
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"thinking": thinking, "max_tokens": 100, "is_vertex_request": True},
        litellm_params={},
        headers={},
    )
    assert result["thinking"] == thinking
    assert {"thinking-binding-controls-2026-08-01", "thinking-display-updates-2026-08-18"} <= set(
        result["anthropic_beta"]
    )


def test_vertex_ai_anthropic_context_management_compact_beta_header():
    """Test that context_management with compact adds the correct beta header for Vertex AI"""
    config = VertexAIAnthropicConfig()

    messages = [{"role": "user", "content": "Hello"}]
    headers = {}
    optional_params = {
        "context_management": {"edits": [{"type": "compact_20260112"}]},
        "max_tokens": 100,
        "is_vertex_request": True,
    }

    result = config.transform_request(
        model="claude-opus-4-6",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers=headers,
    )

    # Verify context_management is included
    assert "context_management" in result
    assert result["context_management"]["edits"][0]["type"] == "compact_20260112"

    # Verify compact beta header is in anthropic_beta body field
    assert "anthropic_beta" in result
    assert "compact-2026-01-12" in result["anthropic_beta"]

    # Verify compact beta header is also set as HTTP header
    assert "anthropic-beta" in headers
    assert "compact-2026-01-12" in headers["anthropic-beta"]


def test_vertex_ai_anthropic_context_management_mixed_edits():
    """Test that context_management with both compact and other edits adds both beta headers"""
    config = VertexAIAnthropicConfig()

    messages = [{"role": "user", "content": "Hello"}]
    headers = {}
    optional_params = {
        "context_management": {
            "edits": [
                {"type": "compact_20260112"},
                {"type": "replace", "message_id": "msg_123", "content": "new content"},
            ]
        },
        "max_tokens": 100,
        "is_vertex_request": True,
    }

    result = config.transform_request(
        model="claude-opus-4-6",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers=headers,
    )

    # Verify both beta headers are present in body field
    assert "anthropic_beta" in result
    assert "compact-2026-01-12" in result["anthropic_beta"]
    assert "context-management-2025-06-27" in result["anthropic_beta"]

    # Verify both beta headers are also set as HTTP header
    assert "anthropic-beta" in headers
    assert "compact-2026-01-12" in headers["anthropic-beta"]
    assert "context-management-2025-06-27" in headers["anthropic-beta"]


def test_vertex_ai_anthropic_structured_output_header_not_added():
    """Test that structured output beta headers are NOT added for Vertex AI requests"""
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    config = AnthropicConfig()

    # Test case 1: Vertex request with output_format should NOT add beta header
    headers_vertex = {}
    optional_params_vertex = {
        "output_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "MathResult",
                "schema": {"properties": {"result": {"type": "integer"}}},
            },
        },
        "is_vertex_request": True,
    }
    result_vertex = config.update_headers_with_optional_anthropic_beta(
        headers_vertex, optional_params_vertex
    )

    assert (
        "anthropic-beta" not in result_vertex
    ), f"Vertex request should NOT have anthropic-beta header for structured output, got: {result_vertex.get('anthropic-beta')}"

    # Test case 2: Non-Vertex request with output_format SHOULD add beta header
    headers_non_vertex = {}
    optional_params_non_vertex = {
        "output_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "MathResult",
                "schema": {"properties": {"result": {"type": "integer"}}},
            },
        },
        "is_vertex_request": False,
    }
    result_non_vertex = config.update_headers_with_optional_anthropic_beta(
        headers_non_vertex, optional_params_non_vertex
    )

    assert (
        "anthropic-beta" in result_non_vertex
    ), "Non-Vertex request SHOULD have anthropic-beta header for structured output"
    assert (
        result_non_vertex["anthropic-beta"] == "structured-outputs-2025-11-13"
    ), f"Expected 'structured-outputs-2025-11-13', got: {result_non_vertex.get('anthropic-beta')}"


def test_vertex_ai_claude_sonnet_4_5_structured_output_fix():
    """
    Test fix for issue #18625: Claude Sonnet 4.5 on VertexAI should use tool-based
    structured outputs when ``response_format`` is supplied via the OpenAI-compat
    interface (``map_openai_params``).

    This test verifies that:
    1. Claude Sonnet 4.5 uses tool-based structured outputs when ``response_format``
       is given to the OpenAI-compat path (the path that triggered #18625).
    2. ``output_format`` reaches Vertex AI as ``output_config.format``, since
       Vertex rejects the top-level field as deprecated.
    """
    config = VertexAIAnthropicConfig()

    # Test data matching the issue report
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "questions",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "response": {"type": "string"},
                },
                "required": ["question", "response"],
                "additionalProperties": False,
            },
        },
    }

    messages = [{"role": "user", "content": "Generate a question and answer about AI."}]

    # Test parameters that would trigger the issue
    non_default_params = {
        "response_format": response_format,
        "max_tokens": 1000,
    }

    # Test 1: Verify map_openai_params forces tool-based approach for Claude Sonnet 4.5
    optional_params = {}
    result_params = config.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="claude-3-5-sonnet-20241022",  # Claude Sonnet 4.5 model
        drop_params=False,
    )

    # Should have tools and tool_choice (tool-based approach)
    assert "tools" in result_params, "Tools should be present for structured output"
    assert (
        "tool_choice" in result_params
    ), "Tool choice should be present for structured output"
    assert "json_mode" in result_params, "JSON mode should be enabled"

    # Verify the tool is the response format tool
    tools = result_params["tools"]
    assert len(tools) == 1, "Should have exactly one tool for response format"
    assert tools[0]["name"] == "json_tool_call", "Tool should be named json_tool_call"

    # Test 2: Verify transform_request removes output_format parameter
    # Simulate what would happen if parent class added output_format
    test_data = {
        "model": "claude-3-5-sonnet-20241022",
        "messages": messages,
        "max_tokens": 1000,
        "tools": tools,
        "tool_choice": result_params["tool_choice"],
        "output_format": {  # This would be added by parent class for Sonnet 4.5
            "type": "json_schema",
            "schema": response_format["json_schema"]["schema"],
        },
    }

    # Mock the parent transform_request to return data with output_format
    original_transform = config.__class__.__bases__[0].transform_request

    def mock_transform_request(
        self, model, messages, optional_params, litellm_params, headers
    ):
        # Return test data that includes output_format
        return test_data.copy()

    # Temporarily replace parent method
    config.__class__.__bases__[0].transform_request = mock_transform_request

    try:
        final_data = config.transform_request(
            model="claude-3-5-sonnet-20241022",
            messages=messages,
            optional_params=result_params,
            litellm_params={},
            headers={},
        )

        assert "output_format" not in final_data
        assert final_data["output_config"]["format"]["type"] == "json_schema"
        assert (
            "model" not in final_data
        ), "model is still stripped (Vertex routes by URL)"
        assert "tools" in final_data, "tools should still be present"
        assert "tool_choice" in final_data, "tool_choice should still be present"

    finally:
        # Restore original method
        config.__class__.__bases__[0].transform_request = original_transform


def test_vertex_ai_anthropic_other_models_still_use_tools():
    """
    Test that other Anthropic models (non-Sonnet 4.5) on VertexAI also use tool-based
    structured outputs, ensuring consistency across all models.
    """
    config = VertexAIAnthropicConfig()

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "test_schema",
            "schema": {"type": "object", "properties": {"result": {"type": "string"}}},
        },
    }

    # Test with Claude 3 Sonnet (not 4.5)
    non_default_params = {"response_format": response_format}
    optional_params = {}

    result_params = config.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="claude-3-sonnet-20240229",
        drop_params=False,
    )

    # Should still use tool-based approach
    assert (
        "tools" in result_params
    ), "Claude 3 Sonnet should also use tool-based structured output"
    assert "tool_choice" in result_params, "Tool choice should be present"
    assert "json_mode" in result_params, "JSON mode should be enabled"


def test_vertex_ai_anthropic_extra_headers_beta_propagation():
    """Test that anthropic-beta values from extra_headers are propagated to both
    the anthropic_beta request body field and the anthropic-beta HTTP header
    for Vertex AI requests.

    Vertex AI rawPredict requires beta flags as HTTP headers. The body field
    anthropic_beta alone is insufficient for features like context_management.
    """
    config = VertexAIAnthropicConfig()

    messages = [{"role": "user", "content": "Hello"}]
    headers = {}
    optional_params = {
        "max_tokens": 100,
        "is_vertex_request": True,
        "extra_headers": {
            "anthropic-beta": "interleaved-thinking-2025-05-14",
        },
    }

    result = config.transform_request(
        model="claude-sonnet-4-20250514",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers=headers,
    )

    assert "anthropic_beta" in result
    assert "interleaved-thinking-2025-05-14" in result["anthropic_beta"]
    assert "extra_headers" not in result

    # Verify HTTP header is also set
    assert "anthropic-beta" in headers
    assert "interleaved-thinking-2025-05-14" in headers["anthropic-beta"]


def test_vertex_ai_anthropic_inline_tools_beta_survives_the_chat_beta_filter(local_beta_headers_config: None) -> None:
    """The chat path runs the Vertex beta filter over both the header and the `anthropic_beta` body field right
    before the request goes out, so inline-tools-2026-09-15 must survive it as the header (source and date in
    tests/unit/test_anthropic_beta_headers_filtering.py) and stay out of the body field, which Vertex rejects
    with 400 "Unexpected value(s) `inline-tools-2026-09-15` for the `anthropic_beta` parameter" (live, global,
    claude-sonnet-5-5, 2026-10-20)."""
    config: Final = VertexAIAnthropicConfig()
    headers: Final[dict[str, str]] = {}
    optional_params: Final[dict[str, object]] = {
        "max_tokens": 100,
        "is_vertex_request": True,
        "extra_headers": {"anthropic-beta": "inline-tools-2026-09-15"},
    }

    request_data: Final = config.transform_request(
        model="claude-opus-5-5",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params=optional_params,
        litellm_params={},
        headers=headers,
    )
    filtered_headers, filtered_request = update_request_with_filtered_beta(
        headers=headers, request_data=request_data, provider="vertex_ai"
    )

    assert filtered_headers["anthropic-beta"].split(",").count("inline-tools-2026-09-15") == 1
    assert "inline-tools-2026-09-15" not in filtered_request.get("anthropic_beta", [])


def test_vertex_ai_anthropic_extra_headers_beta_merged_with_auto_betas():
    """Test that extra_headers betas are merged with auto-detected betas
    rather than replacing them."""
    config = VertexAIAnthropicConfig()

    messages = [{"role": "user", "content": "Hello"}]
    optional_params = {
        "max_tokens": 100,
        "is_vertex_request": True,
        "extra_headers": {
            "anthropic-beta": "interleaved-thinking-2025-05-14",
        },
        "context_management": {"edits": [{"type": "compact_20260112"}]},
    }

    result = config.transform_request(
        model="claude-opus-4-6",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "anthropic_beta" in result
    assert "interleaved-thinking-2025-05-14" in result["anthropic_beta"]
    assert "compact-2026-01-12" in result["anthropic_beta"]


def test_vertex_ai_anthropic_extra_headers_comma_separated_betas():
    """Test that comma-separated beta values in extra_headers are all extracted."""
    config = VertexAIAnthropicConfig()

    messages = [{"role": "user", "content": "Hello"}]
    optional_params = {
        "max_tokens": 100,
        "is_vertex_request": True,
        "extra_headers": {
            "anthropic-beta": "interleaved-thinking-2025-05-14,dev-full-thinking-2025-05-14",
        },
    }

    result = config.transform_request(
        model="claude-sonnet-4-20250514",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "anthropic_beta" in result
    assert "interleaved-thinking-2025-05-14" in result["anthropic_beta"]
    assert "dev-full-thinking-2025-05-14" in result["anthropic_beta"]


def test_vertex_ai_anthropic_no_extra_headers_unchanged():
    """Test that requests without extra_headers still work normally."""
    config = VertexAIAnthropicConfig()

    messages = [{"role": "user", "content": "Hello"}]
    headers = {}
    optional_params = {
        "max_tokens": 100,
        "is_vertex_request": True,
    }

    result = config.transform_request(
        model="claude-sonnet-4-20250514",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers=headers,
    )

    assert "anthropic_beta" not in result
    assert "extra_headers" not in result
    assert "anthropic-beta" not in headers


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_ai_anthropic_prompt_caching_does_not_add_beta_header(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
) -> None:
    from litellm.main import vertex_partner_models_chat_completion

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(
        vertex_partner_models_chat_completion._credentials_project_mapping,
        ("test-vertex-credentials", "test-project"),
        (Credentials(token="test-vertex-token"), "test-project"),
    )
    route: Final = respx_mock.post(
        "https://us-east5-aiplatform.googleapis.com/v1/projects/test-project/locations/us-east5/"
        "publishers/anthropic/models/claude-3-5-sonnet-v2@20241022:rawPredict"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg-cache",
                "type": "message",
                "role": "assistant",
                "model": "claude-3-5-sonnet-v2-20241022",
                "content": [{"type": "text", "text": "cached"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 4, "output_tokens": 1},
            },
        )
    )
    cached_block: Final = {
        "type": "text",
        "text": "Cache this request",
        "cache_control": {"type": "ephemeral"},
    }
    call_params: Final = {
        "model": "vertex_ai/claude-3-5-sonnet-v2@20241022",
        "messages": [{"role": "user", "content": [cached_block]}],
        "vertex_project": "test-project",
        "vertex_location": "us-east5",
        "vertex_credentials": "test-vertex-credentials",
        "max_retries": 0,
    }

    if sync_mode:
        litellm.completion(**call_params)
    else:
        await litellm.acompletion(**call_params)

    assert route.call_count == 1
    request: Final = route.calls[0].request
    assert json.loads(request.content)["messages"] == [{"role": "user", "content": [cached_block]}]
    assert "anthropic-beta" not in request.headers
    assert "anthropic_beta" not in json.loads(request.content)


def test_vertex_ai_partner_models_anthropic_forwards_prompt_caching_scope_beta_header(
    local_beta_headers_config: None,
) -> None:
    """A live Vertex rawPredict probe on 2026-10-28 accepted prompt-caching-scope-2026-01-05, so it goes upstream
    while a beta missing from the vertex_ai column is still dropped."""
    headers: Final = update_headers_with_filtered_beta(
        {"anthropic-beta": "other-feature,prompt-caching-scope-2026-01-05,web-search-2025-03-05"}, "vertex_ai"
    )

    assert headers == {"anthropic-beta": "prompt-caching-scope-2026-01-05,web-search-2025-03-05"}


def test_vertex_ai_anthropic_output_config_effort_only_forwarded():
    """Vertex AI Claude 4.6/4.7 accept ``output_config.effort`` on rawPredict."""
    config = VertexAIAnthropicConfig()

    messages = [{"role": "user", "content": "What is 2+2?"}]
    headers: dict = {}

    optional_params = {
        "max_tokens": 1024,
        "output_config": {"effort": "high"},
    }

    result = config.transform_request(
        model="claude-opus-4-6",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers=headers,
    )

    assert result["output_config"] == {"effort": "high"}
    assert result["max_tokens"] == 1024
    assert "messages" in result


def test_vertex_ai_anthropic_output_config_format_passes_through():
    """
    ``output_config`` containing structured-output ``format`` is FORWARDED to
    Vertex AI Claude — Vertex now accepts it and uses it for JSON Schema
    enforcement. Previously the entire field was being silently stripped, so
    Anthropic Structured Outputs never engaged on Vertex even when callers
    requested it.
    """
    config = VertexAIAnthropicConfig()
    messages = [{"role": "user", "content": "Return a person object."}]

    output_config = {
        "format": {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                },
            },
        }
    }
    optional_params = {"max_tokens": 1024, "output_config": output_config}

    result = config.transform_request(
        model="claude-3-5-sonnet-20241022",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result["output_config"] == output_config


def test_vertex_ai_anthropic_output_config_format_plus_effort_preserved():
    """Both ``format`` and ``effort`` ride along on Vertex Claude 4.6/4.7."""
    config = VertexAIAnthropicConfig()
    messages = [{"role": "user", "content": "Return a person object."}]

    output_config = {
        "format": {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"name": {"type": "string"}},
            },
        },
        "effort": "high",
    }
    optional_params = {"max_tokens": 1024, "output_config": output_config}

    result = config.transform_request(
        model="claude-opus-4-6",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "output_config" in result
    assert result["output_config"]["effort"] == "high"
    assert result["output_config"]["format"] == output_config["format"]


def test_vertex_ai_anthropic_output_config_non_dict_dropped():
    """Defensive: if ``output_config`` is somehow not a dict, drop it rather
    than forwarding malformed data downstream."""
    config = VertexAIAnthropicConfig()
    messages = [{"role": "user", "content": "hi"}]
    optional_params = {"max_tokens": 64, "output_config": "not-a-dict"}

    result = config.transform_request(
        model="claude-3-5-sonnet-20241022",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "output_config" not in result


def test_vertex_ai_anthropic_output_format_and_output_config_effort_preserved():
    """``output_format`` is folded into ``output_config`` next to ``effort`` on Vertex 4.6/4.7."""
    config = VertexAIAnthropicConfig()
    messages = [{"role": "user", "content": "Extract structured data"}]

    output_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "data",
            "schema": {
                "type": "object",
                "properties": {"result": {"type": "string"}},
            },
        },
    }

    optional_params = {
        "max_tokens": 2048,
        "output_format": output_format,
        "output_config": {"effort": "high"},
    }

    test_data = {
        "model": "claude-opus-4-6",
        "messages": messages,
        "max_tokens": 2048,
        "output_format": output_format,
        "output_config": {"effort": "high"},
    }

    original_transform = config.__class__.__bases__[0].transform_request

    def mock_transform_request(
        self, model, messages, optional_params, litellm_params, headers
    ):
        return test_data.copy()

    config.__class__.__bases__[0].transform_request = mock_transform_request

    try:
        result = config.transform_request(
            model="claude-opus-4-6",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        assert "output_format" not in result
        assert result["output_config"] == {"effort": "high", "format": output_format}
        assert result["max_tokens"] == 2048
        assert "model" not in result, "model is still stripped (Vertex routes by URL)"
    finally:
        config.__class__.__bases__[0].transform_request = original_transform


def test_sanitize_vertex_anthropic_output_params_unit():
    """Direct unit coverage for the helper itself (used by both Vertex
    Anthropic transformation paths). Mirrors the integration assertions
    above without going through the full ``transform_request`` stack."""
    from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.output_params_utils import (
        sanitize_vertex_anthropic_output_params,
    )

    supported = "claude-opus-4-6"

    # No-op when output_config absent.
    data: dict = {"max_tokens": 8}
    sanitize_vertex_anthropic_output_params(data, supported)
    assert data == {"max_tokens": 8}

    # Effort-only on a supporting model → preserved (Vertex 4.6/4.7 accept it).
    data = {"output_config": {"effort": "high"}}
    sanitize_vertex_anthropic_output_params(data, supported)
    assert data["output_config"] == {"effort": "high"}

    # Format-only → preserved unchanged.
    fmt = {"format": {"type": "json_schema", "schema": {"type": "object"}}}
    data = {"output_config": dict(fmt)}
    sanitize_vertex_anthropic_output_params(data, supported)
    assert data["output_config"] == fmt

    # Mixed on a supporting model → both effort and format kept.
    data = {"output_config": {"format": fmt["format"], "effort": "high"}}
    sanitize_vertex_anthropic_output_params(data, supported)
    assert data["output_config"] == {"format": fmt["format"], "effort": "high"}

    # Non-dict → dropped defensively.
    data = {"output_config": "garbage"}
    sanitize_vertex_anthropic_output_params(data, supported)
    assert "output_config" not in data


def test_sanitize_strips_effort_for_haiku_45():
    """Regression: Haiku 4.5 on Vertex does not support ``output_config.effort``
    and 400s with ``Extra inputs are not permitted``. Claude Code injects
    ``effort`` into every Messages payload, so the helper must strip it for
    models that don't advertise output_config support while leaving it intact
    for Opus/Sonnet 4.6+."""
    from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.output_params_utils import (
        sanitize_vertex_anthropic_output_params,
    )

    haiku = "claude-haiku-4-5@20251001"

    # Effort-only → output_config removed entirely (no empty dict on the wire).
    data: dict = {"output_config": {"effort": "high"}, "max_tokens": 8}
    sanitize_vertex_anthropic_output_params(data, haiku)
    assert "output_config" not in data
    assert data["max_tokens"] == 8

    # Mixed → effort stripped, format preserved.
    fmt = {"type": "json_schema", "schema": {"type": "object"}}
    data = {"output_config": {"effort": "high", "format": fmt}}
    sanitize_vertex_anthropic_output_params(data, haiku)
    assert data["output_config"] == {"format": fmt}

    # Same payload on a supporting model keeps effort untouched.
    data = {"output_config": {"effort": "high"}}
    sanitize_vertex_anthropic_output_params(data, "vertex_ai/claude-opus-4-6")
    assert data["output_config"] == {"effort": "high"}


def test_vertex_anthropic_custom_name_keeps_an_effort_level_its_base_model_supports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    base_model: Final = next(
        name
        for name, row in litellm.model_cost.items()
        if name.startswith("claude-") and row.get("supports_xhigh_reasoning_effort") is True
    )

    body: Final = VertexAIAnthropicConfig().transform_request(
        model="claude-house-opus",
        messages=[{"role": "user", "content": "Hi"}],
        optional_params={"max_tokens": 16, "anthropic_version": "vertex-2023-10-16", "output_config": {"effort": "xhigh"}},
        litellm_params={"base_model": base_model},
        headers={},
    )

    assert body.get("output_config") == {"effort": "xhigh"}


_STRUCTURED_FORMAT: Final = {
    "type": "json_schema",
    "schema": {"type": "object", "properties": {"result": {"type": "string"}}, "required": ["result"]},
}
_CALLER_FORMAT: Final = {
    "type": "json_schema",
    "schema": {"type": "object", "properties": {"answer": {"type": "integer"}}},
}


@pytest.mark.parametrize(
    "model, data, expected_output_config",
    [
        pytest.param(
            "claude-opus-4-6",
            {"output_format": _STRUCTURED_FORMAT},
            {"format": _STRUCTURED_FORMAT},
            id="output_format_alone",
        ),
        pytest.param(
            "claude-opus-4-6",
            {"output_format": _STRUCTURED_FORMAT, "output_config": {"effort": "high"}},
            {"effort": "high", "format": _STRUCTURED_FORMAT},
            id="merged_with_effort",
        ),
        pytest.param(
            "claude-haiku-4-5@20251001",
            {"output_format": _STRUCTURED_FORMAT, "output_config": {"effort": "high"}},
            {"format": _STRUCTURED_FORMAT},
            id="effort_still_dropped_for_haiku_45",
        ),
        pytest.param(
            "claude-opus-4-6",
            {"output_format": _STRUCTURED_FORMAT, "output_config": {"format": _CALLER_FORMAT}},
            {"format": _STRUCTURED_FORMAT},
            id="output_format_wins_over_output_config_format",
        ),
        pytest.param(
            "claude-opus-4-6",
            {"output_format": _STRUCTURED_FORMAT, "output_config": {"format": None}},
            {"format": _STRUCTURED_FORMAT},
            id="null_output_config_format_counts_as_absent",
        ),
        pytest.param(
            "claude-opus-4-6",
            {"output_format": _STRUCTURED_FORMAT, "output_config": "not-a-dict"},
            {"format": _STRUCTURED_FORMAT},
            id="malformed_output_config_replaced",
        ),
    ],
)
def test_sanitize_folds_output_format_into_output_config(model: str, data: dict, expected_output_config: dict):
    from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.output_params_utils import (
        sanitize_vertex_anthropic_output_params,
    )

    request: Final = copy.deepcopy(data)
    sanitize_vertex_anthropic_output_params(request, model)

    assert "output_format" not in request
    assert request["output_config"] == expected_output_config


def _vertex_chat_request_with_output_format(
    output_format: object, litellm_params: Mapping[str, object]
) -> Mapping[str, object]:
    return VertexAIAnthropicConfig().transform_request(
        model="claude-opus-4-6",
        messages=[{"role": "user", "content": "What is 6 times 7?"}],
        optional_params={"max_tokens": 64, "output_format": output_format},
        litellm_params=dict(litellm_params),
        headers={},
    )


def test_vertex_chat_request_drops_a_malformed_output_format_under_per_request_drop_params():
    request: Final = _vertex_chat_request_with_output_format("json", {"drop_params": True})

    assert "output_format" not in request
    assert "output_config" not in request


def test_vertex_chat_request_drops_a_malformed_output_format_under_the_global_drop_params_flag(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "drop_params", True)

    request: Final = _vertex_chat_request_with_output_format("json", {})

    assert "output_format" not in request
    assert "output_config" not in request


def test_vertex_chat_request_rejects_a_malformed_output_format_without_drop_params_naming_the_proxy_setting():
    with pytest.raises(litellm.UnsupportedParamsError) as error:
        _vertex_chat_request_with_output_format("json", {})

    assert error.value.status_code == 400
    assert "litellm_settings:\n drop_params: true" in str(error.value)


def test_vertex_ai_native_response_format_reaches_vertex_as_output_config_format(local_model_cost_map):
    config = VertexAIAnthropicConfig()
    schema: Final = {"type": "object", "properties": {"result": {"type": "string"}}, "required": ["result"]}
    optional_params: Final = config.map_openai_params(
        non_default_params={
            "response_format": {"type": "json_schema", "json_schema": {"name": "result", "schema": schema}},
            "reasoning_effort": "high",
        },
        optional_params={},
        model="claude-fable-5-1",
        drop_params=False,
    )

    request: Final = config.transform_request(
        model="claude-fable-5-1",
        messages=[{"role": "user", "content": "Return the result"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "output_format" not in request
    assert request["output_config"]["format"] == optional_params["output_format"]
    assert request["output_config"]["format"]["schema"]["properties"] == schema["properties"]
    assert request["output_config"]["effort"] == optional_params["output_config"]["effort"]
    assert "tool_choice" not in request


def test_vertex_ai_fable_5_1_response_format_uses_native_output_format(local_model_cost_map):
    """Regression: Fable 5.1 rejects forced tool use, so the vertex map entry
    advertises native structured output and ``response_format`` must map to
    ``output_format`` instead of the tool-based path's forced tool_choice."""
    config = VertexAIAnthropicConfig()
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "test_schema",
            "schema": {"type": "object", "properties": {"result": {"type": "string"}}},
        },
    }

    result_params = config.map_openai_params(
        non_default_params={"response_format": response_format},
        optional_params={},
        model="claude-fable-5-1",
        drop_params=False,
    )

    assert "output_format" in result_params
    assert "tool_choice" not in result_params
    assert "tools" not in result_params


def _is_tool_based_vertex_claude_rejecting_forced_tools(info: Mapping[str, object]) -> bool:
    return (
        info.get("litellm_provider") == "vertex_ai-anthropic_models"
        and info.get("supports_forced_tool_use") is False
        and info.get("supports_native_structured_output") is not True
    )


def test_vertex_ai_tool_based_response_format_skips_forced_tool_choice_when_model_rejects_it(local_model_cost_map):
    model: Final = next(
        name.removeprefix("vertex_ai/")
        for name, info in litellm.model_cost.items()
        if _is_tool_based_vertex_claude_rejecting_forced_tools(info)
    )
    result_params: Final = VertexAIAnthropicConfig().map_openai_params(
        non_default_params={
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test_schema",
                    "schema": {"type": "object", "properties": {"result": {"type": "string"}}},
                },
            }
        },
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert "output_format" not in result_params
    assert "tools" in result_params
    assert "tool_choice" not in result_params


def test_vertex_ai_anthropic_tool_based_response_format_still_upgrades_legacy_thinking(local_model_cost_map):
    result_params = VertexAIAnthropicConfig().map_openai_params(
        non_default_params={
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test_schema",
                    "schema": {"type": "object", "properties": {"result": {"type": "string"}}},
                },
            },
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "max_tokens": 8192,
        },
        optional_params={},
        model="claude-opus-4-8",
        drop_params=False,
    )

    assert "tools" in result_params
    assert result_params["thinking"] == {"type": "adaptive"}
    assert result_params["output_config"] == {"effort": "high"}




def _mid_conversation_system_conversation() -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}}]},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
        {"role": "system", "content": "<system-reminder>Answer with exactly one word.</system-reminder>"},
        {"role": "assistant", "content": "Second answer"},
        {"role": "user", "content": "Third question"},
    ]


def test_chat_unflagged_model_converts_mid_conversation_system_instead_of_hoisting(local_model_cost_map):
    """A hoisted reminder rewrites the top-level system block and invalidates the
    prompt cache for the whole conversation (#36559)."""
    result = VertexAIAnthropicConfig().transform_request(
        model="claude-opus-4-7",
        messages=_mid_conversation_system_conversation(),
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert result["system"] == [{"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}}]
    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user", "assistant", "user"]
    texts = [b["text"] for b in result["messages"][2]["content"] if b.get("type") == "text"]
    assert texts[0] == "Second question"
    assert texts[-1] == "<system-reminder>Answer with exactly one word.</system-reminder>"


def test_chat_flagged_model_keeps_mid_conversation_system_role_in_place(local_model_cost_map):
    result = VertexAIAnthropicConfig().transform_request(
        model="claude-opus-4-8",
        messages=_mid_conversation_system_conversation(),
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert result["system"] == [{"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}}]
    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user", "system", "assistant", "user"]
    assert result["messages"][3] == {
        "role": "system",
        "content": [{"type": "text", "text": "<system-reminder>Answer with exactly one word.</system-reminder>"}],
    }


def _thinking_reply(text: str) -> dict:
    return {
        "role": "assistant",
        "content": text,
        "thinking_blocks": [{"type": "thinking", "thinking": "Working it out.", "signature": f"sig-{text}"}],
    }


def _preserved_thinking_turns(reminder_after_user: bool) -> tuple[list[dict], list[dict], list[dict]]:
    turn_n = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "First question"}]
    reminder = {"role": "system", "content": "<system-reminder>Answer with exactly one word.</system-reminder>"}
    second_question = {"role": "user", "content": "Second question"}
    second_turn = [second_question, reminder] if reminder_after_user else [reminder, second_question]
    turn_n_plus_one = [*turn_n, _thinking_reply("First answer"), *second_turn]
    turn_n_plus_two = [*turn_n_plus_one, _thinking_reply("Second answer"), {"role": "user", "content": "Third question"}]
    return turn_n, turn_n_plus_one, turn_n_plus_two


def _replayed_prefix(request: dict, message_count: int) -> str:
    replayed = {
        "system": request.get("system"),
        "tools": request.get("tools"),
        "messages": request["messages"][:message_count],
    }
    return json.dumps(replayed, sort_keys=True)


def _assert_prefix_stable(requests: list[dict]) -> None:
    for earlier, later in zip(requests, requests[1:]):
        count = len(earlier["messages"])
        assert _replayed_prefix(later, count) == _replayed_prefix(earlier, count)


@pytest.mark.parametrize("reminder_after_user", [True, False])
def test_chat_flagged_model_replays_a_byte_identical_prefix_around_a_mid_conversation_reminder(
    local_model_cost_map, reminder_after_user
):
    """Preserved thinking binds each signed block to the request prefix it was created
    under (``system``, ``tools`` and the earlier messages), so turn N's transformed
    request must be a byte-identical prefix of turn N+1's or the block is dropped."""
    requests = [
        VertexAIAnthropicConfig().transform_request(
            model="claude-fable-5-1", messages=copy.deepcopy(turn), optional_params={}, litellm_params={}, headers={}
        )
        for turn in _preserved_thinking_turns(reminder_after_user)
    ]

    _assert_prefix_stable(requests)
    assert [m["role"] for m in requests[1]["messages"]] == ["user", "assistant", "user", "system"]
    assert [m["role"] for m in requests[2]["messages"]] == ["user", "assistant", "user", "system", "assistant", "user"]


def test_refusal_stop_details_kept_through_vertex_anthropic_transform():
    body: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE
    result: Final = VertexAIAnthropicConfig().transform_response(
        model="claude-sonnet-5-5",
        raw_response=httpx.Response(status_code=200, headers={}, json=body),
        model_response=litellm.ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert result.choices[0].finish_reason == "content_filter"
    provider_fields: Final = result.choices[0].message.provider_specific_fields
    assert provider_fields["stop_reason"] == "refusal"
    assert provider_fields["stop_details"] == ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]


_SIGNED_COMPACTION_BLOCK: Final = {"type": "compaction", "content": "summary so far", "signature": "sig"}
_CLEAR_TOOL_USES: Final = {"edits": [{"type": "clear_tool_uses_20250919"}]}


def _vertex_request(optional_params: dict[str, object], headers: dict[str, str], litellm_params: dict[str, object] | None = None) -> dict:
    return VertexAIAnthropicConfig().transform_request(
        model="claude-opus-4-6",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"max_tokens": 100, "is_vertex_request": True, **optional_params},
        litellm_params=litellm_params or {},
        headers=headers,
    )


@pytest.mark.parametrize(
    "optional_params,messages",
    [
        (
            {"max_tokens": 100, "is_vertex_request": True, "compaction": {"type": "summarize"}},
            [{"role": "user", "content": "Hello"}],
        ),
        (
            {"max_tokens": 100, "is_vertex_request": True},
            [
                {
                    "role": "assistant",
                    "content": "",
                    "provider_specific_fields": {"compaction_blocks": [_SIGNED_COMPACTION_BLOCK]},
                },
                {"role": "user", "content": "Go on"},
            ],
        ),
    ],
    ids=["compaction_param", "signed_compaction_block_sent_back"],
)
def test_vertex_ai_anthropic_native_compaction_adds_compact_2026_09_04_beta(
    local_beta_headers_config: None, optional_params: dict[str, object], messages: list[dict[str, object]]
) -> None:
    """The chat path skips the Anthropic beta injection for Vertex requests, so the Vertex config
    adds compact-2026-09-04 itself (Google Cloud: beta on
    https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand, read 2026-10-05)
    as the HTTP header only, since Vertex answered 400 "Unexpected value(s) `compact-2026-09-04`
    for the `anthropic_beta` parameter" with the name in the body field (us-east5,
    claude-sonnet-4-6, 2026-10-05), and the header must survive the Vertex beta filter."""
    headers: Final[dict[str, str]] = {}

    result: Final = VertexAIAnthropicConfig().transform_request(
        model="claude-opus-4-6",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers=headers,
    )
    filtered_headers, filtered_body = update_request_with_filtered_beta(
        headers=headers, request_data=result, provider="vertex_ai"
    )

    assert filtered_headers["anthropic-beta"].split(",").count("compact-2026-09-04") == 1
    assert "compact-2026-09-04" not in filtered_body.get("anthropic_beta", [])


def test_vertex_ai_anthropic_no_compaction_signal_leaves_compact_2026_09_04_beta_out() -> None:
    headers: Final[dict[str, str]] = {}

    result: Final = _vertex_request({}, headers)

    assert "compact-2026-09-04" not in result.get("anthropic_beta", [])
    assert "compact-2026-09-04" not in headers.get("anthropic-beta", "")


def test_vertex_ai_anthropic_client_sent_compact_2026_09_04_stays_out_of_the_body_field(
    local_beta_headers_config: None,
) -> None:
    headers: Final[dict[str, str]] = {}

    result: Final = _vertex_request(
        {
            "compaction": {"type": "summarize"},
            "extra_headers": {"anthropic-beta": "compact-2026-09-04,interleaved-thinking-2025-05-14"},
        },
        headers,
    )

    assert headers["anthropic-beta"].split(",").count("compact-2026-09-04") == 1
    assert result["anthropic_beta"] == ["interleaved-thinking-2025-05-14"]


def test_vertex_ai_anthropic_compaction_keeps_the_betas_the_client_sent_as_headers(
    local_beta_headers_config: None,
) -> None:
    headers: Final = {"anthropic-beta": "context-1m-2025-08-07"}

    result: Final = _vertex_request({"compaction": {"type": "summarize"}}, headers)

    assert sorted(headers["anthropic-beta"].split(",")) == ["compact-2026-09-04", "context-1m-2025-08-07"]
    assert "anthropic_beta" not in result


@pytest.mark.parametrize("header_only_beta", ["compact-2026-09-04", "inline-tools-2026-09-15"])
def test_vertex_ai_anthropic_client_sent_body_header_only_beta_moves_to_the_header(
    local_beta_headers_config: None, header_only_beta: str
) -> None:
    """Vertex rejects these betas inside the body `anthropic_beta` field with 400 "Unexpected value(s)" and
    accepts them as the header (live, global, claude-sonnet-5-5, 2026-10-20), so a client that opts in through that field still
    gets the beta as a header and keeps its other betas in the body."""
    headers: Final[dict[str, str]] = {}

    result: Final = _vertex_request(
        {"anthropic_beta": [header_only_beta, "interleaved-thinking-2025-05-14"]}, headers
    )

    assert headers["anthropic-beta"] == header_only_beta
    assert result["anthropic_beta"] == ["interleaved-thinking-2025-05-14"]


@pytest.mark.parametrize(
    "client_beta,body,header",
    [
        (
            "context-1m-2025-08-07",
            ["context-1m-2025-08-07", "context-management-2025-06-27"],
            "context-management-2025-06-27",
        ),
        (
            "inline-tools-2026-09-15",
            ["context-management-2025-06-27"],
            "context-management-2025-06-27,inline-tools-2026-09-15",
        ),
    ],
    ids=["body_beta", "header_only_beta"],
)
def test_vertex_ai_anthropic_litellm_betas_merge_with_the_client_body_betas(
    local_beta_headers_config: None, client_beta: str, body: list[str], header: str
) -> None:
    headers: Final[dict[str, str]] = {}

    result: Final = _vertex_request({"context_management": _CLEAR_TOOL_USES, "anthropic_beta": [client_beta]}, headers)

    assert result["anthropic_beta"] == body
    assert headers["anthropic-beta"] == header


@pytest.mark.parametrize(
    "anthropic_beta",
    [["interleaved-thinking-2025-05-14"], ("interleaved-thinking-2025-05-14",)],
    ids=["list", "sdk_tuple"],
)
def test_vertex_ai_anthropic_client_sent_body_betas_stay_out_of_the_header(anthropic_beta: object) -> None:
    headers: Final[dict[str, str]] = {}

    result: Final = _vertex_request({"anthropic_beta": anthropic_beta}, headers)

    assert result["anthropic_beta"] == ["interleaved-thinking-2025-05-14"]
    assert "anthropic-beta" not in headers


_MALFORMED_BETAS: Final = pytest.mark.parametrize(
    "malformed", [5, [1, 2], {"beta": "x"}], ids=["int", "list_of_ints", "dict"]
)
_MALFORMED_BETA_SOURCES: Final = pytest.mark.parametrize(
    "source,field",
    [("anthropic_beta", "anthropic_beta"), ("extra_headers", "The anthropic-beta header")],
    ids=["body_field", "extra_header"],
)


def _malformed_beta_params(source: str, malformed: object) -> dict[str, object]:
    if source == "extra_headers":
        return {"extra_headers": {"anthropic-beta": malformed}}
    return {"anthropic_beta": malformed}


@_MALFORMED_BETAS
@_MALFORMED_BETA_SOURCES
def test_vertex_ai_anthropic_malformed_anthropic_beta_answers_400_naming_its_field(
    malformed: object, source: str, field: str
) -> None:
    with pytest.raises(AnthropicError) as excinfo:
        _vertex_request(_malformed_beta_params(source, malformed), {})

    assert excinfo.value.status_code == 400
    assert excinfo.value.message.startswith(f"{field} must be")


@_MALFORMED_BETAS
@_MALFORMED_BETA_SOURCES
@pytest.mark.parametrize("auto_beta", [False, True], ids=["alone", "next_to_litellm_beta"])
def test_vertex_ai_anthropic_malformed_anthropic_beta_is_dropped_under_drop_params(
    local_beta_headers_config: None, malformed: object, source: str, field: str, auto_beta: bool
) -> None:
    headers: Final[dict[str, str]] = {}
    params: Final = {**_malformed_beta_params(source, malformed), **({"context_management": _CLEAR_TOOL_USES} if auto_beta else {})}

    result: Final = _vertex_request(params, headers, litellm_params={"drop_params": True})

    assert result.get("anthropic_beta") == (["context-management-2025-06-27"] if auto_beta else None)
    assert headers.get("anthropic-beta") == ("context-management-2025-06-27" if auto_beta else None)


_VERTEX_MESSAGE_RESPONSE: Final = {
    "id": "msg_vrtx_test",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-6",
    "content": [{"type": "text", "text": "pong"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 5, "output_tokens": 1},
}


def test_vertex_ai_anthropic_completion_sends_compact_2026_09_04_beta_on_the_wire(local_beta_headers_config: None) -> None:
    """A chat completion with `compaction` on a Vertex Claude deployment reaches Vertex with the beta in the
    anthropic-beta request header and never in the body field, the shape Vertex accepts (live, 2026-10-05)."""
    mock_response: Final = MagicMock()
    mock_response.status_code = 200
    mock_response.text = json.dumps(_VERTEX_MESSAGE_RESPONSE)
    mock_response.headers = {}
    mock_response.json.return_value = _VERTEX_MESSAGE_RESPONSE
    client: Final = MagicMock(spec=HTTPHandler)
    client.post.return_value = mock_response

    with patch(
        "litellm.llms.vertex_ai.vertex_llm_base.VertexBase._ensure_access_token",
        return_value=("token", "test-project"),
    ):
        litellm.completion(
            model="vertex_ai/claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Reply with the single word: pong"}],
            compaction={"type": "summarize"},
            vertex_project="test-project",
            vertex_location="us-east5",
            client=client,
        )

    sent: Final = client.post.call_args.kwargs
    sent_body: Final = sent["json"] if "json" in sent else json.loads(sent["data"])
    assert sent["headers"]["anthropic-beta"].split(",").count("compact-2026-09-04") == 1
    assert sent_body["compaction"] == {"type": "summarize"}
    assert "anthropic_beta" not in sent_body


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("thinking_type", ("adaptive", "enabled"))
@pytest.mark.parametrize("display", ("summarized", "omitted", "updates"))
def test_chat_preserves_thinking_display_and_beta(thinking_type: str, display: str) -> None:
    from typing import Final

    from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import VertexAIAnthropicConfig
    from litellm.types.llms.anthropic import ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER

    config: Final = VertexAIAnthropicConfig()
    optional_params: Final = config.map_openai_params(
        non_default_params={"thinking": {"type": thinking_type, "display": display, "budget_tokens": 2048}},
        optional_params={},
        model="claude-fable-5-1",
        drop_params=False,
    )
    optional_params["extra_headers"] = {"anthropic-beta": "existing-beta"}
    headers: Final = {}
    result: Final = config.transform_request(
        model="claude-fable-5-1",
        messages=[{"role": "user", "content": "Reply with OK"}],
        optional_params=optional_params,
        litellm_params={},
        headers=headers,
    )

    assert result["thinking"]["type"] == "adaptive"
    assert result["thinking"]["display"] == display
    assert (ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER in headers["anthropic-beta"].split(",")) == (display == "updates")
    assert "existing-beta" in headers["anthropic-beta"].split(",")


@pytest.mark.parametrize("thinking", ("enabled", {"type": "bogus"}, {"type": "adaptive", "display": "future-mode"}))
def test_beta_detection_preserves_unrecognized_thinking(thinking: object) -> None:
    from typing import Final

    from litellm.types.llms.anthropic import ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER

    headers: Final = {}
    result: Final = VertexAIAnthropicConfig().transform_request(
        model="claude-fable-5-1", messages=[{"role": "user", "content": "Hello"}],
        optional_params={"thinking": thinking}, litellm_params={}, headers=headers,
    )

    assert result["thinking"] == thinking
    assert ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER not in headers.get("anthropic-beta", "").split(",")


@pytest.mark.parametrize(
    ("cost_map_rows", "litellm_params", "expected_max_tokens"),
    (
        pytest.param({"vertex_ai/claude-unit-test@20990101": 1234}, {}, 1234, id="vertex-row-fills-unmapped-bare-id"),
        pytest.param(
            {"claude-unit-test@20990101": 4321, "vertex_ai/claude-unit-test@20990101": 1234},
            {},
            4321,
            id="own-row-first",
        ),
        pytest.param(
            {"claude-unit-test": 4321, "vertex_ai/claude-unit-test@20990101": 1234},
            {},
            4321,
            id="unversioned-row-before-vertex-row",
        ),
        pytest.param(
            {"vertex_ai/claude-unit-test@20990101": 1234},
            {"model_info": {"max_output_tokens": 500}},
            500,
            id="deployment-cap-first",
        ),
        pytest.param({}, {}, None, id="no-row-keeps-default"),
    ),
)
def test_vertex_ai_anthropic_default_max_tokens_reads_vertex_row(
    monkeypatch: pytest.MonkeyPatch,
    cost_map_rows: Mapping[str, int],
    litellm_params: Mapping[str, object],
    expected_max_tokens: int | None,
) -> None:
    from litellm.constants import DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS

    for key, max_output_tokens in cost_map_rows.items():
        monkeypatch.setitem(litellm.model_cost, key, {"max_output_tokens": max_output_tokens})

    result: Final = VertexAIAnthropicConfig().transform_request(
        model="claude-unit-test@20990101",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params=dict(litellm_params),
        headers={},
    )

    assert result["max_tokens"] == (
        DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS if expected_max_tokens is None else expected_max_tokens
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_vertex_ai_anthropic_response_alone_is_enough_to_price_a_dated_model(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync_mode: bool,
) -> None:
    from litellm.main import vertex_partner_models_chat_completion

    input_rate: Final = 0.001
    output_rate: Final = 0.002
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setitem(
        vertex_partner_models_chat_completion._credentials_project_mapping,
        ("test-vertex-credentials", "test-project"),
        (Credentials(token="test-vertex-token"), "test-project"),
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "vertex_ai/claude-unit-test@20990101",
        {
            "litellm_provider": "vertex_ai-anthropic_models",
            "mode": "chat",
            "input_cost_per_token": input_rate,
            "output_cost_per_token": output_rate,
        },
    )
    respx_mock.post(
        "https://us-east5-aiplatform.googleapis.com/v1/projects/test-project/locations/us-east5/"
        "publishers/anthropic/models/claude-unit-test@20990101:rawPredict"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg-cost",
                "type": "message",
                "role": "assistant",
                "model": "claude-unit-test@20990101",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 40, "output_tokens": 7},
            },
        )
    )
    call_params: Final = {
        "model": "vertex_ai/claude-unit-test@20990101",
        "messages": [{"role": "user", "content": "hi"}],
        "vertex_project": "test-project",
        "vertex_location": "us-east5",
        "vertex_credentials": "test-vertex-credentials",
        "max_retries": 0,
    }

    response: Final = litellm.completion(**call_params) if sync_mode else await litellm.acompletion(**call_params)

    assert response._hidden_params["custom_llm_provider"] == "vertex_ai"
    assert litellm.completion_cost(completion_response=response) == pytest.approx(40 * input_rate + 7 * output_rate)
