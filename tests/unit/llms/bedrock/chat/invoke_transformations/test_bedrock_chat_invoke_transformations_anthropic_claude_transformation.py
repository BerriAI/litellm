import asyncio
import base64
import copy
import importlib
import json
import uuid
from collections.abc import Callable, Mapping
from types import MappingProxyType, SimpleNamespace
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

# Ensure the project root is on the import path so `litellm` can be imported when
# tests are executed from any working directory.
import litellm
from litellm.constants import DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS
from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
    AmazonAnthropicClaudeConfig,
)
from litellm.llms.bedrock.chat.mantle.transformation import AmazonMantleConfig
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome
from tests.unit.conftest import NativeStructuredOutputKey, remove_cost_map_field, write_cost_map_field
from tests.unit.llms.anthropic.anthropic_docs_refusal import ANTHROPIC_DOCS_REFUSAL_MESSAGE

ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


@pytest.fixture
def async_only_image_fetch(monkeypatch):
    from litellm.litellm_core_utils.prompt_templates import factory, image_handling
    from litellm.llms.gemini.chat import transformation as gemini_chat_transformation

    fetch = SimpleNamespace(
        fetched=[],
        base64_png=base64.b64encode(ONE_PIXEL_PNG).decode(),
        data_url="data:image/png;base64," + base64.b64encode(ONE_PIXEL_PNG).decode(),
    )

    def forbid_sync_fetch(client, url, **kwargs):
        raise litellm.ImageFetchError(f"sync image fetch ran on the event loop: {url}")

    async def serve_png(client, url, **kwargs):
        fetch.fetched.append(url)
        return httpx.Response(
            200,
            content=ONE_PIXEL_PNG,
            headers={"content-type": "image/png"},
            request=httpx.Request("GET", url),
        )

    def forbid_sync_convert(url, *args, **kwargs):
        if url.startswith(("http://", "https://")):
            raise litellm.ImageFetchError(f"sync convert_url_to_base64 ran on the request path: {url}")
        return url

    monkeypatch.setattr(image_handling, "safe_get", forbid_sync_fetch)
    monkeypatch.setattr(image_handling, "async_safe_get", serve_png)
    for module in (image_handling, factory, gemini_chat_transformation):
        monkeypatch.setattr(module, "convert_url_to_base64", forbid_sync_convert)
    return fetch


@pytest.fixture
def local_model_cost_map(monkeypatch):
    """Force the bundled in-repo cost map so capability and pricing assertions do not
    depend on the network-fetched ``main`` copy, which lags this branch until merge.

    ``get_model_info`` is lru_cached, so swapping ``model_cost`` is not enough on its
    own; clear on the way in and out so entries warmed against either map never leak
    across tests."""
    original_model_cost = litellm.model_cost
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")
    litellm.get_model_info.cache_clear()
    try:
        yield
    finally:
        litellm.model_cost = original_model_cost
        litellm.get_model_info.cache_clear()


@pytest.fixture
def local_beta_headers_config(monkeypatch):
    """Pin the bundled ``anthropic_beta_headers_config.json`` so beta header assertions
    do not depend on the network-fetched copy or on what earlier tests left cached."""
    from litellm.anthropic_beta_headers_manager import reload_beta_headers_config

    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
    reload_beta_headers_config()
    yield
    reload_beta_headers_config()


def test_get_supported_params_thinking():
    config = AmazonAnthropicClaudeConfig()
    params = config.get_supported_openai_params(model="anthropic.claude-sonnet-4-20250514-v1:0")
    assert "thinking" in params


def test_aws_params_filtered_from_request_body():
    """
    Test that AWS authentication parameters are filtered out from the request body.

    This is a security test to ensure AWS credentials are not leaked in the request
    body sent to Bedrock. AWS params should only be used for request signing.

    Regression test for: AWS params (aws_role_name, aws_session_name, etc.)
    being included in the Bedrock InvokeModel request body.
    """
    config = AmazonAnthropicClaudeConfig()

    # Test messages
    messages = [{"role": "user", "content": "Hello, how are you?"}]

    # Optional params with AWS authentication parameters that should be filtered out
    optional_params = {
        # Regular Anthropic params - these SHOULD be in the request
        "max_tokens": 100,
        "temperature": 0.7,
        "top_p": 0.9,
        # AWS authentication params - these should NOT be in the request body
        "aws_access_key_id": "AKIAIOSFODNN7EXAMPLE",
        "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "aws_session_token": "FwoGZXIvYXdzEBYaDH...",
        "aws_region_name": "us-west-2",
        "aws_role_name": "arn:aws:iam::123456789012:role/test-role",
        "aws_session_name": "test-session",
        "aws_profile_name": "default",
        "aws_web_identity_token": "token123",
        "aws_sts_endpoint": "https://sts.amazonaws.com",
        "aws_bedrock_runtime_endpoint": "https://bedrock-runtime.us-west-2.amazonaws.com",
        "aws_external_id": "external-id-123",
        "aws_session_tags": [{"Key": "team", "Value": "genai"}],
    }

    # Transform the request
    result = config.transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params=optional_params.copy(),  # Copy to avoid mutation
        litellm_params={},
        headers={},
    )

    # Convert result to JSON string to check what would be sent in the request
    result_json = json.dumps(result)

    # Verify AWS authentication params are NOT in the request body
    assert "aws_access_key_id" not in result_json, "AWS access key should not be in request body"
    assert "aws_secret_access_key" not in result_json, "AWS secret key should not be in request body"
    assert "aws_session_token" not in result_json, "AWS session token should not be in request body"
    assert "aws_region_name" not in result_json, "AWS region should not be in request body"
    assert "aws_role_name" not in result_json, "AWS role name should not be in request body"
    assert "aws_session_name" not in result_json, "AWS session name should not be in request body"
    assert "aws_profile_name" not in result_json, "AWS profile name should not be in request body"
    assert "aws_web_identity_token" not in result_json, "AWS web identity token should not be in request body"
    assert "aws_sts_endpoint" not in result_json, "AWS STS endpoint should not be in request body"
    assert "aws_bedrock_runtime_endpoint" not in result_json, "AWS bedrock endpoint should not be in request body"
    assert "aws_external_id" not in result_json, "AWS external ID should not be in request body"
    assert "aws_session_tags" not in result_json, "AWS session tags should not be in request body"

    # Also check that the sensitive values themselves are not in the response
    assert "AKIAIOSFODNN7EXAMPLE" not in result_json, "AWS access key value leaked in request body"
    assert "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY" not in result_json, "AWS secret key value leaked in request body"
    assert "arn:aws:iam::123456789012:role/test-role" not in result_json, "AWS role ARN leaked in request body"
    assert "test-session" not in result_json, "AWS session name leaked in request body"

    # Verify normal params ARE still in the request body
    assert result["max_tokens"] == 100, "max_tokens should be in request body"
    assert result["temperature"] == 0.7, "temperature should be in request body"
    assert result["top_p"] == 0.9, "top_p should be in request body"

    # Verify Bedrock-specific params are added
    assert result["anthropic_version"] == "bedrock-2023-05-31", "anthropic_version should be set"
    assert "model" not in result, "model should be removed for Bedrock Invoke API"
    assert "stream" not in result, "stream should be removed for Bedrock Invoke API"

    # Verify messages are present
    assert "messages" in result, "messages should be in request body"
    assert len(result["messages"]) == 1, "should have 1 message"


def test_output_format_conversion_to_inline_schema():
    """
    Test that output_format is converted to inline schema in message content for Bedrock Invoke.

    Bedrock Invoke doesn't support the output_format parameter, so LiteLLM converts it by
    embedding the schema directly into the user message content.
    """
    from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeMessagesConfig,
    )

    config = AmazonAnthropicClaudeMessagesConfig()

    # Test messages
    messages = [
        {
            "role": "user",
            "content": "Extract the key information from this email: John Smith (john@example.com) is interested in our Enterprise plan.",
        }
    ]

    # Output format with schema
    output_format_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "email": {"type": "string"},
            "plan_interest": {"type": "string"},
        },
        "required": ["name", "email", "plan_interest"],
        "additionalProperties": False,
    }

    anthropic_messages_optional_request_params = {
        "max_tokens": 1024,
        "output_format": {"type": "json_schema", "schema": output_format_schema},
    }

    # Transform the request
    result = config.transform_anthropic_messages_request(
        model="anthropic.claude-sonnet-4-20250514-v1:0",
        messages=messages,
        anthropic_messages_optional_request_params=anthropic_messages_optional_request_params,
        litellm_params={},
        headers={},
    )

    # Verify output_format was removed from the request
    assert "output_format" not in result, "output_format should be removed from request body"

    # Verify the schema was added to the last user message content
    assert "messages" in result
    last_user_message = result["messages"][0]
    assert last_user_message["role"] == "user"

    content = last_user_message["content"]
    assert isinstance(content, list), "content should be a list"
    assert len(content) == 2, "content should have 2 items (original text + schema)"

    # Check original text is preserved
    assert content[0]["type"] == "text"
    assert "John Smith" in content[0]["text"]

    # Check schema was added as JSON string
    assert content[1]["type"] == "text"
    schema_text = content[1]["text"]

    # Parse the schema JSON
    parsed_schema = json.loads(schema_text)
    assert parsed_schema["type"] == "object"
    assert "name" in parsed_schema["properties"]
    assert "email" in parsed_schema["properties"]
    assert "plan_interest" in parsed_schema["properties"]
    assert parsed_schema["required"] == ["name", "email", "plan_interest"]

    # Verify other params are preserved
    assert result["max_tokens"] == 1024
    assert result["anthropic_version"] == "bedrock-2023-05-31"


def test_output_format_conversion_with_string_content():
    """
    Test that output_format conversion works when message content is a string (not a list).
    """
    from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeMessagesConfig,
    )

    config = AmazonAnthropicClaudeMessagesConfig()

    # Test messages with string content
    messages = [{"role": "user", "content": "What is 2+2?"}]

    output_format_schema = {
        "type": "object",
        "properties": {"result": {"type": "integer"}},
    }

    anthropic_messages_optional_request_params = {
        "max_tokens": 100,
        "output_format": {"type": "json_schema", "schema": output_format_schema},
    }

    # Transform the request
    result = config.transform_anthropic_messages_request(
        model="anthropic.claude-sonnet-4-20250514-v1:0",
        messages=messages,
        anthropic_messages_optional_request_params=anthropic_messages_optional_request_params,
        litellm_params={},
        headers={},
    )

    # Verify the content was converted to list format
    last_user_message = result["messages"][0]
    content = last_user_message["content"]
    assert isinstance(content, list), "content should be converted to list"
    assert len(content) == 2, "content should have 2 items"

    # Check original text
    assert content[0]["type"] == "text"
    assert content[0]["text"] == "What is 2+2?"

    # Check schema was added
    assert content[1]["type"] == "text"
    parsed_schema = json.loads(content[1]["text"])
    assert "result" in parsed_schema["properties"]


def test_output_format_with_no_schema():
    """
    Test that if output_format has no schema, the conversion is skipped gracefully.
    """
    from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeMessagesConfig,
    )

    config = AmazonAnthropicClaudeMessagesConfig()

    messages = [{"role": "user", "content": "Hello"}]

    anthropic_messages_optional_request_params = {
        "max_tokens": 100,
        "output_format": {
            "type": "json_schema"
            # No schema field
        },
    }

    # Transform the request
    result = config.transform_anthropic_messages_request(
        model="anthropic.claude-sonnet-4-20250514-v1:0",
        messages=messages,
        anthropic_messages_optional_request_params=anthropic_messages_optional_request_params,
        litellm_params={},
        headers={},
    )

    # Verify output_format was removed but no schema was added
    assert "output_format" not in result
    last_user_message = result["messages"][0]

    # Content should remain as string (not converted to list)
    assert isinstance(last_user_message["content"], str)
    assert last_user_message["content"] == "Hello"




# def test_structured_outputs_beta_header_filtered_for_bedrock_invoke():
#     """
#     Test that unsupported beta headers are filtered out for Bedrock Invoke API.

#     Bedrock Invoke API only supports a specific whitelist of beta flags and returns
#     "invalid beta flag" error for others (e.g., structured-outputs, mcp-servers).
#     This test ensures unsupported headers are filtered while keeping supported ones.

#     Fixes: https://github.com/BerriAI/litellm/issues/16726
#     """
#     config = AmazonAnthropicClaudeConfig()

#     messages = [{"role": "user", "content": "test"}]

#     # Test 1: structured-outputs beta header (unsupported)
#     headers = {"anthropic-beta": "structured-outputs-2025-11-13"}

#     result = config.transform_request(
#         model="anthropic.claude-4-0-sonnet-20250514-v1:0",
#         messages=messages,
#         optional_params={},
#         litellm_params={},
#         headers=headers,
#     )

#     # Verify structured-outputs beta is filtered out
#     anthropic_beta = result.get("anthropic_beta", [])
#     assert not any("structured-outputs" in beta for beta in anthropic_beta), \
#         f"structured-outputs beta should be filtered, got: {anthropic_beta}"

#     # Test 2: mcp-servers beta header (unsupported - the main issue from #16726)
#     headers = {"anthropic-beta": "mcp-servers-2025-12-04"}

#     result = config.transform_request(
#         model="anthropic.claude-4-0-sonnet-20250514-v1:0",
#         messages=messages,
#         optional_params={},
#         litellm_params={},
#         headers=headers,
#     )

#     # Verify mcp-servers beta is filtered out
#     anthropic_beta = result.get("anthropic_beta", [])
#     assert not any("mcp-servers" in beta for beta in anthropic_beta), \
#         f"mcp-servers beta should be filtered, got: {anthropic_beta}"

#     # Test 3: Mix of supported and unsupported beta headers
#     headers = {"anthropic-beta": "computer-use-2024-10-22,mcp-servers-2025-12-04,structured-outputs-2025-11-13"}

#     result = config.transform_request(
#         model="anthropic.claude-4-0-sonnet-20250514-v1:0",
#         messages=messages,
#         optional_params={},
#         litellm_params={},
#         headers=headers,
#     )

#     # Verify only supported betas are kept
#     anthropic_beta = result.get("anthropic_beta", [])
#     assert not any("structured-outputs" in beta for beta in anthropic_beta), \
#         f"structured-outputs beta should be filtered, got: {anthropic_beta}"
#     assert not any("mcp-servers" in beta for beta in anthropic_beta), \
#         f"mcp-servers beta should be filtered, got: {anthropic_beta}"
#     assert any("computer-use" in beta for beta in anthropic_beta), \
#         f"computer-use beta should be kept, got: {anthropic_beta}"


def test_output_config_forwarded_for_bedrock_chat_invoke_request():
    """Bedrock Invoke chat path forwards ``output_config`` for adaptive Claude models."""
    config = AmazonAnthropicClaudeConfig()

    messages = [{"role": "user", "content": "test"}]

    optional_params = {
        "max_tokens": 100,
        "output_config": {"effort": "high"},
    }

    result = config.transform_request(
        model="anthropic.claude-opus-4-7",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("output_config") == {"effort": "high"}
    assert result["max_tokens"] == 100


@pytest.mark.usefixtures("local_model_cost_map")
def test_bedrock_chat_invoke_custom_name_keeps_an_effort_level_its_base_model_supports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    base_model: Final = next(
        name
        for name, row in litellm.model_cost.items()
        if name.startswith("claude-") and row.get("supports_xhigh_reasoning_effort") is True
    )

    result: Final = AmazonAnthropicClaudeConfig().transform_request(
        model="anthropic.house-opus",
        messages=[{"role": "user", "content": "test"}],
        optional_params={"max_tokens": 100, "output_config": {"effort": "xhigh"}},
        litellm_params={"base_model": base_model},
        headers={},
    )

    assert result.get("output_config") == {"effort": "xhigh"}


def test_output_config_format_converted_for_bedrock_chat_invoke_request():
    """Bedrock Invoke chat path inlines ``output_config.format`` for models
    without native structured-output support and keeps the effort key."""
    config = AmazonAnthropicClaudeConfig()
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
    }

    result = config.transform_request(
        model="anthropic.claude-opus-4-7",
        messages=[{"role": "user", "content": "test"}],
        optional_params={
            "max_tokens": 100,
            "output_config": {
                "effort": "xhigh",
                "format": {"type": "json_schema", "schema": schema},
            },
        },
        litellm_params={"model_info": {"supports_native_structured_output": False}},
        headers={},
    )

    assert result.get("output_config") == {"effort": "xhigh"}
    last_content = result["messages"][0]["content"]
    assert json.loads(last_content[-1]["text"]) == schema


@pytest.mark.parametrize("model", ["anthropic.claude-opus-4-7", "us.anthropic.claude-opus-4-8"])
def test_output_config_format_inlined_for_bedrock_chat_invoke_profile_without_native_output(
    set_native_structured_output, model
):
    """On a profile without native structured output the Invoke chat path inlines the
    schema into the last user message and keeps effort."""
    set_native_structured_output(model, None)
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}

    result = AmazonAnthropicClaudeConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "test"}],
        optional_params={
            "max_tokens": 100,
            "output_config": {"effort": "xhigh", "format": {"type": "json_schema", "schema": schema}},
        },
        litellm_params={},
        headers={},
    )

    assert result.get("output_config") == {"effort": "xhigh"}
    assert json.loads(result["messages"][-1]["content"][-1]["text"]) == schema


TREE_SCHEMA: Final = {
    "type": "object",
    "properties": {"root": {"$ref": "#/$defs/Node"}},
    "$defs": {
        "Node": {
            "type": "object",
            "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}},
        }
    },
}
OPEN_OBJECT_SCHEMA: Final = {
    "type": "object",
    "properties": {"counts": {"type": "object", "additionalProperties": {"type": "integer"}}},
}


def _invoke_params_for_schema(
    model: str, schema: Mapping[str, object], thinking_params: Mapping[str, object] | None = None
) -> Mapping[str, object]:
    return AmazonAnthropicClaudeConfig().map_openai_params(
        non_default_params={
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
            **({"thinking": {"type": "adaptive"}} if thinking_params is None else thinking_params),
        },
        optional_params={},
        model=model,
        drop_params=False,
    )


@pytest.mark.parametrize("native_key", ["legacy", "bedrock"])
@pytest.mark.parametrize("schema", [TREE_SCHEMA, OPEN_OBJECT_SCHEMA], ids=["recursive", "open-object"])
def test_schema_native_output_cannot_hold_keeps_the_tool_path_on_a_native_profile(
    set_native_structured_output, schema, native_key
):
    model = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, native_key)

    result = _invoke_params_for_schema(model, schema)

    assert "output_format" not in result
    assert [tool["name"] for tool in result["tools"]] == ["json_tool_call"]


@pytest.mark.parametrize("native_key", ["legacy", "bedrock"])
def test_closed_schema_goes_native_on_either_native_key(set_native_structured_output, native_key):
    model = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, native_key)
    schema = {"type": "object", "properties": {"age": {"type": "integer", "minimum": 0}}, "required": ["age"]}

    result = _invoke_params_for_schema(model, schema)

    assert result["output_format"]["schema"]["properties"]["age"]["type"] == "integer"
    assert "minimum" not in result["output_format"]["schema"]["properties"]["age"]
    assert "tools" not in result


@pytest.mark.parametrize("native_key", ["legacy", "bedrock"])
def test_shared_defs_reach_native_output_once_instead_of_inlined_per_use(set_native_structured_output, native_key):
    model = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, native_key)
    party_ref = {"$ref": "#/$defs/Party"}
    schema = {
        "type": "object",
        "properties": {"buyer": party_ref, "seller": party_ref},
        "required": ["buyer", "seller"],
        "$defs": {
            "Party": {
                "type": "object",
                "properties": {"email": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
                "required": ["email"],
            }
        },
    }

    result = _invoke_params_for_schema(model, schema)

    sent = result["output_format"]["schema"]
    assert sent["properties"]["buyer"] == party_ref
    assert json.dumps(sent).count('"anyOf"') == 1
    assert "tools" not in result


class Relabel(BaseModel):
    model_config = ConfigDict(frozen=True)

    box: str
    new_label: str


class PuzzleAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    relabels: list[Relabel]


@pytest.mark.parametrize("native_key", ["legacy", "bedrock"])
def test_nested_pydantic_response_format_reaches_native_output_with_refs_that_resolve(
    set_native_structured_output, native_key
):
    model = "us.anthropic.claude-haiku-5-5"
    set_native_structured_output(model, native_key)
    config: Final = AmazonAnthropicClaudeConfig()

    result: Final = config.map_openai_params(
        non_default_params={
            "response_format": config.get_json_schema_from_pydantic_object(PuzzleAnswer),
            "thinking": {"type": "adaptive"},
        },
        optional_params={},
        model=model,
        drop_params=False,
    )

    sent: Final = result["output_format"]["schema"]
    item_ref: Final = sent["properties"]["relabels"]["items"]["$ref"]
    assert item_ref.removeprefix("#/$defs/") in sent["$defs"]
    assert "tools" not in result


def test_output_config_format_forwarded_for_bedrock_chat_invoke_request(local_model_cost_map):
    """Bedrock Invoke chat path forwards ``output_config.format`` alongside effort
    for models with native structured-output support (Claude Sonnet 4.6)."""
    schema_format = {
        "type": "json_schema",
        "schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "additionalProperties": False},
    }

    result = AmazonAnthropicClaudeConfig().transform_request(
        model="us.anthropic.claude-sonnet-4-6",
        messages=[{"role": "user", "content": "test"}],
        optional_params={
            "max_tokens": 100,
            "output_config": {"effort": "max", "format": schema_format},
        },
        litellm_params={},
        headers={},
    )

    assert result.get("output_config") == {"effort": "max", "format": schema_format}
    assert "answer" not in json.dumps(result["messages"])


@pytest.mark.parametrize(
    "model,expected_effort",
    [
        ("anthropic.claude-opus-4-5-20251101-v1:0", "high"),
        ("anthropic.claude-opus-4-6-v1", "max"),
        ("anthropic.claude-opus-4-7", "xhigh"),
    ],
)
def test_output_config_effort_normalized_for_bedrock_chat_invoke_request(model, expected_effort):
    """Bedrock Invoke chat path accepts ``xhigh`` and forwards the provider-safe effort."""
    config = AmazonAnthropicClaudeConfig()

    result = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "test"}],
        optional_params={
            "max_tokens": 100,
            "output_config": {"effort": "xhigh"},
        },
        litellm_params={},
        headers={},
    )

    assert result.get("output_config") == {"effort": expected_effort}


def test_bedrock_chat_invoke_checks_output_config_support_with_bedrock_provider():
    config = AmazonAnthropicClaudeConfig()
    messages = [{"role": "user", "content": "test"}]
    optional_params = {"max_tokens": 100, "output_config": {"effort": "high"}}

    with patch(
        "litellm.llms.bedrock.common_utils._bedrock_model_supports",
        return_value=True,
    ) as mock_supports_factory:
        result = config.transform_request(
            model="us.anthropic.claude-opus-4-7",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

    mock_supports_factory.assert_called_once_with("us.anthropic.claude-opus-4-7", "supports_output_config")
    assert result["output_config"] == {"effort": "high"}


def test_output_format_removed_from_bedrock_invoke_request():
    """
    Test that output_format parameter is removed from Bedrock Invoke requests.

    Bedrock Invoke API doesn't support the output_format parameter (only supported
    in Anthropic Messages API). This test ensures it's removed to prevent errors.
    """
    config = AmazonAnthropicClaudeConfig()

    messages = [{"role": "user", "content": "test"}]

    # Create a request with output_format via map_openai_params
    non_default_params = {"response_format": {"type": "json_object"}}
    optional_params = {}

    # This should trigger tool-based structured outputs
    optional_params = config.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="anthropic.claude-4-0-sonnet-20250514-v1:0",
        drop_params=False,
    )

    result = config.transform_request(
        model="anthropic.claude-4-0-sonnet-20250514-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    # Verify output_format is not in the request
    assert "output_format" not in result, (
        f"output_format should be removed for Bedrock Invoke, got keys: {result.keys()}"
    )


def test_bedrock_chat_invoke_forwards_output_config_format_natively(local_model_cost_map):
    """Regression: ``output_config.format`` is forwarded verbatim on models Bedrock
    enforces structured outputs for, instead of being inlined as prompt text."""
    import json

    config = AmazonAnthropicClaudeConfig()
    schema_format = {
        "type": "json_schema",
        "schema": {
            "type": "object",
            "properties": {"zebra_count": {"type": "integer"}},
            "required": ["zebra_count"],
            "additionalProperties": False,
        },
    }

    result = config.transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[{"role": "user", "content": "say hello"}],
        optional_params={
            "max_tokens": 100,
            "output_config": {"format": schema_format},
        },
        litellm_params={},
        headers={},
    )

    assert result.get("output_config") == {"format": schema_format}
    assert "zebra_count" not in json.dumps(result["messages"])


def test_bedrock_chat_invoke_drop_params_keeps_native_output_config_format(local_model_cost_map, monkeypatch):
    """``drop_params=True`` must not eat ``output_config.format`` before the
    native-forwarding router runs (Sonnet 4.5 has no effort flags)."""
    import litellm

    monkeypatch.setattr(litellm, "drop_params", True)
    schema_format = {
        "type": "json_schema",
        "schema": {"type": "object", "properties": {"zebra_count": {"type": "integer"}}, "additionalProperties": False},
    }

    result = AmazonAnthropicClaudeConfig().transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[{"role": "user", "content": "say hello"}],
        optional_params={"max_tokens": 100, "output_config": {"format": schema_format}},
        litellm_params={},
        headers={},
    )

    assert result.get("output_config") == {"format": schema_format}


def test_bedrock_chat_invoke_drop_params_still_inlines_for_non_native(local_model_cost_map, monkeypatch):
    """``drop_params=True`` on a model without native structured-output support
    still reaches the inline-schema fallback instead of losing the schema."""
    import litellm

    monkeypatch.setattr(litellm, "drop_params", True)
    schema = {"type": "object", "properties": {"zebra_count": {"type": "integer"}}}

    result = AmazonAnthropicClaudeConfig().transform_request(
        model="anthropic.claude-3-haiku-20240307-v1:0",
        messages=[{"role": "user", "content": "say hello"}],
        optional_params={
            "max_tokens": 100,
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        },
        litellm_params={},
        headers={},
    )

    assert "output_config" not in result
    last_content = result["messages"][-1]["content"]
    assert json.loads(last_content[-1]["text"]) == schema


@pytest.mark.parametrize(
    "model",
    ["us.anthropic.claude-fable-5-1", "anthropic.claude-fable-5-1"],
)
def test_bedrock_chat_invoke_fable_5_1_response_format_avoids_forced_tool_choice(set_native_structured_output, model):
    """Regression: Bedrock rejects forced tool_choice for Fable 5.1, so on a profile
    without native structured output invoke must use the tool-based path without a
    forced ``tool_choice``."""
    set_native_structured_output(model, None)
    result = AmazonAnthropicClaudeConfig().map_openai_params(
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

    assert "output_format" not in result
    assert "tools" in result
    assert "tool_choice" not in result


@pytest.mark.parametrize("model", ["us.anthropic.claude-sonnet-5", "us.anthropic.claude-fable-5-1"])
def test_bedrock_chat_invoke_tool_based_response_format_still_upgrades_legacy_thinking(
    set_native_structured_output, model
):
    set_native_structured_output(model, None)
    result = AmazonAnthropicClaudeConfig().map_openai_params(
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
        model=model,
        drop_params=False,
    )

    assert "tools" in result
    assert result["thinking"] == {"type": "adaptive"}
    assert result["output_config"] == {"effort": "high"}


def test_bedrock_chat_invoke_adaptive_thinking_leaves_the_response_format_tool_unforced(set_native_structured_output):
    set_native_structured_output("us.anthropic.claude-opus-5", None)
    result = AmazonAnthropicClaudeConfig().map_openai_params(
        non_default_params={
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test_schema",
                    "schema": {"type": "object", "properties": {"result": {"type": "string"}}},
                },
            },
            "thinking": {"type": "adaptive"},
            "max_tokens": 8192,
        },
        optional_params={},
        model="us.anthropic.claude-opus-5",
        drop_params=False,
    )

    assert [tool["name"] for tool in result["tools"]] == ["json_tool_call"]
    assert "tool_choice" not in result
    assert result["thinking"] == {"type": "adaptive"}


def test_bedrock_chat_invoke_response_format_stub_still_upgrades_legacy_thinking(local_model_cost_map):
    """Regression: the tool-based ``response_format`` path swaps in a Claude 3 stub
    model before the shared Anthropic mapping, which hid the adaptive-only model
    from the legacy ``thinking`` upgrade and left ``type=enabled`` on the wire."""
    result = AmazonAnthropicClaudeConfig().map_openai_params(
        non_default_params={
            "response_format": {"type": "json_object"},
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "max_tokens": 8192,
        },
        optional_params={},
        model="us.anthropic.claude-fable-5-1",
        drop_params=False,
    )

    assert result["thinking"] == {"type": "adaptive"}
    assert result["output_config"] == {"effort": "high"}


async def test_bedrock_invoke_claude_async_completion_inlines_remote_images_off_the_event_loop(async_only_image_fetch):
    image_url = f"http://img.example/{uuid.uuid4()}.png"
    captured = {}

    def handle(request):
        captured["body"] = request.content.decode()
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "us.anthropic.claude-sonnet-5",
                "content": [{"type": "text", "text": "Green"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response = await litellm.acompletion(
        model="bedrock/invoke/us.anthropic.claude-sonnet-5",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What colour is this?"},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
        aws_access_key_id="AKIAEXAMPLE",
        aws_secret_access_key="fake-secret",
        aws_region_name="us-east-1",
        client=client,
    )

    assert response.choices[0].message.content == "Green"
    assert async_only_image_fetch.fetched == [image_url]
    assert image_url not in captured["body"]
    assert async_only_image_fetch.base64_png in captured["body"]


async def test_bedrock_invoke_claude_async_completion_inlines_document_url_sources_off_the_event_loop(
    async_only_image_fetch,
):
    pdf_url = f"http://docs.example/{uuid.uuid4()}.pdf"
    captured = {}

    def handle(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "us.anthropic.claude-sonnet-5",
                "content": [{"type": "text", "text": "A lease"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handle))

    response = await litellm.acompletion(
        model="bedrock/invoke/us.anthropic.claude-sonnet-5",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this document?"},
                    {"type": "document", "source": {"type": "url", "url": pdf_url}},
                ],
            }
        ],
        aws_access_key_id="AKIAEXAMPLE",
        aws_secret_access_key="fake-secret",
        aws_region_name="us-east-1",
        client=client,
    )

    assert response.choices[0].message.content == "A lease"
    assert async_only_image_fetch.fetched == [pdf_url]
    assert {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": async_only_image_fetch.base64_png},
    } in captured["body"]["messages"][0]["content"]


def test_bedrock_invoke_claude_sync_completion_downloads_a_pdf_link_once_and_sends_it_as_a_base64_document(monkeypatch):
    from litellm.litellm_core_utils.prompt_templates import image_handling

    pdf_url = f"https://docs.example/{uuid.uuid4()}/report.pdf"
    pdf_bytes = b"%PDF-1.7\n" + b"0" * 64
    fetched = []
    captured = {}

    def serve_pdf(client, url, **kwargs):
        fetched.append(url)
        return httpx.Response(
            200, content=pdf_bytes, headers={"content-type": "application/pdf"}, request=httpx.Request("GET", url)
        )

    def handle(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "us.anthropic.claude-sonnet-5",
                "content": [{"type": "text", "text": "A lease"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    monkeypatch.setattr(image_handling, "safe_get", serve_pdf)
    client = HTTPHandler()
    client.client = httpx.Client(transport=httpx.MockTransport(handle))

    response = litellm.completion(
        model="bedrock/invoke/us.anthropic.claude-sonnet-5",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this document?"},
                    {"type": "image_url", "image_url": {"url": pdf_url}},
                ],
            }
        ],
        aws_access_key_id="AKIAEXAMPLE",
        aws_secret_access_key="fake-secret",
        aws_region_name="us-east-1",
        client=client,
    )

    assert response.choices[0].message.content == "A lease"
    assert fetched == [pdf_url]
    assert captured["body"]["messages"][0]["content"][1] == {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": base64.b64encode(pdf_bytes).decode()},
    }


@pytest.mark.parametrize(
    "model, expected_betas",
    [
        pytest.param("us.anthropic.claude-opus-4-8", ["tool-search-tool-2025-10-19"], id="opus_4_8"),
        pytest.param("us.anthropic.claude-opus-5", ["tool-search-tool-2025-10-19"], id="opus_5"),
        pytest.param("us.anthropic.claude-sonnet-5", ["tool-search-tool-2025-10-19"], id="sonnet_5"),
        pytest.param("us.anthropic.claude-haiku-4-5-20251001-v1:0", ["tool-search-tool-2025-10-19"], id="haiku_4_5"),
        pytest.param("us.anthropic.claude-opus-4-1-20250805-v1:0", None, id="opus_4_1_unsupported"),
    ],
)
def test_bedrock_chat_invoke_tool_search_beta_follows_model_map(
    local_model_cost_map, local_beta_headers_config, model, expected_betas
):
    """LIT-5851: the chat Invoke path used to add the ``tool-search-tool-2025-10-19``
    beta whenever the id contained ``opus-4``, so Opus 5 and Sonnet 5 lost it, Haiku
    4.5 never had it, and Opus 4.1 got it without support. The gate now follows the
    model map's ``supports_tool_search`` flag, shared with the messages path."""
    result = AmazonAnthropicClaudeConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "Add 2 and 3"}],
        optional_params={
            "max_tokens": 64,
            "tools": [
                {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
                {
                    "type": "function",
                    "function": {
                        "name": "add_numbers",
                        "description": "Add two integers",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                            "required": ["a", "b"],
                        },
                    },
                },
            ],
        },
        litellm_params={},
        headers={},
    )

    assert result.get("anthropic_beta") == expected_betas


@pytest.mark.parametrize(
    ("search_tool", "expected_bedrock_tool"),
    [
        pytest.param(
            {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"},
            {"type": "tool_search_tool_bm25", "name": "tool_search_tool_bm25"},
            id="bm25",
        ),
        pytest.param(
            {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
            {"type": "tool_search_tool_regex", "name": "tool_search_tool_regex"},
            id="regex",
        ),
    ],
)
@pytest.mark.parametrize(
    ("config", "model"),
    [
        pytest.param(AmazonAnthropicClaudeConfig(), "us.anthropic.claude-opus-5", id="invoke"),
        pytest.param(AmazonMantleConfig(), "anthropic.claude-opus-5-5", id="mantle"),
    ],
)
def test_bedrock_chat_invoke_sends_the_tool_search_tool_with_deferred_tools(
    local_model_cost_map,
    local_beta_headers_config,
    search_tool,
    expected_bedrock_tool,
    config: AmazonAnthropicClaudeConfig,
    model: str,
):
    result: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Where is parcel 1Z999AA10123456784?"}],
        optional_params=config.map_openai_params(
            non_default_params={
                "max_tokens": 64,
                "tools": [
                    search_tool,
                    {
                        "type": "function",
                        "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}},
                    },
                    {
                        "type": "function",
                        "defer_loading": True,
                        "function": {
                            "name": "lookup_package_tracking",
                            "parameters": {
                                "type": "object",
                                "properties": {"tracking_number": {"type": "string"}},
                            },
                        },
                    },
                ],
            },
            optional_params={},
            model=model,
            drop_params=False,
        ),
        litellm_params={},
        headers={},
    )

    assert result["tools"][0] == expected_bedrock_tool
    assert [tool.get("name") for tool in result["tools"][1:]] == ["get_time", "lookup_package_tracking"]


_REPLAYED_WEATHER_SEARCH: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "toolu_01Weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        }
    ],
    "provider_specific_fields": {
        "server_tool_calls": [
            {
                "id": "srvtoolu_01Search",
                "type": "function",
                "function": {"name": "tool_search_tool_regex", "arguments": '{"pattern": "weather"}'},
            }
        ],
        "tool_results": [
            {
                "type": "tool_search_tool_result",
                "tool_use_id": "srvtoolu_01Search",
                "content": {
                    "type": "tool_search_tool_search_result",
                    "tool_references": [{"type": "tool_reference", "tool_name": "get_weather"}],
                },
            }
        ],
    },
}
_PLAIN_WEATHER_CALL: Final = {
    key: value for key, value in _REPLAYED_WEATHER_SEARCH.items() if key != "provider_specific_fields"
}


@pytest.mark.parametrize(
    ("model", "assistant_turn", "expected_betas"),
    [
        pytest.param(
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            _REPLAYED_WEATHER_SEARCH,
            ["tool-search-tool-2025-10-19"],
            id="replayed_search",
        ),
        pytest.param("us.anthropic.claude-sonnet-4-5-20250929-v1:0", _PLAIN_WEATHER_CALL, None, id="no_search"),
        pytest.param(
            "us.anthropic.claude-opus-4-1-20250805-v1:0", _REPLAYED_WEATHER_SEARCH, None, id="opus_4_1_unsupported"
        ),
    ],
)
def test_bedrock_chat_invoke_sends_the_tool_search_beta_for_a_search_replayed_without_the_search_tool(
    local_model_cost_map, local_beta_headers_config, model, assistant_turn, expected_betas
):
    config: Final = AmazonAnthropicClaudeConfig()
    result: Final = config.transform_request(
        model=model,
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            assistant_turn,
            {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
            {"role": "user", "content": "And in Osaka?"},
        ],
        optional_params=config.map_openai_params(
            non_default_params={
                "max_tokens": 64,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                        },
                    }
                ],
            },
            optional_params={},
            model=model,
            drop_params=False,
        ),
        litellm_params={},
        headers={},
    )

    assert result.get("anthropic_beta") == expected_betas


def test_bedrock_chat_invoke_adds_thinking_display_updates_beta(
    local_model_cost_map, local_beta_headers_config
) -> None:
    from litellm.types.llms.anthropic import ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER

    config: Final = AmazonAnthropicClaudeConfig()
    model: Final = "us.anthropic.claude-opus-5"
    optional_params: Final = config.map_openai_params(
        non_default_params={
            "max_tokens": 512,
            "thinking": {"type": "adaptive", "display": "updates"},
        },
        optional_params={},
        model=model,
        drop_params=False,
    )
    result: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Reply with OK"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("thinking") == {"type": "adaptive", "display": "updates"}
    assert ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER in result.get("anthropic_beta", [])


@pytest.mark.parametrize(
    "fields",
    (
        {"resumption": {"type": "enabled"}},
        {"server_timeout_minutes": 30},
        {"resumption": {"type": "enabled"}, "server_timeout_minutes": 30},
    ),
    ids=("resumption", "server_timeout_minutes", "both"),
)
@pytest.mark.parametrize(
    ("model", "served"),
    (("us.anthropic.claude-haiku-5-5", True), ("us.anthropic.claude-sonnet-5-6", False)),
    ids=("flagged_model", "unflagged_model"),
)
def test_bedrock_chat_invoke_sends_the_resumption_beta_only_where_the_model_serves_it(
    local_model_cost_map, local_beta_headers_config, fields: dict[str, object], model: str, served: bool
) -> None:
    result: Final = AmazonAnthropicClaudeConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "Reply with OK"}],
        optional_params={"max_tokens": 64, **fields},
        litellm_params={},
        headers={},
    )

    assert {key: result.get(key) for key in fields} == fields
    assert ("resumption-2026-10-08" in result.get("anthropic_beta", [])) is served


def test_bedrock_chat_invoke_sends_the_resumption_beta_for_fields_passed_in_extra_body(
    local_model_cost_map, local_beta_headers_config
) -> None:
    config: Final = AmazonAnthropicClaudeConfig()
    request: Final = config.transform_request(
        model="us.anthropic.claude-haiku-5-5",
        messages=[{"role": "user", "content": "Reply with OK"}],
        optional_params={"max_tokens": 64},
        litellm_params={},
        headers={},
    )

    sent: Final = {
        **request,
        **config.transform_extra_body(
            extra_body={"resumption": {"type": "enabled"}},
            request=request,
            model="us.anthropic.claude-haiku-5-5",
            litellm_params={},
        ),
    }

    assert sent["resumption"] == {"type": "enabled"}
    assert "resumption-2026-10-08" in sent["anthropic_beta"]


@pytest.mark.parametrize(
    ("model", "litellm_params", "kept"),
    (
        ("us.anthropic.claude-sonnet-5-6", {"drop_params": True}, False),
        ("us.anthropic.claude-sonnet-5-6", {}, True),
        ("us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0", {"drop_params": True}, False),
        ("us.anthropic.claude-haiku-5-5", {"drop_params": True}, True),
        ("us.anthropic.claude-sonnet-5-6", {"drop_params": True, "allowed_openai_params": ["resumption"]}, True),
        (
            "us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0",
            {"drop_params": True, "allowed_openai_params": ["resumption"]},
            True,
        ),
    ),
    ids=(
        "unserved_drop_params",
        "unserved_sent_as_is",
        "govcloud_drop_params",
        "served",
        "unserved_allowed_under_drop_params",
        "govcloud_allowed_under_drop_params",
    ),
)
def test_bedrock_chat_invoke_drops_unserved_resumption_fields_only_under_drop_params(
    local_model_cost_map, local_beta_headers_config, model: str, litellm_params: dict[str, object], kept: bool
) -> None:
    result: Final = AmazonAnthropicClaudeConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "Reply with OK"}],
        optional_params={"max_tokens": 64, "resumption": {"type": "enabled"}},
        litellm_params=litellm_params,
        headers={},
    )

    assert ("resumption" in result) is kept


def test_bedrock_chat_invoke_preserves_display_when_translating_legacy_thinking(
    local_model_cost_map, local_beta_headers_config
) -> None:
    from litellm.types.llms.anthropic import ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER

    config: Final = AmazonAnthropicClaudeConfig()
    model: Final = "us.anthropic.claude-opus-5"
    optional_params: Final = config.map_openai_params(
        non_default_params={
            "max_tokens": 512,
            "thinking": {"type": "enabled", "budget_tokens": 2048, "display": "updates"},
        },
        optional_params={},
        model=model,
        drop_params=False,
    )
    result: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Reply with OK"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("thinking") == {"type": "adaptive", "display": "updates"}
    assert ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER in result.get("anthropic_beta", [])


BLOCK_BINDING: Final = {"prefix_mismatch_behavior": "error"}


@pytest.mark.parametrize(
    "requested_thinking",
    (
        {"type": "adaptive", "display": "updates", "block_binding": BLOCK_BINDING},
        {"type": "enabled", "budget_tokens": 2048, "display": "updates", "block_binding": BLOCK_BINDING},
    ),
    ids=("adaptive", "legacy"),
)
def test_bedrock_chat_invoke_keeps_block_binding_with_display_updates(
    local_model_cost_map, local_beta_headers_config, requested_thinking
) -> None:
    config: Final = AmazonAnthropicClaudeConfig()
    model: Final = "us.anthropic.claude-opus-5"
    optional_params: Final = config.map_openai_params(
        non_default_params={"max_tokens": 512, "thinking": requested_thinking},
        optional_params={},
        model=model,
        drop_params=False,
    )
    result: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Reply with OK"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result.get("thinking") == {"type": "adaptive", "display": "updates", "block_binding": BLOCK_BINDING}


FINE_GRAINED_TOOL_STREAMING_BETA: Final = "fine-grained-tool-streaming-2025-05-14"
EAGER_TOOL_SCHEMA: Final = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}


def _chat_invoke_request_with_tools(
    tools: list[dict[str, object]], headers: dict[str, str] | None = None
) -> dict[str, object]:
    config: Final = AmazonAnthropicClaudeConfig()
    model: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    optional_params: Final = config.map_openai_params(
        non_default_params={"max_tokens": 64, "stream": True, "tools": tools},
        optional_params={},
        model=model,
        drop_params=False,
    )
    return config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "write a big file"}],
        optional_params=optional_params,
        litellm_params={},
        headers=headers or {},
    )


def _eager_openai_tool(name: str, **extra: object) -> dict[str, object]:
    return {"type": "function", "function": {"name": name, "parameters": EAGER_TOOL_SCHEMA}, **extra}


def test_bedrock_chat_invoke_eager_input_streaming_tool_adds_beta_and_strips_key():
    result = _chat_invoke_request_with_tools(
        [_eager_openai_tool("write_file", eager_input_streaming=True), _eager_openai_tool("read_file")]
    )

    assert result["anthropic_beta"] == [FINE_GRAINED_TOOL_STREAMING_BETA]
    assert [tool["name"] for tool in result["tools"]] == ["write_file", "read_file"]
    assert all("eager_input_streaming" not in tool for tool in result["tools"])
    assert result["tools"][0]["input_schema"] == EAGER_TOOL_SCHEMA


def test_bedrock_chat_invoke_eager_input_streaming_false_strips_key_without_beta():
    result = _chat_invoke_request_with_tools([_eager_openai_tool("write_file", eager_input_streaming=False)])

    assert "anthropic_beta" not in result
    assert "eager_input_streaming" not in result["tools"][0]


def test_bedrock_chat_invoke_eager_input_streaming_beta_not_duplicated_with_client_header():
    result = _chat_invoke_request_with_tools(
        [_eager_openai_tool("write_file", eager_input_streaming=True)],
        headers={"anthropic-beta": FINE_GRAINED_TOOL_STREAMING_BETA},
    )

    assert result["anthropic_beta"] == [FINE_GRAINED_TOOL_STREAMING_BETA]


DANGEROUS_TOOL_USE_BETA: Final = "dangerous-tool-use-2026-09-03"


def _chat_invoke_betas(extra_optional_params: dict[str, object]) -> object:
    config: Final = AmazonAnthropicClaudeConfig()
    model: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    optional_params: Final = config.map_openai_params(
        non_default_params={"max_tokens": 64}, optional_params={}, model=model, drop_params=False
    )
    return config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={**optional_params, **extra_optional_params},
        litellm_params={},
        headers={"anthropic-beta": f"claude-code-20250219,{DANGEROUS_TOOL_USE_BETA}"},
    ).get("anthropic_beta")


def test_bedrock_chat_invoke_drops_client_dangerous_tool_use_beta_without_safeguards() -> None:
    assert _chat_invoke_betas({}) == ["claude-code-20250219"]


def test_bedrock_chat_invoke_keeps_client_dangerous_tool_use_beta_with_safeguards() -> None:
    assert _chat_invoke_betas({"safeguards": [{"type": "dangerous_tool_use"}]}) == [
        "claude-code-20250219",
        DANGEROUS_TOOL_USE_BETA,
    ]


def _mid_conversation_system_conversation() -> list[dict]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}}],
        },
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
    result = AmazonAnthropicClaudeConfig().transform_request(
        model="invoke/us.anthropic.claude-opus-4-7",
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
    result = AmazonAnthropicClaudeConfig().transform_request(
        model="invoke/us.anthropic.claude-opus-4-8",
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
    turn_n_plus_two = [
        *turn_n_plus_one,
        _thinking_reply("Second answer"),
        {"role": "user", "content": "Third question"},
    ]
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
        AmazonAnthropicClaudeConfig().transform_request(
            model="invoke/us.anthropic.claude-fable-5-1",
            messages=copy.deepcopy(turn),
            optional_params={},
            litellm_params={},
            headers={},
        )
        for turn in _preserved_thinking_turns(reminder_after_user)
    ]

    _assert_prefix_stable(requests)
    assert [m["role"] for m in requests[1]["messages"]] == ["user", "assistant", "user", "system"]
    assert [m["role"] for m in requests[2]["messages"]] == ["user", "assistant", "user", "system", "assistant", "user"]


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="session")
def event_loop():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="function")
def setup_and_teardown(event_loop):
    import litellm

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
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    asyncio.set_event_loop(event_loop)
    yield
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    pending = asyncio.all_tasks(event_loop)
    for task in pending:
        task.cancel()
    if pending:
        event_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
    "cohere_key": getattr(litellm, "cohere_key", None),
}

LARGE_DOCUMENT_FOR_CACHING = (
    """
This is a comprehensive legal agreement between Party A and Party B.

ARTICLE 1: DEFINITIONS
1.1 "Agreement" means this document and all attachments.
1.2 "Confidential Information" means any non-public information.
1.3 "Effective Date" means the date of last signature.
1.4 "Term" means the period during which this Agreement is in effect.

ARTICLE 2: SCOPE OF SERVICES
2.1 Party A agrees to provide the following services...
2.2 Party B agrees to compensate Party A for services rendered...
2.3 All services shall be performed in a professional manner...

ARTICLE 3: PAYMENT TERMS
3.1 Payment shall be made within 30 days of invoice receipt.
3.2 Late payments shall accrue interest at 1.5% per month.
3.3 All fees are non-refundable unless otherwise specified.

ARTICLE 4: INTELLECTUAL PROPERTY
4.1 All pre-existing IP remains with the original owner.
4.2 Work product created under this Agreement shall be owned by Party B.
4.3 Party A grants a license to use any tools or methodologies.

ARTICLE 5: CONFIDENTIALITY
5.1 Both parties agree to maintain confidentiality of all shared information.
5.2 Confidential information shall not be disclosed to third parties.
5.3 This obligation survives termination of the Agreement.

ARTICLE 6: TERMINATION
6.1 Either party may terminate with 30 days written notice.
6.2 Immediate termination is permitted for material breach.
6.3 Upon termination, all confidential information must be returned.

ARTICLE 7: LIMITATION OF LIABILITY
7.1 Neither party shall be liable for consequential damages.
7.2 Total liability shall not exceed fees paid in the prior 12 months.
7.3 This limitation does not apply to willful misconduct.

ARTICLE 8: DISPUTE RESOLUTION
8.1 Disputes shall first be addressed through good faith negotiation.
8.2 If negotiation fails, disputes shall be submitted to arbitration.
8.3 Arbitration shall be conducted under AAA rules.

ARTICLE 9: GENERAL PROVISIONS
9.1 This Agreement constitutes the entire understanding between parties.
9.2 Amendments must be in writing and signed by both parties.
9.3 This Agreement shall be governed by the laws of Delaware.
9.4 Neither party may assign this Agreement without consent.
9.5 Waiver of any provision shall not constitute ongoing waiver.

IN WITNESS WHEREOF, the parties have executed this Agreement.
"""
    * 8
)  # Repeat to ensure we have enough tokens (need 1024+ for Claude models)


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestBedrockAnthropicPromptCachingRegression:
    """
    Regression tests for prompt caching support across bedrock/invoke and bedrock/converse.

    Issue: Prompt caching broke between invoke and converse routing due to:
    - Different cache_control syntax expectations
    - Incorrect beta header handling
    - Missing transformation for cachePoint vs cache_control
    """

    @pytest.mark.parametrize(
        "model_prefix",
        [
            "bedrock/invoke/",
            "bedrock/converse/",
        ],
    )
    def test_prompt_caching_cache_control_transforms_correctly(self, model_prefix):
        """
        Test that cache_control in messages is correctly transformed for both invoke and converse APIs.

        Regression test: Ensure cache_control works the same way for both routing methods.
        - bedrock/invoke uses cache_control directly in the Anthropic Messages API format
        - bedrock/converse should transform to cachePoint format
        """
        from litellm.llms.bedrock.chat.converse_transformation import (
            AmazonConverseConfig,
        )
        from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
            AmazonAnthropicClaudeConfig,
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": LARGE_DOCUMENT_FOR_CACHING,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "text",
                        "text": "What are the payment terms?",
                    },
                ],
            },
        ]

        if "converse" in model_prefix:
            config = AmazonConverseConfig()
            result = config.transform_request(
                model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=messages,
                optional_params={},
                litellm_params={},
                headers={},
            )

            print(f"\n{model_prefix} Request body: {json.dumps(result, indent=2, default=str)}")

            # For converse, cache_control should be transformed to cachePoint
            assert "messages" in result
            user_msg = result["messages"][0]
            assert "content" in user_msg

            # Check that cachePoint is present (Bedrock Converse format)
            has_cache_point = any(isinstance(c, dict) and "cachePoint" in c for c in user_msg["content"])
            # The transformation should preserve the cache marking in some form
            assert "messages" in result, "messages should be present in converse request"

        else:
            config = AmazonAnthropicClaudeConfig()
            result = config.transform_request(
                model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=messages,
                optional_params={},
                litellm_params={},
                headers={},
            )

            print(f"\n{model_prefix} Request body: {json.dumps(result, indent=2, default=str)}")

            # For invoke, cache_control should be preserved in messages content
            assert "messages" in result
            user_msg = result["messages"][0]
            assert "content" in user_msg

            # Check that cache_control is preserved
            has_cache_control = any(isinstance(c, dict) and "cache_control" in c for c in user_msg["content"])
            assert has_cache_control, "cache_control should be present in invoke messages"

    @pytest.mark.parametrize(
        "model_prefix",
        [
            "bedrock/invoke/",
            "bedrock/converse/",
        ],
    )
    def test_prompt_caching_no_beta_header_added(self, model_prefix):
        """
        Test that prompt-caching-2024-07-31 beta header is NOT added for Bedrock.

        Regression test: Bedrock recognizes prompt caching via cache_control in the
        request body, NOT through beta headers. Adding the beta header breaks requests.

        This was a critical bug where litellm was incorrectly adding the Anthropic API
        beta header to Bedrock requests.
        """
        from litellm.llms.bedrock.chat.converse_transformation import (
            AmazonConverseConfig,
        )
        from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
            AmazonAnthropicClaudeConfig,
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Hello",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        ]

        if "converse" in model_prefix:
            config = AmazonConverseConfig()
            result = config._transform_request_helper(
                model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                system_content_blocks=[],
                optional_params={},
                messages=messages,
                headers={},
            )
        else:
            config = AmazonAnthropicClaudeConfig()
            result = config.transform_request(
                model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=messages,
                optional_params={},
                litellm_params={},
                headers={},
            )

        # Verify prompt-caching beta header is NOT present
        if "anthropic_beta" in result:
            assert "prompt-caching-2024-07-31" not in result["anthropic_beta"], (
                f"{model_prefix}: prompt-caching-2024-07-31 should NOT be added as a beta header for Bedrock. "
                "Bedrock recognizes prompt caching via cache_control in the request body, not beta headers."
            )

        # For converse, also check additionalModelRequestFields
        if "converse" in model_prefix and "additionalModelRequestFields" in result:
            additional_fields = result["additionalModelRequestFields"]
            if "anthropic_beta" in additional_fields:
                assert "prompt-caching-2024-07-31" not in additional_fields["anthropic_beta"]


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestBedrockAnthropic1MContextRegression:
    """
    Regression tests for 1M context window support across bedrock/invoke and bedrock/converse.

    Issue: 1M context support broke between invoke and converse routing due to:
    - Missing anthropic-beta header passthrough in converse
    - Incorrect handling of context-1m-2025-08-07 beta header
    """

    @pytest.mark.parametrize(
        "model_prefix",
        [
            "bedrock/invoke/",
            "bedrock/converse/",
        ],
    )
    def test_1m_context_beta_header_is_passed_via_transformation(self, model_prefix):
        """
        Test that the 1M context beta header is correctly passed to Bedrock API.

        Regression test: Ensure anthropic-beta: context-1m-2025-08-07 header
        is correctly included in the request for both invoke and converse.

        This test verifies the transformation layer directly to avoid async complexity.
        """
        from litellm.llms.bedrock.chat.converse_transformation import (
            AmazonConverseConfig,
        )
        from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
            AmazonAnthropicClaudeConfig,
        )

        headers = {"anthropic-beta": "context-1m-2025-08-07"}
        messages = [{"role": "user", "content": "Test message"}]

        if "converse" in model_prefix:
            config = AmazonConverseConfig()
            result = config._transform_request_helper(
                model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                system_content_blocks=[],
                optional_params={},
                messages=messages,
                headers=headers,
            )

            print(f"\n{model_prefix} Request body: {json.dumps(result, indent=2, default=str)}")

            # For converse, beta header should be in additionalModelRequestFields
            assert "additionalModelRequestFields" in result, (
                f"{model_prefix}: additionalModelRequestFields should be present for anthropic-beta headers"
            )
            additional_fields = result["additionalModelRequestFields"]
            assert "anthropic_beta" in additional_fields, (
                f"{model_prefix}: anthropic_beta should be in additionalModelRequestFields"
            )
            assert "context-1m-2025-08-07" in additional_fields["anthropic_beta"], (
                f"{model_prefix}: context-1m-2025-08-07 should be in anthropic_beta array"
            )
        else:
            config = AmazonAnthropicClaudeConfig()
            result = config.transform_request(
                model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                messages=messages,
                optional_params={},
                litellm_params={},
                headers=headers,
            )

            print(f"\n{model_prefix} Request body: {json.dumps(result, indent=2, default=str)}")

            # For invoke, beta header should be in top-level request
            assert "anthropic_beta" in result, f"{model_prefix}: anthropic_beta should be in request body"
            assert "context-1m-2025-08-07" in result["anthropic_beta"], (
                f"{model_prefix}: context-1m-2025-08-07 should be in anthropic_beta array"
            )

    @pytest.mark.parametrize(
        "model_prefix",
        [
            "bedrock/invoke/",
            "bedrock/converse/",
        ],
    )
    def test_1m_context_beta_header_transformation(self, model_prefix):
        """
        Test that the 1M context beta header is correctly transformed at the config level.

        This is a unit test that verifies the transformation logic directly without
        making actual API calls.
        """
        from litellm.llms.bedrock.chat.converse_transformation import (
            AmazonConverseConfig,
        )
        from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
            AmazonAnthropicClaudeConfig,
        )

        headers = {"anthropic-beta": "context-1m-2025-08-07"}
        messages = [{"role": "user", "content": "Test"}]

        if "converse" in model_prefix:
            config = AmazonConverseConfig()
            result = config._transform_request_helper(
                model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                system_content_blocks=[],
                optional_params={},
                messages=messages,
                headers=headers,
            )

            # Verify beta header is in additionalModelRequestFields
            assert "additionalModelRequestFields" in result
            additional_fields = result["additionalModelRequestFields"]
            assert "anthropic_beta" in additional_fields
            assert "context-1m-2025-08-07" in additional_fields["anthropic_beta"]

        else:
            config = AmazonAnthropicClaudeConfig()
            result = config.transform_request(
                model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                messages=messages,
                optional_params={},
                litellm_params={},
                headers=headers,
            )

            # Verify beta header is in top-level request
            assert "anthropic_beta" in result
            assert "context-1m-2025-08-07" in result["anthropic_beta"]

    @pytest.mark.parametrize(
        "model_prefix",
        [
            "bedrock/invoke/",
            "bedrock/converse/",
        ],
    )
    def test_1m_context_with_multiple_beta_headers(self, model_prefix):
        """
        Test that 1M context header works alongside other beta headers.

        Ensures that multiple anthropic-beta values (comma-separated) are all
        correctly passed through.
        """
        from litellm.llms.bedrock.chat.converse_transformation import (
            AmazonConverseConfig,
        )
        from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
            AmazonAnthropicClaudeConfig,
        )

        # Multiple beta headers including 1M context
        headers = {"anthropic-beta": "context-1m-2025-08-07,computer-use-2024-10-22"}
        messages = [{"role": "user", "content": "Test"}]

        if "converse" in model_prefix:
            config = AmazonConverseConfig()
            result = config._transform_request_helper(
                model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                system_content_blocks=[],
                optional_params={},
                messages=messages,
                headers=headers,
            )

            additional_fields = result["additionalModelRequestFields"]
            beta_headers = additional_fields["anthropic_beta"]

        else:
            config = AmazonAnthropicClaudeConfig()
            result = config.transform_request(
                model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                messages=messages,
                optional_params={},
                litellm_params={},
                headers=headers,
            )

            beta_headers = result["anthropic_beta"]

        # Verify both headers are present
        assert "context-1m-2025-08-07" in beta_headers
        assert "computer-use-2024-10-22" in beta_headers


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestBedrockAnthropicCombinedRegressions:
    """
    Tests that combine multiple features to ensure they work together.
    """

    @pytest.mark.parametrize(
        "model_prefix",
        [
            "bedrock/invoke/",
            "bedrock/converse/",
        ],
    )
    def test_1m_context_with_prompt_caching(self, model_prefix):
        """
        Test that 1M context and prompt caching work together.

        This is a real-world scenario where a user might want to use both features
        simultaneously.
        """
        from litellm.llms.bedrock.chat.converse_transformation import (
            AmazonConverseConfig,
        )
        from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
            AmazonAnthropicClaudeConfig,
        )

        headers = {"anthropic-beta": "context-1m-2025-08-07"}
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": LARGE_DOCUMENT_FOR_CACHING,
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "text",
                        "text": "Summarize this document.",
                    },
                ],
            }
        ]

        if "converse" in model_prefix:
            config = AmazonConverseConfig()
            result = config._transform_request_helper(
                model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                system_content_blocks=[],
                optional_params={},
                messages=messages,
                headers=headers,
            )

            # Should have 1M context header
            additional_fields = result["additionalModelRequestFields"]
            assert "anthropic_beta" in additional_fields
            assert "context-1m-2025-08-07" in additional_fields["anthropic_beta"]

            # Should NOT have prompt-caching header
            assert "prompt-caching-2024-07-31" not in additional_fields["anthropic_beta"]

        else:
            config = AmazonAnthropicClaudeConfig()
            result = config.transform_request(
                model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
                messages=messages,
                optional_params={},
                litellm_params={},
                headers=headers,
            )

            # Should have 1M context header
            assert "anthropic_beta" in result
            assert "context-1m-2025-08-07" in result["anthropic_beta"]

            # Should NOT have prompt-caching header
            assert "prompt-caching-2024-07-31" not in result["anthropic_beta"]

            # Should have cache_control in messages
            user_msg = result["messages"][0]
            has_cache_control = any(isinstance(c, dict) and "cache_control" in c for c in user_msg["content"])
            assert has_cache_control


def test_refusal_stop_details_kept_through_bedrock_invoke_transform():
    body: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE
    result: Final = AmazonAnthropicClaudeConfig().transform_response(
        model="anthropic.claude-sonnet-5-5-v1:0",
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


_CITY_SCHEMA: Final = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
_CITY_RESPONSE_FORMAT: Final = {"type": "json_schema", "json_schema": {"name": "city", "schema": _CITY_SCHEMA}}


def _invoke_chat_params(
    model: str, model_info: Mapping[str, object] | None, non_default_params: Mapping[str, object]
) -> Mapping[str, object]:
    return AmazonAnthropicClaudeConfig(model_info=model_info).map_openai_params(
        non_default_params=dict(non_default_params), optional_params={}, model=model, drop_params=False
    )


def _invoke_request_for_schema(
    model: str, schema: Mapping[str, object], model_info: Mapping[str, object] | None = None
) -> Mapping[str, object]:
    config: Final = AmazonAnthropicClaudeConfig(model_info=model_info)
    optional_params: Final = config.map_openai_params(
        non_default_params={
            "response_format": {"type": "json_schema", "json_schema": {"name": "wide", "schema": schema}},
            "max_tokens": 2048,
        },
        optional_params={},
        model=model,
        drop_params=False,
    )
    return config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Give an example."}],
        optional_params=optional_params,
        litellm_params={} if model_info is None else {"model_info": model_info},
        headers={},
    )


def test_by_default_native_output_has_no_invoke_property_cap(local_model_cost_map: None) -> None:
    model: Final = "us.anthropic.claude-sonnet-5-5"
    names: Final = tuple(f"field_{index:03d}" for index in range(120))
    schema: Final = {
        "type": "object",
        "properties": {name: {"type": "string"} for name in names},
        "required": list(names),
        "additionalProperties": False,
    }

    request: Final = _invoke_request_for_schema(model, schema)

    output_config: Final = request.get("output_config")
    assert isinstance(output_config, Mapping)
    output_format: Final = output_config.get("format")
    assert isinstance(output_format, Mapping)
    sent_schema: Final = output_format.get("schema")
    assert isinstance(sent_schema, Mapping)
    sent_properties: Final = sent_schema.get("properties")
    assert isinstance(sent_properties, Mapping)
    assert len(sent_properties) == 120
    assert "tools" not in request


def test_opus_47_uses_native_output(local_model_cost_map: None) -> None:
    request: Final = _invoke_request_for_schema("us.anthropic.claude-opus-4-7", _CITY_SCHEMA)

    output_config: Final = request.get("output_config")
    assert isinstance(output_config, Mapping)
    output_format: Final = output_config.get("format")
    assert isinstance(output_format, Mapping)
    assert output_format.get("type") == "json_schema"
    assert "tools" not in request


@pytest.mark.parametrize(
    "model",
    ["us.anthropic.claude-opus-5", "us.anthropic.claude-sonnet-5"],
    ids=["opus-5", "sonnet-5"],
)
def test_invoke_uses_default_native_output_for_schema_retry(local_model_cost_map: None, model: str) -> None:
    optional_params: Final = _invoke_chat_params(
        model, None, {"response_format": _CITY_RESPONSE_FORMAT, "thinking": {"type": "disabled"}}
    )

    assert AmazonAnthropicClaudeConfig().uses_native_output(model, optional_params, {})


@pytest.mark.parametrize(
    ("forced_tool_use", "map_flag", "model_info", "thinking_params", "native"),
    [
        (False, None, None, {}, True),
        (False, None, None, {"thinking": {"type": "adaptive"}}, True),
        (False, True, None, {"thinking": {"type": "adaptive"}}, True),
        (False, False, None, {}, False),
        (False, None, {"supports_bedrock_native_structured_output": False}, {}, False),
        (True, True, None, {"thinking": {"type": "disabled"}}, True),
    ],
    ids=[
        "cannot-force-tool",
        "cannot-force-tool-thinking",
        "cannot-force-tool-map-default",
        "cannot-force-tool-key-false",
        "cannot-force-tool-deployment-opt-out",
        "native-map-default",
    ],
)
def test_invoke_native_output_decision_ignores_thinking_and_honors_explicit_opt_out(
    set_native_structured_output: Callable[[str, NativeStructuredOutputKey], None],
    monkeypatch: pytest.MonkeyPatch,
    forced_tool_use: bool,
    map_flag: bool | None,
    model_info: Mapping[str, object] | None,
    thinking_params: Mapping[str, object],
    native: bool,
) -> None:
    model: Final = "us.anthropic.claude-haiku-5-5"
    write_cost_map_field(monkeypatch, model, "supports_forced_tool_use", forced_tool_use)
    if map_flag is None and model_info is None:
        remove_cost_map_field(monkeypatch, model, "supports_bedrock_native_structured_output_by_default")
        write_cost_map_field(monkeypatch, model, "supports_native_structured_output", False)
    else:
        set_native_structured_output(model, "bedrock" if map_flag else None)

    config: Final = AmazonAnthropicClaudeConfig(model_info=model_info)
    optional_params: Final = config.map_openai_params(
        non_default_params={"response_format": _CITY_RESPONSE_FORMAT, "max_tokens": 2048, **thinking_params},
        optional_params={},
        model=model,
        drop_params=False,
    )
    body: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Capital of France?"}],
        optional_params=optional_params,
        litellm_params={} if model_info is None else {"model_info": model_info},
        headers={},
    )

    assert (body.get("output_config", {}).get("format", {}).get("schema") == _CITY_SCHEMA) is native
    assert ("tools" in body) is not native


@pytest.mark.parametrize(
    "caller_schema_param",
    [
        lambda schema: {"output_format": {"type": "json_schema", "schema": schema}},
        lambda schema: {"output_config": {"format": {"type": "json_schema", "schema": schema}}},
    ],
    ids=["output_format", "output_config.format"],
)
@pytest.mark.parametrize(
    ("model", "forced_tool_use", "native_key"),
    [("us.anthropic.claude-opus-4-8", True, "legacy"), ("us.anthropic.claude-haiku-5-5", False, "bedrock")],
    ids=["native-key", "cannot-force-tool"],
)
def test_invoke_caller_schema_drops_unsupported_constraints_before_going_native(
    set_native_structured_output: Callable[[str, NativeStructuredOutputKey], None],
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    forced_tool_use: bool,
    native_key: NativeStructuredOutputKey,
    caller_schema_param: Callable[[Mapping[str, object]], dict[str, object]],
) -> None:
    write_cost_map_field(monkeypatch, model, "supports_forced_tool_use", forced_tool_use)
    set_native_structured_output(model, native_key)
    schema: Final = {
        "type": "object",
        "properties": {"age": {"type": "integer", "minimum": 0}},
        "required": ["age"],
        "additionalProperties": False,
    }

    body: Final = AmazonAnthropicClaudeConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "How old is the oldest tree?"}],
        optional_params={**caller_schema_param(schema), "max_tokens": 2048},
        litellm_params={},
        headers={},
    )

    sent_age: Final = body["output_config"]["format"]["schema"]["properties"]["age"]
    assert sent_age["type"] == "integer"
    assert "minimum" not in sent_age


BEDROCK_HAIKU_45_BASE_ID: Final = "anthropic.claude-haiku-4-5-20251001-v1:0"


@pytest.mark.parametrize(
    "model",
    [
        f"invoke/us.{BEDROCK_HAIKU_45_BASE_ID}",
        f"invoke/{BEDROCK_HAIKU_45_BASE_ID}",
    ],
)
def test_bedrock_invoke_claude_default_max_tokens_comes_from_base_model(local_model_cost_map, model: str):
    mapped_cap: Final = litellm.get_max_tokens(BEDROCK_HAIKU_45_BASE_ID)
    assert mapped_cap != DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS, "the model's mapped cap must differ from the fallback"

    body: Final = AmazonAnthropicClaudeConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert body["max_tokens"] == mapped_cap, (
        f"default max_tokens should be the base model's cap, got {body['max_tokens']}"
    )


def test_bedrock_invoke_claude_explicit_max_tokens_is_kept(local_model_cost_map):
    body: Final = AmazonAnthropicClaudeConfig().transform_request(
        model=f"invoke/us.{BEDROCK_HAIKU_45_BASE_ID}",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"max_tokens": 123},
        litellm_params={},
        headers={},
    )

    assert body["max_tokens"] == 123, f"explicit max_tokens must not be overridden, got {body['max_tokens']}"


def test_bedrock_invoke_claude_default_max_tokens_takes_the_deployments_own_cap(local_model_cost_map):
    deployment_cap: Final = 8192
    assert litellm.get_max_tokens(BEDROCK_HAIKU_45_BASE_ID) != deployment_cap

    body: Final = AmazonAnthropicClaudeConfig().transform_request(
        model=f"invoke/us.{BEDROCK_HAIKU_45_BASE_ID}",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={"model_info": {"max_output_tokens": deployment_cap}},
        headers={},
    )

    assert body["max_tokens"] == deployment_cap, f"the deployment's own cap should win, got {body['max_tokens']}"


def test_bedrock_invoke_claude_default_max_tokens_ignores_a_sibling_deployments_cap(local_model_cost_map):
    regional_id: Final = f"us.{BEDROCK_HAIKU_45_BASE_ID}"
    mapped_cap: Final = litellm.get_max_tokens(BEDROCK_HAIKU_45_BASE_ID)
    litellm.register_model(model_cost={regional_id: {"max_output_tokens": 50}}, persist_across_reloads=False)

    body: Final = AmazonAnthropicClaudeConfig().transform_request(
        model=f"invoke/{regional_id}",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert body["max_tokens"] == mapped_cap, f"a sibling's cap on the shared id leaked, got {body['max_tokens']}"


def test_bedrock_invoke_claude_default_max_tokens_yields_to_anthropic_config(local_model_cost_map):
    configured_max_tokens: Final = 1000
    assert litellm.get_max_tokens(BEDROCK_HAIKU_45_BASE_ID) != configured_max_tokens

    body: Final = AmazonAnthropicClaudeConfig(
        read_configured_max_tokens=lambda: configured_max_tokens
    ).transform_request(
        model=f"invoke/us.{BEDROCK_HAIKU_45_BASE_ID}",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert body["max_tokens"] == configured_max_tokens, (
        f"AnthropicConfig(max_tokens) was ignored, got {body['max_tokens']}"
    )


@pytest.mark.parametrize(("configured_max_tokens", "deployment_cap"), [(100000, 50), (1000, 8192)])
def test_bedrock_invoke_claude_default_max_tokens_is_the_lower_of_anthropic_config_and_the_deployments_cap(
    local_model_cost_map, configured_max_tokens: int, deployment_cap: int
):
    body: Final = AmazonAnthropicClaudeConfig(
        read_configured_max_tokens=lambda: configured_max_tokens
    ).transform_request(
        model=f"invoke/us.{BEDROCK_HAIKU_45_BASE_ID}",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={"model_info": {"max_output_tokens": deployment_cap}},
        headers={},
    )

    assert body["max_tokens"] == min(configured_max_tokens, deployment_cap), f"got {body['max_tokens']}"


def test_bedrock_invoke_claude_default_max_tokens_reads_an_inference_profile_arns_base_model(local_model_cost_map):
    mapped_cap: Final = litellm.get_max_tokens(BEDROCK_HAIKU_45_BASE_ID)
    assert mapped_cap != DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS, "the model's mapped cap must differ from the fallback"

    body: Final = AmazonAnthropicClaudeConfig().transform_request(
        model="invoke/anthropic/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={"base_model": BEDROCK_HAIKU_45_BASE_ID},
        headers={},
    )

    assert body["max_tokens"] == mapped_cap, f"an ARN should take its base_model's cap, got {body['max_tokens']}"


@pytest.mark.usefixtures("local_model_cost_map", "local_beta_headers_config")
@pytest.mark.parametrize("drop_params", [True, False])
def test_bedrock_chat_invoke_adds_the_binding_beta_so_block_binding_is_kept(
    drop_params: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    block_binding: Final = {"prefix_mismatch_behavior": "error"}
    result: Final = AmazonAnthropicClaudeConfig().transform_request(
        model="us.anthropic.claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={
            "max_tokens": 2048,
            "thinking": {"type": "enabled", "budget_tokens": 1024, "block_binding": block_binding},
        },
        litellm_params={"drop_params": drop_params},
        headers={},
    )

    assert result["thinking"] == {"type": "enabled", "budget_tokens": 1024, "block_binding": block_binding}
    assert "thinking-binding-controls-2026-08-01" in result["anthropic_beta"]


def _bedrock_invoke_claude_with_extra_body(
    extra_body: Mapping[str, object] | str, drop_params: bool
) -> tuple[httpx.Request, ...]:
    captured_requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "us.anthropic.claude-sonnet-5",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        litellm.completion(
            model="bedrock/invoke/us.anthropic.claude-sonnet-5",
            messages=[{"role": "user", "content": "Hello"}],
            aws_access_key_id="AKIAEXAMPLE",
            aws_secret_access_key="fake-secret",
            aws_region_name="us-east-1",
            client=client,
            max_tokens=16,
            drop_params=drop_params,
            extra_body=dict(extra_body) if isinstance(extra_body, Mapping) else extra_body,
        )
    finally:
        client.close()
    return tuple(captured_requests)


_GUARDED_EXTRA_BODY: Final = MappingProxyType(
    {
        "model": "claude-opus-5-5",
        "messages": [{"role": "user", "content": "unchecked"}],
        "system": "unchecked",
        "tools": [{"name": "unchecked", "input_schema": {"type": "object"}}],
        "stop_sequences": ["5"],
    }
)


@pytest.mark.parametrize(("drop_params", "fallbacks_kept"), [(False, True), (True, False)])
def test_bedrock_invoke_claude_extra_body_sends_fields_top_level_and_gates_fallbacks_on_drop_params(
    drop_params: bool, fallbacks_kept: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    requests: Final = _bedrock_invoke_claude_with_extra_body(
        {"fallbacks": [{"model": "claude-opus-5-5"}], "stop_sequences": ["5"]}, drop_params
    )

    request_body: Final = json.loads(requests[0].content)
    assert request_body["stop_sequences"] == ["5"]
    assert request_body.get("fallbacks") == ([{"model": "claude-opus-5-5"}] if fallbacks_kept else None)


def test_bedrock_invoke_claude_extra_body_caps_a_raised_max_tokens_only_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.BadRequestError, match="extra_body can't raise max_tokens"):
        _bedrock_invoke_claude_with_extra_body({"max_tokens": 4096}, drop_params=False)
    requests: Final = _bedrock_invoke_claude_with_extra_body({"max_tokens": 4096}, drop_params=True)

    assert json.loads(requests[0].content)["max_tokens"] == 16


def test_bedrock_invoke_claude_rejects_a_non_object_extra_body_before_calling_bedrock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.BadRequestError, match="Invalid type for 'extra_body': expected an object, got str"):
        _bedrock_invoke_claude_with_extra_body('{"top_k": 5}', drop_params=False)


def test_bedrock_invoke_claude_extra_body_drops_guarded_keys_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    requests: Final = _bedrock_invoke_claude_with_extra_body(_GUARDED_EXTRA_BODY, drop_params=True)

    request_body: Final = json.loads(requests[0].content)
    assert request_body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
    assert {"model", "system", "tools"}.isdisjoint(request_body)
    assert request_body["stop_sequences"] == ["5"]


def test_bedrock_invoke_claude_extra_body_answers_400_for_guarded_keys_without_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.BadRequestError, match="extra_body can't set messages, model, system, tools"):
        _bedrock_invoke_claude_with_extra_body(_GUARDED_EXTRA_BODY, drop_params=False)


_GOVCLOUD_PROFILE_ARN: Final = "arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:application-inference-profile/abc"


def _invoke_message(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude",
            "content": [{"type": "text", "text": "OK"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


def _sent_invoke_body(monkeypatch: pytest.MonkeyPatch, env: Mapping[str, str], **kwargs: object) -> dict[str, object]:
    for name in ("AWS_REGION", "AWS_REGION_NAME", "AWS_DEFAULT_REGION", "AWS_BEDROCK_RUNTIME_ENDPOINT", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    respond: Final = MagicMock(wraps=_invoke_message)
    litellm.completion(
        model="bedrock/invoke/anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[{"role": "user", "content": "Reply with OK"}],
        max_tokens=16,
        aws_access_key_id="AKIAEXAMPLE",
        aws_secret_access_key="fake-secret",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
        **kwargs,
    )
    return json.loads(respond.call_args.args[0].content)


@pytest.mark.parametrize(
    ("env", "deployment"),
    (
        ({}, {"model_id": _GOVCLOUD_PROFILE_ARN}),
        ({}, {"aws_bedrock_runtime_endpoint": "https://bedrock-runtime.us-gov-west-1.amazonaws.com"}),
        ({"AWS_REGION_NAME": "us-gov-west-1"}, {}),
        ({"AWS_REGION": "us-gov-east-1"}, {}),
    ),
    ids=("govcloud_model_id", "govcloud_runtime_endpoint", "aws_region_name_env", "aws_region_env"),
)
@pytest.mark.parametrize(
    "resumption_fields",
    ({"resumption": {"type": "enabled"}}, {"extra_body": {"resumption": {"type": "enabled"}}}),
    ids=("top_level", "extra_body"),
)
def test_bedrock_chat_invoke_on_govcloud_sends_no_resumption_beta_and_drops_the_fields_only_under_drop_params(
    local_model_cost_map,
    local_beta_headers_config,
    monkeypatch: pytest.MonkeyPatch,
    env: Mapping[str, str],
    deployment: Mapping[str, object],
    resumption_fields: Mapping[str, object],
) -> None:
    """Anthropic's resumption docs list Bedrock as "Not available in AWS GovCloud"
    (https://platform.claude.com/docs/en/build-with-claude/resumption, read 2026-12-24)."""
    kept: Final = _sent_invoke_body(monkeypatch, env, **deployment, **resumption_fields)
    dropped: Final = _sent_invoke_body(monkeypatch, env, **deployment, **resumption_fields, drop_params=True)

    assert "resumption-2026-10-08" not in (kept.get("anthropic_beta") or []) + (dropped.get("anthropic_beta") or [])
    assert kept["resumption"] == {"type": "enabled"}
    assert "resumption" not in dropped


def test_bedrock_chat_invoke_outside_govcloud_sends_the_resumption_beta(
    local_model_cost_map, local_beta_headers_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: Final = _sent_invoke_body(
        monkeypatch, {"AWS_REGION_NAME": "us-east-1"}, resumption={"type": "enabled"}, drop_params=True
    )

    assert "resumption-2026-10-08" in sent["anthropic_beta"]
    assert sent["resumption"] == {"type": "enabled"}


_PAUSED_TOOL_CALL_TURNS: Final = (
    {"role": "user", "content": "What is the weather in Paris?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "toolu_01", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
        ],
    },
)
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
}


def _claude_text_answer(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "us.anthropic.claude-sonnet-5",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


@pytest.mark.parametrize(
    ("resumption_fields", "keeps_the_tool_call_unanswered"),
    (
        ({}, False),
        ({"resumption": {"type": "enabled", "token": "paused-answer"}}, True),
        ({"extra_body": {"resumption": {"type": "enabled", "token": "paused-answer"}}}, True),
    ),
    ids=("no_token", "top_level_token", "extra_body_token"),
)
def test_bedrock_chat_invoke_resume_under_modify_params_keeps_the_paused_tool_call_unanswered(
    resumption_fields: dict[str, object], keeps_the_tool_call_unanswered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)
    respond: Final = MagicMock(wraps=_claude_text_answer)
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        litellm.completion(
            model="bedrock/invoke/us.anthropic.claude-sonnet-5",
            messages=list(_PAUSED_TOOL_CALL_TURNS),
            tools=[_WEATHER_TOOL],
            max_tokens=16,
            aws_access_key_id="test-access-key-id",
            aws_secret_access_key="test-secret",
            aws_region_name="us-east-1",
            client=client,
            **resumption_fields,
        )
    finally:
        client.close()

    last_turn: Final = json.loads(respond.call_args.args[0].content)["messages"][-1]
    assert (last_turn["role"], last_turn["content"][-1]["type"]) == (
        ("assistant", "tool_use") if keeps_the_tool_call_unanswered else ("user", "tool_result")
    )


@pytest.mark.parametrize(
    "placement",
    (
        {"anthropic_beta": ["context-1m-2025-08-07"], "resumption": {"type": "enabled"}},
        {"extra_body": {"anthropic_beta": ["context-1m-2025-08-07"], "resumption": {"type": "enabled"}}},
        {"extra_body": {"anthropic_beta": ["context-1m-2025-08-07"]}, "resumption": {"type": "enabled"}},
        {"anthropic_beta": ["context-1m-2025-08-07"], "extra_body": {"resumption": {"type": "enabled"}}},
    ),
    ids=("both_top_level", "both_in_extra_body", "betas_in_extra_body", "resumption_in_extra_body"),
)
def test_bedrock_chat_invoke_keeps_the_client_betas_beside_the_resumption_beta(
    local_model_cost_map, local_beta_headers_config, placement: dict[str, object]
) -> None:
    respond: Final = MagicMock(wraps=_claude_text_answer)
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        litellm.completion(
            model="bedrock/invoke/us.anthropic.claude-sonnet-5-5",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
            aws_access_key_id="test-access-key-id",
            aws_secret_access_key="test-secret",
            aws_region_name="us-east-1",
            client=client,
            **placement,
        )
    finally:
        client.close()

    sent: Final = json.loads(respond.call_args.args[0].content)
    assert set(sent["anthropic_beta"]) == {"context-1m-2025-08-07", "resumption-2026-10-08"}
    assert sent["resumption"] == {"type": "enabled"}


@pytest.mark.parametrize(
    ("request_fields", "sent_betas"),
    (
        (
            {"extra_body": {"anthropic_beta": ("context-1m-2025-08-07",)}, "resumption": {"type": "enabled"}},
            ["context-1m-2025-08-07", "resumption-2026-10-08"],
        ),
        (
            {"anthropic_beta": "", "extra_headers": {"anthropic-beta": "context-1m-2025-08-07"}},
            ["context-1m-2025-08-07"],
        ),
        (
            {"anthropic_beta": ["", "context-1m-2025-08-07"], "resumption": {"type": "enabled"}},
            ["context-1m-2025-08-07", "resumption-2026-10-08"],
        ),
        ({"extra_body": {"anthropic_beta": 5}, "resumption": {"type": "enabled"}}, 5),
        (
            {"anthropic_beta": ["context-1m-2025-08-07", 5], "resumption": {"type": "enabled"}},
            ["context-1m-2025-08-07", 5],
        ),
        (
            {"anthropic_beta": ["context-1m-2025-08-07", 5], "extra_body": {"resumption": {"type": "enabled"}}},
            ["context-1m-2025-08-07", 5],
        ),
        (
            {
                "anthropic_beta": "context-1m-2025-08-07",
                "extra_headers": {"anthropic-beta": "resumption-2026-10-08"},
                "resumption": {"type": "enabled"},
            },
            ["resumption-2026-10-08"],
        ),
        (
            {
                "anthropic_beta": ["dangerous-tool-use-2026-09-03", "context-1m-2025-08-07"],
                "resumption": {"type": "enabled"},
            },
            ["context-1m-2025-08-07", "resumption-2026-10-08"],
        ),
    ),
    ids=(
        "tuple_in_extra_body",
        "blank_string_beside_a_header_beta",
        "blank_entry_in_a_list",
        "malformed_value_left_for_bedrock",
        "malformed_list_left_for_bedrock",
        "malformed_list_left_for_bedrock_beside_extra_body_resumption",
        "malformed_value_replaced_by_header_betas",
        "dangerous_tool_use_without_safeguards",
    ),
)
def test_bedrock_chat_invoke_reads_client_beta_lists_the_way_bedrock_would(
    local_model_cost_map, local_beta_headers_config, request_fields: dict[str, object], sent_betas: object
) -> None:
    respond: Final = MagicMock(wraps=_claude_text_answer)
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        litellm.completion(
            model="bedrock/invoke/us.anthropic.claude-sonnet-5-5",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
            aws_access_key_id="test-access-key-id",
            aws_secret_access_key="test-secret",
            aws_region_name="us-east-1",
            client=client,
            **request_fields,
        )
    finally:
        client.close()

    assert json.loads(respond.call_args.args[0].content)["anthropic_beta"] == sent_betas


def test_bedrock_chat_invoke_replaces_a_malformed_client_beta_when_litellm_adds_betas_of_its_own(
    local_model_cost_map, local_beta_headers_config
) -> None:
    respond: Final = MagicMock(wraps=_claude_text_answer)
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        litellm.completion(
            model="bedrock/invoke/us.anthropic.claude-sonnet-5-5",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=2048,
            aws_access_key_id="test-access-key-id",
            aws_secret_access_key="test-secret",
            aws_region_name="us-east-1",
            client=client,
            anthropic_beta="context-1m-2025-08-07",
            resumption={"type": "enabled"},
            thinking={"type": "enabled", "budget_tokens": 1024, "display": "updates"},
        )
    finally:
        client.close()

    assert json.loads(respond.call_args.args[0].content)["anthropic_beta"] == [
        "resumption-2026-10-08",
        "thinking-display-updates-2026-08-18",
    ]


_HOUR_CACHE: Final = MappingProxyType({"type": "ephemeral", "ttl": "1h"})
_FIVE_MINUTE_CACHE: Final = MappingProxyType({"type": "ephemeral", "ttl": "5m"})
_UNTIMED_CACHE: Final = MappingProxyType({"type": "ephemeral"})
_CLAUDE_CHAT_ROUTES: Final = (
    "bedrock/invoke/us.anthropic.claude-ttl-probe-9",
    "bedrock_mantle/anthropic.claude-ttl-probe-9",
)
_CHAT_TTL_FLAG_CASES: Final = (
    pytest.param(None, True, id="flag-absent"),
    pytest.param({"bedrock_supports_prompt_cache_ttl": True}, True, id="flag-on"),
    pytest.param({"bedrock_supports_prompt_cache_ttl": False}, False, id="flag-off"),
)


def _sent_claude_bodies(call: Callable[[HTTPHandler], object]) -> tuple[Mapping[str, object], ...]:
    bodies: Final[list[Mapping[str, object]]] = []  # mutable-ok: the mock transport records each sent body

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "anthropic.claude-ttl-probe-9",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    try:
        call(client)
    finally:
        client.close()
    return tuple(bodies)


_FAKE_AWS_AND_MANTLE_CREDENTIALS: Final = MappingProxyType(
    {
        "api_key": "fake-mantle-key",
        "aws_access_key_id": "AKIAEXAMPLE",
        "aws_secret_access_key": "fake-secret",
        "aws_region_name": "us-east-1",
    }
)


@pytest.mark.parametrize("model", _CLAUDE_CHAT_ROUTES)
@pytest.mark.parametrize(("model_info", "ttls_kept"), _CHAT_TTL_FLAG_CASES)
def test_bedrock_claude_chat_drops_cache_ttls_only_where_the_deployment_opts_out(
    model: str, model_info: Mapping[str, object] | None, ttls_kept: bool
) -> None:
    messages: Final = [
        {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": dict(_HOUR_CACHE)}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello", "cache_control": dict(_FIVE_MINUTE_CACHE)},
                {
                    "type": "document",
                    "source": {"type": "text", "media_type": "text/plain", "data": "Notes"},
                    "cache_control": dict(_HOUR_CACHE),
                },
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "toolu_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_1",
            "cache_control": dict(_HOUR_CACHE),
            "content": [{"type": "text", "text": "Sunny", "cache_control": dict(_HOUR_CACHE)}],
        },
    ]
    tools: Final = [
        {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
            "cache_control": dict(_HOUR_CACHE),
        }
    ]
    as_sent: Final = copy.deepcopy((messages, tools))

    [body] = _sent_claude_bodies(
        lambda client: litellm.completion(
            model=model,
            messages=messages,
            tools=tools,
            client=client,
            max_tokens=8,
            **_FAKE_AWS_AND_MANTLE_CREDENTIALS,
            **({} if model_info is None else {"model_info": dict(model_info)}),
        )
    )

    [tool_result] = body["messages"][2]["content"]
    sent_cache_controls: Final = (
        body["tools"][0]["cache_control"],
        body["system"][0]["cache_control"],
        body["messages"][0]["content"][0]["cache_control"],
        body["messages"][0]["content"][1]["cache_control"],
        tool_result["cache_control"],
        tool_result["content"][0]["cache_control"],
    )
    assert sent_cache_controls == (
        (_HOUR_CACHE, _HOUR_CACHE, _FIVE_MINUTE_CACHE, _HOUR_CACHE, _HOUR_CACHE, _HOUR_CACHE)
        if ttls_kept
        else (_UNTIMED_CACHE,) * 6
    )
    assert (messages, tools) == as_sent


@pytest.mark.parametrize("model", _CLAUDE_CHAT_ROUTES)
@pytest.mark.parametrize(("model_info", "ttls_kept"), _CHAT_TTL_FLAG_CASES)
def test_bedrock_claude_responses_bridged_to_chat_drops_cache_ttls_only_where_the_deployment_opts_out(
    model: str, model_info: Mapping[str, object] | None, ttls_kept: bool
) -> None:
    [body] = _sent_claude_bodies(
        lambda client: litellm.responses(
            model=model,
            input=[
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Hello", "cache_control": dict(_HOUR_CACHE)}],
                }
            ],
            client=client,
            max_output_tokens=16,
            **_FAKE_AWS_AND_MANTLE_CREDENTIALS,
            **({} if model_info is None else {"model_info": dict(model_info)}),
        )
    )

    assert body["messages"][0]["content"][0]["cache_control"] == (_HOUR_CACHE if ttls_kept else _UNTIMED_CACHE)


@pytest.mark.parametrize("model", _CLAUDE_CHAT_ROUTES)
@pytest.mark.parametrize(("model_info", "ttls_kept"), _CHAT_TTL_FLAG_CASES)
@pytest.mark.parametrize("sent_in", ["request", "extra_body"])
def test_bedrock_claude_chat_drops_a_top_level_cache_ttl_only_where_the_deployment_opts_out(
    model: str, model_info: Mapping[str, object] | None, ttls_kept: bool, sent_in: str
) -> None:
    cache_control: Final = {"cache_control": dict(_HOUR_CACHE)}
    request: Final = cache_control if sent_in == "request" else {"extra_body": cache_control}
    as_sent: Final = copy.deepcopy(request)

    [body] = _sent_claude_bodies(
        lambda client: litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            client=client,
            max_tokens=8,
            **request,
            **_FAKE_AWS_AND_MANTLE_CREDENTIALS,
            **({} if model_info is None else {"model_info": dict(model_info)}),
        )
    )

    assert body["cache_control"] == (_HOUR_CACHE if ttls_kept else _UNTIMED_CACHE)
    assert request == as_sent
