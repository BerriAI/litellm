import base64
import json
import uuid
from typing import Final

import pytest
from pydantic import JsonValue

from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import MISTRAL_THINKING_SIGNATURE
from litellm.llms.bedrock.count_tokens.transformation import (
    DEFAULT_ANTHROPIC_INVOKE_MODEL_MAX_TOKENS,
    BedrockCountTokensConfig,
)
from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
    AmazonAnthropicClaudeMessagesConfig,
)
from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
from litellm.types.router import GenericLiteLLMParams


def test_detect_input_type():
    """Test input type detection (converse vs invokeModel)"""
    config = BedrockCountTokensConfig()

    # Test messages format -> converse
    request_with_messages = {"messages": [{"role": "user", "content": "hi"}]}
    assert config._detect_input_type(request_with_messages) == "converse"

    # Test text format -> invokeModel
    request_with_text = {"inputText": "hello"}
    assert config._detect_input_type(request_with_text) == "invokeModel"


def test_detect_input_type_anthropic_blocks_route_to_invoke_model():
    """Anthropic-shape content blocks must not go through the Converse path,
    which Bedrock rejects with a 400 (and the caller then silently falls back
    to the local tokenizer)."""
    config = BedrockCountTokensConfig()

    request = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Reading the file."},
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "read_file",
                        "input": {"path": "main.py"},
                    },
                ],
            },
        ],
    }
    assert config._detect_input_type(request) == "invokeModel"


def test_detect_input_type_converse_blocks_route_to_converse():
    """Converse-shape blocks (no "type" key) keep using the converse input."""
    config = BedrockCountTokensConfig()

    request = {"messages": [{"role": "user", "content": [{"text": "hi"}]}]}
    assert config._detect_input_type(request) == "converse"


@pytest.mark.parametrize("content", [[{"text": "hi"}], "hi"])
@pytest.mark.parametrize("context_management", [None, {"edits": [{"type": "clear_tool_uses_20250919"}]}])
def test_a_pass_through_body_with_context_management_keeps_its_converse_input(content, context_management):
    request = {
        "model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "messages": [{"role": "user", "content": content}],
        "context_management": context_management,
    }

    transformed = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(request, request["model"])

    assert transformed["input"]["converse"]["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]


def test_transform_to_invoke_model_format_base64_encodes_body():
    """The CountTokens API expects invokeModel.body as a base64-encoded blob;
    Anthropic Messages bodies additionally need anthropic_version/max_tokens
    to pass Bedrock's InvokeModel schema validation."""
    config = BedrockCountTokensConfig()

    request = {
        "model": "anthropic.claude-3-sonnet-20240229-v1:0",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
    }

    result = config.transform_anthropic_to_bedrock_count_tokens(request, request["model"])

    body = json.loads(base64.b64decode(result["input"]["invokeModel"]["body"]))
    assert body["messages"] == request["messages"]
    assert "model" not in body
    assert body["anthropic_version"] == "bedrock-2023-05-31"
    assert body["max_tokens"] == DEFAULT_ANTHROPIC_INVOKE_MODEL_MAX_TOKENS


def test_transform_to_invoke_model_format_counts_tools_the_way_bedrock_messages_sends_them():
    schema = {"type": "object", "properties": {}}

    result = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(
        {
            "model": "anthropic.claude-haiku-5-5",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
            "tools": [
                {"name": "read", "input_schema": schema, "custom": {"defer_loading": True}},
                {"name": "write", "input_schema": schema, "custom": {"eager_input_streaming": True}},
            ],
        },
        "anthropic.claude-haiku-5-5",
    )

    body = json.loads(base64.b64decode(result["input"]["invokeModel"]["body"]))
    assert body["tools"] == [
        {"name": "read", "input_schema": schema, "defer_loading": True},
        {"name": "write", "input_schema": schema},
    ]


def test_transform_to_invoke_model_format_raw_body_unchanged():
    """Non-messages bodies (e.g. Titan inputText) must not get Anthropic fields."""
    config = BedrockCountTokensConfig()

    result = config.transform_anthropic_to_bedrock_count_tokens(
        {"model": "amazon.titan-text-express-v1", "inputText": "hello"}, "amazon.titan-text-express-v1"
    )

    body = json.loads(base64.b64decode(result["input"]["invokeModel"]["body"]))
    assert body == {"inputText": "hello"}


def test_transform_anthropic_to_bedrock_request():
    """Test basic request transformation"""
    config = BedrockCountTokensConfig()

    anthropic_request = {
        "model": "anthropic.claude-3-sonnet-20240229-v1:0",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    result = config.transform_anthropic_to_bedrock_count_tokens(anthropic_request, anthropic_request["model"])

    assert "input" in result
    assert "converse" in result["input"]
    assert "messages" in result["input"]["converse"]


def test_transform_includes_system_prompt():
    """Test that system prompt is included in Bedrock converse format."""
    config = BedrockCountTokensConfig()

    request = {
        "model": "anthropic.claude-3-sonnet-20240229-v1:0",
        "messages": [{"role": "user", "content": "Hello"}],
        "system": "You are a helpful assistant.",
    }

    result = config.transform_anthropic_to_bedrock_count_tokens(request, request["model"])

    converse = result["input"]["converse"]
    assert "system" in converse
    assert converse["system"] == [{"text": "You are a helpful assistant."}]


def test_transform_includes_system_prompt_as_list():
    """Test that system prompt as list of blocks is handled."""
    config = BedrockCountTokensConfig()

    request = {
        "model": "anthropic.claude-3-sonnet-20240229-v1:0",
        "messages": [{"role": "user", "content": "Hello"}],
        "system": [
            {"type": "text", "text": "Block 1"},
            {"type": "text", "text": "Block 2"},
        ],
    }

    result = config.transform_anthropic_to_bedrock_count_tokens(request, request["model"])

    converse = result["input"]["converse"]
    assert converse["system"] == [{"text": "Block 1"}, {"text": "Block 2"}]


def test_transform_includes_tools():
    """Test that tools are transformed to Bedrock toolConfig format."""
    config = BedrockCountTokensConfig()

    request = {
        "model": "anthropic.claude-3-sonnet-20240229-v1:0",
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
    }

    result = config.transform_anthropic_to_bedrock_count_tokens(request, request["model"])

    converse = result["input"]["converse"]
    assert "toolConfig" in converse
    tools = converse["toolConfig"]["tools"]
    assert len(tools) == 1
    assert tools[0]["toolSpec"]["name"] == "read_file"
    assert tools[0]["toolSpec"]["description"] == "Read a file"
    assert tools[0]["toolSpec"]["inputSchema"]["json"]["type"] == "object"


def test_transform_maps_chat_function_tools():
    parameters = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    request = {
        "model": "amazon.nova-pro-v1:0",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "get_weather", "description": "Look up the weather", "parameters": parameters},
            }
        ],
    }

    result = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(request, request["model"])

    assert result["input"]["converse"]["toolConfig"]["tools"] == [
        {"toolSpec": {"name": "get_weather", "description": "Look up the weather", "inputSchema": {"json": parameters}}}
    ]


def test_transform_includes_system_and_tools_together():
    """Test that both system and tools are included together."""
    config = BedrockCountTokensConfig()

    request = {
        "model": "anthropic.claude-3-sonnet-20240229-v1:0",
        "messages": [{"role": "user", "content": "Hello"}],
        "system": "Be helpful",
        "tools": [
            {
                "name": "my_tool",
                "description": "A tool",
                "input_schema": {"type": "object", "properties": {}},
            },
        ],
    }

    result = config.transform_anthropic_to_bedrock_count_tokens(request, request["model"])

    converse = result["input"]["converse"]
    assert "system" in converse
    assert "toolConfig" in converse
    assert "messages" in converse


def test_transform_no_system_no_tools():
    """Test that missing system and tools don't add extra keys."""
    config = BedrockCountTokensConfig()

    request = {
        "model": "anthropic.claude-3-sonnet-20240229-v1:0",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    result = config.transform_anthropic_to_bedrock_count_tokens(request, request["model"])

    converse = result["input"]["converse"]
    assert "system" not in converse
    assert "toolConfig" not in converse


def test_tool_name_sanitization():
    """Test that tool names are sanitized for Bedrock requirements."""
    config = BedrockCountTokensConfig()

    request = {
        "model": "anthropic.claude-3-sonnet-20240229-v1:0",
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [
            {
                "name": "my-tool!",
                "description": "A tool",
                "input_schema": {"type": "object", "properties": {}},
            },
        ],
    }

    result = config.transform_anthropic_to_bedrock_count_tokens(request, request["model"])

    tool_name = result["input"]["converse"]["toolConfig"]["tools"][0]["toolSpec"]["name"]
    # Should be sanitized: only [a-zA-Z0-9_]
    assert tool_name == "my_tool_"


def test_count_tokens_endpoint_encodes_model_id(monkeypatch):
    """Test model IDs are treated as a single Bedrock path segment."""
    config = BedrockCountTokensConfig()

    monkeypatch.setattr(
        config,
        "get_runtime_endpoint",
        lambda **kwargs: ("https://bedrock-runtime.us-east-1.amazonaws.com", None),
    )

    endpoint = config.get_bedrock_count_tokens_endpoint(
        model="bedrock/../../model/other?x=1#frag",
        aws_region_name="us-east-1",
    )

    assert (
        endpoint
        == "https://bedrock-runtime.us-east-1.amazonaws.com/model/..%2F..%2Fmodel%2Fother%3Fx%3D1%23frag/count-tokens"
    )


@pytest.mark.parametrize(
    "request_data",
    [
        {"model": "us.anthropic.claude-opus-4-8", "messages": [{"role": "user", "content": "hi"}]},
        {"model": "us.anthropic.claude-opus-4-8", "messages": "hi"},
        {
            "model": "us.anthropic.claude-opus-4-8",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}, {"content": "hi"}],
        },
        {
            "model": "us.anthropic.claude-opus-4-8",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "t", "input_schema": {"type": "object"}, "eager_input_streaming": False}],
        },
    ],
)
def test_count_tokens_request_problem_leaves_bodies_bedrock_can_judge_to_bedrock(request_data):
    assert BedrockCountTokensConfig().count_tokens_request_problem(request_data, request_data["model"]) is None


def test_count_tokens_request_problem_names_tool_calls_instead_of_asking_for_content():
    problem = BedrockCountTokensConfig().count_tokens_request_problem(
        {
            "model": "us.amazon.nova-pro-v1:0",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "1", "type": "function", "function": {"name": "t", "arguments": "{}"}}],
                },
            ],
        },
        "us.amazon.nova-pro-v1:0",
    )

    assert problem is not None
    assert "tool_calls" in problem
    assert "must have a 'content' field" not in problem


def _thought_history(signature: str) -> list[dict[str, JsonValue]]:
    return [
        {"role": "user", "content": "Pick a number."},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "plan", "signature": "EqQBCkYIAxgCIkA_anthropic_signed"},
                {"type": "text", "text": "Seven."},
            ],
        },
        {"role": "user", "content": "Double it."},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Gemini reasoning", "signature": signature},
                {"type": "text", "text": "Fourteen."},
            ],
        },
        {"role": "user", "content": "Halve it."},
    ]


_THOUGHT_SIGNATURES: Final = (
    pytest.param("", id="unsigned"),
    pytest.param("c5" * 32, id="minimax-hex-digest"),
    pytest.param(str(uuid.uuid5(uuid.NAMESPACE_DNS, "deepseek.com")), id="deepseek-uuid"),
    pytest.param(MISTRAL_THINKING_SIGNATURE, id="mistral-placeholder"),
)


_GEMINI_THOUGHT_HISTORY: Final = _thought_history("")


def _counted_invoke_body(request_model: str, messages: list[object], model: str) -> dict[str, object]:
    transformed: Final = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(
        {"model": request_model, "messages": messages}, model
    )
    return json.loads(base64.b64decode(transformed["input"]["invokeModel"]["body"]))


@pytest.mark.parametrize("signature", _THOUGHT_SIGNATURES)
def test_count_tokens_counts_the_thinking_history_bedrock_invoke_sends(signature: str):
    model: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    messages: Final = _thought_history(signature)
    sent: Final = AmazonAnthropicClaudeMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 1024},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    transformed: Final = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(
        {"model": model, "messages": messages}, model
    )
    counted: Final = json.loads(base64.b64decode(transformed["input"]["invokeModel"]["body"]))

    assert counted["messages"] == sent["messages"]
    assert counted["messages"][3]["content"] == [{"type": "text", "text": "Fourteen."}]
    assert counted["messages"] != messages


def test_count_tokens_counts_the_eager_streaming_tool_bedrock_invoke_sends():
    model: Final = "us.anthropic.claude-sonnet-4-6"
    messages: Final = [{"role": "user", "content": [{"type": "text", "text": "What is the weather in Paris?"}]}]
    tools: Final = [
        {
            "name": "get_weather",
            "description": "Get weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            "eager_input_streaming": True,
        }
    ]
    sent: Final = AmazonAnthropicClaudeMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 1024, "tools": tools},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    transformed: Final = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(
        {"model": model, "messages": messages, "tools": tools}, model
    )
    counted: Final = json.loads(base64.b64decode(transformed["input"]["invokeModel"]["body"]))

    assert counted["tools"] == sent["tools"]


def _globally_cached_request() -> dict[str, object]:
    global_cache: Final = {"type": "ephemeral", "scope": "global"}
    return {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi", "cache_control": global_cache}]}],
        "system": [{"type": "text", "text": "Be brief.", "cache_control": dict(global_cache)}],
        "tools": [
            {
                "name": "get_weather",
                "input_schema": {"type": "custom", "properties": {"city": {"type": "string"}}},
                "cache_control": dict(global_cache),
                "eager_input_streaming": True,
            },
            {"input_schema": {"type": "object"}},
        ],
    }


def test_count_tokens_counts_the_cache_control_and_schema_bedrock_invoke_sends():
    model: Final = "us.anthropic.claude-sonnet-4-6"
    inference_request: Final = _globally_cached_request()
    sent: Final = AmazonAnthropicClaudeMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=inference_request["messages"],
        anthropic_messages_optional_request_params={
            "max_tokens": 1024,
            "system": inference_request["system"],
            "tools": inference_request["tools"],
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    transformed: Final = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(
        {"model": model, **_globally_cached_request()}, model
    )
    counted: Final = json.loads(base64.b64decode(transformed["input"]["invokeModel"]["body"]))

    assert (counted["tools"], counted["system"], counted["messages"]) == (sent["tools"], sent["system"], sent["messages"])


@pytest.mark.parametrize("content", ["Hi", [{"type": "text", "text": "Hi"}]])
def test_count_tokens_refuses_the_eager_streaming_value_bedrock_invoke_refuses(content):
    model: Final = "us.anthropic.claude-sonnet-4-6"
    messages: Final = [{"role": "user", "content": content}]
    tools: Final = [{"name": "t", "input_schema": {"type": "object"}, "eager_input_streaming": "yes"}]
    with pytest.raises(UnsupportedParamsError) as refused:
        AmazonAnthropicClaudeMessagesConfig().transform_anthropic_messages_request(
            model=model,
            messages=messages,
            anthropic_messages_optional_request_params={"max_tokens": 1024, "tools": tools},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

    problem: Final = BedrockCountTokensConfig().count_tokens_request_problem(
        {"model": model, "messages": messages, "tools": tools}, model
    )

    assert problem == refused.value.message


def _converse_inference_problem(model: str, tools: list[dict[str, object]]) -> str | None:
    try:
        AmazonConverseConfig().transform_request(
            model=model,
            messages=[{"role": "user", "content": "Hi"}],
            optional_params={"tools": tools},
            litellm_params={},
            headers={},
        )
    except UnsupportedParamsError as error:
        return error.message
    return None


@pytest.mark.parametrize(
    ("model", "refused"),
    [
        ("us.anthropic.claude-sonnet-4-6", True),
        ("us.amazon.nova-pro-v1:0", False),
        ("meta.llama3-3-70b-instruct-v1:0", False),
    ],
)
def test_count_tokens_refuses_a_non_boolean_eager_streaming_only_where_inference_does(model, refused):
    tools: Final = [
        {
            "type": "function",
            "function": {"name": "t", "parameters": {"type": "object"}},
            "eager_input_streaming": "yes",
        }
    ]

    problem: Final = BedrockCountTokensConfig().count_tokens_request_problem(
        {"model": model, "messages": [{"role": "user", "content": "Hi"}], "tools": tools}, model
    )

    assert (problem is not None, problem) == (refused, _converse_inference_problem(model, tools))


@pytest.mark.parametrize(
    ("content", "tools"),
    [("Hi", None), ("Hi", False), ("Hi", 0), ([{"type": "text", "text": "Hi"}], None)],
)
def test_count_tokens_counts_a_body_whose_tools_is_not_a_list_like_one_without_tools(content, tools):
    model: Final = "us.anthropic.claude-sonnet-4-6"
    messages: Final = [{"role": "user", "content": content}]
    config: Final = BedrockCountTokensConfig()

    assert config.transform_anthropic_to_bedrock_count_tokens(
        {"model": model, "messages": messages, "tools": tools}, model
    ) == config.transform_anthropic_to_bedrock_count_tokens({"model": model, "messages": messages}, model)


@pytest.mark.parametrize("budget_tokens", [1024, 4096])
def test_count_tokens_asks_for_more_output_than_the_thinking_budget_bedrock_requires(budget_tokens):
    model: Final = "us.anthropic.claude-sonnet-4-6"
    transformed: Final = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(
        {
            "model": model,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            "thinking": {"type": "enabled", "budget_tokens": budget_tokens},
        },
        model,
    )
    counted: Final = json.loads(base64.b64decode(transformed["input"]["invokeModel"]["body"]))

    assert counted["max_tokens"] > counted["thinking"]["budget_tokens"]


@pytest.mark.parametrize(
    "edits",
    [
        [{"type": "clear_thinking_20251015", "keep": "all"}, {"type": "clear_tool_uses_20250919"}],
        [{"type": "clear_thinking_20251015", "keep": "all"}],
    ],
)
def test_count_tokens_counts_the_context_management_bedrock_invoke_sends(edits):
    model: Final = "us.anthropic.claude-sonnet-4-6"
    messages: Final = [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    context_management: Final = {"edits": edits}
    sent: Final = AmazonAnthropicClaudeMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 4096, "context_management": context_management},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    transformed: Final = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(
        {"model": model, "messages": messages, "context_management": context_management}, model
    )
    counted: Final = json.loads(base64.b64decode(transformed["input"]["invokeModel"]["body"]))

    assert (counted.get("context_management"), counted.get("anthropic_beta")) == (
        sent.get("context_management"),
        sent.get("anthropic_beta"),
    )



_WEATHER_TOOL: Final = {
    "name": "get_weather",
    "description": "Get weather",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}
_JSON_FORMAT: Final = {"format": {"type": "json_schema", "schema": {"type": "object"}}}


@pytest.mark.parametrize(
    "tools",
    [
        [
            {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
            {**_WEATHER_TOOL, "defer_loading": True},
        ],
        [{**_WEATHER_TOOL, "eager_input_streaming": True}],
    ],
)
def test_count_tokens_sends_the_anthropic_beta_bedrock_invoke_sends(tools):
    model: Final = "us.anthropic.claude-sonnet-4-6"
    messages: Final = [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    sent: Final = AmazonAnthropicClaudeMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 1024, "tools": tools},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    transformed: Final = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(
        {"model": model, "messages": messages, "tools": tools}, model
    )
    counted: Final = json.loads(base64.b64decode(transformed["input"]["invokeModel"]["body"]))

    assert sent.get("anthropic_beta")
    assert counted.get("anthropic_beta") == sent["anthropic_beta"]


def test_count_tokens_keeps_the_caller_anthropic_beta_ahead_of_the_one_inference_adds():
    model: Final = "us.anthropic.claude-sonnet-4-6"
    transformed: Final = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(
        {
            "model": model,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            "tools": [{**_WEATHER_TOOL, "eager_input_streaming": True}],
            "anthropic_beta": ["context-1m-2025-08-07"],
        },
        model,
    )
    counted: Final = json.loads(base64.b64decode(transformed["input"]["invokeModel"]["body"]))

    assert counted["anthropic_beta"][0] == "context-1m-2025-08-07"
    assert len(counted["anthropic_beta"]) == len(set(counted["anthropic_beta"])) > 1



@pytest.mark.parametrize(
    "model, messages, tools",
    [
        (
            "us.amazon.nova-pro-v1:0",
            [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            [{**_WEATHER_TOOL, "eager_input_streaming": "yes"}],
        ),
        (
            "us.anthropic.claude-sonnet-4-6",
            [
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "assistant", "content": [{"text": "Hello"}]},
            ],
            [_WEATHER_TOOL],
        ),
        (
            "us.anthropic.claude-sonnet-4-6",
            [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            [{**_WEATHER_TOOL, "type": 5}],
        ),
    ],
)
def test_count_tokens_forwards_a_body_inference_beta_flags_cannot_read(model, messages, tools):
    transformed: Final = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(
        {"model": model, "messages": messages, "tools": tools}, model
    )
    counted: Final = json.loads(base64.b64decode(transformed["input"]["invokeModel"]["body"]))

    assert counted["messages"] == messages
    assert "anthropic_beta" not in counted


@pytest.mark.parametrize(
    "output_config, expected",
    [
        ({"effort": "low"}, None),
        ({"effort": "low", **_JSON_FORMAT}, _JSON_FORMAT),
        (_JSON_FORMAT, _JSON_FORMAT),
    ],
)
def test_count_tokens_drops_only_the_output_config_effort_bedrock_count_tokens_refuses(output_config, expected):
    model: Final = "us.anthropic.claude-sonnet-4-6"
    transformed: Final = BedrockCountTokensConfig().transform_anthropic_to_bedrock_count_tokens(
        {
            "model": model,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
            "output_config": output_config,
        },
        model,
    )
    counted: Final = json.loads(base64.b64decode(transformed["input"]["invokeModel"]["body"]))

    assert counted.get("output_config") == expected


def test_count_tokens_judges_the_deployment_model_and_not_the_alias_the_caller_named():
    counted: Final = _counted_invoke_body(
        "team-sonnet", _GEMINI_THOUGHT_HISTORY, "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    )

    assert counted["messages"] != _GEMINI_THOUGHT_HISTORY


@pytest.mark.parametrize("signature", _THOUGHT_SIGNATURES)
def test_count_tokens_keeps_every_thought_as_it_came_for_a_model_that_is_not_claude(signature: str):
    model: Final = "us.amazon.nova-2-lite-v1:0"
    history: Final = _thought_history(signature)

    assert _counted_invoke_body(model, history, model)["messages"] == history


def test_count_tokens_leaves_a_message_that_is_not_an_object_for_bedrock_to_judge():
    model: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    messages: Final = ["hi", *_GEMINI_THOUGHT_HISTORY]

    assert _counted_invoke_body(model, messages, model)["messages"] == messages


_GEMINI_TOOL_TURN: Final = [
    {"role": "user", "content": "What is the weather in Oslo?"},
    {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_01",
                "name": "get_weather",
                "input": {"city": "Oslo"},
                "provider_specific_fields": {"signature": "gemini-thought-signature"},
            }
        ],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "4 C"}]},
]
_GEMINI_TOOL_TURN_AS_SENT: Final = [
    {"role": "user", "content": "What is the weather in Oslo?"},
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Oslo"}}],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "4 C"}]},
]


def test_count_tokens_drops_the_provider_specific_fields_litellm_puts_on_a_returned_block():
    model: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

    assert _counted_invoke_body(model, _GEMINI_TOOL_TURN, model)["messages"] == _GEMINI_TOOL_TURN_AS_SENT
