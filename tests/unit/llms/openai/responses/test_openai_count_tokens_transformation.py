from typing import Final

import pytest

from litellm.llms.anthropic.messages.responses_adapters.transformation import (
    LiteLLMAnthropicToResponsesAPIAdapter,
)
from litellm.litellm_core_utils.tool_fields import DropPolicy
from litellm.llms.openai.responses.count_tokens.transformation import (
    OpenAICountTokensConfig,
    native_count_request,
)
from litellm.llms.vertex_ai.gemini.web_search_calls import gemini_web_search_calls
from litellm.responses.litellm_completion_transformation.reasoning_items import (
    encode_hosted_tool_result,
    encode_thinking_blocks,
    hosted_tool_result_item_id,
    mint_reasoning_item_id,
)
from tests.unit.litellm_core_utils.attribute_forwarder import AttributeForwarder


def test_transform_basic_request():
    """Test basic request with model and input."""
    config = OpenAICountTokensConfig()

    result = config.transform_request_to_count_tokens(
        model="gpt-4o",
        input="Hello, how are you?",
    )

    assert result == {
        "model": "gpt-4o",
        "input": "Hello, how are you?",
    }


def test_transform_with_list_input():
    """Test request with list input format."""
    config = OpenAICountTokensConfig()

    input_items = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]

    result = config.transform_request_to_count_tokens(
        model="gpt-4o",
        input=input_items,
    )

    assert result["model"] == "gpt-4o"
    assert result["input"] == input_items


def test_transform_includes_instructions():
    """Test that instructions are included when provided."""
    config = OpenAICountTokensConfig()

    result = config.transform_request_to_count_tokens(
        model="gpt-4o",
        input="Hello",
        instructions="You are a helpful assistant.",
    )

    assert result["instructions"] == "You are a helpful assistant."
    assert result["model"] == "gpt-4o"
    assert result["input"] == "Hello"


def test_transform_includes_tools():
    """Test that tools are included when provided."""
    config = OpenAICountTokensConfig()

    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        }
    ]

    result = config.transform_request_to_count_tokens(
        model="gpt-4o",
        input="What's the weather?",
        tools=tools,
    )

    assert result["tools"] == tools


_SCHEMA: Final[dict[str, object]] = {"type": "object", "properties": {}}  # mutable-ok: matches the tools param type


@pytest.mark.parametrize(
    ("tool", "expected"),
    (
        (
            {"name": "lookup", "input_schema": _SCHEMA},
            {"type": "function", "name": "lookup", "description": "", "parameters": _SCHEMA, "strict": False},
        ),
        (
            {"name": "lookup", "input_schema": _SCHEMA, "strict": True},
            {"type": "function", "name": "lookup", "description": "", "parameters": _SCHEMA, "strict": True},
        ),
        (
            {"type": "custom", "name": "lookup", "description": "Find a record", "input_schema": _SCHEMA},
            {
                "type": "function",
                "name": "lookup",
                "description": "Find a record",
                "parameters": _SCHEMA,
                "strict": False,
            },
        ),
        (
            {
                "type": "custom",
                "name": "lookup",
                "description": "Find a record",
                "input_schema": _SCHEMA,
                "custom": {"eager_input_streaming": True},
            },
            {
                "type": "function",
                "name": "lookup",
                "description": "Find a record",
                "parameters": _SCHEMA,
                "strict": False,
            },
        ),
    ),
    ids=("anthropic", "anthropic-strict", "anthropic-custom-type", "anthropic-custom-options"),
)
def test_transform_anthropic_tool_shapes(tool: dict[str, object], expected: dict[str, object]) -> None:
    result: Final = OpenAICountTokensConfig().transform_request_to_count_tokens(
        model="gpt-4o", input="Find a record", tools=[tool]
    )

    assert result["tools"] == [expected]


def test_transform_builtin_tool_passes_through():
    config: Final = OpenAICountTokensConfig()
    tools: Final = [{"type": "web_search", "search_context_size": "low"}]

    result: Final = config.transform_request_to_count_tokens(
        model="gpt-4o",
        input="Find a record",
        tools=tools,
    )

    assert result["tools"] == tools


def test_transform_no_instructions_no_tools():
    """Test that None values are not included."""
    config = OpenAICountTokensConfig()

    result = config.transform_request_to_count_tokens(
        model="gpt-4o",
        input="Hello",
        instructions=None,
        tools=None,
    )

    assert "instructions" not in result
    assert "tools" not in result


def test_messages_to_responses_input_basic():
    """Test converting basic chat messages to Responses API input format."""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "How are you?"},
    ]

    input_items, instructions = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert len(input_items) == 3
    assert input_items[0] == {"role": "user", "content": "Hello"}
    assert input_items[1] == {"role": "assistant", "content": "Hi there!"}
    assert input_items[2] == {"role": "user", "content": "How are you?"}
    assert instructions is None


def test_messages_to_responses_input_with_system():
    """Test that system messages are extracted as instructions."""
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
    ]

    input_items, instructions = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert len(input_items) == 1
    assert input_items[0] == {"role": "user", "content": "Hello"}
    assert instructions == "You are helpful."


def test_messages_to_responses_input_with_developer():
    """Test that developer messages are extracted as instructions."""
    messages = [
        {"role": "developer", "content": "Be concise."},
        {"role": "user", "content": "Hello"},
    ]

    input_items, instructions = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert len(input_items) == 1
    assert instructions == "Be concise."


def test_messages_to_responses_input_with_tool():
    """Test that tool messages are converted to function_call_output."""
    messages = [
        {"role": "user", "content": "What's the weather?"},
        {"role": "tool", "content": "72°F", "tool_call_id": "call_123"},
    ]

    input_items, instructions = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert len(input_items) == 2
    assert input_items[1] == {
        "type": "function_call_output",
        "call_id": "call_123",
        "output": "72°F",
    }


def test_messages_to_responses_input_reads_a_tool_call_that_forwards_its_fields():
    tool_call: Final = {"id": "call_123", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
    messages: Final = [
        {"role": "user", "content": "What's the weather?"},
        {"role": "assistant", "content": None, "tool_calls": [AttributeForwarder(tool_call)]},
    ]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items[1] == {
        "type": "function_call",
        "call_id": "call_123",
        "name": "get_weather",
        "arguments": '{"city": "Paris"}',
    }


def test_messages_to_responses_input_maps_custom_tool_calls_and_their_outputs():
    messages: Final = [
        {"role": "user", "content": "Run it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_custom", "type": "custom", "custom": {"name": "code_exec", "input": "print(2+3)"}},
                {"id": "call_fn", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_custom", "content": "5"},
        {"role": "tool", "tool_call_id": "call_fn", "content": "sunny"},
    ]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items[1:] == [
        {"type": "custom_tool_call", "call_id": "call_custom", "name": "code_exec", "input": "print(2+3)"},
        {"type": "function_call", "call_id": "call_fn", "name": "get_weather", "arguments": "{}"},
        {"type": "custom_tool_call_output", "call_id": "call_custom", "output": "5"},
        {"type": "function_call_output", "call_id": "call_fn", "output": "sunny"},
    ]


@pytest.mark.parametrize("call_id", ({"id": "call_custom"}, ["call_custom"]), ids=("dict", "list"))
def test_messages_to_responses_input_passes_a_non_string_call_id_through_for_the_provider_to_reject(
    call_id: object,
) -> None:
    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(
        [
            {"role": "user", "content": "Run it"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": call_id, "type": "custom", "custom": {"name": "code_exec", "input": "print(2+3)"}}],
            },
            {"role": "tool", "tool_call_id": call_id, "content": "5"},
        ]
    )

    assert input_items[1:] == [
        {"type": "custom_tool_call", "call_id": call_id, "name": "code_exec", "input": "print(2+3)"},
        {"type": "function_call_output", "call_id": call_id, "output": "5"},
    ]


@pytest.mark.parametrize(
    ("tool_call", "expected"),
    (
        (
            {"id": "call_1", "type": "custom", "custom": None},
            {"type": "custom_tool_call", "call_id": "call_1", "name": "", "input": ""},
        ),
        (
            {"id": "call_1", "type": "function", "function": None},
            {"type": "function_call", "call_id": "call_1", "name": "", "arguments": ""},
        ),
    ),
    ids=("custom", "function"),
)
def test_messages_to_responses_input_maps_null_tool_call_payloads_to_empty_calls(
    tool_call: dict[str, object], expected: dict[str, object]
) -> None:
    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(
        [{"role": "user", "content": "Run it"}, {"role": "assistant", "content": None, "tool_calls": [tool_call]}]
    )

    assert input_items[1:] == [expected]


@pytest.mark.parametrize(
    "call_with_function_payload",
    (
        {"id": "call_fn", "type": "function", "function": {"name": "lookup", "arguments": "{}"}, "custom": {}},
        {"id": "call_fn", "function": {"name": "lookup", "arguments": "{}"}, "custom": {}},
        {
            "id": "call_fn",
            "type": "custom",
            "function": {"name": "lookup", "arguments": "{}"},
            "custom": {"name": "lookup", "input": ""},
        },
    ),
    ids=("function-typed-stray-custom", "typeless-stray-custom", "custom-typed-with-function"),
)
def test_messages_to_responses_input_maps_a_call_carrying_a_function_payload_to_a_function_call(
    call_with_function_payload: dict[str, object],
):
    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(
        [
            {"role": "user", "content": "Run it"},
            {"role": "assistant", "content": None, "tool_calls": [call_with_function_payload]},
            {"role": "tool", "tool_call_id": "call_fn", "content": "found"},
        ]
    )

    assert input_items[1:] == [
        {"type": "function_call", "call_id": "call_fn", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_fn", "output": "found"},
    ]


@pytest.mark.parametrize(
    ("tool_call", "expected_item"),
    (
        (
            {"id": "call_fn", "type": "custom", "custom": "print(2+3)"},
            {"type": "custom_tool_call", "call_id": "call_fn", "name": "", "input": "print(2+3)"},
        ),
        (
            {"id": "call_fn", "type": "function", "function": "print(2+3)"},
            {"type": "function_call", "call_id": "call_fn", "name": "", "arguments": "print(2+3)"},
        ),
        (
            {"id": "call_fn", "type": "custom", "function": {}, "custom": {"name": "lookup", "input": "print(2+3)"}},
            {"type": "custom_tool_call", "call_id": "call_fn", "name": "lookup", "input": "print(2+3)"},
        ),
    ),
    ids=("plain-text-custom", "plain-text-function", "custom-typed-empty-function"),
)
def test_messages_to_responses_input_keeps_the_text_of_a_tool_call_payload(
    tool_call: dict[str, object], expected_item: dict[str, object]
):
    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(
        [
            {"role": "user", "content": "Run it"},
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
        ]
    )

    assert input_items[1:] == [expected_item]


@pytest.mark.parametrize(
    "tool",
    (
        {
            "type": "custom",
            "custom": {
                "name": "code_exec",
                "description": "Run python",
                "format": {"type": "grammar", "grammar": {"syntax": "lark", "definition": "start: /.+/"}},
            },
        },
        {
            "type": "custom",
            "custom": {},
            "name": "code_exec",
            "description": "Run python",
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"},
        },
    ),
    ids=("chat-shape", "flat-with-empty-custom"),
)
def test_transform_custom_tool_uses_the_flat_responses_shape(tool: dict[str, object]) -> None:
    result: Final = OpenAICountTokensConfig().transform_request_to_count_tokens(
        model="gpt-4o", input="Run it", tools=[tool]
    )

    assert result["tools"] == [
        {
            "type": "custom",
            "name": "code_exec",
            "description": "Run python",
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"},
        }
    ]


@pytest.mark.parametrize(
    ("tool", "bad_format"),
    (
        ({"type": "custom", "custom": {"name": "code_exec", "format": 5}}, 5),
        ({"type": "custom", "custom": {"name": "code_exec", "format": ["grammar"]}}, ["grammar"]),
        ({"type": "custom", "custom": {}, "name": "code_exec", "format": 5}, 5),
        ({"type": "custom", "custom": {}, "name": "code_exec", "format": ["grammar"]}, ["grammar"]),
        ({"type": "custom", "custom": {"name": "code_exec", "format": "text"}}, "text"),
        ({"type": "custom", "custom": {"name": "code_exec", "format": False}}, False),
        ({"type": "custom", "custom": {}, "name": "code_exec", "format": ""}, ""),
    ),
    ids=("chat-shape-int", "chat-shape-list", "flat-int", "flat-list", "chat-shape-str", "chat-shape-false", "flat-empty"),
)
def test_transform_custom_tool_keeps_a_malformed_format_for_openai_to_reject(
    tool: dict[str, object], bad_format: object
) -> None:
    result: Final = OpenAICountTokensConfig().transform_request_to_count_tokens(
        model="gpt-4o", input="Run it", tools=[tool]
    )

    assert result["tools"] == [{"type": "custom", "name": "code_exec", "format": bad_format}]


def test_messages_to_responses_input_preserves_images():
    """An image block must survive the round trip, or OpenAI counts only the text.

    A 256x256 image is worth 255 tokens to OpenAI's counting API; dropping it
    turned a 268-token request into a 13-token one.
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo=", "detail": "high"},
                },
            ],
        }
    ]

    input_items, instructions = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert instructions is None
    assert input_items == [
        {
            "role": "user",
            "content": (
                {"type": "input_text", "text": "What is in this image?"},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,iVBORw0KGgo=",
                    "detail": "high",
                },
            ),
        }
    ]


def test_messages_to_responses_input_image_without_detail_defaults_to_auto():
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}],
        }
    ]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items[0]["content"] == (
        {"type": "input_image", "image_url": "https://example.com/cat.png", "detail": "auto"},
    )


def test_messages_to_responses_input_bare_string_image_url_is_preserved():
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": "https://example.com/cat.png"}]}]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items[0]["content"] == (
        {"type": "input_image", "image_url": "https://example.com/cat.png", "detail": "auto"},
    )


def test_messages_to_responses_input_text_only_blocks_stay_a_joined_string():
    """Text-only content must keep collapsing to a string so existing counts do not shift."""
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}],
        }
    ]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items == [{"role": "user", "content": "first\nsecond"}]


def test_messages_to_responses_input_drops_unmappable_blocks():
    """A block with no Responses API equivalent is skipped, never forwarded verbatim."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
                {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
            ],
        }
    ]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items[0]["content"] == (
        {"type": "input_text", "text": "hi"},
        {"type": "input_image", "image_url": "https://example.com/cat.png", "detail": "auto"},
    )


def test_messages_to_responses_input_assistant_blocks_collapse_to_a_string():
    """An assistant turn must never forward chat `text` blocks.

    The Responses API only accepts output_text and refusal inside an assistant turn, so
    forwarding them 400s the whole request and silently drops the count back to the local
    tokenizer, which is exactly what defeats the image fix above.
    """
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "What is the capital of France?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Paris."}]},
    ]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items == [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "Paris."},
    ]


def test_messages_to_responses_input_assistant_image_block_is_dropped():
    """An image part is illegal inside an assistant turn, so it must not reach the provider."""
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Here it is"},
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
            ],
        }
    ]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items == [{"role": "assistant", "content": "Here it is"}]


def test_messages_to_responses_input_keeps_user_image_alongside_an_assistant_turn():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "A cat."}]},
    ]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items == [
        {
            "role": "user",
            "content": (
                {"type": "input_text", "text": "What is in this image?"},
                {"type": "input_image", "image_url": "https://example.com/cat.png", "detail": "auto"},
            ),
        },
        {"role": "assistant", "content": "A cat."},
    ]


def test_messages_to_responses_input_preserves_inline_files():
    """An inline file must survive the round trip, or the count silently drops the file.

    A small PDF is worth 36 tokens to OpenAI's counting API; dropping it left the same
    request counting 13, the text-only total.
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this file."},
                {
                    "type": "file",
                    "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,JVBERi0="},
                },
            ],
        }
    ]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items == [
        {
            "role": "user",
            "content": (
                {"type": "input_text", "text": "Summarize this file."},
                {
                    "type": "input_file",
                    "filename": "report.pdf",
                    "file_data": "data:application/pdf;base64,JVBERi0=",
                },
            ),
        }
    ]


def test_messages_to_responses_input_drops_a_file_with_no_inline_data():
    """OpenAI rejects `file_data` without a `filename`, and a rejected request loses the whole count."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this file."},
                {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBERi0="}},
                {"type": "file", "file": {"file_id": "file-abc123"}},
            ],
        }
    ]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items == [{"role": "user", "content": "Summarize this file."}]


def test_messages_to_responses_input_assistant_file_block_is_dropped():
    """A file part is illegal inside an assistant turn, so it must not reach the provider."""
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Here it is"},
                {
                    "type": "file",
                    "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,JVBERi0="},
                },
            ],
        }
    ]

    input_items, _ = OpenAICountTokensConfig.messages_to_responses_input(messages)

    assert input_items == [{"role": "assistant", "content": "Here it is"}]


def test_validate_request_valid():
    """Test that valid requests pass validation."""
    config = OpenAICountTokensConfig()
    config.validate_request(model="gpt-4o", input="Hello")


def test_validate_request_missing_model():
    """Test that missing model raises ValueError."""
    config = OpenAICountTokensConfig()
    with pytest.raises(ValueError, match="model") as exc_info:
        config.validate_request(model="", input="Hello")
    e = exc_info.value
    assert "model" in str(e)


def test_validate_request_missing_input():
    """Test that missing input raises ValueError."""
    config = OpenAICountTokensConfig()
    with pytest.raises(ValueError, match="input") as exc_info:
        config.validate_request(model="gpt-4o", input="")
    e = exc_info.value
    assert "input" in str(e)


def test_get_endpoint_default():
    """Test default endpoint URL."""
    config = OpenAICountTokensConfig()
    assert config.get_openai_count_tokens_endpoint() == "https://api.openai.com/v1/responses/input_tokens"


def test_get_endpoint_custom_base():
    """Test custom API base URL."""
    config = OpenAICountTokensConfig()
    assert (
        config.get_openai_count_tokens_endpoint("https://custom.api.com/v1")
        == "https://custom.api.com/v1/responses/input_tokens"
    )


def test_get_required_headers():
    """Test required headers include Authorization."""
    config = OpenAICountTokensConfig()
    headers = config.get_required_headers("sk-test-key")

    assert headers["Authorization"] == "Bearer sk-test-key"
    assert headers["Content-Type"] == "application/json"


PDF_BASE64: Final = "JVBERi0xLjcK"
PNG_BASE64: Final = "iVBORw0KGgo="

ANTHROPIC_AGENT_TURN: Final[list[dict[str, object]]] = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Summarize the indemnity terms."},
            {
                "type": "document",
                "title": "contract.pdf",
                "source": {"type": "base64", "media_type": "application/pdf", "data": PDF_BASE64},
            },
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_BASE64}},
        ],
    },
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me pull clause 14."},
            {"type": "tool_use", "id": "toolu_01", "name": "lookup_clause", "input": {"id": "14"}},
        ],
    },
    {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "14. Indemnification."}],
    },
]

ANTHROPIC_TOOLS: Final[list[dict[str, object]]] = [
    {
        "name": "lookup_clause",
        "description": "Fetch a clause by id",
        "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}},
    }
]


@pytest.mark.parametrize(
    "system",
    [None, "You review contracts.", [{"type": "text", "text": "You review contracts."}]],
)
def test_anthropic_messages_convert_exactly_as_v1_messages_inference_converts_them(system: object) -> None:
    inference_request: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": ANTHROPIC_AGENT_TURN,
        "tools": ANTHROPIC_TOOLS,
        **({"system": system} if system is not None else {}),
    }
    inference: Final = LiteLLMAnthropicToResponsesAPIAdapter().translate_request(
        inference_request, include_encrypted_reasoning=False
    )

    counted: Final = OpenAICountTokensConfig.anthropic_messages_to_responses_input(
        model="gpt-4o", messages=ANTHROPIC_AGENT_TURN, system=system, tools=ANTHROPIC_TOOLS
    )

    assert counted == (
        tuple(inference["input"]),
        inference.get("instructions"),
        tuple(inference["tools"]),
        inference.get("text"),
    )


def test_anthropic_messages_keep_every_block_the_chat_converter_drops() -> None:
    input_items, _, _, _ = OpenAICountTokensConfig.anthropic_messages_to_responses_input(
        model="gpt-4o", messages=ANTHROPIC_AGENT_TURN, system=None, tools=None
    )

    assert input_items == (
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Summarize the indemnity terms."},
                {
                    "type": "input_file",
                    "filename": "contract.pdf",
                    "file_data": f"data:application/pdf;base64,{PDF_BASE64}",
                },
                {"type": "input_image", "image_url": f"data:image/png;base64,{PNG_BASE64}", "detail": "auto"},
            ],
        },
        {"type": "function_call", "call_id": "toolu_01", "name": "lookup_clause", "arguments": '{"id": "14"}'},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Let me pull clause 14."}],
        },
        {"type": "function_call_output", "call_id": "toolu_01", "output": "14. Indemnification."},
    )


def test_anthropic_list_system_is_counted_as_leading_developer_input() -> None:
    input_items, instructions, _, _ = OpenAICountTokensConfig.anthropic_messages_to_responses_input(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        system=[{"type": "text", "text": "First rule."}, {"type": "text", "text": "Second rule."}],
        tools=None,
    )

    assert instructions is None
    assert input_items == (
        {
            "type": "message",
            "role": "developer",
            "content": [
                {"type": "input_text", "text": "First rule."},
                {"type": "input_text", "text": "Second rule."},
            ],
        },
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
    )


def test_a_saved_conversation_with_a_null_created_by_is_counted_without_it() -> None:
    compaction: Final = {"id": "cmp_1", "type": "compaction", "encrypted_content": "gAAAA"}
    tool_output: Final = {"type": "function_call_output", "call_id": "call_1", "output": "42"}
    sent_created_by: Final = {
        "type": "function_call_output",
        "call_id": "call_2",
        "output": "7",
        "created_by": "user_1",
    }
    request: Final = {
        "model": "gpt-5.6",
        "input": [{**compaction, "created_by": None}, {**tool_output, "created_by": None}, sent_created_by],
    }

    policy: Final = DropPolicy(drop_params=False, additional_drop_params=frozenset())

    body: Final = native_count_request(request, "gpt-5.6", policy)

    assert body["input"] == [compaction, tool_output, sent_created_by]



def test_a_set_created_by_is_counted_without_it_under_drop_params() -> None:
    tool_output: Final = {"type": "function_call_output", "call_id": "call_1", "output": "42"}
    request: Final = {"model": "gpt-5.6", "input": [{**tool_output, "created_by": "user_1"}]}
    policy: Final = DropPolicy(drop_params=True, additional_drop_params=frozenset())

    body: Final = native_count_request(request, "gpt-5.6", policy)

    assert body["input"] == [tool_output]


def test_a_gemini_function_call_is_counted_without_its_thought_signature() -> None:
    signed_call_id: Final = "call_7__thought__CsEBAXLI2nw"
    call_fields: Final = {"type": "function_call", "name": "get_weather", "arguments": "{}"}
    request: Final = {
        "model": "gpt-5.6",
        "input": [
            {
                **call_fields,
                "id": f"fc_{signed_call_id}",
                "call_id": signed_call_id,
                "provider_specific_fields": {"thought_signature": "CsEBAXLI2nw"},
            },
            {"type": "function_call_output", "call_id": signed_call_id, "output": "18C"},
        ],
    }
    policy: Final = DropPolicy(drop_params=False, additional_drop_params=frozenset())

    body: Final = native_count_request(request, "gpt-5.6", policy)

    assert body["input"] == [
        {**call_fields, "id": "fc_call_7", "call_id": "call_7"},
        {"type": "function_call_output", "call_id": "call_7", "output": "18C"},
    ]


def test_resent_gemini_web_searches_are_left_out_of_the_counted_input() -> None:
    question: Final = {"role": "user", "content": "Find a fruit tree"}
    openai_search: Final = {
        "id": "ws_08d3a89dbb92277a006abf04f4266087d0b4eedacd7848f306",
        "type": "web_search_call",
        "status": "completed",
        "action": {"type": "search", "query": "fig tree"},
    }
    gemini_searches: Final = [search.model_dump() for search in gemini_web_search_calls("resp_1", ["persimmon"])]
    request: Final = {"model": "gpt-5.6", "input": [question, *gemini_searches, openai_search]}
    policy: Final = DropPolicy(drop_params=False, additional_drop_params=frozenset())

    body: Final = native_count_request(request, "gpt-5.6", policy)

    assert body["input"] == [question, openai_search]


_CLAUDE_SEARCH_RESULT: Final = {
    "type": "web_search_tool_result",
    "tool_use_id": "srvtoolu_01",
    "content": [{"type": "web_search_result", "url": "https://example.com/tokyo", "title": "Tokyo population"}],
}
_CLAUDE_SEARCH_RESULT_ITEM: Final = {
    "type": "reasoning",
    "status": "completed",
    "role": "assistant",
    "content": [],
    "summary": [],
    "encrypted_content": encode_hosted_tool_result(_CLAUDE_SEARCH_RESULT, "anthropic:0123456789abcdef"),
}


@pytest.mark.parametrize(
    "minted_item",
    [
        pytest.param(
            {"id": hosted_tool_result_item_id("srvtoolu_01"), **_CLAUDE_SEARCH_RESULT_ITEM}, id="search-result"
        ),
        pytest.param(_CLAUDE_SEARCH_RESULT_ITEM, id="search-result-resent-without-its-id"),
        pytest.param(
            {
                "id": mint_reasoning_item_id(),
                "type": "reasoning",
                "summary": [],
                "encrypted_content": encode_thinking_blocks(
                    [{"type": "thinking", "thinking": "Check Tokyo first.", "signature": "sig-tokyo"}]
                ),
            },
            id="claude-thinking",
        ),
    ],
)
def test_reasoning_litellm_minted_for_a_claude_turn_is_left_out_of_the_counted_input(
    minted_item: dict[str, object],
) -> None:
    question: Final = {"role": "user", "content": "Search the web for the population of Tokyo"}
    claude_search: Final = {
        "id": "srvtoolu_01",
        "type": "web_search_call",
        "status": "completed",
        "action": {"type": "search", "query": "Tokyo population 2026"},
    }
    answer: Final = {"role": "assistant", "content": "About 14 million people live in Tokyo."}
    follow_up: Final = {"role": "user", "content": "Name the source"}
    request: Final = {"model": "gpt-5.5", "input": [question, claude_search, minted_item, answer, follow_up]}
    policy: Final = DropPolicy(drop_params=False, additional_drop_params=frozenset())

    body: Final = native_count_request(request, "gpt-5.5", policy)

    assert body["input"] == [question, claude_search, answer, follow_up]


def test_a_text_input_is_counted_as_sent() -> None:
    policy: Final = DropPolicy(drop_params=False, additional_drop_params=frozenset())

    body: Final = native_count_request({"model": "gpt-5.6", "input": "Hello"}, "gpt-5.6", policy)

    assert body["input"] == "Hello"


def test_a_reasoning_item_is_counted_without_its_null_fields() -> None:
    reasoning: Final = {"id": "rs_1", "type": "reasoning", "summary": []}
    request: Final = {
        "model": "gpt-5.6",
        "input": [{**reasoning, "status": None, "content": None, "encrypted_content": None}],
    }
    policy: Final = DropPolicy(drop_params=False, additional_drop_params=frozenset())

    body: Final = native_count_request(request, "gpt-5.6", policy)

    assert body["input"] == [reasoning]


@pytest.mark.parametrize("drop_params", [False, True])
def test_access_programs_are_counted_as_sent(drop_params: bool) -> None:
    access_programs: Final = {"cyber": "daybreak_blue"}
    request: Final = {"model": "gpt-6.2-cyber", "input": "hi", "access_programs": access_programs}
    policy: Final = DropPolicy(drop_params=drop_params, additional_drop_params=frozenset())

    body: Final = native_count_request(request, "gpt-6.2-cyber", policy)

    assert body["access_programs"] == access_programs
