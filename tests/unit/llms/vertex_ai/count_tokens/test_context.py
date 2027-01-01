import base64
from typing import Final, Literal
from unittest.mock import patch

import pytest
from pydantic import JsonValue

import litellm
from litellm.llms.anthropic.messages.adapters.transformation import (
    LiteLLMAnthropicMessagesAdapter,
    truncate_tool_name,
)
from litellm.llms.anthropic.messages.context_management.inference_view import (
    CountContextEdits,
    InferenceRequestView,
    inference_request_view,
)
from litellm.llms.vertex_ai.count_tokens.context import (
    VertexGeminiCountContext,
    VertexGeminiCountContextError,
    gemini_count_call_params,
    gemini_count_contents,
    unconvertible_messages_error,
    vertex_gemini_count_context,
)
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

_SCHEMA: Final[JsonValue] = {
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}
_NO_EDITS: Final = CountContextEdits(spec=None, model="gemini/gemini-2.5-flash", tools=None)
_FUNCTION_DECLARATION: Final = {
    "functionDeclarations": [
        {
            "name": "lookup",
            "description": "Look up a value",
            "parameters": {"type": "object"},
        }
    ]
}


@pytest.mark.parametrize(
    "tool",
    (
        {
            "name": "lookup",
            "description": "Look up a value",
            "input_schema": _SCHEMA,
        },
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a value",
                "parameters": _SCHEMA,
            },
        },
        {
            "type": "function",
            "name": "lookup",
            "description": "Look up a value",
            "parameters": _SCHEMA,
        },
    ),
    ids=("anthropic", "openai-chat", "responses"),
)
def test_function_tool_shapes_map_to_vertex_declarations(tool: JsonValue) -> None:
    context: Final = vertex_gemini_count_context(model="gemini-2.5-flash", system=None, tools=[tool])

    assert isinstance(context, VertexGeminiCountContext)
    assert context.tools == (_FUNCTION_DECLARATION,)
    assert _SCHEMA["additionalProperties"] is False


def test_long_anthropic_tool_name_is_truncated_for_vertex() -> None:
    name: Final = "mcp__docs__" + "a" * 70
    context: Final = vertex_gemini_count_context(
        model="gemini-2.5-flash",
        system=None,
        tools=[{"name": name, "description": "Look up a value", "input_schema": _SCHEMA}],
    )

    assert isinstance(context, VertexGeminiCountContext)
    assert context.tools == (
        {
            "functionDeclarations": [
                {
                    "name": truncate_tool_name(name),
                    "description": "Look up a value",
                    "parameters": {"type": "object"},
                }
            ]
        },
    )
    assert len(truncate_tool_name(name)) == 64


def test_64_character_anthropic_tool_name_is_unchanged_for_vertex() -> None:
    name: Final = "mcp__docs__" + "a" * 53
    context: Final = vertex_gemini_count_context(
        model="gemini-2.5-flash",
        system=None,
        tools=[{"name": name, "input_schema": _SCHEMA}],
    )

    assert isinstance(context, VertexGeminiCountContext)
    assert context.tools == ({"functionDeclarations": [{"name": name, "parameters": {"type": "object"}}]},)


def test_long_openai_chat_tool_name_is_unchanged_for_vertex() -> None:
    name: Final = "mcp__docs__" + "a" * 70
    context: Final = vertex_gemini_count_context(
        model="gemini-2.5-flash",
        system=None,
        tools=[{"type": "function", "function": {"name": name, "parameters": _SCHEMA}}],
    )

    assert isinstance(context, VertexGeminiCountContext)
    assert context.tools == ({"functionDeclarations": [{"name": name, "parameters": {"type": "object"}}]},)


def test_unknown_tools_are_omitted() -> None:
    context: Final = vertex_gemini_count_context(
        model="gemini-2.5-flash",
        system=None,
        tools=[{"type": "web_search_preview"}, {"type": "computer_use"}],
    )

    assert isinstance(context, VertexGeminiCountContext)
    assert context.tools is None


def test_text_block_system_instruction_keeps_one_part_per_block() -> None:
    context: Final = vertex_gemini_count_context(
        model="gemini-2.5-flash",
        system=[{"type": "text", "text": "First instruction."}, {"type": "text", "text": "Second instruction."}],
        tools=None,
    )

    assert isinstance(context, VertexGeminiCountContext)
    assert context.system_instruction == {"parts": ({"text": "First instruction."}, {"text": "Second instruction."})}


def test_string_system_instruction_maps_to_one_part() -> None:
    context: Final = vertex_gemini_count_context(
        model="gemini-2.5-flash", system="Follow this instruction.", tools=None
    )

    assert isinstance(context, VertexGeminiCountContext)
    assert context.system_instruction == {"parts": ({"text": "Follow this instruction."},)}


def test_non_text_system_block_returns_an_error_value() -> None:
    context: Final = vertex_gemini_count_context(
        model="gemini-2.5-flash",
        system=[{"type": "image", "source": {"type": "base64", "data": "AAAA"}}],
        tools=None,
    )

    assert isinstance(context, VertexGeminiCountContextError)
    assert "text blocks" in context.error_message


@pytest.mark.parametrize(("system", "tools"), ((None, None), ("", None), ([], [])))
def test_empty_context_is_omitted(system: JsonValue | None, tools: JsonValue | None) -> None:
    context: Final = vertex_gemini_count_context(model="gemini-2.5-flash", system=system, tools=tools)

    assert isinstance(context, VertexGeminiCountContext)
    assert context.system_instruction is None
    assert context.tools is None


@pytest.mark.parametrize(
    "tool",
    (
        {"description": "Look up a value", "input_schema": _SCHEMA},
        {"type": "bash_20250124", "name": "bash"},
    ),
    ids=("unnamed", "anthropic-hosted"),
)
def test_anthropic_tools_count_the_same_declarations_inference_sends(tool: dict[str, JsonValue]) -> None:
    translated_tools, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_tools_to_openai([tool])  # pyright: ignore[reportArgumentType]  # raw Anthropic tool dict
    inference_tools: Final = VertexGeminiConfig().map_function(
        value=[dict(translated) for translated in translated_tools],
        optional_params={},
    )

    context: Final = vertex_gemini_count_context(model="gemini-2.5-flash", system=None, tools=[tool])

    assert isinstance(context, VertexGeminiCountContext)
    assert context.tools is not None
    assert [tool_value["functionDeclarations"] for tool_value in context.tools] == [
        inference_tool["function_declarations"] for inference_tool in inference_tools
    ]


_ANSWER_FORMAT: Final[JsonValue] = {"type": "json_schema", "schema": {"type": "object", "properties": {}}}
_REGION_PAST_THE_BUDGET: Final[JsonValue] = {
    "type": "string",
    "enum": [f"region_{n:03d}".ljust(32, "x") for n in range(70)],
}


def _nested_schema(depth: int) -> JsonValue:
    return {"type": "object"} if depth == 0 else {"type": "object", "properties": {"inner": _nested_schema(depth - 1)}}


_DEEP_SCHEMA: Final = _nested_schema(400)


@pytest.mark.parametrize(
    ("extra_body", "budget_counts_the_tool"),
    (
        (None, False),
        ({"toolConfig": {"functionCallingConfig": {"mode": "AUTO"}}}, False),
        ({"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}, True),
        ({"generationConfig": {"responseMimeType": "application/json"}}, True),
        ({"generation_config": {"response_schema": {"type": "object"}}}, True),
        ({"generationConfig": {"responseFormat": {"text": {"mimeType": "APPLICATION_JSON"}}}}, True),
    ),
    ids=(
        "no-extra-body",
        "extra-body-auto",
        "extra-body-forces-a-call",
        "extra-body-json-mime",
        "extra-body-schema",
        "extra-body-gemini-json-response-format",
    ),
)
def test_a_count_counts_the_integer_enums_its_extra_body_call_sends(
    extra_body: JsonValue, budget_counts_the_tool: bool
) -> None:
    ids: Final = range(1, 3)
    tool: Final = {
        "type": "function",
        "function": {
            "name": "open_record",
            "parameters": {
                "type": "object",
                "properties": {"record_id": {"type": "integer", "enum": list(ids)}, "region": _REGION_PAST_THE_BUDGET},
                "required": ["record_id"],
            },
        },
    }

    context: Final = vertex_gemini_count_context(
        model="gemini-3.8-flash", system=None, tools=[tool], extra_body=extra_body
    )

    assert isinstance(context, VertexGeminiCountContext)
    assert context.tools is not None
    assert context.tools[0]["functionDeclarations"][0]["parameters"]["properties"]["record_id"] == (
        {"type": "integer"}
        if budget_counts_the_tool
        else {"type": "integer", "enum": [str(record_id) for record_id in ids]}
    )


@pytest.mark.parametrize(
    ("count_options", "output_format", "budget_counts_the_tool"),
    (
        ({}, None, False),
        ({"tool_choice": {"type": "auto"}}, None, False),
        ({"tool_choice": {"type": "any"}}, None, True),
        ({"tool_choice": {"type": "tool", "name": "open_record"}}, None, True),
        ({}, _ANSWER_FORMAT, True),
        ({"output_config": {"format": _ANSWER_FORMAT}}, None, True),
        ({"tool_choice": {"type": "bogus"}}, None, False),
        ({"tool_choice": {"type": "tool", "name": 7}}, None, False),
        ({}, {"type": "json_schema", "schema": _DEEP_SCHEMA}, True),
    ),
    ids=(
        "no-tool-choice",
        "auto",
        "any",
        "named-tool",
        "output-format",
        "output-config-format",
        "malformed-tool-choice",
        "malformed-tool-name",
        "deeply-nested-output-format",
    ),
)
def test_an_anthropic_count_counts_the_integer_enums_its_messages_call_sends(
    count_options: dict[str, JsonValue], output_format: JsonValue, budget_counts_the_tool: bool
) -> None:
    ids: Final = range(1, 3)
    tool: Final = {
        "name": "open_record",
        "input_schema": {
            "type": "object",
            "properties": {"record_id": {"type": "integer", "enum": list(ids)}, "region": _REGION_PAST_THE_BUDGET},
            "required": ["record_id"],
        },
    }

    context: Final = vertex_gemini_count_context(
        model="gemini-3.8-flash",
        system=None,
        tools=[tool],
        chat_params=gemini_count_call_params("anthropic", {}, count_options, output_format),
    )

    assert isinstance(context, VertexGeminiCountContext)
    assert context.tools is not None
    assert context.tools[0]["functionDeclarations"][0]["parameters"]["properties"]["record_id"] == (
        {"type": "integer"}
        if budget_counts_the_tool
        else {"type": "integer", "enum": [str(record_id) for record_id in ids]}
    )


@pytest.mark.parametrize(
    "chat_params",
    (
        {},
        {"tool_choice": "required"},
        {"tool_choice": {"type": "function", "function": {"name": "open_record"}}},
        {"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}}},
        {"response_format": {"type": "json_object"}},
    ),
    ids=("no-tool-choice", "required", "named", "json-schema-response", "json-object-response"),
)
@pytest.mark.parametrize(("model", "sends_integer_enums"), (("gemini-3.8-flash", True), ("gemini-2.5-flash", False)))
@pytest.mark.parametrize("ids", (range(3), range(10**12, 10**12 + 200)), ids=("small-enum", "past-enum-budget"))
def test_count_context_counts_the_integer_enums_inference_sends(
    model: str, sends_integer_enums: bool, ids: range, chat_params: dict[str, JsonValue]
) -> None:
    tool: Final = {
        "type": "function",
        "function": {
            "name": "open_record",
            "parameters": {
                "type": "object",
                "properties": {"record_id": {"type": "integer", "enum": list(ids)}},
                "required": ["record_id"],
            },
        },
    }
    inference_params: Final = VertexGeminiConfig().map_openai_params(
        non_default_params={"tools": [tool], **chat_params}, optional_params={}, model=model, drop_params=False
    )

    context: Final = vertex_gemini_count_context(model=model, system=None, tools=[tool], chat_params=chat_params)

    assert isinstance(context, VertexGeminiCountContext)
    assert context.tools is not None
    assert [tool_value["functionDeclarations"] for tool_value in context.tools] == [
        inference_tool["function_declarations"] for inference_tool in inference_params["tools"]
    ]
    past_the_budget: Final = len(ids) > 3
    assert context.tools[0]["functionDeclarations"][0]["parameters"]["properties"]["record_id"] == (
        {"type": "integer", "enum": [str(record_id) for record_id in ids]}
        if sends_integer_enums and not past_the_budget
        else {"type": "integer"}
    )


@pytest.mark.parametrize(
    "tools",
    (
        "lookup",
        [1],
        [{"name": "lookup", "input_schema": "not-a-schema"}],
        [{"type": "function", "function": {"name": "lookup", "parameters": [1]}}],
        [{"name": "lookup", "input_schema": {"type": "object", "properties": {"query": "not-a-schema"}}}],
    ),
    ids=("not-a-list", "non-object-tool", "string-schema", "list-parameters", "malformed-property"),
)
def test_invalid_tools_return_an_error_value(tools: JsonValue) -> None:
    context: Final = vertex_gemini_count_context(model="gemini-2.5-flash", system=None, tools=tools)

    assert isinstance(context, VertexGeminiCountContextError)
    assert "tools" in context.error_message


_ANTHROPIC_CONVERSATION: Final = (
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Summarize both"},
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0="}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="}},
        ],
    },
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_01", "name": "lookup", "input": {"query": "x"}}],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "42"}]},
)


@pytest.mark.parametrize("custom_llm_provider", ("vertex_ai", "gemini"))
async def test_anthropic_documents_images_and_tool_turns_become_gemini_parts(
    custom_llm_provider: Literal["vertex_ai", "gemini"],
) -> None:
    contents: Final = await gemini_count_contents(
        _ANTHROPIC_CONVERSATION, "anthropic", "gemini-2.5-flash", custom_llm_provider, {}
    )

    assert contents == [
        {
            "role": "user",
            "parts": [
                {"text": "Summarize both"},
                {"inline_data": {"data": "JVBERi0=", "mime_type": "application/pdf"}},
                {"inline_data": {"data": "aW1hZ2U=", "mime_type": "image/png"}},
            ],
        },
        {"role": "model", "parts": [{"function_call": {"name": "lookup", "args": {"query": "x"}}}]},
        {"role": "user", "parts": [{"function_response": {"name": "lookup", "response": {"content": "42"}}}]},
    ]


@pytest.mark.parametrize("custom_llm_provider", ("vertex_ai", "gemini"))
async def test_openai_messages_keep_their_chat_conversion(custom_llm_provider: Literal["vertex_ai", "gemini"]) -> None:
    contents: Final = await gemini_count_contents(
        ({"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}),
        "openai",
        "gemini-2.5-flash",
        custom_llm_provider,
        {},
    )

    assert contents == [
        {"role": "user", "parts": [{"text": "hello"}]},
        {"role": "model", "parts": [{"text": "hi"}]},
    ]


_PNG_BYTES: Final = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


async def test_gcs_media_type_lookup_uses_the_deployment_vertex_project() -> None:
    with patch(
        "litellm.llms.vertex_ai.gemini.transformation._get_gcs_object_content_type",
        return_value="image/png",
    ) as lookup:
        contents: Final = await gemini_count_contents(
            (
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "url", "url": "gs://bucket/image-without-extension"}}
                    ],
                },
            ),
            "anthropic",
            "gemini-2.5-flash",
            "vertex_ai",
            {"vertex_project": "deployment-project"},
        )

    assert lookup.call_args.kwargs.get("vertex_project") == "deployment-project"
    assert not isinstance(contents, VertexGeminiCountContextError)
    assert contents[0]["parts"][0] == {
        "file_data": {"mime_type": "image/png", "file_uri": "gs://bucket/image-without-extension"}
    }


@pytest.mark.parametrize("custom_llm_provider", ("vertex_ai", "gemini"))
async def test_anthropic_replayed_web_search_result_is_counted_as_its_text(
    custom_llm_provider: Literal["vertex_ai", "gemini"],
) -> None:
    snippet: Final = "LiteLLM ships a weekly release candidate and a stable line."
    messages: Final = (
        {"role": "user", "content": "What is new?"},
        {
            "role": "assistant",
            "content": [
                {"type": "server_tool_use", "id": "srvtoolu_01", "name": "web_search", "input": {"query": "news"}},
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_01",
                    "content": [
                        {
                            "type": "web_search_result",
                            "url": "https://docs.litellm.ai/release_notes",
                            "title": "Release notes",
                            "encrypted_content": "",
                            "snippet": snippet,
                        }
                    ],
                },
            ],
        },
        {"role": "user", "content": "Thanks."},
    )

    view: Final = await inference_request_view(messages, None, "anthropic", _NO_EDITS)
    assert isinstance(view, InferenceRequestView)
    contents: Final = await gemini_count_contents(
        view.messages, "anthropic", "gemini-2.5-flash", custom_llm_provider, {}
    )

    assert snippet in str(contents)


async def test_anthropic_view_names_the_block_gemini_cannot_count_when_an_edit_trigger_cannot_tokenize_it() -> None:
    clear_old_tool_results: Final = CountContextEdits(
        spec={
            "edits": [
                {
                    "type": "clear_tool_uses_20250919",
                    "trigger": {"type": "input_tokens", "value": 500},
                    "keep": {"type": "tool_uses", "value": 1},
                }
            ]
        },
        model="gemini/gemini-2.5-flash",
        tools=({"name": "read_file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},),
    )
    turns: Final = (
        {"role": "user", "content": "Read file 0."},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_0", "name": "read_file", "input": {"path": "0"}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_0", "content": "line of a long file. " * 180}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "search_result",
                    "source": "https://docs.litellm.ai",
                    "title": "Docs",
                    "content": [{"type": "text", "text": "LiteLLM docs"}],
                }
            ],
        },
    )

    view: Final = await inference_request_view(turns, None, "anthropic", clear_old_tool_results)

    assert isinstance(view, InferenceRequestView)
    blocks_error: Final = unconvertible_messages_error(view.messages, "anthropic")
    assert blocks_error is not None
    assert blocks_error.status_code == 400
    assert "search_result" in blocks_error.error_message
