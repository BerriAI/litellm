"""
OCI Generative AI — Cohere-specific chat transformation helpers.

Handles message history building, tool definition adaptation, non-streaming
response parsing, and streaming chunk parsing for models served with
``apiFormat="COHERE"`` (e.g. ``cohere.command-*``).
"""

import datetime
import json
from collections.abc import Iterable, Mapping, Sequence
from itertools import chain
from typing import Final

import httpx
from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm.litellm_core_utils.prompt_templates.common_utils import DEFAULT_ASSISTANT_CONTINUE_MESSAGE
from litellm.llms.oci.chat.generic import (
    normalize_oci_finish_reason,
    synthesize_oci_tool_call_id,
)
from litellm.llms.oci.common_utils import (
    OCI_JSON_TO_PYTHON_TYPES,
    OCIError,
    enrich_cohere_param_description,
    resolve_oci_schema_anyof,
    resolve_oci_schema_refs,
    sanitize_oci_schema,
)
from litellm.types.llms.oci import (
    CohereChatResult,
    CohereMessage,
    CohereParameterDefinition,
    CohereStreamChunk,
    CohereTool,
    CohereToolCall,
    CohereToolMessage,
    CohereToolResult,
)
from litellm.types.llms.openai import AllMessageValues, ChatCompletionAssistantToolCall
from litellm.types.utils import (
    Choices,
    Delta,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    Usage,
)


def _json_dict(value: JsonValue) -> dict[str, JsonValue]:
    return value if isinstance(value, dict) else {}


def _json_list(value: JsonValue) -> list[JsonValue]:
    return value if isinstance(value, list) else []


def _json_str(value: JsonValue) -> str:
    return value if isinstance(value, str) else ""


def _content_block_text(block: Mapping[str, object]) -> str:
    if not isinstance(block, dict) or block.get("type") != "text":
        return ""
    text: Final = block.get("text", "")
    return text if isinstance(text, str) else ""


def _content_text(content: str | Iterable[Mapping[str, object]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_content_block_text(block) for block in content)
    return str(content)


def extract_text_content(content: str | Iterable[Mapping[str, object]] | None) -> str:
    """Return the plain-text representation of a message content value."""
    return _content_text(content)


_extract_text_content = extract_text_content

_TOOL_ARGUMENTS_ADAPTER: Final = TypeAdapter(dict[str, object])


def _parsed_tool_arguments(raw_arguments: str | dict[str, object]) -> dict[str, object]:
    if not isinstance(raw_arguments, str):
        return raw_arguments
    try:
        return _TOOL_ARGUMENTS_ADAPTER.validate_json(raw_arguments)
    except ValidationError:
        return {}


def _to_cohere_tool_call(tool_call: ChatCompletionAssistantToolCall) -> CohereToolCall:
    function_fields: Final = tool_call.get("function", {})
    return CohereToolCall(
        name=str(function_fields.get("name", "")),
        parameters=_parsed_tool_arguments(function_fields.get("arguments", "{}")),
    )


def adapt_messages_to_cohere_standard(
    messages: Sequence[AllMessageValues],
) -> list[CohereMessage]:
    """Convert an OpenAI-format message array into a Cohere ``chatHistory``.

    Every message is converted in order, including the last user turn and any
    trailing tool result. The caller decides which message becomes the request's
    top-level ``message`` and lifts a trailing tool result into the top-level
    ``toolResults`` field, see :func:`build_cohere_request_messages`.

    - System messages must be filtered out by the caller (they are routed into
      ``preambleOverride`` separately) and are not represented in ``chatHistory``.
    - Tool results are expressed as OCI ``CohereToolMessage.toolResults`` entries,
      with the originating call's name and parameters resolved from the preceding
      assistant message via a ``tool_call_id`` lookup.
    """
    # First pass: build tool_call_id → CohereToolCall so tool-result messages can
    # reference the originating call by name and parameters.
    tool_call_lookup: Final = {
        tool_call.get("id", ""): _to_cohere_tool_call(tool_call)
        for msg in messages
        if msg.get("role") == "assistant" and "tool_calls" in msg
        for tool_call in msg["tool_calls"] or []
    }

    chat_history: Final[list[CohereMessage]] = []
    for msg in messages:
        role = msg.get("role")
        content = extract_text_content(msg.get("content"))

        tool_calls = (
            [_to_cohere_tool_call(tool_call) for tool_call in msg["tool_calls"]]
            if role == "assistant" and "tool_calls" in msg and msg["tool_calls"]
            else None
        )

        if role == "user":
            chat_history.append(CohereMessage(role="USER", message=content))
        elif role == "assistant":
            chat_history.append(CohereMessage(role="CHATBOT", message=content, toolCalls=tool_calls))
        elif role == "tool":
            tool_call_id = str(msg.get("tool_call_id", "") or "")
            cohere_call = tool_call_lookup.get(tool_call_id, CohereToolCall(name="", parameters={}))
            tool_result = CohereToolResult(
                call=cohere_call,
                outputs=[{"output": content}],
            )
            # OpenAI emits one tool-role message per parallel tool call, but
            # the OCI Cohere API expects all results from a single assistant
            # turn to share one TOOL history entry with multiple toolResults.
            # Merge consecutive tool messages so the model sees the parallel
            # call/result pairing correctly during agentic loops.
            if chat_history and isinstance(chat_history[-1], CohereToolMessage):
                chat_history[-1].toolResults.append(tool_result)
            else:
                chat_history.append(CohereToolMessage(toolResults=[tool_result]))

    return chat_history


def _trailing_tool_split_index(chat_history: Sequence[CohereMessage]) -> int:
    """Index where the trailing run of TOOL entries starts (``len`` if there is none)."""
    trailing_tool_count: Final = next(
        (i for i, entry in enumerate(reversed(chat_history)) if not isinstance(entry, CohereToolMessage)),
        len(chat_history),
    )
    return len(chat_history) - trailing_tool_count


def _flatten_tool_results(tool_messages: Sequence[CohereMessage]) -> Sequence[CohereToolResult]:
    return list(
        chain.from_iterable(entry.toolResults for entry in tool_messages if isinstance(entry, CohereToolMessage))
    )


def _with_turn_after_tool_results(history: Sequence[CohereMessage]) -> Sequence[CohereMessage]:
    if not history or not isinstance(history[-1], CohereToolMessage):
        return history
    return [
        *history,
        CohereMessage(role="CHATBOT", message=extract_text_content(DEFAULT_ASSISTANT_CONTINUE_MESSAGE.get("content"))),
    ]


def build_cohere_request_messages(
    messages: Sequence[AllMessageValues],
) -> tuple[str, Sequence[CohereMessage], Sequence[CohereToolResult]]:
    """Split OpenAI-format messages into Cohere's ``message``, ``chatHistory`` and ``toolResults``.

    A tool-result turn, the standard agentic continuation where the last message
    is a tool result, must send those results in the request's top-level
    ``toolResults`` and leave ``message`` empty. OCI rejects a request that sets
    ``message`` while the last ``chatHistory`` entry holds tool results, and it
    rejects an empty ``message`` unless ``toolResults`` is present. The user turn
    that triggered the call stays in ``chatHistory``.

    Any other turn puts the last user message's text in ``message`` and every
    other message in ``chatHistory``. When tool results sit right before that
    user message, a placeholder CHATBOT turn follows them in ``chatHistory``,
    since OCI only takes ``message`` alongside ``toolResults`` in single-step
    mode, where the model often skips the next tool call.
    """
    converted: Final = adapt_messages_to_cohere_standard([m for m in messages if m["role"] != "system"])

    split_index: Final = _trailing_tool_split_index(converted)
    if split_index < len(converted):
        return "", converted[:split_index], _flatten_tool_results(converted[split_index:])

    last_user_index: Final = next((i for i in reversed(range(len(converted))) if converted[i].role == "USER"), None)
    if last_user_index is None:
        return "", converted, []
    return (
        converted[last_user_index].message or "",
        _with_turn_after_tool_results([*converted[:last_user_index], *converted[last_user_index + 1 :]]),
        [],
    )


def _resolved_oci_parameter_schema(raw_parameters: dict[str, JsonValue]) -> JsonValue:
    return sanitize_oci_schema(resolve_oci_schema_anyof(resolve_oci_schema_refs(raw_parameters)))


def _python_type_name(json_type: str) -> str:
    return OCI_JSON_TO_PYTHON_TYPES.get(json_type, json_type)


def _cohere_parameter_type(param_schema: dict[str, JsonValue]) -> str:
    json_type: Final = _json_str(param_schema.get("type")) or "string"
    if json_type != "array":
        return _python_type_name(json_type)
    items: Final = _json_dict(param_schema.get("items"))
    return f"List[{_cohere_parameter_type(items) if _json_str(items.get('type')) else 'Dict'}]"


def _cohere_parameter_definition(param_schema: dict[str, JsonValue], is_required: bool) -> CohereParameterDefinition:
    return CohereParameterDefinition(
        description=enrich_cohere_param_description(_json_str(param_schema.get("description")), param_schema),
        type=_cohere_parameter_type(param_schema),
        isRequired=is_required,
    )


def _cohere_parameter_definitions(resolved_schema: JsonValue) -> dict[str, CohereParameterDefinition]:
    schema_fields: Final = _json_dict(resolved_schema)
    required: Final = _json_list(schema_fields.get("required"))
    return {
        param_name: _cohere_parameter_definition(_json_dict(param_schema), param_name in required)
        for param_name, param_schema in _json_dict(schema_fields.get("properties")).items()
    }


def _to_cohere_tool(tool: Mapping[str, JsonValue]) -> CohereTool:
    function_def: Final = _json_dict(tool.get("function"))
    return CohereTool(
        name=_json_str(function_def.get("name")),
        description=_json_str(function_def.get("description")),
        parameterDefinitions=_cohere_parameter_definitions(
            _resolved_oci_parameter_schema(_json_dict(function_def.get("parameters")))
        ),
    )


def adapt_tool_definitions_to_cohere_standard(
    tools: Sequence[Mapping[str, JsonValue]],
) -> list[CohereTool]:
    """Adapt OpenAI-format tool definitions to the OCI Cohere format.

    - Resolves ``$ref``/``$defs`` and ``anyOf`` patterns that OCI rejects.
    - Maps JSON Schema type names to Python type names (``"string"`` → ``"str"``).
    - Embeds unsupported constraints (enum, format, range, pattern) into the
      parameter description so the model can still see them.
    """
    return [_to_cohere_tool(tool) for tool in tools]


def handle_cohere_response(
    json_response: Mapping[str, JsonValue],
    model: str,
    model_response: ModelResponse,
    raw_response: httpx.Response,
) -> ModelResponse:
    """Parse a non-streaming Cohere OCI response into a LiteLLM ModelResponse."""
    try:
        cohere_response: Final = CohereChatResult.model_validate(json_response)
    except (TypeError, ValidationError) as e:
        raise OCIError(
            message=f"Response cannot be casted to CohereChatResult: {e}",
            status_code=raw_response.status_code,
        )

    model_response.model = model
    model_response.created = int(datetime.datetime.now().timestamp())

    response_text: Final = cohere_response.chatResponse.text
    finish_reason: Final = normalize_oci_finish_reason(cohere_response.chatResponse.finishReason)

    tool_calls: list[dict[str, object]] | None = None
    if cohere_response.chatResponse.toolCalls:
        tool_calls = [
            {
                "id": synthesize_oci_tool_call_id(i, tc.name, json.dumps(tc.parameters, sort_keys=True)),
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.parameters),
                },
            }
            for i, tc in enumerate(cohere_response.chatResponse.toolCalls)
        ]

    content: Final[str | None] = response_text if response_text else None

    # Only include ``tool_calls`` in the message dict when actually present.
    # Passing an explicit ``None`` would let downstream consumers that key off
    # ``"tool_calls" in message`` (rather than truthiness) incorrectly conclude
    # that tool calls were attempted. Matches the generic handler's behaviour,
    # which only sets ``message.tool_calls`` when tool calls are present.
    message: Final[dict[str, object]] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls

    model_response.choices = [
        Choices(
            index=0,
            message=message,
            finish_reason=finish_reason,
        )
    ]

    usage_info: Final = cohere_response.chatResponse.usage
    if usage_info is not None:
        model_response.usage = Usage(
            prompt_tokens=usage_info.promptTokens,
            completion_tokens=usage_info.completionTokens,
            total_tokens=usage_info.totalTokens,
        )
    else:
        model_response.usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

    return model_response


def handle_cohere_stream_chunk(
    dict_chunk: Mapping[str, JsonValue],
    prior_tool_calls_emitted: bool = False,
    prior_text_emitted: bool = False,
) -> ModelResponseStream:
    """Parse a single Cohere SSE chunk into a LiteLLM ModelResponseStream.

    OCI Cohere streams the answer as single-token ``text`` deltas, then restates
    the whole assembled ``text`` on every chunk that carries ``toolCalls`` or
    ``chatHistory`` (the tool-calls event and the terminal event). Once the
    caller reports that earlier chunks already emitted text
    (``prior_text_emitted``), those restatements are dropped so the client does
    not see the answer twice; a stream whose only text lives on such a chunk
    keeps it. ``prior_tool_calls_emitted`` plays the same role for the tool
    calls the terminal ``chatHistory`` chunk repeats.
    """
    try:
        typed_chunk: Final = CohereStreamChunk.model_validate(dict_chunk)
    except (TypeError, ValidationError) as e:
        raise OCIError(
            status_code=500,
            message=f"Chunk cannot be parsed as CohereStreamChunk: {e}",
        )

    if typed_chunk.index is None:
        typed_chunk.index = 0

    restates_text: Final = typed_chunk.chatHistory is not None or typed_chunk.toolCalls is not None
    restates_tool_calls: Final = typed_chunk.chatHistory is not None
    text: Final[str | None] = None if (restates_text and prior_text_emitted) else typed_chunk.text
    cohere_tool_calls: Final = None if (restates_tool_calls and prior_tool_calls_emitted) else typed_chunk.toolCalls

    tool_calls: list[dict[str, object]] | None = None
    if cohere_tool_calls:
        tool_calls = [
            {
                # Cohere protocol has no tool-call id, so we synthesize one
                # deterministically from the call's content/position. A random
                # uuid4 per chunk would cause downstream stream-mergers to
                # treat each chunk as a distinct tool call.
                "id": synthesize_oci_tool_call_id(i, tc.name, json.dumps(tc.parameters, sort_keys=True)),
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.parameters),
                },
            }
            for i, tc in enumerate(cohere_tool_calls)
        ]

    finish_reason: Final = normalize_oci_finish_reason(typed_chunk.finishReason)

    return ModelResponseStream(
        choices=[
            StreamingChoices(
                index=typed_chunk.index,
                delta=Delta(
                    content=text,
                    tool_calls=tool_calls,
                    provider_specific_fields=None,
                    thinking_blocks=None,
                    reasoning_content=None,
                ),
                finish_reason=finish_reason,
            )
        ]
    )
