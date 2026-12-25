"""Shared helpers for the attribute mappers.

Small, mapper-agnostic utilities — JSON serialization, message extraction, and
extractor-table application — pulled out of the individual mapper modules so
they live in one place.
"""

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from litellm.integrations.otel.mappers.base import AttributeMap, AttrValue
from litellm.integrations.otel.model.payloads import LLMCallSpanData, ToolDefinition
from litellm.integrations.otel.model.utils import as_str_mapping
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
from litellm.litellm_core_utils.safe_json_dumps import escape_surrogates
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads_value
from litellm.llms.anthropic.common_utils import anthropic_server_tool_call_params


@dataclass(frozen=True, slots=True)
class MessageToolCall:
    id: str | None
    type: str
    name: str | None
    arguments: str | None

    def to_openai_dict(self) -> Mapping[str, object]:
        return {
            "id": self.id,
            "type": self.type,
            "function": {"name": self.name, "arguments": self.arguments},
        }

    def to_semconv_part(self) -> Mapping[str, object]:
        """The call as a ``tool_call`` part, with JSON-object arguments decoded.

        Anything else stays the provider's text: a custom tool's ``input`` is free-form, and it reaches
        this mapper typed ``function`` when the Responses API bridge rewrote it.
        """
        decoded: Final = as_str_mapping(
            safe_json_loads_value(self.arguments, default=None) if self.arguments and self.type != "custom" else None
        )
        return {
            "type": "tool_call",
            "id": self.id,
            "name": self.name,
            "arguments": decoded if decoded is not None else self.arguments,
        }


DEFAULT_SPAN_ATTRIBUTE_LIMIT: Final = 128
"""The OTel SDK's default per-span attribute count limit."""

MAX_TOOL_DEFINITION_ATTRS_PER_SPAN: Final = DEFAULT_SPAN_ATTRIBUTE_LIMIT // 4
"""Span-wide ceiling on attributes spent spelling out declared tool definitions.

Tool definitions are an unbounded attribute family: one entry per declared
tool, per field, per active vocabulary. Agentic clients declare hundreds, which
overruns the span attribute limit. That limit evicts oldest-first, so an
uncapped family silently destroys the core ``gen_ai.*`` attributes written
before it.

The ceiling is span-wide rather than per-mapper because several vocabularies
can be active at once and each spells the same tools out under its own keys, so
a per-mapper allowance multiplies by the number of vocabularies and reaches the
limit again. Reserving a quarter of the span for tool detail leaves the rest to
core telemetry no matter how many vocabularies are configured.
"""


def tool_attr_budget(vocabularies: int) -> int:
    """Split the span-wide tool-definition ceiling across active vocabularies."""
    return MAX_TOOL_DEFINITION_ATTRS_PER_SPAN // max(vocabularies, 1)


def drop_none(values: Mapping[str, AttrValue | None]) -> AttributeMap:
    """Return ``values`` with ``None``-valued entries removed."""
    return drop_none_pairs(values.items())


def drop_none_pairs(pairs: Iterable[tuple[str, AttrValue | None]]) -> AttributeMap:
    """Return ``pairs`` as a map with ``None``-valued entries removed."""
    return {k: v for k, v in pairs if v is not None}


def tool_definition_attrs(
    key_for: Callable[[int, str], str],
    tools: Sequence[ToolDefinition],
    extractors: Mapping[str, Callable[[ToolDefinition], AttrValue | None]],
    attr_budget: int,
) -> AttributeMap:
    """Per-index attributes for as many tools as ``attr_budget`` affords.

    ``key_for`` builds a vocabulary's key from the tool's index and the field
    name, so each mapper keeps its own naming while sharing the budget. One tool
    always keeps its detail, so the family stays legible even when many
    vocabularies split the ceiling.
    """
    max_tools: Final = max(attr_budget // max(len(extractors), 1), 1)
    return drop_none(
        {
            key_for(idx, suffix): extract(tool)
            for idx, tool in enumerate(tools[:max_tools])
            for suffix, extract in extractors.items()
        }
    )


def collect(table: Mapping[str, Callable[..., AttrValue | None]], source: object) -> AttributeMap:
    """Apply an extractor table to ``source``, dropping ``None`` results."""
    return drop_none({key: extract(source) for key, extract in table.items()})


def json_if(payload: Mapping[str, object]) -> str | None:
    """JSON-serialize ``payload`` only when it's non-empty; else ``None``."""
    return json.dumps(payload) if payload else None


def json_or_none(value: object, *, ensure_ascii: bool = True) -> str | None:
    """JSON-serialize ``value`` (falling back to ``str``); ``None`` on failure."""
    try:
        return _dumps(value, ensure_ascii=ensure_ascii)
    except Exception:
        return None


def _dumps(value: object, *, ensure_ascii: bool) -> str:
    text: Final = json.dumps(value, default=str, ensure_ascii=ensure_ascii)
    return text if ensure_ascii else escape_surrogates(text)


def stringify_message(message: object) -> str | None:
    """JSON-serialize a chat message dict; ``None`` if not a dict or on failure."""
    if not isinstance(message, dict):
        return None
    try:
        return json.dumps(message, default=str)
    except Exception:
        return None


def serialize_messages(messages: Sequence[object], *, ensure_ascii: bool = True) -> str | None:
    """Round-trip a sequence of message dicts through ``stringify_message``."""
    serialized: Final = [json.loads(s) for s in (stringify_message(m) for m in messages) if s is not None]
    return _dumps(serialized, ensure_ascii=ensure_ascii) if serialized else None


def message_content(message: object) -> str | None:
    """Extract the textual ``content`` from a chat message dict."""
    if not isinstance(message, dict):
        return None
    content: Final = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # multimodal: concatenate text parts only
        parts = [part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"]
        return "".join(p for p in parts if isinstance(p, str)) or None
    return None


def output_messages(data: LLMCallSpanData) -> list[object]:
    """The ``message`` payload of each response choice."""
    return [c.get("message") for c in data.choices_out if isinstance(c, dict)]


def semconv_input_messages(messages: Sequence[Mapping[str, object]]) -> str | None:
    """``messages`` in the GenAI semantic-convention ``{"role", "parts"}`` shape."""
    converted: Final = [_semconv_message(message, default_role="user") for message in messages]
    return json_or_none(converted) if converted else None


def semconv_output_messages(data: LLMCallSpanData) -> str | None:
    """Response choices in the GenAI semantic-convention shape, each with its ``finish_reason``."""
    converted: Final = [
        {**_semconv_message(message, default_role="assistant"), **_finish_reason(choice)}
        for choice in data.choices_out
        if (message := as_str_mapping(choice.get("message"))) is not None
    ]
    return json_or_none(converted) if converted else None


def _finish_reason(choice: Mapping[str, object]) -> Mapping[str, object]:
    finish_reason: Final = choice.get("finish_reason")
    return {"finish_reason": finish_reason} if finish_reason else {}


def _semconv_message(message: Mapping[str, object], default_role: str) -> Mapping[str, object]:
    chat_message: Final = _responses_item_as_chat_message(message)
    if chat_message is not None:
        return _semconv_chat_message(chat_message, default_role)
    kind: Final = message.get("type")
    if message.get("role") is None and isinstance(kind, str):
        return {"role": _responses_item_role(kind, default_role), "parts": (message,)}
    return _semconv_chat_message(message, default_role)


def _responses_item_role(kind: str, default_role: str) -> str:
    """Who wrote a Responses API item: the model for calls and reasoning, a tool for tool outputs."""
    if kind.endswith("_call") or kind == "reasoning":
        return "assistant"
    return "tool" if kind.endswith("_output") else default_role


def _responses_item_as_chat_message(item: Mapping[str, object]) -> Mapping[str, object] | None:
    """A Responses API ``input`` item (tool call, tool output, reasoning summary) as its chat-message equivalent.

    Other role-less items (computer, MCP, shell calls and the like) have no semconv kind, so the caller
    keeps each whole as a generic part.
    """
    kind: Final = item.get("type")
    call_id: Final = item.get("call_id") or item.get("id")
    if kind == "function_call":
        function: Final = {"name": item.get("name"), "arguments": item.get("arguments")}
        return {"role": "assistant", "tool_calls": ({"id": call_id, "type": "function", "function": function},)}
    if kind == "custom_tool_call":
        custom: Final = {"name": item.get("name"), "input": item.get("input")}
        return {"role": "assistant", "tool_calls": ({"id": call_id, "type": "custom", "custom": custom},)}
    if kind in ("function_call_output", "custom_tool_call_output"):
        return {"role": "tool", "tool_call_id": call_id, "content": item.get("output")}
    content: Final = item.get("content")
    reasoning_text: Final = content if isinstance(content, str) else None
    reasoning_blocks: Final = (*parts_of(item.get("summary")), *parts_of(content))
    if kind == "reasoning" and (reasoning_text or reasoning_blocks):
        return {"role": "assistant", "reasoning_content": reasoning_text, "content": reasoning_blocks}
    return None


def _semconv_chat_message(message: Mapping[str, object], default_role: str) -> Mapping[str, object]:
    role: Final = message.get("role") or default_role
    content: Final = message.get("content")
    tool_call_id: Final = message.get("tool_call_id")
    parts: Final = (
        ({"type": "tool_call_response", "id": tool_call_id, "response": content},)
        if role == "tool" and tool_call_id is not None
        else (
            *_semconv_reasoning_parts(message),
            *_semconv_content_parts(content),
            *_semconv_content_parts(message.get("refusal")),
            *(call.to_semconv_part() for call in _semconv_tool_calls(message)),
        )
    )
    return {"role": role, "parts": parts}


def _semconv_tool_calls(message: Mapping[str, object]) -> tuple[MessageToolCall, ...]:
    """Tool calls of ``message``, including OpenAI custom tools and the legacy ``function_call``."""
    function_call: Final = as_str_mapping(message.get("function_call"))
    normalized: Final = (
        *(_custom_tool_as_function(call) for call in parts_of(message.get("tool_calls"))),
        *(({"type": "function", "function": dict(function_call)},) if function_call else ()),
    )
    return message_tool_calls({**message, "tool_calls": normalized})


def _custom_tool_as_function(call: object) -> object:
    fields: Final = as_str_mapping(call)
    custom: Final = as_str_mapping(fields.get("custom")) if fields is not None else None
    if fields is None or custom is None or fields.get("function") is not None:
        return call
    return {**fields, "function": {"name": custom.get("name"), "arguments": custom.get("input")}}


def _semconv_reasoning_parts(message: Mapping[str, object]) -> tuple[object, ...]:
    """Reasoning text of ``message``: ``reasoning_content``, else the text of its ``thinking_blocks``."""
    reasoning: Final = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        return ({"type": "reasoning", "content": reasoning},)
    return tuple(
        {"type": "reasoning", "content": thinking}
        for block in parts_of(message.get("thinking_blocks"))
        if (fields := as_str_mapping(block)) is not None
        and isinstance(thinking := fields.get("thinking"), str)
        and thinking
    )


def _semconv_content_parts(content: object) -> tuple[object, ...]:
    if isinstance(content, str):
        return ({"type": "text", "content": content},) if content else ()
    return tuple(_semconv_content_part(part) for part in parts_of(content))


def _semconv_content_part(part: object) -> object:
    """One content block as a semconv part; Anthropic tool and thinking blocks map to their semconv kinds."""
    fields: Final = as_str_mapping(part)
    if fields is None:
        return {"type": "text", "content": str(part)}
    kind: Final = fields.get("type")
    text: Final = fields.get("text")
    if kind in ("text", "input_text", "output_text") and isinstance(text, str):
        return {"type": "text", "content": text}
    if kind in ("summary_text", "reasoning_text") and isinstance(text, str):
        return {"type": "reasoning", "content": text}
    if kind == "thinking":
        return {"type": "reasoning", "content": fields.get("thinking")}
    if kind == "tool_use":
        return {
            "type": "tool_call",
            "id": fields.get("id"),
            "name": fields.get("name"),
            "arguments": fields.get("input"),
        }
    if kind == "tool_result":
        return {"type": "tool_call_response", "id": fields.get("tool_use_id"), "response": fields.get("content")}
    return part


def message_tool_calls(message: object) -> tuple[MessageToolCall, ...]:
    tool_call_values: Final = (
        *anthropic_server_tool_call_params(message),
        *parts_of(message_field(message, "tool_calls")),
    )
    if not isinstance(message, dict):
        return ()
    return tuple(tool_call for value in tool_call_values if (tool_call := _message_tool_call(value)) is not None)


def _message_tool_call(value: object) -> MessageToolCall | None:
    if not isinstance(value, dict):
        return None
    function: Final = value.get("function")
    function_data: Final = function if isinstance(function, dict) else {}
    raw_type: Final = value.get("type")
    raw_arguments: Final = function_data.get("arguments")
    arguments: Final = (
        raw_arguments
        if isinstance(raw_arguments, str)
        else _stringify_tool_arguments(raw_arguments)
        if raw_arguments is not None
        else None
    )
    name: Final = function_data.get("name")
    identifier: Final = value.get("id")
    return MessageToolCall(
        id=identifier if isinstance(identifier, str) else None,
        type=raw_type if isinstance(raw_type, str) else "function",
        name=name if isinstance(name, str) else None,
        arguments=arguments,
    )


def _stringify_tool_arguments(value: object) -> str:
    """Serialize non-string tool-call arguments, falling back to ``repr``.

    Arguments normally arrive as already-JSON strings, but provider adapters and
    ``model_construct`` responses hand over raw Python objects. ``json.dumps``
    raises on those (tuple-keyed dicts, cycles) and the escaping exception would
    lose the whole span, so keep a readable ``repr`` instead.
    """
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return repr(value)
