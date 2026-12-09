"""
Utilities for handling OpenAI Responses API 'custom' tools (freeform/grammar tools)
when bridging to Chat Completions providers.

Custom tools are defined with ``type: "custom"`` and a grammar/format specification.
Since most Chat Completions providers only support standard ``function`` tools,
the bridge converts them to ``function`` tools with a single ``content`` string
parameter. When the model responds with a ``function_call`` for such a tool, this
module converts it back to the ``custom_tool_call`` format expected by clients like
Codex CLI.

The forward direction (custom -> function) and reverse direction (function_call ->
custom_tool_call) are both handled here so future custom tool types can be added by
extending this module without touching the streaming iterator or transformation
logic.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from pydantic import TypeAdapter, ValidationError

from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import (
    ChatCompletionToolParam,
    ChatCompletionToolParamFunctionChunk,
)

_MAX_ARGUMENTS_LEN: Final = 1_000_000
_DECODED_JSON: Final = TypeAdapter(object)

TOOL_CALL_ITEM_ID_PREFIX_BY_TYPE: Final = MappingProxyType(
    {"function_call": "fc", "custom_tool_call": "ctc", "tool_search_call": "tsc", "tool_search_output": "tso"}
)


def openai_shaped_tool_call_item_id(item_type: str, tool_id: str) -> str:
    prefix: Final = TOOL_CALL_ITEM_ID_PREFIX_BY_TYPE.get(item_type)
    if prefix is None or not tool_id or tool_id.startswith(prefix):
        return tool_id
    return f"{prefix}_{tool_id}"


def responses_call_id(tool_id: str) -> str:
    """The call_id a Responses client sees: the signature stays in the item id, a digest of it keeps ids distinct."""
    unsigned_id, separator, signature = tool_id.partition(THOUGHT_SIGNATURE_SEPARATOR)
    if not separator or not signature:
        return tool_id
    return f"{unsigned_id}_{hashlib.sha256(signature.encode()).hexdigest()[:12]}"


def signed_tool_call_id(item: Mapping[str, object]) -> tuple[str, str] | None:
    """(call_id, the tool id the call was made with) for an item whose id kept the signature its call_id dropped."""
    call_id: Final = item.get("call_id")
    item_id: Final = item.get("id")
    item_type: Final = item.get("type")
    if not isinstance(call_id, str) or not isinstance(item_id, str) or not isinstance(item_type, str):
        return None
    prefix: Final = TOOL_CALL_ITEM_ID_PREFIX_BY_TYPE.get(item_type)
    candidates: Final = (item_id, item_id.removeprefix(f"{prefix}_")) if prefix else (item_id,)
    return next(
        (
            (call_id, tool_id)
            for tool_id in candidates
            if THOUGHT_SIGNATURE_SEPARATOR in tool_id
            and openai_shaped_tool_call_item_id(item_type, tool_id) == item_id
            and responses_call_id(tool_id) == call_id
        ),
        None,
    )


def tool_call_item_id(item: object) -> str | None:
    fields: Final = as_str_mapping(item)
    item_id: Final = fields.get("id") if fields is not None else attribute_or_none(item, "id")
    return item_id if isinstance(item_id, str) else None


def signed_item_id_field(item: Mapping[str, object]) -> Mapping[str, str]:
    """The item's id, for a rebuilt call to carry, when that id kept the thought signature its call_id dropped."""
    item_id: Final = item.get("id")
    if not isinstance(item_id, str) or signed_tool_call_id(item) is None:
        return MappingProxyType({})
    return MappingProxyType({"id": item_id})


class _ToolNameFields(LiteLLMBaseModel):
    type: str = ""
    name: str = ""
    tools: tuple[object, ...] = ()


def _tool_name_fields_of(tool: object) -> _ToolNameFields | None:
    try:
        return _ToolNameFields.model_validate(tool)
    except ValidationError:
        return None


def _custom_tool_name_of(tool: object) -> str | None:
    parsed: Final = _tool_name_fields_of(tool)
    if parsed is None or parsed.type != "custom" or not parsed.name:
        return None
    return parsed.name


def _nested_tools_of(tool: object) -> tuple[object, ...]:
    parsed: Final = _tool_name_fields_of(tool)
    if parsed is None or parsed.type != "namespace":
        return ()
    return parsed.tools


def extract_custom_tool_names(tools: Sequence[object] | None) -> set[str]:
    """Extract names of ``type: "custom"`` tools, at the top level or one level inside a ``namespace`` tool."""
    top_level: Final = tuple(tools or ())
    nested: Final = tuple(nested_tool for tool in top_level for nested_tool in _nested_tools_of(tool))
    return {name for tool in (*top_level, *nested) if (name := _custom_tool_name_of(tool)) is not None}


CustomToolKey: TypeAlias = tuple[str | None, str]


def _namespaced_custom_tool_keys(tool: object) -> frozenset[CustomToolKey]:
    parsed: Final = _tool_name_fields_of(tool)
    if parsed is None or parsed.type != "namespace" or not parsed.name:
        return frozenset()
    return frozenset(
        (parsed.name, name) for member in parsed.tools if (name := _custom_tool_name_of(member)) is not None
    )


def extract_custom_tool_keys(tools: Sequence[object] | None) -> frozenset[CustomToolKey]:
    top_level: Final = tuple(tools or ())
    named: Final[frozenset[CustomToolKey]] = frozenset(
        (None, name) for tool in top_level if (name := _custom_tool_name_of(tool)) is not None
    )
    return named.union(*(_namespaced_custom_tool_keys(tool) for tool in top_level))


def is_custom_tool_call(tool_name: str, custom_tool_names: set[str]) -> bool:
    """Check if a tool call name corresponds to a custom tool."""
    return tool_name in custom_tool_names


def serialize_tool_call_arguments(raw_arguments: object, default: str = "") -> str:
    """Render tool call arguments as the JSON string tool-call schemas require.

    Arguments normally arrive already JSON-encoded, but clients and providers
    also send the decoded object. ``str()`` on a dict yields a Python repr with
    single quotes, which every downstream JSON parser rejects with errors like
    "Expecting ',' delimiter".
    """
    if isinstance(raw_arguments, str):
        return raw_arguments or default
    if raw_arguments is None:
        return default
    return json.dumps(raw_arguments, default=str)


def unwrap_custom_tool_arguments(arguments: str) -> str:
    """Extract the raw content string from JSON-wrapped arguments.

    The bridge converts custom tools to function tools with schema
    ``{"properties": {"content": {"type": "string"}}}``, so the model returns
    arguments like ``{"content": "*** Begin Patch\\n..."}``. This function
    extracts just the content string. If the arguments are not valid JSON or do
    not contain a ``content`` key, the original string is returned unchanged.
    """
    if not arguments:
        return ""
    if len(arguments) > _MAX_ARGUMENTS_LEN:
        return arguments
    try:
        parsed: Final = as_str_mapping(_DECODED_JSON.validate_python(json.loads(arguments)))
        if parsed is not None and "content" in parsed:
            return str(parsed["content"])
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return arguments


def build_tool_call_item_kwargs(
    call_id: str,
    name: str,
    arguments_or_input: str,
    status: str,
    custom_tool_names: set[str],
) -> dict[str, str]:
    """Build kwargs for an output item dict that is either a ``function_call``
    or a ``custom_tool_call`` depending on whether *name* is in
    *custom_tool_names*.

    For custom tools the ``arguments`` JSON is unwrapped into the ``input``
    field. For regular function tools the raw ``arguments`` string is kept.

    This centralises the branching logic so the streaming iterator and the
    non-streaming transformation share a single code path.
    """
    custom: Final = is_custom_tool_call(name, custom_tool_names)
    item_type: Final = "custom_tool_call" if custom else "function_call"
    kwargs: Final[dict[str, str]] = {
        "type": item_type,
        "id": openai_shaped_tool_call_item_id(item_type, call_id),
        "call_id": responses_call_id(call_id),
        "name": name,
        "status": status,
    }
    if custom:
        if status == "completed":
            kwargs["input"] = unwrap_custom_tool_arguments(arguments_or_input)
        else:
            kwargs["input"] = ""
    else:
        kwargs["arguments"] = arguments_or_input
    return kwargs


class _CustomToolFormat(LiteLLMBaseModel):
    syntax: str = ""
    definition: str = ""


_ALLOWED_CALLERS_ADAPTER: Final = TypeAdapter[list[str] | None](list[str] | None)


def validated_allowed_callers(value: object) -> list[str] | None:
    try:
        return _ALLOWED_CALLERS_ADAPTER.validate_python(value, strict=True)
    except ValidationError as exc:
        raise BadRequestError(message="allowed_callers must be a list of strings", model="", llm_provider="") from exc


_DEFER_LOADING_ADAPTER: Final = TypeAdapter[bool | None](bool | None)


def validated_defer_loading(value: object) -> bool:
    try:
        return bool(_DEFER_LOADING_ADAPTER.validate_python(value, strict=True))
    except ValidationError as exc:
        raise BadRequestError(message="defer_loading must be a boolean", model="", llm_provider="") from exc


ToolSearchExecution: TypeAlias = Literal["server", "client"]
_TOOL_SEARCH_EXECUTION_ADAPTER: Final = TypeAdapter[ToolSearchExecution | None](ToolSearchExecution | None)


def validated_tool_search_execution(value: object) -> ToolSearchExecution | None:
    try:
        return _TOOL_SEARCH_EXECUTION_ADAPTER.validate_python(value, strict=True)
    except ValidationError as exc:
        raise BadRequestError(
            message="tool_search execution must be 'server' or 'client'", model="", llm_provider=""
        ) from exc


_TOOL_FLAG_ADAPTERS: Final = MappingProxyType(
    {
        "defer_loading": _DEFER_LOADING_ADAPTER,
        "allowed_callers": _ALLOWED_CALLERS_ADAPTER,
        "execution": _TOOL_SEARCH_EXECUTION_ADAPTER,
    }
)


def _is_well_formed_tool_flag(key: str, value: object) -> bool:
    adapter: Final = _TOOL_FLAG_ADAPTERS.get(key)
    if adapter is None:
        return True
    try:
        adapter.validate_python(value, strict=True)
    except ValidationError:
        return False
    return True


_NAMESPACE_MEMBERS_ADAPTER: Final = TypeAdapter[list[object]](list[object])
_TOOL_ADAPTER: Final = TypeAdapter[dict[str, object]](dict[str, object])


def _with_well_formed_flags(tool: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in tool.items() if _is_well_formed_tool_flag(key, value)}


def _member_with_well_formed_flags(member: object) -> object:
    try:
        return _with_well_formed_flags(_TOOL_ADAPTER.validate_python(member))
    except ValidationError:
        return member


def without_malformed_tool_flags(tool: Mapping[str, object]) -> Mapping[str, object]:
    kept: Final = _with_well_formed_flags(tool)
    if tool.get("type") != "namespace":
        return kept
    try:
        members: Final = _NAMESPACE_MEMBERS_ADAPTER.validate_python(tool.get("tools"))
    except ValidationError:
        return kept
    return {**kept, "tools": [_member_with_well_formed_flags(member) for member in members]}


def function_chat_tool(
    function: ChatCompletionToolParamFunctionChunk, allowed_callers: Sequence[str] | None, deferred: bool
) -> ChatCompletionToolParam:
    if allowed_callers is None and not deferred:
        return ChatCompletionToolParam(type="function", function=function)
    if allowed_callers is None:
        return ChatCompletionToolParam(type="function", function=function, defer_loading=True)
    if not deferred:
        return ChatCompletionToolParam(type="function", function=function, allowed_callers=list(allowed_callers))
    return ChatCompletionToolParam(
        type="function", function=function, allowed_callers=list(allowed_callers), defer_loading=True
    )


def custom_tool_grammar_suffix(fmt: object) -> str:
    try:
        parsed: Final = _CustomToolFormat.model_validate(fmt)
    except ValidationError:
        return ""
    if not parsed.definition:
        return ""
    return f"\n\nFormat:\n```{parsed.syntax}\n{parsed.definition}\n```"


def convert_custom_tool_to_function_tool(tool: Mapping[str, object]) -> ChatCompletionToolParam | None:
    """Convert a Responses API ``custom`` tool to a Chat Completions ``function``
    tool.

    The grammar definition is embedded in the description so the model can
    produce correctly-formatted output. Returns ``None`` if the tool is not a
    custom tool. Raises ``BadRequestError`` if ``allowed_callers`` is not a list
    of strings or ``defer_loading`` is not a boolean.
    """
    if tool.get("type") != "custom":
        return None
    raw_name: Final = tool.get("name")
    name: Final = raw_name if isinstance(raw_name, str) else ""
    raw_description: Final = tool.get("description")
    description: Final = (raw_description if isinstance(raw_description, str) else "") + custom_tool_grammar_suffix(
        tool.get("format")
    )
    allowed_callers: Final = validated_allowed_callers(tool.get("allowed_callers"))
    deferred: Final = validated_defer_loading(tool.get("defer_loading"))
    function_chunk: Final = ChatCompletionToolParamFunctionChunk(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": f"The {name} content following the specified format",
                }
            },
            "required": ["content"],
        },
    )
    return function_chat_tool(function_chunk, allowed_callers, deferred)
