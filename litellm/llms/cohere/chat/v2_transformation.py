import itertools
import re
import reprlib
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

import httpx
from pydantic import TypeAdapter

import litellm
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MINIMAL_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
)
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import (
    allowed_openai_param_names,
    as_object_list,
    as_str_mapping,
    drops_unsupported_params,
    map_finish_reason,
)
from litellm.litellm_core_utils.model_cost_table import VersionCached
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    JSON_SCHEMA_KEPT_REF_SIBLINGS,
    DefsRefTargetNotASchemaError,
    defs_unpacked,
)
from litellm.litellm_core_utils.prompt_templates.prompt_cache_breakpoint_utils import (
    LITELLM_RESPONSE_ONLY_MESSAGE_FIELDS,
)
from litellm.litellm_core_utils.reasoning_effort_utils import warn_dropped_reasoning
from litellm.llms.base_llm.chat.transformation import BaseLLMException, ChatCallTarget
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.cohere import CohereV2ChatResponse, CohereV2Usage
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAnnotation,
    ChatCompletionAnnotationURLCitation,
    ChatCompletionToolCallChunk,
)
from litellm.types.utils import ModelResponse, Usage

from ..common_utils import CohereError, CohereV2ModelResponseIterator, cohere_v2_usage
from ..common_utils import validate_environment as cohere_validate_environment

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

_COHERE_TOOL_CHOICE: Final = MappingProxyType({"none": "NONE", "required": "REQUIRED"})
_COHERE_TOOL_CHOICE_VALUES: Final = frozenset(_COHERE_TOOL_CHOICE.values())
_COHERE_THINKING_BUDGET: Final = MappingProxyType(
    {
        "minimal": DEFAULT_REASONING_EFFORT_MINIMAL_THINKING_BUDGET,
        "low": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
        "medium": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
        "high": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
        "xhigh": DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
        "max": DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET,
    }
)
_NOTHING: Final[Mapping[str, object]] = MappingProxyType({})
_RESPONSE_FORMAT_EXCLUSIVE_PARAMS: Final = ("tools", "documents")
_MODELS_REJECTING_RESPONSE_FORMAT_BESIDE_TOOLS: Final = frozenset({"command-r-08-2024", "command-r-plus-08-2024"})
_SCHEMA_KEYWORDS_COHERE_REJECTS: Final = frozenset(
    {
        "allOf",
        "oneOf",
        "not",
        "minimum",
        "maximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minProperties",
        "maxProperties",
    }
)
_STRICT_TOOL_KEYWORDS_COHERE_REJECTS: Final = (_SCHEMA_KEYWORDS_COHERE_REJECTS - {"not"}) | frozenset(
    {"definitions", "example", "examples", "deprecated", "readOnly", "writeOnly", "nullable", "$comment"}
)
_SCHEMA_KEYWORDS_HOLDING_NAMED_SCHEMAS: Final = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)
_SCHEMA_KEYWORDS_HOLDING_DATA: Final = frozenset({"const", "default", "enum", "example", "examples"})
_DEFINITION_KEYWORDS: Final = frozenset({"$defs", "definitions"})
_INLINED_REF_KEYS: Final = JSON_SCHEMA_KEPT_REF_SIBLINGS | {"$ref"}
_PATTERN_SYNTAX_COHERE_REJECTS: Final = ("(?=", "(?!", "(?<=", "(?<!")
_COHERE_PROVIDERS: Final = ("cohere_chat", "cohere")
_VERSIONED_NAME: Final = re.compile(r"(.+)-(?:\d{2}-\d{4}|\d+\.\d+)")
_COHERE_ASSISTANT_FIELDS: Final = frozenset({"role", "content", "tool_calls", "tool_plan", "citations"})
_COHERE_TOOL_CALL_FIELDS: Final = frozenset({"id", "type", "function"})
_COHERE_FUNCTION_FIELDS: Final = frozenset({"name", "arguments"})
_HISTORY: Final = TypeAdapter(list[object])
_SCHEMA_DEPTH_CHECKED: Final = 64
_RESPONSE_FORMAT_SCHEMA_TOO_DEEP: Final = (
    f"LiteLLM does not check a Cohere response_format schema nested more than {_SCHEMA_DEPTH_CHECKED} levels deep."
)
_REQUEST_BODY: Final = TypeAdapter(dict[str, object])
_NOT_SET: Final = object()


def _is_signed(block: object) -> bool:
    match block:
        case {"signature": str(signature)}:
            return bool(signature)
        case _:
            return False


def _thinking_block_text(block: object) -> str:
    match block:
        case {"type": "thinking", "thinking": str(thinking)}:
            return thinking
        case _:
            return ""


def _replayed_reasoning(message: Mapping[str, object]) -> str:
    blocks: Final = as_object_list(message.get("thinking_blocks")) or ()
    if any(map(_is_signed, blocks)):
        return ""
    reasoning_content: Final = message.get("reasoning_content")
    if isinstance(reasoning_content, str) and reasoning_content:
        return reasoning_content
    return "\n".join(text for block in blocks if (text := _thinking_block_text(block)))


def _assistant_content_parts(content: object) -> tuple[object, ...]:
    if isinstance(content, str):
        return ({"type": "text", "text": content},) if content else ()
    return tuple(as_object_list(content) or ())


def _has_thinking_part(content_parts: tuple[object, ...]) -> bool:
    return any((as_str_mapping(part) or _NOTHING).get("type") == "thinking" for part in content_parts)


def _cohere_tool_call(tool_call: object) -> object:
    fields: Final = as_str_mapping(tool_call)
    if fields is None:
        return tool_call
    kept: Final = {key: value for key, value in fields.items() if key in _COHERE_TOOL_CALL_FIELDS}
    function: Final = as_str_mapping(kept.get("function"))
    if function is None:
        return kept
    return {**kept, "function": {key: value for key, value in function.items() if key in _COHERE_FUNCTION_FIELDS}}


def _cohere_assistant_fields(fields: Mapping[str, object]) -> Mapping[str, object]:
    tool_calls: Final = as_object_list(fields.get("tool_calls"))
    kept: Final = {key: value for key, value in fields.items() if key in _COHERE_ASSISTANT_FIELDS}
    if not tool_calls:
        return kept
    return {**kept, "tool_calls": [_cohere_tool_call(tool_call) for tool_call in tool_calls]}


def _without_reply_fields(fields: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in fields.items() if key not in LITELLM_RESPONSE_ONLY_MESSAGE_FIELDS}


def _assistant_tool_call_ids(message: object) -> frozenset[object]:
    fields: Final = as_str_mapping(message) or _NOTHING
    if fields.get("role") != "assistant":
        return frozenset()
    tool_calls: Final = as_object_list(fields.get("tool_calls")) or ()
    return frozenset(call_id for call in tool_calls if (call_id := (as_str_mapping(call) or _NOTHING).get("id")))


def _without_repeated_tool_calls(message: object, sent_ids: frozenset[object]) -> object | None:
    fields: Final = as_str_mapping(message)
    if fields is None or fields.get("role") != "assistant" or not sent_ids:
        return message
    tool_calls: Final = as_object_list(fields.get("tool_calls")) or ()
    new_calls: Final = [call for call in tool_calls if (as_str_mapping(call) or _NOTHING).get("id") not in sent_ids]
    if len(new_calls) == len(tool_calls):
        return message
    if new_calls:
        return {**fields, "tool_calls": new_calls}
    rest: Final = {key: value for key, value in fields.items() if key != "tool_calls"}
    return rest if rest.get("content") else None


def _with_each_tool_call_once(messages: Sequence[object]) -> Sequence[object]:
    sent_before: Final = itertools.accumulate(
        map(_assistant_tool_call_ids, messages), lambda sent, ids: sent | ids, initial=frozenset[object]()
    )
    kept: Final = (_without_repeated_tool_calls(message, sent) for message, sent in zip(messages, sent_before))
    return [message for message in kept if message is not None]


def _cohere_history_message(message: object, resends_thinking: bool) -> object:
    fields: Final = as_str_mapping(message)
    if fields is None:
        return message
    if fields.get("role") != "assistant":
        return _without_reply_fields(fields)
    turn: Final = _cohere_assistant_fields(fields)
    reasoning: Final = _replayed_reasoning(fields) if resends_thinking else ""
    content_parts: Final = _assistant_content_parts(turn.get("content"))
    if not reasoning or not (content_parts or turn.get("tool_calls")) or _has_thinking_part(content_parts):
        return turn
    return {**turn, "content": [{"type": "thinking", "thinking": reasoning}, *content_parts]}


def _response_part_text(content: object, part_type: str) -> str:
    fields: Final = as_str_mapping(content) or _NOTHING
    text: Final = fields.get(part_type)
    return text if fields.get("type") == part_type and isinstance(text, str) else ""


def _cohere_model_id(model: str) -> str:
    return model.removeprefix("v2/")


def _cohere_model_ids(model: str, base_model: object) -> tuple[str, ...]:
    names: Final = (model, _cohere_model_id(model), f"v2/{_cohere_model_id(model)}", base_model)
    return tuple(dict.fromkeys(name for name in names if isinstance(name, str)))


@VersionCached
def _any_model_supports(capability: Callable[..., bool], model_ids: tuple[str, ...]) -> bool:
    return any(
        capability(model=model_id, custom_llm_provider=provider)
        for model_id, provider in itertools.product(model_ids, _COHERE_PROVIDERS)
    )


def _declared_reasoning(model_id: str, provider: str) -> object:
    try:
        return litellm.get_model_info(model=model_id, custom_llm_provider=provider).get("supports_reasoning")
    except Exception:  # noqa: BLE001  # get_model_info raises a bare Exception for a model the cost map does not list
        return None


def _alias_of(versioned_name: str) -> str | None:
    versioned: Final = _VERSIONED_NAME.fullmatch(versioned_name)
    return None if versioned is None else versioned.group(1)


def _versioned_names(aliases: frozenset[str]) -> tuple[str, ...]:
    return tuple(name for name in litellm.model_cost if _alias_of(name) in aliases)


def _declares_no_reasoning(model_ids: tuple[str, ...]) -> bool:
    return any(
        _declared_reasoning(model_id, provider) is False
        for model_id, provider in itertools.product(model_ids, _COHERE_PROVIDERS)
    )


@VersionCached
def _known_to_reason(model: str, base_model: str | None) -> bool:
    if _declares_no_reasoning(_cohere_model_ids(model, None)):
        return False
    model_ids: Final = _cohere_model_ids(model, base_model)
    if _any_model_supports(litellm.supports_reasoning, model_ids):
        return True
    versions: Final = _versioned_names(frozenset(model_id.rpartition("/")[2] for model_id in model_ids))
    return bool(versions) and all(_any_model_supports(litellm.supports_reasoning, (version,)) for version in versions)


def _carries_reasoning(message: object) -> bool:
    fields: Final = as_str_mapping(message)
    return fields is not None and fields.get("role") == "assistant" and bool(_replayed_reasoning(fields))


def _function_fields(tool: object) -> Mapping[str, object] | None:
    return as_str_mapping((as_str_mapping(tool) or _NOTHING).get("function"))


def _function_name(tool: object) -> object:
    function: Final = _function_fields(tool)
    return None if function is None else function.get("name")


def _strict_flag(tool: object) -> object:
    return (_function_fields(tool) or _NOTHING).get("strict")


def _is_strict(tool: object) -> bool:
    return _strict_flag(tool) is True


def _any_tool_strict(tools: Sequence[object]) -> bool:
    return any(_is_strict(tool) for tool in tools or ())


def _strict_flag_rejection(tool: object) -> str | None:
    flag: Final = _strict_flag(tool)
    if flag is None or isinstance(flag, bool):
        return None
    return f"A tool's strict flag takes true or false, got {reprlib.repr(flag)}."


def _strict_tool_schema_rejection(tool: object) -> str | None:
    parameters: Final = (_function_fields(tool) or _NOTHING).get("parameters")
    return _schema_rejection(parameters, _strict_tool_schema_node_rejection, _subschemas, None) or _schema_rejection(
        parameters, _ref_node_rejection, _every_subschema, None
    )


def _sends_strict_tools(tools: Sequence[object], caller_strict_tools: object) -> bool:
    if caller_strict_tools is _NOT_SET:
        return _any_tool_strict(tools)
    return caller_strict_tools is True


def _is_root_definition_ref(ref: object, parameters: Mapping[str, object]) -> bool:
    if not isinstance(ref, str):
        return False
    match ref.split("/"):
        case ["#", keyword, name] if keyword in _DEFINITION_KEYWORDS:
            return name in (as_str_mapping(parameters.get(keyword)) or _NOTHING)
        case _:
            return False


def _is_remote_ref(ref: object) -> bool:
    return isinstance(ref, str) and not ref.startswith("#")


def _holds_data(keyword: str) -> bool:
    return keyword in _SCHEMA_KEYWORDS_HOLDING_DATA or keyword.startswith("x-")


def _data_holds_ref(value: object, depth: int = 0) -> bool:
    if depth > _SCHEMA_DEPTH_CHECKED:
        return True
    fields: Final = as_str_mapping(value)
    if fields is not None:
        return "$ref" in fields or any(_data_holds_ref(item, depth + 1) for item in fields.values())
    return any(_data_holds_ref(item, depth + 1) for item in as_object_list(value) or ())


def _inlines_exactly(node: Mapping[str, object], depth: int, parameters: Mapping[str, object]) -> bool:
    if depth > _SCHEMA_DEPTH_CHECKED or (depth > 0 and node.keys() & _DEFINITION_KEYWORDS):
        return False
    if any(_data_holds_ref(value) for keyword, value in node.items() if _holds_data(keyword)):
        return False
    return (
        "$ref" not in node
        or _is_remote_ref(node["$ref"])
        or (node.keys() <= _INLINED_REF_KEYS and _is_root_definition_ref(node["$ref"], parameters))
    )


def _is_inlinable(parameters: Mapping[str, object]) -> bool:
    return all(
        _inlines_exactly(node, depth, parameters) for node, depth in _checked_schema_nodes(parameters, _every_subschema)
    )


def _with_definitions_inlined(tool: object) -> object:
    fields: Final = as_str_mapping(tool)
    function: Final = _function_fields(tool)
    parameters: Final = as_str_mapping((function or _NOTHING).get("parameters"))
    if fields is None or function is None or parameters is None:
        return tool
    if not parameters.keys() & _DEFINITION_KEYWORDS or not _is_inlinable(parameters):
        return tool
    try:
        inlined: Final = defs_unpacked(
            parameters, keep_ref_siblings=True, keeps_ref=lambda ref, _definitions: _is_remote_ref(ref)
        )
    except (ValueError, DefsRefTargetNotASchemaError, RecursionError):
        return tool
    return {**fields, "function": {**function, "parameters": inlined}}


def _strict_tools_rejection(strict_tools: object) -> str | None:
    if strict_tools is _NOT_SET or strict_tools is None or isinstance(strict_tools, bool):
        return None
    return f"Cohere's strict_tools takes true or false, got {reprlib.repr(strict_tools)}."


def _checked_tool_rejection(tool: object, caller_strict_tools: object) -> str | None:
    reason: Final = _strict_tool_schema_rejection(tool)
    if reason is None or caller_strict_tools is not _NOT_SET or _is_strict(tool):
        return reason
    return f"Cohere applies strict to every tool or to none, so a tool without strict is held to it too. {reason}"


def _strict_reasons(
    tools: Sequence[object], schema_reasons: Sequence[str | None], strict_tools: object, caller_strict_tools: object
) -> Iterator[tuple[str, str | None]]:
    yield "strict_tools", _strict_tools_rejection(strict_tools)
    flagged_tools: Final = tools if caller_strict_tools is _NOT_SET else ()
    yield from (("strict", _strict_flag_rejection(tool)) for tool in flagged_tools)
    schema_param: Final = "strict" if caller_strict_tools is _NOT_SET else "strict_tools"
    yield from ((schema_param, reason) for reason in schema_reasons)


def _strict_rejections(
    tools: Sequence[object], schema_reasons: Sequence[str | None], strict_tools: object, caller_strict_tools: object
) -> Mapping[str, str]:
    reasons: Final = tuple(_strict_reasons(tools, schema_reasons, strict_tools, caller_strict_tools))
    return {param: reason for param, reason in reversed(reasons) if reason is not None}


def _without_strict(tool: object) -> object:
    fields: Final = as_str_mapping(tool)
    function: Final = _function_fields(tool)
    if fields is None or function is None or "strict" not in function:
        return tool
    return {**fields, "function": {key: value for key, value in function.items() if key != "strict"}}


def _cohere_tool_params(tools: object, derives_strict_tools: bool) -> Mapping[str, object]:
    listed: Final = as_object_list(tools)
    if listed is None:
        return _NOTHING
    sends_strict_tools: Final = derives_strict_tools and _any_tool_strict(listed)
    strict_tools: Final = {"strict_tools": True} if sends_strict_tools else _NOTHING
    return {"tools": [_without_strict(tool) for tool in listed], **strict_tools}


def _sole_tool_name(tools: object) -> object:
    match as_object_list(tools):
        case [tool]:
            return _function_name(tool)
        case _:
            return None


def _tool_choice_params(tool_choice: object, tools: object) -> Mapping[str, object]:
    if tool_choice == "auto":
        return _NOTHING
    if isinstance(tool_choice, str):
        return MappingProxyType({"tool_choice": _COHERE_TOOL_CHOICE.get(tool_choice, tool_choice)})
    named: Final = _function_name(tool_choice)
    forces_sole_tool: Final = named is not None and named == _sole_tool_name(tools)
    return MappingProxyType({"tool_choice": "REQUIRED" if forces_sole_tool else tool_choice})


def _effort_level(reasoning_effort: object) -> object:
    fields: Final = as_str_mapping(reasoning_effort)
    return reasoning_effort if fields is None else fields.get("effort")


def _token_budget(effort: str, max_tokens: object) -> int:
    budget: Final = _COHERE_THINKING_BUDGET[effort]
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
        return min(budget, max_tokens)
    return budget


def _thinking_params(reasoning_effort: object, max_tokens: object) -> Mapping[str, object]:
    effort: Final = _effort_level(reasoning_effort)
    match effort:
        case "default":
            return _NOTHING
        case "none":
            return MappingProxyType({"thinking": {"type": "disabled"}})
        case str() if effort in _COHERE_THINKING_BUDGET:
            return MappingProxyType(
                {"thinking": {"type": "enabled", "token_budget": _token_budget(effort, max_tokens)}}
            )
        case _:
            return MappingProxyType({"reasoning_effort": reasoning_effort})


def _cohere_json_object(schema: object) -> Mapping[str, object]:
    schema_field: Final = {} if schema is None else {"json_schema": schema}
    return MappingProxyType({"response_format": {"type": "json_object", **schema_field}})


def _response_format_params(response_format: object) -> Mapping[str, object]:
    fields: Final = as_str_mapping(response_format) or _NOTHING
    match fields.get("type"):
        case "text":
            return _NOTHING
        case "json_object":
            return _cohere_json_object(fields.get("json_schema"))
        case "json_schema":
            json_schema: Final = as_str_mapping(fields.get("json_schema")) or _NOTHING
            return _cohere_json_object(json_schema.get("schema"))
        case _:
            return MappingProxyType({"response_format": response_format})


def _cohere_v2_native_params(non_default_params: Mapping[str, object]) -> Mapping[str, object]:
    tool_choice: Final = (
        _tool_choice_params(non_default_params["tool_choice"], non_default_params.get("tools"))
        if "tool_choice" in non_default_params
        else _NOTHING
    )
    max_tokens: Final = non_default_params.get("max_completion_tokens", non_default_params.get("max_tokens"))
    thinking: Final = (
        _thinking_params(non_default_params["reasoning_effort"], max_tokens)
        if "reasoning_effort" in non_default_params
        else _NOTHING
    )
    response_format: Final = (
        _response_format_params(non_default_params["response_format"])
        if "response_format" in non_default_params
        else _NOTHING
    )
    return {**tool_choice, **thinking, **response_format}


def _beside_tools_on_rejecting_model(optional_params: Mapping[str, object], model_ids: tuple[str, ...]) -> bool:
    beside_tools: Final = any(optional_params.get(param) for param in _RESPONSE_FORMAT_EXCLUSIVE_PARAMS)
    return beside_tools and any(
        model_id.rsplit("/", 1)[-1] in _MODELS_REJECTING_RESPONSE_FORMAT_BESIDE_TOOLS for model_id in model_ids
    )


def _subschemas(schema: Mapping[str, object]) -> Iterator[object]:
    yield from (as_str_mapping(schema.get("properties")) or _NOTHING).values()
    yield from as_object_list(schema.get("anyOf")) or ()
    yield schema.get("items")


def _keyword_subschemas(keyword: str, value: object) -> Sequence[object]:
    if _holds_data(keyword):
        return ()
    if keyword in _SCHEMA_KEYWORDS_HOLDING_NAMED_SCHEMAS:
        return tuple((as_str_mapping(value) or _NOTHING).values())
    return as_object_list(value) or (value,)


def _every_subschema(schema: Mapping[str, object]) -> Iterator[object]:
    for keyword, value in schema.items():
        yield from _keyword_subschemas(keyword, value)


def _ends_with_end_anchor(pattern: str) -> bool:
    before_dollar: Final = pattern[:-1]
    escaping_backslashes: Final = len(before_dollar) - len(before_dollar.rstrip("\\"))
    return pattern.endswith("$") and escaping_backslashes % 2 == 0


def _pattern_cohere_rejects(pattern: object) -> bool:
    return isinstance(pattern, str) and (
        pattern.startswith("^")
        or _ends_with_end_anchor(pattern)
        or any(syntax in pattern for syntax in _PATTERN_SYNTAX_COHERE_REJECTS)
    )


def _response_format_schema_node_rejection(fields: Mapping[str, object]) -> str | None:
    keyword: Final = next((key for key in fields if key in _SCHEMA_KEYWORDS_COHERE_REJECTS), None)
    if keyword is not None:
        return f"Cohere's response_format schema does not support '{keyword}'."
    if _pattern_cohere_rejects(fields.get("pattern")):
        return "Cohere's response_format schema does not support a pattern with ^, $, or a lookaround."
    if as_object_list(fields.get("items")) is not None:
        return "Cohere's response_format schema takes a single schema object in 'items', not a list."
    return None


def _strict_tool_schema_node_rejection(fields: Mapping[str, object]) -> str | None:
    keyword: Final = next(
        (key for key in fields if key in _STRICT_TOOL_KEYWORDS_COHERE_REJECTS or key.startswith("x-")), None
    )
    if keyword is not None:
        return f"Cohere's strict tool schema does not support '{keyword}'."
    if _pattern_cohere_rejects(fields.get("pattern")):
        return "Cohere's strict tool schema does not support a pattern with ^, $, or a lookaround."
    if "object" in (as_object_list(fields.get("type")) or ()):
        return "Cohere's strict tool schema does not support a type list that holds 'object'."
    if fields.get("type") == "object" and not fields.get("required"):
        return "Cohere's strict tool schema needs at least one required field in every object."
    if fields.get("type") == "object" and "properties" not in fields:
        return "Cohere's strict tool schema needs 'properties' in every object."
    return None


def _ref_node_rejection(fields: Mapping[str, object]) -> str | None:
    ref: Final = fields.get("$ref")
    if not isinstance(ref, str) or _is_remote_ref(ref):
        return None
    return "Cohere's strict tool schema does not support a local '$ref' that LiteLLM cannot inline."


def _checked_schema_nodes(
    schema: object, subschemas: Callable[[Mapping[str, object]], Iterator[object]], depth: int = 0
) -> Iterator[tuple[Mapping[str, object], int]]:
    fields: Final = as_str_mapping(schema)
    if fields is None:
        return
    yield fields, depth
    deeper: Final = subschemas(fields) if depth <= _SCHEMA_DEPTH_CHECKED else ()
    for subschema in deeper:
        yield from _checked_schema_nodes(subschema, subschemas, depth + 1)


def _schema_rejection(
    schema: object,
    node_rejection: Callable[[Mapping[str, object]], str | None],
    subschemas: Callable[[Mapping[str, object]], Iterator[object]],
    rejection_past_checked_depth: str | None,
) -> str | None:
    reasons: Final = (
        rejection_past_checked_depth if depth > _SCHEMA_DEPTH_CHECKED else node_rejection(fields)
        for fields, depth in _checked_schema_nodes(schema, subschemas)
    )
    return next((reason for reason in reasons if reason is not None), None)


def _rejection(
    param: str, value: object, optional_params: Mapping[str, object], model_ids: tuple[str, ...]
) -> str | None:
    model: Final = model_ids[0]
    match param:
        case "tool_choice" if not (optional_params.get("tools") or optional_params.get("functions")):
            return None
        case "tool_choice" if not (isinstance(value, str) and value in _COHERE_TOOL_CHOICE_VALUES):
            return (
                "Cohere's tool_choice takes only 'auto', 'none', 'required', "
                f"or a function when it is the only tool, got {reprlib.repr(value)}."
            )
        case "tool_choice" if not _any_model_supports(litellm.utils.supports_tool_choice, model_ids):
            return f"Cohere model {model} does not support tool_choice."
        case "reasoning_effort":
            return f"Cohere does not support reasoning_effort={reprlib.repr(value)}."
        case "response_format" if (as_str_mapping(value) or _NOTHING).get("type") != "json_object":
            return "Cohere's response_format takes only 'text', 'json_object', or 'json_schema'."
        case "response_format" if _beside_tools_on_rejecting_model(optional_params, model_ids):
            return f"Cohere model {model} does not take response_format beside tools or documents."
        case "response_format" if (
            schema_rejection := _schema_rejection(
                (as_str_mapping(value) or _NOTHING).get("json_schema"),
                _response_format_schema_node_rejection,
                _subschemas,
                _RESPONSE_FORMAT_SCHEMA_TOO_DEEP,
            )
        ) is not None:
            return schema_rejection
        case _:
            return None


def _logged_value(param: str, optional_params: Mapping[str, object]) -> object:
    if param == "strict":
        return [_strict_flag(tool) for tool in as_object_list(optional_params.get("tools")) or ()]
    value: Final = optional_params[param]
    fields: Final = as_str_mapping(value)
    return fields.get("type") if param == "response_format" and fields is not None else value


def _translated_to_thinking(param: str, value: object) -> bool:
    return param == "reasoning_effort" and "reasoning_effort" not in _thinking_params(value, None)


def _allowed_openai_params(litellm_params: Mapping[str, object]) -> frozenset[str]:
    return frozenset(allowed_openai_param_names(litellm_params.get("allowed_openai_params")))


def _params_cohere_takes(
    model: str, optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
) -> dict[str, object]:
    model_ids: Final = _cohere_model_ids(model, litellm_params.get("base_model"))
    allowed: Final = _allowed_openai_params(litellm_params)
    strict_tools: Final = optional_params.get("strict_tools", _NOT_SET)
    caller_strict_tools: Final = strict_tools if isinstance(strict_tools, bool) else _NOT_SET
    tools: Final = as_object_list(optional_params.get("tools"))
    inlined_tools: Final = (
        [_with_definitions_inlined(tool) for tool in tools]
        if tools is not None and _sends_strict_tools(tools, caller_strict_tools)
        else None
    )
    schema_reasons: Final = tuple(_checked_tool_rejection(tool, caller_strict_tools) for tool in inlined_tools or ())
    schema_rejected: Final = any(reason is not None for reason in schema_reasons)
    reasons: Final = {
        param: _rejection(param, value, optional_params, model_ids)
        for param, value in optional_params.items()
        if param not in allowed
    }
    rejected: Final = {
        **{param: reason for param, reason in reasons.items() if reason is not None},
        **_strict_rejections(tools or (), schema_reasons, strict_tools, caller_strict_tools),
    }
    if rejected and not drops_unsupported_params(litellm_params.get("drop_params")):
        raise UnsupportedParamsError(
            message=(
                f"{' '.join(rejected.values())} "
                "To drop unsupported openai params from the call, set `litellm.drop_params = True`"
            ),
            status_code=400,
        )
    for param, reason in rejected.items():
        warn_dropped_reasoning(
            param, _logged_value(param, optional_params), model_ids[0], reason, drop_params_gated=True
        )
    dropped: Final = frozenset((*rejected, "strict_tools")) if strict_tools is None else frozenset(rejected)
    kept: Final = {
        param: value
        for param, value in optional_params.items()
        if param not in dropped and not _translated_to_thinking(param, value)
    }
    sends_inlined_tools: Final = inlined_tools is not None and not schema_rejected
    derives_strict_tools: Final = caller_strict_tools is _NOT_SET and not schema_rejected
    sent_tools: Final = inlined_tools if sends_inlined_tools else kept.get("tools")
    return {**kept, **_cohere_tool_params(sent_tools, derives_strict_tools)}


class CohereV2ChatConfig(OpenAIGPTConfig):
    """
    Configuration class for Cohere's API interface.

    Args:
        preamble (str, optional): When specified, the default Cohere preamble will be replaced with the provided one.
        chat_history (List[Dict[str, str]], optional): A list of previous messages between the user and the model.
        generation_id (str, optional): Unique identifier for the generated reply.
        response_id (str, optional): Unique identifier for the response.
        conversation_id (str, optional): An alternative to chat_history, creates or resumes a persisted conversation.
        prompt_truncation (str, optional): Dictates how the prompt will be constructed. Options: 'AUTO', 'AUTO_PRESERVE_ORDER', 'OFF'.
        connectors (List[Dict[str, str]], optional): List of connectors (e.g., web-search) to enrich the model's reply.
        search_queries_only (bool, optional): When true, the response will only contain a list of generated search queries.
        documents (List[Dict[str, str]], optional): A list of relevant documents that the model can cite.
        temperature (float, optional): A non-negative float that tunes the degree of randomness in generation.
        max_tokens (int, optional): The maximum number of tokens the model will generate as part of the response.
        k (int, optional): Ensures only the top k most likely tokens are considered for generation at each step.
        p (float, optional): Ensures that only the most likely tokens, with total probability mass of p, are considered for generation.
        frequency_penalty (float, optional): Used to reduce repetitiveness of generated tokens.
        presence_penalty (float, optional): Used to reduce repetitiveness of generated tokens.
        tools (List[Dict[str, str]], optional): A list of available tools (functions) that the model may suggest invoking.
        tool_results (List[Dict[str, Any]], optional): A list of results from invoking tools.
        seed (int, optional): A seed to assist reproducibility of the model's response.
    """

    preamble: str | None = None
    chat_history: list | None = None
    generation_id: str | None = None
    response_id: str | None = None
    conversation_id: str | None = None
    prompt_truncation: str | None = None
    connectors: list | None = None
    search_queries_only: bool | None = None
    documents: list | None = None
    temperature: int | None = None
    max_tokens: int | None = None
    k: int | None = None
    p: int | None = None
    frequency_penalty: int | None = None
    presence_penalty: int | None = None
    tools: list | None = None
    tool_results: list | None = None
    seed: int | None = None

    def __init__(
        self,
        preamble: str | None = None,
        chat_history: Sequence[object] | None = None,
        generation_id: str | None = None,
        response_id: str | None = None,
        conversation_id: str | None = None,
        prompt_truncation: str | None = None,
        connectors: Sequence[object] | None = None,
        search_queries_only: bool | None = None,
        documents: Sequence[object] | None = None,
        temperature: int | None = None,
        max_tokens: int | None = None,
        k: int | None = None,
        p: int | None = None,
        frequency_penalty: int | None = None,
        presence_penalty: int | None = None,
        tools: Sequence[object] | None = None,
        tool_results: Sequence[object] | None = None,
        seed: int | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = MappingProxyType(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        return cohere_validate_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            api_key=api_key,
        )

    def get_supported_openai_params(self, model: str) -> list[str]:
        model_ids: Final = _cohere_model_ids(model, None)
        json_mode: Final = (
            ["response_format"] if _any_model_supports(litellm.supports_response_schema, model_ids) else []
        )
        reasoning: Final = ["reasoning_effort"] if _any_model_supports(litellm.supports_reasoning, model_ids) else []
        return [
            "stream",
            "temperature",
            "max_tokens",
            "max_completion_tokens",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "n",
            "tools",
            "tool_choice",
            "seed",
            "extra_headers",
            *json_mode,
            *reasoning,
        ]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        for param, value in non_default_params.items():
            if param == "stream":
                optional_params["stream"] = value
            if param == "temperature":
                optional_params["temperature"] = value
            if param == "max_tokens" and "max_completion_tokens" not in non_default_params:
                optional_params["max_tokens"] = value
            if param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            if param == "n":
                optional_params["num_generations"] = value
            if param == "top_p":
                optional_params["p"] = value
            if param == "frequency_penalty":
                optional_params["frequency_penalty"] = value
            if param == "presence_penalty":
                optional_params["presence_penalty"] = value
            if param == "stop":
                optional_params["stop_sequences"] = [value] if isinstance(value, str) else value
            if param == "tools":
                optional_params["tools"] = value
            if param == "seed":
                optional_params["seed"] = value
        return {**optional_params, **_cohere_v2_native_params(non_default_params)}

    def with_extra_body_strict_tools(
        self,
        optional_params: dict[str, object],  # mutable-ok: returned as is so logging keeps the handler's pops
    ) -> dict[str, object]:  # mutable-ok: http handler pops extra_body off the returned dict
        extra_body: Final = as_str_mapping(optional_params.get("extra_body"))
        if extra_body is None or "strict_tools" not in extra_body:
            return optional_params
        return {
            **optional_params,
            "strict_tools": extra_body["strict_tools"],
            "extra_body": {key: value for key, value in extra_body.items() if key != "strict_tools"},
        }

    def _forwards_litellm_reply_fields(self, custom_llm_provider: str | None, api_base: str | None) -> bool:
        """Cohere's history transform keeps only the fields Cohere takes, and reads thinking_blocks to resend reasoning."""
        return True

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict:
        """
        Cohere v2 chat api is in openai format, so we can use the openai transform request function to transform the request.
        """
        data: Final = _REQUEST_BODY.validate_python(
            super().transform_request(
                model,
                messages,
                _params_cohere_takes(model, optional_params, litellm_params),
                litellm_params,
                headers,
            )
        )
        history: Final = _HISTORY.validate_python(data["messages"])
        base_model: Final = litellm_params.get("base_model")
        resends_thinking: Final = any(map(_carries_reasoning, history)) and _known_to_reason(
            model, base_model if isinstance(base_model, str) else None
        )
        cohere_history: Final = [_cohere_history_message(message, resends_thinking) for message in history]
        return {**data, "messages": _with_each_tool_call_once(cohere_history)}

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: LiteLLMLoggingObj,
        request_data: Mapping[str, object],
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        try:
            raw_response_json: Final[CohereV2ChatResponse] = raw_response.json()
        except Exception:
            raise CohereError(message=raw_response.text, status_code=raw_response.status_code)

        try:
            cohere_v2_chat_response: Final = CohereV2ChatResponse(**raw_response_json)
        except Exception:
            raise CohereError(message=raw_response.text, status_code=422)

        cohere_content: Final = cohere_v2_chat_response["message"].get("content", None)
        if cohere_content is not None:
            model_response.choices[0].message.content = "".join(
                [content.get("text", "") for content in cohere_content if content is not None]
            )
        reasoning_content: Final = "".join(_response_part_text(content, "thinking") for content in cohere_content or ())

        ## ADD CITATIONS AS ANNOTATIONS
        annotations: list[ChatCompletionAnnotation] | None = None
        citations = None

        if "message" in cohere_v2_chat_response and "citations" in cohere_v2_chat_response["message"]:
            citations = cohere_v2_chat_response["message"]["citations"]

        if citations:
            annotations = self._translate_citations_to_openai_annotations(citations)

        ## Tool calling response
        cohere_tools_response: Final = cohere_v2_chat_response["message"].get("tool_calls", [])
        if cohere_tools_response is not None and cohere_tools_response != []:
            # convert cohere_tools_response to OpenAI response format
            tool_calls: Final[list[ChatCompletionToolCallChunk]] = []
            for index, tool in enumerate(cohere_tools_response):
                tool_call: ChatCompletionToolCallChunk = {
                    **tool,
                    "index": index,
                }
                tool_calls.append(tool_call)
            _message: Final = litellm.Message(
                tool_calls=tool_calls,
                content=None,
                annotations=annotations,
                reasoning_content=reasoning_content or None,
            )
            model_response.choices[0].message = _message
        else:
            current_message: Final = model_response.choices[0].message
            if annotations:
                current_message.annotations = annotations
            if reasoning_content:
                current_message.reasoning_content = reasoning_content

        model_response.choices[0].finish_reason = map_finish_reason(  # rebind-ok: ModelResponse is filled in place
            cohere_v2_chat_response.get("finish_reason", "COMPLETE")
        )
        model_response.created = int(time.time())
        model_response.model = model
        usage: Final = cohere_v2_usage(CohereV2Usage.model_validate(cohere_v2_chat_response["usage"])) or Usage(
            prompt_tokens=0, completion_tokens=0, total_tokens=0
        )
        setattr(model_response, "usage", usage)
        return model_response

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ):
        return CohereV2ModelResponseIterator(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        """
        Get the complete URL for Cohere v2 chat completion.
        The api_base should already include the full path.
        """
        if api_base is None:
            raise ValueError("api_base is required")
        return api_base

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return CohereError(status_code=status_code, message=error_message)

    def _translate_citations_to_openai_annotations(self, citations: list[dict]) -> list[ChatCompletionAnnotation]:
        """
        Transform Cohere citations to OpenAI annotations format.

        Creates separate annotations for each source in a citation, allowing multiple
        annotations with the same start/end index if they reference different sources.

        Args:
            citations: List of Cohere citation objects with format:
                {
                    "start": int,
                    "end": int,
                    "text": str,
                    "sources": [
                        {
                            "type": "document",
                            "document": {
                                "title": str,
                                "snippet": str,
                                ...
                            },
                            "id": str
                        }
                    ]
                }

        Returns:
            List of OpenAI ChatCompletionAnnotation objects (one per source)
        """
        annotations: Final[list[ChatCompletionAnnotation]] = []

        for citation in citations:
            start_index = citation.get("start", 0)
            end_index = citation.get("end", 0)

            # Extract source information - loop through all sources
            sources = citation.get("sources", [])
            if not sources:
                continue

            # Create an annotation for each source
            for source in sources:
                if source.get("type") == "document" and "document" in source:
                    document = source["document"]
                    title = document.get("title", "")
                    url = source.get("url") or f"source:{source.get('id', 'unknown')}"

                    url_citation: ChatCompletionAnnotationURLCitation = {
                        "start_index": start_index,
                        "end_index": end_index,
                        "title": title,
                        "url": url,
                    }

                    annotation: ChatCompletionAnnotation = {
                        "type": "url_citation",
                        "url_citation": url_citation,
                    }

                    annotations.append(annotation)

        return annotations

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            model=target.model.replace("v2/", ""),
            api_key=target.api_key
            or litellm.cohere_key
            or get_secret_str("COHERE_API_KEY")
            or get_secret_str("CO_API_KEY")
            or litellm.api_key,
            api_base=target.api_base
            or litellm.api_base
            or get_secret_str("COHERE_API_BASE")
            or "https://api.cohere.com/v2/chat",
            headers={**(target.headers or litellm.headers or {}), **(target.extra_headers or {})},
            optional_params=self.with_extra_body_strict_tools(target.optional_params),
        )
