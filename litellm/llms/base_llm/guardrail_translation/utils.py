from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from itertools import chain
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    NamedTuple,
    TypeAlias,
    TypeVar,
    cast,  # noqa: TID251  # a rebuilt chat row has no typed constructor across roles
)

from openai.types.responses import ResponseFunctionWebSearch
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.llms.custom_httpx.sse_lines import split_sse_lines
from litellm.types.llms.anthropic import ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicUsage
from litellm.types.llms.gemini import GEMINI_SEARCH_TOOL_ID_PREFIX
from litellm.types.llms.openai import AllMessageValues, ResponseAPIUsage
from litellm.types.responses.main import hosted_web_tool_call, web_search_call_tool_id, with_hosted_web_tool_arguments
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging

_DECODED_JSON: Final = TypeAdapter(object)
_SCANNED_HOSTED_SEARCH_TOOL_ID_PREFIXES: Final = (ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX, GEMINI_SEARCH_TOOL_ID_PREFIX)


class GuardrailPayloadResult(NamedTuple):
    returned: GenericGuardrailAPIInputs
    changes: GenericGuardrailAPIInputs


def _strict_payload_children(before: object, after: object) -> Iterable[tuple[object, object]] | None:
    if (before_fields := _mapping_or_none(before)) is not None and (
        after_fields := _mapping_or_none(after)
    ) is not None:
        before_by_key: Final = {(type(key), key): value for key, value in before_fields.items()}
        after_by_key: Final = {(type(key), key): value for key, value in after_fields.items()}
        if before_by_key.keys() != after_by_key.keys():
            return None
        return ((value, after_by_key[key]) for key, value in before_by_key.items())
    if type(before) is not type(after):
        return None
    if isinstance(before, BaseModel) and isinstance(after, BaseModel):
        return ((vars(before), vars(after)), (before.model_extra, after.model_extra))
    if (before_items := _list_or_tuple_or_none(before)) is not None and (
        after_items := _list_or_tuple_or_none(after)
    ) is not None:
        return zip(before_items, after_items, strict=True) if len(before_items) == len(after_items) else None
    return () if before == after else None


def _equal_beyond_patch_depth(original: object, rewritten: object) -> bool:
    pending: Final[deque[tuple[object, object]]] = deque(  # mutable-ok: local stack avoids unbounded recursion
        ((original, rewritten),)
    )
    seen: Final[set[tuple[int, int]]] = set()  # mutable-ok: local memo terminates comparisons of cyclic values

    def visit(before: object, after: object) -> bool:
        pair: Final = (id(before), id(after))
        if before is after or pair in seen:
            return True
        seen.add(pair)
        children: Final = _strict_payload_children(before, after)
        if children is None:
            return False
        pending.extend(children)
        return True

    while pending:
        if not visit(*pending.pop()):
            return False
    return True


def _reuse_unchanged_payload(original: object, rewritten: object, depth: int = DEFAULT_MAX_RECURSE_DEPTH) -> object:
    if original is rewritten:
        return original
    if depth <= 0:
        return original if _equal_beyond_patch_depth(original, rewritten) else rewritten
    if isinstance(original, BaseModel) and isinstance(rewritten, BaseModel):
        original_model_fields: Final = vars(original)
        original_extra: Final = original.model_extra
        return (
            original
            if type(original) is type(rewritten)
            and _reuse_unchanged_payload(original_model_fields, vars(rewritten), depth - 1) is original_model_fields
            and _reuse_unchanged_payload(original_extra, rewritten.model_extra, depth - 1) is original_extra
            else rewritten
        )
    if (original_fields := _mapping_or_none(original)) is not None and (
        rewritten_fields := _mapping_or_none(rewritten)
    ) is not None:
        original_keys: Final = {(type(key), key): key for key in original_fields}
        fields: Final = {
            key: _reuse_unchanged_payload(original_fields[original_keys[type(key), key]], value, depth - 1)
            if (type(key), key) in original_keys
            else value
            for key, value in rewritten_fields.items()
        }
        if len(original_fields) == len(fields) and all(
            (type(key), key) in original_keys and value is original_fields[original_keys[type(key), key]]
            for key, value in fields.items()
        ):
            return original
        return fields
    original_items: Final = _list_or_tuple_or_none(original)
    rewritten_items: Final = _list_or_tuple_or_none(rewritten)
    if type(original) is not type(rewritten):
        return rewritten
    if original_items is not None and rewritten_items is not None:
        if len(original_items) != len(rewritten_items):
            return rewritten
        items: Final = tuple(
            _reuse_unchanged_payload(before, after, depth - 1)
            for before, after in zip(original_items, rewritten_items, strict=True)
        )
        if all(before is after for before, after in zip(original_items, items, strict=True)):
            return original
        return items if isinstance(rewritten, tuple) else list(items)
    return original if original == rewritten else rewritten


def guardrail_payloads_equal(original: object, rewritten: object) -> bool:
    return _reuse_unchanged_payload(original, rewritten) is original


async def apply_guardrail_payload_patch(
    guardrail: CustomGuardrail,
    *,
    inputs: GenericGuardrailAPIInputs,
    request_data: dict[str, object],  # mutable-ok: the guardrail records its audit metadata here
    input_type: Literal["request", "response"],
    logging_obj: Logging | None,
) -> GuardrailPayloadResult:
    result: Final = await guardrail.apply_guardrail(
        inputs=deepcopy(inputs),
        request_data=request_data,
        input_type=input_type,
        logging_obj=logging_obj,
    )
    changes: Final = cast(  # cast-ok: a subset of an optional-key TypedDict keeps its field types
        GenericGuardrailAPIInputs,
        {
            key: patched
            for key, value in result.items()
            if (patched := _reuse_unchanged_payload(before := inputs.get(key), value)) is not before
            or key not in inputs
        },
    )
    return GuardrailPayloadResult(result, changes)


def _dict_or_none(value: object) -> Mapping[object, object] | None:
    return value if isinstance(value, dict) else None


def _list_or_none(value: object) -> Sequence[object] | None:
    return value if isinstance(value, list) else None


def _list_or_tuple_or_none(value: object) -> Sequence[object] | None:
    if isinstance(value, tuple):
        return cast("tuple[object, ...]", value)  # cast-ok: opaque tuple items
    return _list_or_none(value)


def _mapping_or_none(value: object) -> Mapping[object, object] | None:
    return value if isinstance(value, Mapping) else None


def _anthropic_stream_chunk_events(item: object) -> list[dict]:
    if isinstance(item, dict):
        return [item]
    if isinstance(item, bytes):
        chunk = item.decode("utf-8", errors="replace")
    elif isinstance(item, str):
        chunk = item
    else:
        return []

    events: Final[list[dict]] = []
    for block in chunk.split("\n\n"):
        for line in split_sse_lines(block):
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            payload = stripped[len("data:") :].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                parsed = _DECODED_JSON.validate_python(json.loads(payload))
            except (ValueError, RecursionError):
                continue
            if isinstance(parsed, dict):
                events.append(parsed)
    return events


def _usage_from_anthropic_stream_chunks(original_response: Sequence[object]) -> AnthropicUsage | None:
    input_tokens = 0
    output_tokens = 0
    found_usage = False

    for item in original_response:
        for event in _anthropic_stream_chunk_events(item):
            event_type = event.get("type")
            if event_type == "message_start":
                message = event.get("message") or {}
                usage_obj = message.get("usage") or {}
            elif event_type == "message_delta":
                usage_obj = event.get("usage") or {}
            else:
                usage_obj = {}
            if not isinstance(usage_obj, dict):
                continue
            if usage_obj.get("input_tokens") is not None:
                input_tokens = int(usage_obj.get("input_tokens") or 0)
                found_usage = True
            if usage_obj.get("output_tokens") is not None:
                output_tokens = int(usage_obj.get("output_tokens") or 0)
                found_usage = True

    if not found_usage:
        return None
    return AnthropicUsage(input_tokens=input_tokens, output_tokens=output_tokens)


def _blocked_usage_obj(original_response: object) -> object:
    fields: Final = _dict_or_none(original_response)
    if fields is not None:
        return fields.get("usage")
    if original_response is not None and not isinstance(original_response, list):
        return getattr(original_response, "usage", None)
    return None


def _usage_tokens(usage_obj: object, key: str, fallback_key: str) -> int:
    if isinstance(usage_obj, dict):
        return int(usage_obj.get(key, usage_obj.get(fallback_key, 0)) or 0)
    return int(getattr(usage_obj, key, getattr(usage_obj, fallback_key, 0)) or 0)


def blocked_response_usage(original_response: object) -> AnthropicUsage:
    """
    Token usage for a synthetic guardrail-blocked response.

    A post-call block replaces the LLM's response with the violation message,
    but the upstream call already consumed tokens -- report that real usage
    (carried on ``ModifyResponseException.original_response``) rather than
    discarding it. Pre-call blocks never invoked the LLM (no original_response),
    so usage is zero.
    """
    chunks: Final = _list_or_none(original_response)
    if chunks is not None:
        stream_usage: Final = _usage_from_anthropic_stream_chunks(chunks)
        if stream_usage is not None:
            return stream_usage

    usage_obj: Final = _blocked_usage_obj(original_response)
    return AnthropicUsage(
        input_tokens=_usage_tokens(usage_obj, "input_tokens", "prompt_tokens"),
        output_tokens=_usage_tokens(usage_obj, "output_tokens", "completion_tokens"),
    )


def blocked_responses_api_usage(original_response: object) -> ResponseAPIUsage:
    """
    Token usage for a synthetic guardrail-blocked /v1/responses reply.

    Same contract as ``blocked_response_usage`` in Responses API shape: a
    native ``ResponsesAPIResponse`` usage passes through unchanged, a bridged
    chat ``ModelResponse`` usage maps prompt/completion tokens to input/output
    tokens, and a pre-call block (no original_response) reports zeros.
    """
    usage_obj: Final = _blocked_usage_obj(original_response)
    if isinstance(usage_obj, ResponseAPIUsage):
        return usage_obj

    input_tokens: Final = _usage_tokens(usage_obj, "input_tokens", "prompt_tokens")
    output_tokens: Final = _usage_tokens(usage_obj, "output_tokens", "completion_tokens")
    total_tokens: Final = _usage_tokens(usage_obj, "total_tokens", "total_tokens")
    return ResponseAPIUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens or input_tokens + output_tokens,
    )


def stream_item_field(item: object, field: str) -> object | None:
    fields: Final = _dict_or_none(item)
    if fields is not None:
        return fields.get(field)
    return getattr(item, field, None)


MessageTextSlot: TypeAlias = tuple[int, int | None] | tuple[int, int, Literal["style"]]


def _content_items(message: object) -> Sequence[object]:
    return _list_or_none(stream_item_field(message, "content")) or ()


def _speech_metadata(content_item: object) -> Mapping[object, object] | None:
    fields: Final = _dict_or_none(content_item)
    return _dict_or_none(fields.get("speech_metadata")) if fields is not None else None


def speech_style(content_item: object) -> str | None:
    style: Final = (_speech_metadata(content_item) or {}).get("style")
    return style if isinstance(style, str) and style else None


def message_speech_styles(message: object) -> tuple[tuple[int, str], ...]:
    styles: Final = ((content_idx, speech_style(item)) for content_idx, item in enumerate(_content_items(message)))
    return tuple((content_idx, style) for content_idx, style in styles if style is not None)


def _restyled_metadata(content_item: object, style: str) -> Mapping[object, object]:
    return {**(_speech_metadata(content_item) or {}), "style": style}


def with_speech_style(message: object, content_idx: int, style: str) -> Mapping[object, object]:
    return _restyled_metadata(_content_items(message)[content_idx], style)


def part_with_speech_style(part: Mapping[str, object], style: str) -> Mapping[str, object]:
    return {**part, "speech_metadata": _restyled_metadata(part, style)}


def _part_without_speech_metadata(part: object) -> object:
    fields: Final = _dict_or_none(part)
    return part if fields is None else {key: value for key, value in fields.items() if key != "speech_metadata"}


def message_without_speech_metadata(message: AllMessageValues) -> AllMessageValues:
    parts: Final = _list_or_none(_row_field(message, "content"))
    if parts is None:
        return message
    unstyled: Final = {**message, "content": [_part_without_speech_metadata(part) for part in parts]}
    return cast("AllMessageValues", unstyled)  # cast-ok: the same row without speech_metadata on its parts


def message_with_speech_styles_as_texts(message: AllMessageValues) -> AllMessageValues:
    """Put each speech style in a text part ahead of the message's other parts, the order the chat
    translation handler lists them in ``texts``, for guardrails that read only text parts."""
    styles: Final = message_speech_styles(message)
    if not styles:
        return message
    style_parts: Final = [{"type": "text", "text": style} for _, style in styles]
    unstyled: Final = message_without_speech_metadata(message)
    styled: Final = {**unstyled, "content": [*style_parts, *_content_items(unstyled)]}
    return cast("AllMessageValues", styled)  # cast-ok: the same row with its speech styles as text parts


def web_search_call(item: object) -> ResponseFunctionWebSearch | None:
    if isinstance(item, ResponseFunctionWebSearch):
        return item
    if stream_item_field(item, "type") != "web_search_call":
        return None
    try:
        return ResponseFunctionWebSearch.model_validate(item.model_dump() if isinstance(item, BaseModel) else item)
    except ValidationError:
        return None


def scanned_hosted_web_tool_call(item: object) -> tuple[str, str, str] | None:
    search: Final = web_search_call(item)
    tool_id: Final = None if search is None else web_search_call_tool_id(search.id)
    if search is None or tool_id is None or not tool_id.startswith(_SCANNED_HOSTED_SEARCH_TOOL_ID_PREFIXES):
        return None
    hosted_call: Final = hosted_web_tool_call(search.action)
    return None if hosted_call is None else (tool_id, *hosted_call)


def hosted_web_tool_arguments(item: object) -> str | None:
    hosted_call: Final = scanned_hosted_web_tool_call(item)
    return None if hosted_call is None else hosted_call[2]


def with_web_search_call_arguments(item: object, arguments: str) -> object:
    search: Final = web_search_call(item)
    if search is None:
        return item
    action: Final = with_hosted_web_tool_arguments(search.action, arguments)
    if isinstance(item, ResponseFunctionWebSearch):
        return item.model_copy(update={"action": action})
    if isinstance(item, BaseModel):
        return item.model_copy(update={"action": action.model_dump()})
    fields: Final = cast("Mapping[str, object]", item)  # cast-ok: a validated web_search_call dict is str-keyed JSON
    return {**fields, "action": action.model_dump()}


def choice_payload(choice: object) -> object | None:
    delta: Final = stream_item_field(choice, "delta")
    return delta if delta is not None else stream_item_field(choice, "message")


def choice_refusal(choice: object) -> str | None:
    refusal: Final = stream_item_field(choice_payload(choice), "refusal")
    return refusal if isinstance(refusal, str) and refusal else None


def stream_item_fingerprint(item: object) -> str:
    plain: Final = item.model_dump() if isinstance(item, BaseModel) else item
    return json.dumps(plain, sort_keys=True, default=str)


def stream_item_items(item: object, field: str) -> tuple[object, ...]:
    value: Final = stream_item_field(item, field)
    return tuple(value) if isinstance(value, (list, tuple)) else ()


def blocked_chat_stream_usage(original_response: object) -> tuple[int, int]:
    """
    ``(prompt_tokens, completion_tokens)`` for a synthetic guardrail-blocked
    chat completions stream.

    A mid-stream block carries the chunks received so far as a list; real usage
    rides on the final chunk when the upstream sent one
    (``stream_options.include_usage``). Non-list originals defer to
    ``blocked_response_usage``.
    """
    chunks: Final = _list_or_none(original_response)
    if chunks is None:
        usage: Final = blocked_response_usage(original_response)
        return usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    usage_obj: Final = next(
        (chunk_usage for item in reversed(chunks) if (chunk_usage := stream_item_field(item, "usage")) is not None),
        None,
    )
    return (
        _usage_tokens(usage_obj, "prompt_tokens", "input_tokens"),
        _usage_tokens(usage_obj, "completion_tokens", "output_tokens"),
    )


def blocked_responses_stream_usage(original_response: object) -> ResponseAPIUsage:
    """
    ``ResponseAPIUsage`` for a synthetic guardrail-blocked /v1/responses stream.

    A mid-stream block carries the events received so far as a list; real usage
    rides on the ``response.completed`` or ``response.incomplete`` event's
    response when the upstream sent one. Non-list originals defer to
    ``blocked_responses_api_usage``.
    """
    events: Final = _list_or_none(original_response)
    if events is None:
        return blocked_responses_api_usage(original_response)
    completed: Final = next(
        (
            response
            for item in reversed(events)
            if stream_item_field(item, "type") in ("response.completed", "response.incomplete")
            and (response := stream_item_field(item, "response")) is not None
        ),
        None,
    )
    return blocked_responses_api_usage(completed)


def effective_skip_system_message_for_guardrail(guardrail_to_apply: object) -> bool:
    per: Final[object] = getattr(guardrail_to_apply, "skip_system_message_in_guardrail", None)
    if per is not None:
        return bool(per)
    import litellm

    return bool(getattr(litellm, "skip_system_message_in_guardrail", False))


def effective_skip_tool_message_for_guardrail(guardrail_to_apply: object) -> bool:
    per: Final[object] = getattr(guardrail_to_apply, "skip_tool_message_in_guardrail", None)
    if per is not None:
        return bool(per)
    import litellm

    return bool(getattr(litellm, "skip_tool_message_in_guardrail", False))


def _row_field(row: Mapping[str, object], key: str) -> object:
    return row.get(key)


def _message_role(message: AllMessageValues) -> str:
    return str(_row_field(message or {}, "role") or "").lower()


def openai_messages_without_system(
    messages: Sequence[AllMessageValues],
) -> tuple[AllMessageValues, ...]:
    return tuple(m for m in messages if _message_role(m) != "system")


def openai_messages_without_tool(
    messages: Sequence[AllMessageValues],
) -> tuple[AllMessageValues, ...]:
    return tuple(m for m in messages if _message_role(m) != "tool")


def filter_messages_by_skip_flags(
    guardrail_to_apply: object, messages: Sequence[AllMessageValues]
) -> tuple[tuple[AllMessageValues, ...], bool]:
    system_filtered = (
        openai_messages_without_system(messages)
        if effective_skip_system_message_for_guardrail(guardrail_to_apply)
        else tuple(messages)
    )
    fully_filtered = (
        openai_messages_without_tool(system_filtered)
        if effective_skip_tool_message_for_guardrail(guardrail_to_apply)
        else system_filtered
    )
    return fully_filtered, len(fully_filtered) != len(messages)


def effective_scan_only_tool_results_for_guardrail(guardrail_to_apply: object) -> bool:
    return getattr(guardrail_to_apply, "scan_only_tool_results", None) is True


def effective_scan_tool_calls_as_text_for_guardrail(guardrail_to_apply: object) -> bool:
    return getattr(guardrail_to_apply, "scan_tool_calls_as_text", None) is True


def tool_calls_in_guardrail_scope(guardrail_to_apply: object) -> bool:
    return not effective_scan_only_tool_results_for_guardrail(
        guardrail_to_apply
    ) or effective_scan_tool_calls_as_text_for_guardrail(guardrail_to_apply)


def role_out_of_guardrail_scope(
    role: str,
    *,
    skip_system_message: bool,
    skip_tool_message: bool,
    scan_only_tool_results: bool = False,
) -> bool:
    if skip_system_message and role == "system":
        return True
    if skip_tool_message and role == "tool":
        return True
    return scan_only_tool_results and role not in ("tool", "function")


def scoped_structured_message_indices(
    messages: Sequence[AllMessageValues],
    *,
    scan_only_tool_results: bool,
    skip_system: bool,
    skip_tool: bool,
) -> tuple[int, ...]:
    return tuple(
        index
        for index, message in enumerate(messages)
        if not role_out_of_guardrail_scope(
            _message_role(message),
            skip_system_message=skip_system,
            skip_tool_message=skip_tool,
            scan_only_tool_results=scan_only_tool_results,
        )
    )


ToolT = TypeVar("ToolT")


def openai_tool_name(tool: object) -> str | None:
    fields: Final = _dict_or_none(tool)
    if fields is None:
        return None
    function: Final = _dict_or_none(fields.get("function"))
    if function is not None:
        function_name: Final = function.get("name")
        return function_name if isinstance(function_name, str) else None
    flat_name: Final = fields.get("name")
    return flat_name if isinstance(flat_name, str) else None


_FIELDS: Final = TypeAdapter(Mapping[object, object], config=ConfigDict(strict=True))
_ITEMS: Final = TypeAdapter(Sequence[object], config=ConfigDict(strict=True))


def list_field(data: object, key: str) -> Sequence[object]:
    try:
        return _ITEMS.validate_python(_FIELDS.validate_python(data).get(key))
    except ValidationError:
        return ()


def anthropic_tool_names(tool: object) -> tuple[str, ...]:
    """Every name a /v1/messages tool dict can act under: the flat Anthropic ``name`` plus
    ``function.name`` for OpenAI-format tools the bridge forwards verbatim. Allowlist checks
    must see both, or a decoy flat name could smuggle a disallowed ``function.name`` through."""
    fields: Final = _dict_or_none(tool)
    if fields is None:
        return ()
    function: Final = _dict_or_none(fields.get("function")) if fields.get("type") == "function" else None
    function_name: Final = function.get("name") if function is not None else None
    return tuple(name for name in (fields.get("name"), function_name) if isinstance(name, str) and name)


def _inline_tool_definition(block: object) -> object | None:
    fields: Final = _dict_or_none(block)
    if fields is None or fields.get("type") != "tool_addition":
        return None
    tool: Final = _dict_or_none(fields.get("tool"))
    if tool is None or tool.get("type") != "tool_definition":
        return None
    return tool.get("definition")


def anthropic_inline_tool_definitions(data: object) -> tuple[object, ...]:
    """Tools defined by value in ``tool_addition`` blocks, callable like ``tools[]`` entries."""
    blocks: Final = chain.from_iterable(list_field(message, "content") for message in list_field(data, "messages"))
    return tuple(definition for definition in map(_inline_tool_definition, blocks) if definition is not None)


def anthropic_mcp_server_name(server: object) -> str | None:
    fields: Final = _dict_or_none(server)
    name: Final = fields.get("name") if fields is not None else None
    return name if isinstance(name, str) and name else None


def anthropic_tool_name(tool: object) -> str | None:
    names: Final = anthropic_tool_names(tool)
    return names[0] if names else None


def merge_returned_tools_into_request_tools(
    request_tools: Sequence[ToolT] | None,
    returned_tools: Sequence[ToolT],
    tool_name: Callable[[ToolT], str | None],
) -> list[ToolT]:
    """Union of the request's tools and guardrail-returned tools, keyed by name.

    Under ``scan_only_tool_results`` the guardrail never saw the request's
    tools, so a returned list can neither replace them (it would drop every
    user-defined function) nor be discarded (it may carry a tool the guardrail
    synthesized and told the model to call, like Compresr's retrieve tool).
    Keep every request tool and append only returned tools whose names aren't
    already taken by a request tool or an earlier returned tool.
    """
    originals: Final = tuple(request_tools or ())
    taken_names: Final = frozenset(name for tool in originals if (name := tool_name(tool)) is not None)
    additions: Final = tuple(
        tool
        for index, tool in enumerate(returned_tools)
        if (name := tool_name(tool)) not in taken_names
        and (name is None or all(tool_name(earlier) != name for earlier in returned_tools[:index]))
    )
    return [*originals, *additions]


def merge_guardrailed_scoped_messages(
    full_messages: Sequence[AllMessageValues],
    scoped_indices: Sequence[int],
    guardrailed_scoped: Sequence[AllMessageValues],
) -> list[AllMessageValues]:
    """Substitute guardrail-returned messages back into the full conversation.

    Guardrails only ever see the scoped subset of messages, so a replacement
    list they hand back describes that subset, not the whole request. Writing
    it over ``data["messages"]`` wholesale would silently drop every
    out-of-scope message (system prompt, prior turns). Instead, swap each
    returned message into the position its scoped original came from; extra
    returned messages land after the last scoped position, and scoped
    originals without a counterpart are treated as removed by the guardrail.
    When nothing was filtered out this degenerates to the returned list
    itself, preserving wholesale-replacement behavior for unscoped guardrails.
    """
    replacements: Final = dict(zip(scoped_indices, guardrailed_scoped))
    removed: Final = frozenset(scoped_indices[len(guardrailed_scoped) :])
    appended: Final = tuple(guardrailed_scoped[len(scoped_indices) :])
    last_scoped_index: Final = scoped_indices[-1] if scoped_indices else None

    def _merged() -> Iterator[AllMessageValues]:
        for index, message in enumerate(full_messages):
            if index in removed:
                continue
            yield replacements.get(index, message)
            if index == last_scoped_index:
                yield from appended

    return list(_merged())


def _content_part_text(part: object) -> str | None:
    fields: Final = _mapping_or_none(part)
    if fields is None:
        return None
    text: Final = fields.get("text")
    return text if isinstance(text, str) else None


def message_slot_texts(message: Mapping[str, object]) -> tuple[str, ...]:
    content: Final = message.get("content")
    if isinstance(content, str):
        return (content,)
    parts: Final = _list_or_none(content)
    if parts is None:
        return ()
    styles: Final = tuple(style for _, style in message_speech_styles(message))
    return (*styles, *(text for part in parts if (text := _content_part_text(part)) is not None))


def message_text_slot_count(message: AllMessageValues) -> int:
    return len(message_slot_texts(message))


def _part_with_text(part: object, text: str) -> object:
    fields: Final = _mapping_or_none(part)
    if fields is None:
        return part
    return {**fields, "text": text}


def _part_with_slot_texts(part: object, style: str | None, remaining_texts: Iterator[str]) -> object:
    fields: Final = _mapping_or_none(part)
    styled: Final = (
        part if style is None or fields is None else {**fields, "speech_metadata": _restyled_metadata(part, style)}
    )
    return _part_with_text(styled, next(remaining_texts)) if _content_part_text(part) is not None else styled


def _content_with_slot_texts(message: object, content: Sequence[object], texts: Sequence[str]) -> Sequence[object]:
    styled_indices: Final = tuple(content_idx for content_idx, _ in message_speech_styles(message))
    styles: Final = MappingProxyType(dict(zip(styled_indices, texts)))
    remaining_texts: Final = iter(texts[len(styled_indices) :])
    return [
        _part_with_slot_texts(part, styles.get(content_idx), remaining_texts)
        for content_idx, part in enumerate(content)
    ]


def message_with_slot_texts(message: AllMessageValues, texts: Sequence[str]) -> AllMessageValues | None:
    """Swap one rewritten text into each text slot of a chat row, in order.

    A slot is a string ``content``, a list part's speech style, or one list part carrying a
    string ``text``, styles first; images and other parts ride along untouched. Returns None unless the counts
    line up exactly, so a rewrite never lands on the wrong slot.
    """
    if message_text_slot_count(message) != len(texts):
        return None
    content: Final = _row_field(message, "content")
    parts: Final = _list_or_none(content)
    if not isinstance(content, str) and parts is None:
        return message
    rewritten_content: Final = texts[0] if parts is None else _content_with_slot_texts(message, parts, texts)
    rewritten: Final = {**message, "content": rewritten_content}
    return cast("AllMessageValues", rewritten)  # cast-ok: the same row with only its text slots swapped


class UnappliableRequestRewrite(Exception):
    def __init__(self, guardrail_name: str) -> None:
        super().__init__(
            f"Guardrail '{guardrail_name}' rewrote the request in a way this endpoint cannot apply, "
            "so the request was rejected rather than sent unrewritten"
        )
        self.guardrail_name: Final = guardrail_name


def unappliable_request_rewrite(guardrail_name: str | None) -> UnappliableRequestRewrite:
    return UnappliableRequestRewrite(guardrail_name or "unknown")
