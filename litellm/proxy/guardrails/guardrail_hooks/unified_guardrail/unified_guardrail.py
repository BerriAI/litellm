"""
Unified Guardrail, leveraging LiteLLM's /applyGuardrail endpoint

1. Implements a way to call /applyGuardrail endpoint for `/chat/completions` + `/v1/messages` requests on async_pre_call_hook
2. Implements a way to call /applyGuardrail endpoint for `/chat/completions` + `/v1/messages` requests on async_post_call_success_hook
3. Implements a way to call /applyGuardrail endpoint for `/chat/completions` + `/v1/messages` requests on async_post_call_streaming_iterator_hook
"""

import asyncio
import contextlib
import copy
import functools
import itertools
import json
import re
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias, cast, runtime_checkable

import anyio
from fastapi import HTTPException
from pydantic import TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.cost.shared.response_usage import infer_call_type
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    clear_masked_entity_counts,
    guardrail_log_entries,
    guardrail_log_entries_since,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.api_route_to_call_types import get_call_types_for_route
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    get_or_create_metadata_bucket,
    loads_json_object,
)
from litellm.litellm_core_utils.guardrail_token_map import hides_tool_calls, token_maps_of
from litellm.litellm_core_utils.hidden_params import get_hidden_params, set_hidden_params
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.safe_json_dumps import jsonable_or_str
from litellm.litellm_core_utils.streaming_chunk_builder_utils import streamed_prompt_fields
from litellm.llms import get_guardrail_translation_mapping, load_guardrail_translation_mappings
from litellm.llms.anthropic.common_utils import anthropic_server_call_fields, validated_object_mapping
from litellm.llms.base_llm.guardrail_translation.utils import (
    choice_refusal,
    chunk_notes,
    content_is_commentary,
    drop_commentary_annotations,
    message_commentary,
    stream_item_field,
    write_message_commentary,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.reply_restorer import ReplyRestorer
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.tool_descriptions import scanned_request_tools
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import (
    MCP_GUARDRAIL_CALL_TYPES,
    CallTypes,
    CallTypesLiteral,
    ChatCompletionDeltaToolCall,
    Delta,
    ModelResponseStream,
    StandardLoggingGuardrailInformation,
    StreamingChoices,
)

if TYPE_CHECKING:
    # Imported lazily at runtime (inside the streaming hook) to avoid a
    # module-level cyclic import with litellm.integrations.custom_guardrail.
    from litellm.integrations.custom_guardrail import ModifyResponseException
    from litellm.llms.base_llm.guardrail_translation.base_translation import (
        BaseTranslation,
        StreamingScanKey,
    )

# Call types that stream JSON-RPC events (A2A); guardrail HTTPException is emitted as in-stream error
A2A_CALL_TYPES: Final = (CallTypes.asend_message, CallTypes.send_message)

GUARDRAIL_NAME: Final = "unified_llm_guardrails"

_DECODED_JSON: Final = TypeAdapter(object)

_RequestData: TypeAlias = dict[str, object]


@runtime_checkable
class RequestAttachmentScanner(Protocol):
    async def async_scan_request_attachments(
        self,
        data: _RequestData,
        call_type: CallTypesLiteral,
    ) -> None: ...


async def _scan_request_attachments(
    guardrail: CustomGuardrail, data: _RequestData, call_type: CallTypesLiteral
) -> None:
    if isinstance(guardrail, RequestAttachmentScanner) and hasattr(type(guardrail), "async_scan_request_attachments"):
        await guardrail.async_scan_request_attachments(data=data, call_type=call_type)


class _EndpointTranslation(Protocol):
    @property
    def process_input_messages(self) -> "Callable[..., Awaitable[dict[str, object]]]": ...

    @property
    def process_output_response(self) -> "Callable[..., Awaitable[object]]": ...

    @property
    def process_output_streaming_response(self) -> "Callable[..., Awaitable[object]]": ...

    @property
    def get_streaming_scan_key(self) -> "Callable[[Sequence[object]], StreamingScanKey | None]": ...

    @property
    def needs_ended_stream_scan(self) -> "Callable[[CustomGuardrail, Sequence[object]], bool]": ...

    @property
    def released_stream_as_ended(self) -> "Callable[[Sequence[object]], tuple[object, ...]]": ...

    @property
    def build_block_sse_chunks(self) -> "Callable[..., Sequence[bytes] | None]": ...

    @property
    def build_stream_error_items(self) -> "Callable[..., Sequence[object] | None]": ...


def _as_endpoint_translation(translation: _EndpointTranslation) -> _EndpointTranslation:
    return translation


def _remainder(counter: int, divisor: object) -> object:
    return counter % divisor  # pyright: ignore[reportOperatorIssue, reportUnknownVariableType]  # % raises the error


def resolve_endpoint_translation(
    user_api_key_dict: UserAPIKeyAuth, first_response_item: object | None
) -> "tuple[str, BaseTranslation] | None":
    """
    Resolve the endpoint guardrail translation for a streamed response: the
    request route wins, falling back to inferring the call type from the first
    response chunk (the same resolution order the streaming iterator hook uses).
    Returns None when the call type is unresolvable or has no translation.
    """
    route_call_types: Final = (
        get_call_types_for_route(user_api_key_dict.request_route) if user_api_key_dict.request_route else None
    )
    call_type: Final = (
        route_call_types[0].value
        if route_call_types
        else (
            infer_call_type(call_type=None, completion_response=first_response_item)
            if first_response_item is not None
            else None
        )
    )
    if call_type is None:
        return None
    try:
        handler_cls: Final = get_guardrail_translation_mapping(CallTypes(call_type))
    except ValueError:
        return None
    return call_type, handler_cls()


def _chunk_choices(item: object) -> Sequence[object]:
    choices: Final[Sequence[object]] = getattr(item, "choices", None) or []
    return choices


def _ends_stream(endpoint_translation: object, item: object) -> bool:
    has_ended: Final[Callable[[Sequence[object]], bool] | None] = getattr(
        endpoint_translation, "_check_streaming_has_ended", None
    )
    return has_ended is not None and has_ended((item,))


def _passthrough_delta(delta: object) -> Delta:
    server_call_fields: Final = anthropic_server_call_fields(delta)
    role: Final = getattr(delta, "role", None)
    tool_calls: Final = getattr(delta, "tool_calls", None)
    if not server_call_fields:
        return Delta(content=None, role=role, tool_calls=tool_calls)
    return Delta(content=None, role=role, tool_calls=tool_calls, provider_specific_fields=dict(server_call_fields))


def _with_stream_prompt_fields(
    chunk: ModelResponseStream, responses_so_far: Sequence[object], responses_yielded: Sequence[object]
) -> ModelResponseStream:
    if responses_yielded:
        return chunk
    prompt_fields: Final = streamed_prompt_fields(responses_so_far)
    if not prompt_fields:
        return chunk
    return chunk.model_copy(update=dict(prompt_fields))


def _in_place_of(source: object, rebuilt: ModelResponseStream, *, keeps_hidden_params: bool) -> ModelResponseStream:
    if not keeps_hidden_params:
        return rebuilt
    kept: Final = rebuilt.model_copy()
    set_hidden_params(kept, {**(get_hidden_params(source) or {})})
    return kept


_FIELDS_OF_ANY_CHUNK: Final = frozenset(
    {"id", "object", "created", "model", "system_fingerprint", "service_tier", "usage", "choices"}
)


def _with_tool_calls_of(held: ModelResponseStream, rewritten: object) -> ModelResponseStream:
    choices: Final = [
        choice.model_copy(update={"delta": _passthrough_delta(getattr(after, "delta", None))})
        for choice, after in zip(held.choices, _chunk_choices(rewritten), strict=True)
    ]
    return held.model_copy(update={"choices": choices})


def _delta_besides_answer(delta: Delta) -> Delta:
    server_calls: Final = anthropic_server_call_fields(delta)
    provider_fields: Final = validated_object_mapping(getattr(delta, "provider_specific_fields", None)) or {}
    rest: Final = delta.model_copy(
        update={
            "role": None,
            "content": None,
            "refusal": None,
            "tool_calls": None,
            "provider_specific_fields": {k: v for k, v in provider_fields.items() if k not in server_calls} or None,
        }
    )
    # The empty text keeps the proxy from dropping a chunk that holds only citations as a usage chunk
    return rest if any(rest.model_dump().values()) else Delta(content="")


def _besides_answer(item: object) -> ModelResponseStream | None:
    """What a chunk says besides its text and tool calls, such as reasoning, which leaves as the provider sent it."""
    if not isinstance(item, ModelResponseStream):
        return None
    choices: Final = [
        choice.model_copy(
            update={"delta": _delta_besides_answer(choice.delta), "finish_reason": None, "logprobs": None}
        )
        for choice in item.choices
    ]
    said: Final = (
        item.model_dump(exclude=_FIELDS_OF_ANY_CHUNK),
        *(choice.model_dump(exclude={"index", "delta"}) for choice in choices),
        *(choice.delta.model_dump() for choice in choices),
    )
    return item.model_copy(update={"choices": choices}) if any(any(fields.values()) for fields in said) else None


def _choice_indexes(item: object) -> frozenset[int]:
    return frozenset(choice.index for choice in _chunk_choices(item) if isinstance(choice, StreamingChoices))


def _reply_details(item: object) -> Mapping[str, object]:
    details: Final = ((name, getattr(item, name, None)) for name in ("system_fingerprint", "service_tier"))
    return {name: value for name, value in details if value is not None}


def _as_served(item: object, started: frozenset[int], details: Mapping[str, object]) -> object:
    """A client joins the deltas, so a choice names its role once, and a rebuilt chunk says who answered it."""
    if not isinstance(item, ModelResponseStream):
        return item
    choices: Final = [
        choice.model_copy(
            update={"delta": choice.delta.model_copy(update={"role": None if choice.index in started else "assistant"})}
        )
        for choice in item.choices
    ]
    return item.model_copy(update={**details, **_reply_details(item), "choices": choices})


def _function_tool_call_fragments(
    chunks: Iterable[object],
) -> Iterator[tuple[tuple[int, int], ChatCompletionDeltaToolCall]]:
    for choice in itertools.chain.from_iterable(map(_chunk_choices, chunks)):
        if isinstance(choice, StreamingChoices):
            for tool_call in choice.delta.tool_calls or ():
                if isinstance(tool_call, ChatCompletionDeltaToolCall):
                    yield (choice.index, tool_call.index), tool_call


def _copied_with_separate_tool_calls(chunks: Sequence[object]) -> Sequence[object]:
    """The reply rebuilt from a stream joins calls that reuse an index and leaves out a call without an id, so in
    this copy each call has an index and an id of its own. A complete reply gets the missing id the same way."""
    copied: Final = copy.deepcopy(chunks)
    calls: Final[dict[tuple[int, int], tuple[int, str | None]]] = {}  # mutable-ok: the call each index holds so far
    for number, (key, fragment) in enumerate(_function_tool_call_fragments(copied)):
        call, call_id = calls.get(key, (number, None))
        opens_another = fragment.id and fragment.function.name and call_id not in (None, fragment.id)
        fragment.index = number if opens_another else call
        calls[key] = (fragment.index, fragment.id or call_id)
    fragments: Final = tuple(_function_tool_call_fragments(copied))
    identified: Final = frozenset(key for key, fragment in fragments if fragment.id)
    opening: Final = {key: fragment for key, fragment in reversed(fragments) if key not in identified}
    for fragment in opening.values():
        fragment.id = str(uuid.uuid4())
    return copied


def _runs_or_hides_tool_calls(data: Mapping[str, object]) -> bool:
    """An MCP tool that needs no approval runs before the reply is restored."""
    offered: Final = data.get("tools")
    tools: Final = (as_str_mapping(tool) or {} for tool in as_object_list(offered) or ())
    runs: Final = any(tool.get("type") == "mcp" and tool.get("require_approval") == "never" for tool in tools)
    return runs or hides_tool_calls(
        tools=offered, functions=data.get("functions"), function_call=data.get("function_call")
    )


def _asks_every_listed_model(data: Mapping[str, object]) -> bool:
    return "," in str(data.get("model")) and not data.get("fastest_response")


def _held_choices(held_chars_per_choice: Mapping[int, int]) -> frozenset[int]:
    return frozenset(idx for idx, held in held_chars_per_choice.items() if held > 0)


def _choice_refusals(items: Sequence[object]) -> Iterator[tuple[int, str]]:
    for item in items:
        for choice in _chunk_choices(item):
            refusal = choice_refusal(choice)
            if refusal is not None:
                yield getattr(choice, "index", 0) or 0, refusal


def _guardrailed_refusal_chunk(
    inspected: Sequence[object], emitted_text_per_choice: Mapping[int, str]
) -> ModelResponseStream | None:
    refusals: Final = tuple(_choice_refusals(inspected))
    if not refusals:
        return None
    reference: Final = inspected[0]
    return ModelResponseStream(
        id=getattr(reference, "id", None),
        created=getattr(reference, "created", None),
        model=getattr(reference, "model", None),
        choices=[
            StreamingChoices(
                index=idx,
                delta=Delta(
                    content=None,
                    role=None if emitted_text_per_choice.get(idx) else "assistant",
                    refusal="".join(text for refusal_idx, text in refusals if refusal_idx == idx),
                ),
            )
            for idx in dict.fromkeys(idx for idx, _ in refusals)
        ],
    )


def _recorded_guardrail_information(request_data: _RequestData) -> tuple[StandardLoggingGuardrailInformation, ...]:
    _metadata_key, metadata_bucket = get_or_create_metadata_bucket(request_data)
    entries: Final = metadata_bucket.get("standard_logging_guardrail_information")
    if not isinstance(entries, list):
        return ()
    return tuple(
        cast(  # cast-ok: only the guardrail logging helpers write this metadata key
            "list[StandardLoggingGuardrailInformation]", entries
        )
    )


def _is_redundant_scan(scan_key: "StreamingScanKey | None", last_scan_key: "StreamingScanKey | None") -> bool:
    if scan_key is None:
        return False
    return scan_key == last_scan_key or scan_key.has_nothing_to_scan


_UNSET_STREAMING_SETTING: Final = object()
_REPLY_RESTORER: Final = ReplyRestorer(guardrail_name="token_map")
_RESTORED_EVERY_CHUNKS: Final = 5


def _owes_ended_scan(
    endpoint_translation: _EndpointTranslation,
    guardrail: CustomGuardrail,
    responses_so_far: Sequence[object],
    last_scan_key: "StreamingScanKey | None",
) -> bool:
    """Whether the end-of-stream round still runs after a sampled round covered every text before the stream ended,
    because the translation hands ``guardrail`` marks only an ended round carries."""
    return (
        last_scan_key is not None
        and not last_scan_key.stream_ended
        and endpoint_translation.needs_ended_stream_scan(guardrail, responses_so_far)
    )


class _StreamTerminated(Exception):
    """Internal signal that the incremental transform stream has already emitted
    its terminal chunks (block message or in-stream error) and must stop."""


def _get_a2a_request_id(responses_so_far: Sequence[object], request_data: Mapping[str, object]) -> str | int | None:
    """Get JSON-RPC request id from first A2A chunk or request body for in-stream error reporting."""
    for item in responses_so_far:
        if isinstance(item, dict) and "id" in item:
            return item.get("id")
        if isinstance(item, str):
            try:
                obj = _DECODED_JSON.validate_python(json.loads(item.strip()))
                if isinstance(obj, dict) and "id" in obj:
                    return obj.get("id")
            except (json.JSONDecodeError, TypeError):
                continue
    body: Final = as_str_mapping(request_data.get("body") or request_data.get("data")) or request_data
    request_id: Final = body.get("id")
    return request_id if isinstance(request_id, (str, int)) else None


def a2a_jsonrpc_error_chunk(exc: HTTPException, request_id: str | int | None) -> Mapping[str, object]:
    """Build the in-stream JSON-RPC error object for a mid-stream A2A failure.

    Returned as an object, not a serialized string: the A2A endpoint owns wire
    framing and serializes whatever the stream yields.
    """
    from litellm.proxy.common_request_processing import serialize_http_exception_detail

    detail: Final = _plain_error_detail(exc.detail)
    error: Final = None if detail is None else detail.get("error")
    message: Final = (
        error
        if isinstance(error, str)
        else serialize_http_exception_detail(exc.detail if detail is None else detail)[0]
    )
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {
            "code": -32000 if exc.status_code < 500 else -32603,
            "message": message,
            "data": _a2a_jsonrpc_error_data(detail, message),
        },
    }


def _plain_error_detail(detail: object) -> Mapping[str, object] | None:
    mapping: Final = as_str_mapping(detail)
    return None if mapping is None else loads_json_object(json.dumps(mapping, default=_dict_or_jsonable))


def _dict_or_jsonable(value: object) -> object:
    mapping: Final = as_str_mapping(value)
    return jsonable_or_str(value) if mapping is None else dict(mapping)


def _a2a_jsonrpc_error_data(detail: Mapping[str, object] | None, message: str) -> Mapping[str, object]:
    if detail is None:
        return {}
    top_level: Final = {key: value for key, value in detail.items() if key not in ("error", "message")}
    error: Final = detail.get("error")
    nested_error: Final = as_str_mapping(error)
    if nested_error is None:
        return top_level if error is None or error == message else {**top_level, "error": error}
    nested_fields: Final = {key: value for key, value in nested_error.items() if key != "message"}
    return {**top_level, "error": nested_fields} if nested_fields else top_level


def _ensure_litellm_metadata(data: dict[str, object], user_api_key_dict: UserAPIKeyAuth) -> None:
    """Populate data['litellm_metadata'] from user_api_key_dict if absent."""
    if "litellm_metadata" not in data:
        from litellm.llms.base_llm.guardrail_translation.base_translation import (
            BaseTranslation,
        )

        user_metadata: Final = BaseTranslation.transform_user_api_key_dict_to_metadata(user_api_key_dict)
        if user_metadata:
            data["litellm_metadata"] = user_metadata


def _choice_releases_held_notes(choice: object, content_is_notes: bool) -> bool:
    delta: Final = stream_item_field(choice, "delta")
    content: Final = stream_item_field(delta, "content")
    carries_text: Final = isinstance(content, str) and content != ""
    text_may_be_notes: Final = (
        content_is_notes
        or bool(stream_item_field(delta, "tool_calls"))
        or stream_item_field(choice, "finish_reason") is not None
    )
    return message_commentary(delta) is not None or (carries_text and text_may_be_notes)


def _choice_notes(items: Sequence[object]) -> Iterator[tuple[object, str]]:
    for item in items:
        for index, note in chunk_notes(item).items():
            if note:
                yield index, note


def _joined_notes(items: Sequence[object]) -> Mapping[object, str]:
    notes: Final = tuple(_choice_notes(items))
    return MappingProxyType(
        {
            index: "\n\n".join(note for at, note in notes if at == index)
            for index in dict.fromkeys(at for at, _ in notes)
        }
    )


def _is_sent_closing(scanned: str, released: str, held: str, closing: str) -> bool:
    return (
        closing[:1].isspace()
        and scanned.endswith(closing)
        and released.endswith(closing)
        and scanned.count(closing) <= released.count(closing) + held.count(closing)
    )


def _matched_after(pattern: Sequence[str], borders: Sequence[int], matched: int, word: str) -> int:
    shorter: Final = itertools.accumulate(
        itertools.repeat(None), lambda length, _: borders[length - 1], initial=matched
    )
    candidates: Final = itertools.chain(itertools.takewhile(lambda length: length > 0, shorter), (0,))
    return next((length + 1 for length in candidates if length < len(pattern) and pattern[length] == word), 0)


def _border_lengths(pattern: Sequence[str]) -> tuple[int, ...]:
    borders: Final[list[int]] = [0]  # mutable-ok: each border reads the earlier ones while the table grows
    for word in pattern[1:]:
        borders.append(_matched_after(pattern, borders, borders[-1], word))
    return tuple(borders)


def _trailers_open_with_held_ending(released: str, held: str) -> Iterator[bool]:
    pattern: Final = tuple(reversed(held.split()))
    borders: Final = _border_lengths(pattern)
    matched: Final = itertools.accumulate(
        reversed(released.split()), lambda length, word: _matched_after(pattern, borders, length, word), initial=0
    )
    return (length > 0 for length in itertools.islice(matched, 1, None))


def _breaks_before_sent_trailer(scanned: str, released: str, held: str, closing_at: int) -> bool:
    return _is_sent_closing(scanned, released, held, released[closing_at:]) and scanned.startswith(
        released[:closing_at]
    )


def _without_note_separator(note: str, held: str) -> str:
    held_indent: Final = held[: len(held) - len(held.lstrip())]
    note_indent: Final = note[: len(note) - len(note.lstrip())]
    if not note_indent.endswith(held_indent):
        return note.removeprefix("\n\n")
    joiner: Final = note_indent[: len(note_indent) - len(held_indent)]
    return joiner.removeprefix("\n\n") + note[len(joiner) :]


def _whitespace_unlike_held(note: str, held: str) -> tuple[bool, bool]:
    note_indent: Final = note[: len(note) - len(note.lstrip())]
    held_indent: Final = held[: len(held) - len(held.lstrip())]
    return note[len(note.rstrip()) :] != held[len(held.rstrip()) :], note_indent != held_indent


def _note_at_cut(scanned: str, released: str, held: str, closing_at: int) -> str:
    return _without_note_separator(scanned[closing_at : len(scanned) - len(released) + closing_at], held)


def _cuts_matching_held_whitespace(note: str, held: str) -> frozenset[int]:
    note_indent: Final = len(note) - len(note.lstrip())
    held_indent: Final = len(held) - len(held.lstrip())
    held_ending: Final = len(held) - len(held.rstrip())
    note_ending: Final = len(note) - len(note.rstrip())
    return frozenset((held_ending - note_ending, note_indent - held_indent - 2, note_indent - held_indent))


def _note_before_gap(scanned: str, released: str, held: str, gap: re.Match[str], cuts_kept_around: range) -> str:
    first: Final = max(gap.start(), cuts_kept_around.start)
    shifts: Final = _cuts_matching_held_whitespace(scanned[first : len(scanned) - len(released) + first], held)
    later_cuts: Final = sorted(first + shift for shift in shifts if 0 < shift < gap.end() - first)
    cuts: Final = (first, *(cut for cut in later_cuts if _breaks_before_sent_trailer(scanned, released, held, cut)))
    notes: Final = (_note_at_cut(scanned, released, held, cut) for cut in cuts)
    return min(notes, key=lambda note: _whitespace_unlike_held(note, held))


def _shared_prefix_length(left: str, right: str) -> int:
    return next((at for at, (one, other) in enumerate(zip(left, right)) if one != other), min(len(left), len(right)))


def _sent_text_ends_with_note(released: str, held: str) -> bool:
    held_words: Final = held.split()
    return len(held_words) > 1 and released.split()[-len(held_words) :] == held_words


def _note_before_kept_trailer(scanned: str, released: str, held: str) -> str | None:
    cuts_kept_around: Final = range(
        len(released) - _shared_prefix_length(scanned[::-1], released[::-1]),
        _shared_prefix_length(scanned, released) + 1,
    )
    if not cuts_kept_around or _sent_text_ends_with_note(released, held):
        return None
    gaps: Final = itertools.takewhile(
        lambda gap: gap.end() > cuts_kept_around.start,
        reversed(tuple(re.finditer(r"\s+", released[: len(released.rstrip())]))),
    )
    trailers_open_with_held: Final = (
        _trailers_open_with_held_ending(released, held) if held in scanned else itertools.repeat(False)
    )
    gaps_in_window: Final = itertools.dropwhile(
        lambda gap_and_trailer: gap_and_trailer[0].start() >= cuts_kept_around.stop,
        zip(gaps, trailers_open_with_held),
    )
    kept_gaps: Final = (gap for gap, opens_with_held in gaps_in_window if not opens_with_held)
    notes: Final = (_note_before_gap(scanned, released, held, gap, cuts_kept_around) for gap in kept_gaps)
    return next(notes, None)


def _text_after_sent_words(scanned: str, released: str, held: str) -> str:
    words: Final = tuple(re.finditer(r"\S+", scanned))
    kept: Final = sum(
        1 for _ in itertools.takewhile(lambda pair: pair[0].group() == pair[1], zip(words, released.split()))
    )
    return _without_note_separator(scanned[words[kept - 1].end() :], held) if kept else scanned


def _joiner_start(before_held: str, released: str) -> int:
    sent_words: Final = released.rsplit(maxsplit=1)
    sent_tail: Final = released[len(released.rstrip()) - len(sent_words[-1]) :] if sent_words else ""
    tail_at: Final = before_held.rfind(sent_tail) if sent_tail else -1
    if tail_at < 0 or re.search(r"\w", before_held[tail_at + len(sent_tail) :]):
        return len(before_held.rstrip(" \t"))
    return tail_at + len(sent_tail)


def _held_note_onward(scanned: str, released: str, held: str, held_at: int) -> str:
    after_held: Final = scanned[held_at + len(held) :]
    sent_closing: Final = after_held if _is_sent_closing(scanned, released, held, after_held) else ""
    start: Final = _joiner_start(scanned[:held_at], released)
    return _without_note_separator(scanned[start : len(scanned) - len(sent_closing)], held)


def _unsent_note(scanned: str, released: str, held: str) -> str:
    if not released:
        return scanned
    if scanned.startswith(released):
        return _without_note_separator(scanned[len(released) :], held)
    before_trailer: Final = _note_before_kept_trailer(scanned, released, held)
    if before_trailer is not None:
        return _kept_trailer_note_in_sent_word_order(scanned, released, held, before_trailer)
    held_at: Final = scanned.rfind(held)
    if held_at >= 0:
        return _held_note_onward(scanned, released, held, held_at)
    return _text_after_sent_words(scanned, released, held)


def _kept_trailer_note_in_sent_word_order(scanned: str, released: str, held: str, before_trailer: str) -> str:
    sent_words: Final = released.split()
    held_words: Final = held.split()
    if scanned.split()[: len(sent_words)] != sent_words or before_trailer.split()[: len(held_words)] == held_words:
        return before_trailer
    return _text_after_sent_words(scanned, released, held)


def _noted_deltas(items: Sequence[object], index: object) -> Iterator[object]:
    for item in items:
        for choice in _chunk_choices(item):
            if stream_item_field(choice, "index") == index:
                yield stream_item_field(choice, "delta")


def _write_note_once(deltas: Iterable[object], note: str) -> None:
    for position, delta in enumerate(delta for delta in deltas if message_commentary(delta) is not None):
        write_message_commentary(delta, note if position == 0 else "")


@dataclass(frozen=True, slots=True)
class _ReleasedNotes:
    scanned: Mapping[object, str] = field(default_factory=lambda: MappingProxyType({}))
    rewritten: frozenset[object] = frozenset()


def _drop_citations_of_rewritten_notes(items: Sequence[object], rewritten: frozenset[object]) -> None:
    for index in rewritten:
        for delta in _noted_deltas(items, index):
            drop_commentary_annotations(delta)


def _release_scanned_notes(
    held: Sequence[object], scanned: Sequence[object], released: _ReleasedNotes
) -> _ReleasedNotes:
    scanned_notes: Final = _joined_notes(scanned)
    held_notes: Final = _joined_notes(held)
    unsent_notes: Final = MappingProxyType(
        {
            index: _unsent_note(scanned_notes.get(index, ""), released.scanned.get(index, ""), note)
            for index, note in held_notes.items()
        }
    )
    for index, note in unsent_notes.items():
        _write_note_once(_noted_deltas(held, index), note)
    rewritten: Final = released.rewritten | frozenset(
        index for index, note in held_notes.items() if unsent_notes[index] != note
    )
    _drop_citations_of_rewritten_notes(held, rewritten)
    return _ReleasedNotes(scanned_notes, rewritten)


class UnifiedLLMGuardrails(CustomLogger):
    def __init__(
        self,
        **kwargs,
    ):
        # store kwargs as optional_params
        self.optional_params = kwargs

        super().__init__(**kwargs)

        verbose_proxy_logger.debug(
            "UnifiedLLMGuardrails initialized with optional_params: %s",
            self.optional_params,
        )

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:
        """
        Runs before the LLM API call
        Runs on only Input
        Use this if you want to MODIFY the input
        """

        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        verbose_proxy_logger.debug("Running UnifiedLLMGuardrails pre-call hook")

        guardrail_to_apply: Final[CustomGuardrail] = data.pop("guardrail_to_apply", None)
        if guardrail_to_apply is None:
            return data

        event_type: GuardrailEventHooks = GuardrailEventHooks.pre_call
        if call_type in MCP_GUARDRAIL_CALL_TYPES:
            event_type = GuardrailEventHooks.pre_mcp_call

        if guardrail_to_apply.should_run_guardrail(data=data, event_type=event_type) is not True:
            verbose_proxy_logger.debug(
                "UnifiedLLMGuardrails: Pre-call scanning disabled for %s",
                guardrail_to_apply.guardrail_name,
            )
            return data

        mappings: Final = load_guardrail_translation_mappings()

        try:
            if CallTypes(call_type) not in mappings:
                return data
        except ValueError:
            return data  # handle unmapped call types

        endpoint_translation: Final = _as_endpoint_translation(mappings[CallTypes(call_type)]())

        _ensure_litellm_metadata(data, user_api_key_dict)

        await _scan_request_attachments(guardrail_to_apply, data, call_type)  # pyright: ignore[reportUnknownArgumentType]  # hook data is an untyped dict

        if event_type is GuardrailEventHooks.pre_call:
            scanned: Final = await scanned_request_tools(guardrail_to_apply, data, data.get("litellm_logging_obj"))  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # hook data is an untyped dict
            data |= scanned  # pyright: ignore[reportUnknownVariableType]  # hook data is an untyped dict  # rebind-ok: pre_call hooks rewrite the request dict in place

        data = await endpoint_translation.process_input_messages(
            data=data,
            guardrail_to_apply=guardrail_to_apply,
            litellm_logging_obj=data.get("litellm_logging_obj"),
        )

        if not guardrail_to_apply.records_own_guardrail_information:
            add_guardrail_to_applied_guardrails_header(
                request_data=data, guardrail_name=guardrail_to_apply.guardrail_name
            )
        return data

    def open_token_map_slot(
        self,
        guardrail: CustomGuardrail,
        data: Mapping[str, object],
        call_type: CallTypesLiteral,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> None:
        if not guardrail.supports_token_map() or guardrail.scan_raw_request:
            return
        if call_type != CallTypes.acompletion.value:
            return
        if _runs_or_hides_tool_calls(data) or _asks_every_listed_model(data):
            return
        runs_before_the_call: Final = guardrail.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]  # base hook leaves data untyped
            data=data, event_type=GuardrailEventHooks.pre_call
        )
        if runs_before_the_call is not True:
            return
        if self._resolve_transform_call_type(user_api_key_dict, load_guardrail_translation_mappings()) is None:
            return
        token_maps_of(data.get("litellm_logging_obj")).open_slot(guardrail.guardrail_name)

    async def restored_reply(
        self, response: object, request_data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth
    ) -> object:
        """The success log and the response cache hold ``response`` itself, so the values go into a copy."""
        logging_obj: Final = request_data.get("litellm_logging_obj")
        token_maps: Final = token_maps_of(logging_obj)
        if not token_maps.restores_reply():
            return response
        translation: Final = _as_endpoint_translation(load_guardrail_translation_mappings()[CallTypes.acompletion]())
        try:
            return await translation.process_output_response(
                response=copy.deepcopy(response),
                guardrail_to_apply=_REPLY_RESTORER,
                litellm_logging_obj=logging_obj,
                user_api_key_dict=user_api_key_dict,
                request_data={**request_data},
            )
        finally:
            token_maps.drop()

    async def restored_stream(
        self,
        stream: AsyncGenerator[object, None],
        request_data: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> AsyncGenerator[object, None]:
        token_maps: Final = token_maps_of(request_data.get("litellm_logging_obj"))
        token_maps.serves_a_stream = True
        cut_short_by: Final[list[str | bytes | Exception]] = []  # mutable-ok: another guardrail's block or a failure
        details: Final[dict[str, object]] = {}  # mutable-ok: what the provider last said about the whole reply

        async def chunks() -> AsyncGenerator[object, None]:
            try:
                async for item in stream:
                    if isinstance(item, (str, bytes)):
                        cut_short_by.append(item)
                    elif not cut_short_by:
                        details.update(_reply_details(item))
                        # A block_only guardrail writes its text into chunks it already passed on
                        yield copy.deepcopy(item)
            except Exception as error:  # noqa: BLE001  # raised again once the text before it is served
                cut_short_by.append(error)

        restored_items: Final = self._run_incremental_transform_stream(
            guardrail_to_apply=_REPLY_RESTORER,
            response=chunks(),
            request_data={**request_data},
            user_api_key_dict=user_api_key_dict,
            call_type=CallTypes.acompletion.value,
            sampling_rate=_RESTORED_EVERY_CHUNKS,
            end_of_stream_only=False,
            mappings=load_guardrail_translation_mappings(),
            rewrites_tool_calls=True,
        )
        started: frozenset[int] = frozenset()  # rebind-ok: the choices that named their role
        try:
            async with contextlib.aclosing(restored_items):
                async for item in restored_items:
                    if not cut_short_by or self._chunk_carries_text(item) or self._chunk_has_refusal(item):
                        yield _as_served(item, started, details)
                        started |= _choice_indexes(item)
            for ending in cut_short_by:
                if isinstance(ending, Exception):
                    raise ending
                yield ending
        finally:
            token_maps.drop()
            await stream.aclose()

    async def async_moderation_hook(
        self, data: dict, user_api_key_dict: UserAPIKeyAuth, call_type: CallTypesLiteral
    ) -> object:
        """
        Runs in parallel to LLM API call
        Runs on only Input

        This can NOT modify the input, only used to reject or accept a call before going to LLM API
        """
        verbose_proxy_logger.debug("Running UnifiedLLMGuardrails moderation hook")

        guardrail_to_apply: Final[CustomGuardrail] = data.pop("guardrail_to_apply", None)
        if guardrail_to_apply is None:
            return data

        event_type: GuardrailEventHooks = GuardrailEventHooks.during_call
        if call_type in MCP_GUARDRAIL_CALL_TYPES:
            event_type = GuardrailEventHooks.during_mcp_call

        if guardrail_to_apply.should_run_guardrail(data=data, event_type=event_type) is not True:
            verbose_proxy_logger.debug(
                "UnifiedLLMGuardrails: Pre-call scanning disabled for %s",
                guardrail_to_apply.guardrail_name,
            )
            return data

        mappings: Final = load_guardrail_translation_mappings()
        if call_type is not None and CallTypes(call_type) not in mappings:
            return data

        endpoint_translation: Final = _as_endpoint_translation(mappings[CallTypes(call_type)]())

        _ensure_litellm_metadata(data, user_api_key_dict)

        return await endpoint_translation.process_input_messages(
            data=data,
            guardrail_to_apply=guardrail_to_apply,
            litellm_logging_obj=data.get("litellm_logging_obj"),
        )

    async def async_post_call_success_hook(
        self,
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
    ) -> object:
        """
        Runs on response from LLM API call

        It can be used to reject a response

        Uses Enkrypt AI guardrails to check the response for policy violations, PII, and injection attacks
        """
        # Local import avoids a module-level cyclic import with
        # litellm.integrations.custom_guardrail.
        from litellm.integrations.custom_guardrail import ModifyResponseException
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )
        from litellm.types.guardrails import GuardrailEventHooks

        guardrail_to_apply: Final[CustomGuardrail] = data.pop("guardrail_to_apply", None)

        if guardrail_to_apply is None:
            return

        if guardrail_to_apply.should_run_guardrail(data=data, event_type=GuardrailEventHooks.post_call) is not True:
            return

        verbose_proxy_logger.debug("async_post_call_success_hook response: %s", response)

        call_type: CallTypesLiteral | None = None
        if user_api_key_dict.request_route is not None:
            call_types: Final = get_call_types_for_route(user_api_key_dict.request_route)
            if call_types is not None and len(call_types) > 0:
                call_type = call_types[0]
        if call_type is None:
            call_type = infer_call_type(call_type=None, completion_response=response)

        if call_type is None:
            litellm_logging_obj: Final = data.get("litellm_logging_obj")
            logging_call_type: Final = (
                getattr(litellm_logging_obj, "call_type", None) if litellm_logging_obj is not None else None
            )
            if logging_call_type in (
                CallTypes.pass_through.value,
                CallTypes.allm_passthrough_route.value,
                CallTypes.ocr.value,
                CallTypes.aocr.value,
            ):
                call_type = logging_call_type

        if call_type is None:
            verbose_proxy_logger.warning(
                "Guardrail '%s' selected for route '%s' but its call type could not be resolved; "
                "skipping post-call scanning. Add the route to API_ROUTE_TO_CALL_TYPES.",
                guardrail_to_apply.guardrail_name,
                user_api_key_dict.request_route,
            )
            return response

        mappings: Final = load_guardrail_translation_mappings()

        if CallTypes(call_type) not in mappings:
            verbose_proxy_logger.warning(
                "Guardrail '%s' selected for route '%s' but call type '%s' has no guardrail translation handler; "
                "skipping post-call scanning.",
                guardrail_to_apply.guardrail_name,
                user_api_key_dict.request_route,
                call_type,
            )
            return response

        endpoint_translation: Final = _as_endpoint_translation(mappings[CallTypes(call_type)]())

        try:
            response = await endpoint_translation.process_output_response(
                response=response,
                guardrail_to_apply=guardrail_to_apply,
                litellm_logging_obj=data.get("litellm_logging_obj"),
                user_api_key_dict=user_api_key_dict,
                request_data=data,
            )
        except ModifyResponseException as e:
            # The guardrail blocked the response. Attach the original LLM
            # response so the endpoint handler can report its real token usage
            # instead of discarding it (the block replaces the content, but the
            # upstream call already consumed those tokens).
            if e.original_response is None:
                e.original_response = response
            raise
        if not guardrail_to_apply.records_own_guardrail_information:
            add_guardrail_to_applied_guardrails_header(
                request_data=data, guardrail_name=guardrail_to_apply.guardrail_name
            )

        return response

    async def handle_streaming_block(
        self,
        exc: "ModifyResponseException",
        endpoint_translation: _EndpointTranslation,
        stream_started: bool,
        responses_so_far: Sequence[object],
    ) -> AsyncGenerator[object, None]:
        """
        Terminate a streamed response cleanly when a guardrail blocks it.

        Format-agnostic routing: delegates to the provider translation handler's
        ``build_block_sse_chunks`` (see ``BaseTranslation.build_block_sse_chunks``
        for the ``stream_started`` / ``responses_so_far`` contract). When the
        format has no safe terminator the handler returns None and we re-raise
        ``exc`` so the proxy can surface a clean error.
        """
        block_chunks: Final = endpoint_translation.build_block_sse_chunks(
            exc, stream_started=stream_started, responses_so_far=responses_so_far
        )
        if block_chunks is None:
            raise exc
        for chunk in block_chunks:
            yield chunk

    @staticmethod
    def _resolve_transform_call_type(
        user_api_key_dict: UserAPIKeyAuth,
        mappings: Mapping[CallTypes, type["BaseTranslation"]],
    ) -> str | None:
        """Resolve the call type for the incremental_diff path, or None if the
        route is unresolvable / unsupported.

        Incremental transformation needs a route we can resolve before the first
        chunk and a handler that supports the streaming text-diff protocol (v1:
        the OpenAI chat completions handler only). Returning None makes the caller
        fall back to block_only.
        """
        from litellm.llms.openai.chat.guardrail_translation.handler import (
            OpenAIChatCompletionsHandler,
        )

        if user_api_key_dict.request_route is None:
            return None
        call_types: Final = get_call_types_for_route(user_api_key_dict.request_route)
        if not call_types:
            return None
        call_type: Final = call_types[0].value
        try:
            mapped: Final = CallTypes(call_type)
        except ValueError:
            return None
        handler_cls: Final = mappings.get(mapped)
        if handler_cls is None or not issubclass(handler_cls, OpenAIChatCompletionsHandler):
            return None
        return call_type

    async def emit_streaming_http_error(
        self,
        exc: HTTPException,
        call_type: str | None,
        responses_so_far: Sequence[object],
        request_data: Mapping[str, object],
        endpoint_translation: _EndpointTranslation | None = None,
        stream_started: bool = False,
        responses_yielded: Sequence[object] | None = None,
        guardrail_to_apply: CustomGuardrail | None = None,
    ) -> AsyncGenerator[object, None]:
        """Surface a mid-stream HTTPException (a guardrail block with the default
        exception-on-block config, or a failed scan).

        A2A call types emit an in-stream JSON-RPC error chunk. For other call
        types, once chunks have already reached the client the HTTP status is
        gone, so the failure is delegated to the endpoint translation's
        ``build_stream_error_items`` and travels as an in-stream error frame in
        that endpoint's wire format. Before the first chunk (or when the format
        has no in-stream error frame) the exception is re-raised so the proxy
        can report it with a real HTTP status.
        """
        if call_type is not None and CallTypes(call_type) in A2A_CALL_TYPES:
            if guardrail_to_apply is not None:
                enrich_http_exception_with_guardrail_context(exc, guardrail_to_apply)
            yield a2a_jsonrpc_error_chunk(exc, _get_a2a_request_id(responses_so_far, request_data))
            return
        if stream_started and endpoint_translation is not None:
            error_items: Final = endpoint_translation.build_stream_error_items(
                exc, responses_so_far=tuple(responses_yielded) if responses_yielded is not None else None
            )
            if error_items is not None:
                logging_obj: Final = request_data.get("litellm_logging_obj")
                if isinstance(logging_obj, Logging):
                    logging_obj.refuse_stream_in_band(exc)
                for error_item in error_items:
                    yield error_item
                return
        raise exc

    def _build_transform_chunk(
        self,
        *,
        reference_chunk: object,
        mutated_text_per_choice: dict[int, str],
        emitted_text_per_choice: dict[int, str],
        holdback_per_choice: dict[int, int],
        finish_reason_per_choice: dict[int, str | None],
        held_chars_per_choice: dict[int, int],
        is_final: bool,
    ) -> ModelResponseStream | None:
        """Build the synthetic chunk carrying the newly-guardrailed deltas.

        For each choice, the new delta is the mutated accumulated text past what
        has already been emitted, minus a trailing holdback (forced to 0 on the
        final flush). ``emitted_text_per_choice`` holds the exact bytes already
        sent per choice and is extended in place; ``held_chars_per_choice`` is
        updated in place with how many mutated chars per choice are still withheld
        after this round. Returns None when there is no
        text to emit (e.g. a tool-call-only turn) or nothing new and this is not
        the final chunk.

        Raises HTTPException(400, stream_transform_underflow) when the guardrail's
        transform is not a forward extension of what has already been streamed
        (shorter than, or rewrites, the already-sent prefix), since emitted bytes
        cannot be retracted. This makes the framework fail closed rather than
        silently leave un-transformed text on the wire; a guardrail that needs to
        rewrite recent output must withhold it first via ``stream_holdback_chars``.
        """
        # Fix #4 — on the final flush a finish_reason recorded for a choice with no
        # guardrailed text (a refusal, or a mixed content+tool_calls chunk whose
        # passthrough suppressed it) still needs to reach the client.
        finish_only_choices: Final = (
            tuple(
                StreamingChoices(
                    index=choice_idx,
                    delta=Delta(content="", role=None, tool_calls=None),
                    finish_reason=finish_reason,
                )
                for choice_idx, finish_reason in finish_reason_per_choice.items()
                if finish_reason is not None and choice_idx not in mutated_text_per_choice
            )
            if is_final
            else ()
        )
        if not mutated_text_per_choice:
            if not finish_only_choices:
                return None
            return ModelResponseStream(
                id=getattr(reference_chunk, "id", None),
                created=getattr(reference_chunk, "created", None),
                model=getattr(reference_chunk, "model", None),
                choices=list(finish_only_choices),
            )

        deltas: Final[dict[int, str]] = {}
        for choice_idx, text in mutated_text_per_choice.items():
            already = emitted_text_per_choice.get(choice_idx, "")
            if not text.startswith(already):
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "stream_transform_underflow",
                        "message": (
                            f"Guardrail streaming transform for choice {choice_idx} is not a forward "
                            f"extension of the {len(already)} chars already streamed to the client "
                            "(it is shorter than, or rewrites, the emitted prefix); emitted bytes "
                            "cannot be retracted. Withhold recent output via stream_holdback_chars "
                            "before rewriting it."
                        ),
                    },
                )
            holdback = 0 if is_final else max(0, holdback_per_choice.get(choice_idx, 0))
            end = max(len(already), len(text) - holdback)
            deltas[choice_idx] = text[len(already) : end]
            held_chars_per_choice[choice_idx] = len(text) - end

        # Iterate the mutated choices (not just those in reference_chunk) so a
        # choice with pending text is never dropped for n > 1. finish_reason is
        # taken per choice from the accumulated map (a choice can finish in an
        # earlier chunk than the stream's last one); tool_calls are dropped since
        # v1 does not transform streamed tool calls (they pass through raw).
        synthetic_choices: Final[list[StreamingChoices]] = []
        for choice_idx in mutated_text_per_choice:
            delta_text = deltas.get(choice_idx, "")
            finish_reason = finish_reason_per_choice.get(choice_idx) if is_final else None
            # Skip a choice with nothing to say: no new content and no
            # finish_reason to deliver. This avoids emitting an empty delta for an
            # already-finished choice (e.g. one that terminated via a passed-through
            # tool-call chunk, which already carried its own finish_reason).
            if not delta_text and finish_reason is None:
                continue
            # role="assistant" on this choice's first emitted delta only.
            role = "assistant" if not emitted_text_per_choice.get(choice_idx) else None
            synthetic_choices.append(
                StreamingChoices(
                    index=choice_idx,
                    delta=Delta(content=delta_text, role=role, tool_calls=None),
                    finish_reason=finish_reason,
                )
            )

        if not synthetic_choices and not finish_only_choices:
            return None

        for choice_idx in mutated_text_per_choice:
            emitted_text_per_choice[choice_idx] = emitted_text_per_choice.get(choice_idx, "") + deltas.get(
                choice_idx, ""
            )

        return ModelResponseStream(
            id=getattr(reference_chunk, "id", None),
            created=getattr(reference_chunk, "created", None),
            model=getattr(reference_chunk, "model", None),
            choices=[*synthetic_choices, *finish_only_choices],
        )

    async def _emit_transform_round(
        self,
        *,
        endpoint_translation: _EndpointTranslation,
        guardrail_to_apply: CustomGuardrail,
        request_data: _RequestData,
        user_api_key_dict: UserAPIKeyAuth,
        call_type: str,
        reference_chunk: object,
        responses_so_far: Sequence[object],
        responses_yielded: list[object],
        emitted_text_per_choice: dict[int, str],
        finish_reason_per_choice: dict[int, str | None],
        held_chars_per_choice: dict[int, int],
        is_final: bool,
        terminated: asyncio.Event,
        keeps_hidden_params: bool,
    ) -> AsyncGenerator[object, None]:
        """Run one guardrail processing round and emit the resulting diff chunk.

        Raises ``_StreamTerminated`` (after emitting the terminal block message or
        in-stream error) when the guardrail blocks or an underflow occurs.
        """
        from litellm.integrations.custom_guardrail import ModifyResponseException
        from litellm.llms.base_llm.guardrail_translation.base_translation import (
            StreamTransformSink,
        )

        sink: Final = StreamTransformSink()
        try:
            await endpoint_translation.process_output_streaming_response(
                responses_so_far=responses_so_far,
                guardrail_to_apply=guardrail_to_apply,
                litellm_logging_obj=request_data.get("litellm_logging_obj"),
                user_api_key_dict=user_api_key_dict,
                request_data=request_data,
                stream_transform_sink=sink,
            )
            synthetic: Final = self._build_transform_chunk(
                reference_chunk=reference_chunk,
                mutated_text_per_choice=sink.mutated_text_per_choice,
                emitted_text_per_choice=emitted_text_per_choice,
                holdback_per_choice=sink.holdback_per_choice,
                finish_reason_per_choice=finish_reason_per_choice,
                held_chars_per_choice=held_chars_per_choice,
                is_final=is_final,
            )
        except ModifyResponseException as e:
            terminated.set()
            if e.original_response is None:
                e.original_response = responses_so_far
            async for block_chunk in self.handle_streaming_block(
                e,
                endpoint_translation,
                stream_started=bool(responses_yielded),
                responses_so_far=responses_yielded,
            ):
                yield block_chunk
            raise _StreamTerminated()
        except HTTPException as e:
            terminated.set()
            async for error_item in self.emit_streaming_http_error(
                e,
                call_type,
                responses_so_far,
                request_data,
                endpoint_translation=endpoint_translation,
                stream_started=bool(responses_yielded),
                responses_yielded=responses_yielded,
            ):
                yield error_item
            raise _StreamTerminated()

        if is_final and sink.commentary_per_choice:
            notes: Final = ModelResponseStream(
                id=getattr(reference_chunk, "id", None),
                created=getattr(reference_chunk, "created", None),
                model=getattr(reference_chunk, "model", None),
                choices=[
                    StreamingChoices(index=idx, delta=Delta(provider_specific_fields={"commentary": text}))
                    for idx, text in sink.commentary_per_choice.items()
                ],
            )
            emitted_notes: Final = _with_stream_prompt_fields(notes, responses_so_far, responses_yielded)
            responses_yielded.append(emitted_notes)
            yield emitted_notes
        if synthetic is not None:
            rebuilt: Final = _in_place_of(reference_chunk, synthetic, keeps_hidden_params=keeps_hidden_params)
            emitted: Final = _with_stream_prompt_fields(rebuilt, responses_so_far, responses_yielded)
            responses_yielded.append(emitted)
            yield emitted

    async def _run_incremental_transform_stream(
        self,
        *,
        guardrail_to_apply: CustomGuardrail,
        response: AsyncIterable[object],
        request_data: _RequestData,
        user_api_key_dict: UserAPIKeyAuth,
        call_type: str,
        sampling_rate: object,
        end_of_stream_only: object,
        mappings: Mapping[CallTypes, type["BaseTranslation"]],
        hold_tool_calls: bool = False,
        rewrites_tool_calls: bool = False,
    ) -> AsyncGenerator[object, None]:
        """Emit guardrail text transformations as new deltas on the stream.

        Raw chunks are withheld and accumulated; on each sampled processing round
        (and once at end of stream) the guardrailed accumulated text is diffed
        against what has already been emitted and the new portion is sent as a
        synthetic chunk. A BLOCK terminates the stream via the shared block
        handler; an underflow surfaces as an HTTPException.
        """
        endpoint_translation: Final = _as_endpoint_translation(mappings[CallTypes(call_type)]())
        responses_so_far: Final[list[object]] = []
        responses_yielded: Final[list[object]] = []
        emitted_text_per_choice: Final[dict[int, str]] = {}
        finish_reason_per_choice: Final[dict[int, str | None]] = {}
        held_chars_per_choice: Final[dict[int, int]] = {}
        chunk_counter = 0
        last_chunk: object | None = None
        terminated: Final = asyncio.Event()

        def _round(reference_chunk: object, is_final: bool) -> AsyncGenerator[object, None]:
            return self._emit_transform_round(
                endpoint_translation=endpoint_translation,
                guardrail_to_apply=guardrail_to_apply,
                request_data=request_data,
                user_api_key_dict=user_api_key_dict,
                call_type=call_type,
                reference_chunk=reference_chunk,
                responses_so_far=responses_so_far,
                responses_yielded=responses_yielded,
                emitted_text_per_choice=emitted_text_per_choice,
                finish_reason_per_choice=finish_reason_per_choice,
                held_chars_per_choice=held_chars_per_choice,
                is_final=is_final,
                terminated=terminated,
                keeps_hidden_params=rewrites_tool_calls,
            )

        saw_tool_calls = False
        saw_text_content = False
        tool_calls_released = False  # rebind-ok: set once a raw tool call reaches the client unscanned
        # With hold_tool_calls, the raw tool-call chunks wait here for the end-of-stream block inspection.
        held_tool_call_chunks: Final[list[ModelResponseStream]] = []  # mutable-ok: released or dropped at stream end
        end_of_stream_inspection_started = False  # rebind-ok: set once the end-of-stream inspection owns the verdict

        try:
            async for item in response:
                passes_on = rewrites_tool_calls and not self._is_trailing_metadata_chunk(item)
                besides_answer = _besides_answer(item) if passes_on else None
                if besides_answer is not None:
                    responses_yielded.append(besides_answer)
                    yield besides_answer

                # v1 transforms only text. A chunk carrying tool_calls is passed
                # through raw so function-calling turns are not dropped, but ONLY
                # its tool-call fields are forwarded: content is stripped so any
                # response text (in the same delta, or in another choice of an n>1
                # chunk) can never bypass the transform. The original chunk is kept
                # in responses_so_far so its text is still accumulated + redacted +
                # emitted as synthetic deltas, and so the guardrail inspects the
                # assembled tool calls at end of stream (see the block inspection
                # below), matching block_only. finish_reason rides on the raw
                # tool-only chunk, so it is not recorded for the text flush.
                if self._chunk_has_tool_calls(item):
                    saw_tool_calls = True
                    responses_so_far.append(item)
                    last_chunk = item
                    # Fix #3 — flush accumulated text BEFORE the tool-call
                    # passthrough. Without this, a stream of text chunks that
                    # hasn't yet hit a sampled round can be trailed by a
                    # tool-call chunk carrying finish_reason="tool_calls"; an
                    # SSE-compliant client stops reading at that finish_reason
                    # and drops the end-of-stream text flush that would follow.
                    if saw_text_content:
                        async for out in _round(item, is_final=False):
                            yield out
                    # Fix #1 — pass finish_reason_per_choice into the
                    # passthrough so a mixed content+tool_call chunk defers its
                    # finish_reason to the final text terminator (see the
                    # _tool_call_passthrough_chunk docstring).
                    tool_only = self._tool_call_passthrough_chunk(
                        item,
                        finish_reason_per_choice=finish_reason_per_choice,
                        held_choices=_held_choices(held_chars_per_choice),
                    )
                    if hold_tool_calls or rewrites_tool_calls:
                        held_tool_call_chunks.append(
                            _in_place_of(item, tool_only, keeps_hidden_params=rewrites_tool_calls)
                        )
                        continue
                    released = _with_stream_prompt_fields(tool_only, responses_so_far, responses_yielded)
                    responses_yielded.append(released)
                    tool_calls_released = True
                    yield released
                    continue

                if self._is_trailing_metadata_chunk(item):
                    responses_so_far.append(item)
                    continue

                chunk_counter += 1
                responses_so_far.append(item)
                last_chunk = item
                self._record_finish_reasons(item, finish_reason_per_choice)
                saw_text_content = saw_text_content or self._chunk_carries_text(item)
                # Skip the sampled round for a terminal chunk: the end-of-stream
                # flush below processes it once with holdback forced to 0, so a
                # sampled round here would guardrail the same content twice.
                if (
                    not end_of_stream_only
                    and not self._chunk_has_finish_reason(item)
                    and _remainder(chunk_counter, sampling_rate) == 0
                ):
                    async for out in _round(item, is_final=False):
                        yield out

            # v1 does not transform streamed tool calls, but they must still go
            # through the guardrail's block decision. Run the block_only inspection
            # over the full assembled response so tool calls cannot bypass it.
            #
            # Pass a deep copy of responses_so_far — the block path routes through
            # ``_process_streaming_block_only`` which mutates ``delta.content``
            # in-place on the chunk objects it receives. For an n>1 chunk carrying
            # text on one choice and tool_calls (with finish_reason) on another,
            # ``has_stream_ended`` reads ``choices[0]`` alone and can miss the
            # terminal signal, letting the block path rewrite the raw accumulator.
            # The subsequent final ``_round`` would then re-read the already-mutated
            # text, producing double-application for a non-idempotent guardrail or a
            # ``stream_transform_underflow`` 400 from mismatched prefixes. A shallow
            # list copy wouldn't help — the mutation is on the chunk objects
            # themselves — so we deepcopy.
            end_of_stream_inspection_started = True
            async for out in self._inspect_then_release_held_output(
                inspect=saw_tool_calls,
                held_tool_call_chunks=held_tool_call_chunks,
                rewrites_tool_calls=rewrites_tool_calls,
                emitted_text_per_choice=emitted_text_per_choice,
                endpoint_translation=endpoint_translation,
                guardrail_to_apply=guardrail_to_apply,
                request_data=request_data,
                user_api_key_dict=user_api_key_dict,
                responses_so_far=responses_so_far,
                responses_yielded=responses_yielded,
            ):
                yield out

            async for out in self._emit_stream_tail(
                last_chunk=last_chunk,
                final_round=_round,
                responses_so_far=responses_so_far,
                responses_yielded=responses_yielded,
            ):
                yield out
        except _StreamTerminated:
            return
        except (GeneratorExit, asyncio.CancelledError):
            await self._scan_uninspected_tool_calls_after_disconnect(
                uninspected=tool_calls_released and not end_of_stream_inspection_started and not terminated.is_set(),
                endpoint_translation=endpoint_translation,
                responses_released=responses_yielded,
                guardrail_to_apply=guardrail_to_apply,
                user_api_key_dict=user_api_key_dict,
                request_data=request_data,
            )
            raise

    @staticmethod
    async def _scan_uninspected_tool_calls_after_disconnect(
        *,
        uninspected: bool,
        endpoint_translation: _EndpointTranslation,
        responses_released: Sequence[object],
        guardrail_to_apply: CustomGuardrail,
        user_api_key_dict: UserAPIKeyAuth,
        request_data: _RequestData,
    ) -> None:
        if not uninspected:
            return
        await UnifiedLLMGuardrails._scan_released_stream_after_disconnect(
            endpoint_translation=endpoint_translation,
            responses_released=responses_released,
            last_scan_key=None,
            guardrail_to_apply=guardrail_to_apply,
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
        )

    async def _emit_stream_tail(
        self,
        *,
        last_chunk: object | None,
        final_round: Callable[[object, bool], AsyncGenerator[object, None]],
        responses_so_far: Sequence[object],
        responses_yielded: list[object],
    ) -> AsyncGenerator[object, None]:
        """Flush the held text with holdback 0, then replay metadata-only chunks
        (usage) so they land after the text and its finish_reason, as upstream sent them."""
        if last_chunk is not None:
            async for out in final_round(last_chunk, True):
                yield out
        for trailing in self._trailing_metadata_chunks(responses_so_far):
            responses_yielded.append(trailing)
            yield trailing

    async def _inspect_then_release_held_output(
        self,
        *,
        inspect: bool,
        held_tool_call_chunks: Sequence[ModelResponseStream],
        rewrites_tool_calls: bool,
        emitted_text_per_choice: Mapping[int, str],
        endpoint_translation: _EndpointTranslation,
        guardrail_to_apply: CustomGuardrail,
        request_data: _RequestData,
        user_api_key_dict: UserAPIKeyAuth,
        responses_so_far: Sequence[object],
        responses_yielded: list[object],  # mutable-ok: records what the client received, as the caller does
    ) -> AsyncGenerator[object, None]:
        """The end-of-stream block inspection of a stream that carried tool calls or a refusal, over a deep copy of
        its chunks, then the raw tool-call chunks a tool-call hold kept back for that verdict and the refusal as the
        guardrail rewrote it in that copy. A block ends the stream first, so neither is ever released."""
        holds_refusal: Final = any(self._chunk_has_refusal(item) for item in responses_so_far)
        copied: Final = _copied_with_separate_tool_calls if rewrites_tool_calls else copy.deepcopy
        inspected: Final = copied(responses_so_far) if inspect or holds_refusal else ()
        if inspected:
            async for out in self._inspect_full_response_for_block(
                endpoint_translation=endpoint_translation,
                guardrail_to_apply=guardrail_to_apply,
                request_data=request_data,
                user_api_key_dict=user_api_key_dict,
                # A stream that stopped without its terminal marker is inspected closed, so the verdict covers
                # the tool calls kept back for it.
                responses_so_far=(
                    endpoint_translation.released_stream_as_ended(inspected) if held_tool_call_chunks else inspected
                ),
                responses_yielded=responses_yielded,
                deliver_rewrites=holds_refusal or rewrites_tool_calls,
            ):
                yield out
        if rewrites_tool_calls:
            for (_, sent), (_, rewritten) in zip(
                _function_tool_call_fragments(responses_so_far), _function_tool_call_fragments(inspected), strict=True
            ):
                rewritten.index, rewritten.id, rewritten.function.name = sent.index, sent.id, sent.function.name
        releasable: Final = (
            self._with_rewritten_tool_calls(held_tool_call_chunks, responses_so_far, inspected)
            if rewrites_tool_calls and held_tool_call_chunks
            else held_tool_call_chunks
        )
        for held_tool_call_chunk in releasable:
            released = _with_stream_prompt_fields(held_tool_call_chunk, responses_so_far, responses_yielded)
            responses_yielded.append(released)
            yield released
        refusal_chunk: Final = _guardrailed_refusal_chunk(inspected, emitted_text_per_choice)
        if refusal_chunk is not None:
            released_refusal: Final = _with_stream_prompt_fields(refusal_chunk, responses_so_far, responses_yielded)
            responses_yielded.append(released_refusal)
            yield released_refusal

    @classmethod
    def _with_rewritten_tool_calls(
        cls, held: Sequence[ModelResponseStream], received: Sequence[object], inspected: Sequence[object]
    ) -> tuple[ModelResponseStream, ...]:
        rewritten: Final = (
            after for before, after in zip(received, inspected, strict=True) if cls._chunk_has_tool_calls(before)
        )
        return tuple(_with_tool_calls_of(chunk, after) for chunk, after in zip(held, rewritten, strict=True))

    async def _inspect_full_response_for_block(
        self,
        *,
        endpoint_translation: _EndpointTranslation,
        guardrail_to_apply: CustomGuardrail,
        request_data: _RequestData,
        user_api_key_dict: UserAPIKeyAuth,
        responses_so_far: Sequence[object],
        responses_yielded: Sequence[object],
        deliver_rewrites: bool,
    ) -> AsyncGenerator[object, None]:
        """Run the block-only guardrail inspection over the full assembled
        response (text + tool calls + refusal) so nothing bypasses the block decision.

        With ``deliver_rewrites`` the guardrail's transforms are written back into
        ``responses_so_far``, which the caller reads the rewritten refusal from.
        Otherwise they are discarded (v1 does not transform tool calls) and only
        the block decision matters. A block is surfaced the same way as elsewhere:
        ModifyResponseException terminates the stream via the shared block handler;
        a GenericGuardrailAPI block raises and propagates, matching block_only.
        """
        from litellm.integrations.custom_guardrail import ModifyResponseException

        inspect_stream: Final = (
            functools.partial(
                endpoint_translation.process_output_streaming_response, deliver_ended_stream_rewrites=True
            )
            if deliver_rewrites
            else endpoint_translation.process_output_streaming_response
        )
        try:
            with anyio.CancelScope(shield=bool(responses_yielded)):
                await inspect_stream(
                    responses_so_far=responses_so_far,
                    guardrail_to_apply=guardrail_to_apply,
                    litellm_logging_obj=request_data.get("litellm_logging_obj"),
                    user_api_key_dict=user_api_key_dict,
                    request_data=request_data,
                    stream_transform_sink=None,
                )
        except ModifyResponseException as e:
            if e.original_response is None:
                e.original_response = responses_so_far
            async for block_chunk in self.handle_streaming_block(
                e,
                endpoint_translation,
                stream_started=bool(responses_yielded),
                responses_so_far=responses_yielded,
            ):
                yield block_chunk
            raise _StreamTerminated()

    @staticmethod
    def _chunk_has_tool_calls(item: object) -> bool:
        for choice in _chunk_choices(item):
            delta = getattr(choice, "delta", None)
            if getattr(delta, "tool_calls", None) or anthropic_server_call_fields(delta):
                return True
        return False

    @staticmethod
    def _chunk_has_refusal(item: object) -> bool:
        return any(choice_refusal(choice) is not None for choice in _chunk_choices(item))

    @classmethod
    def _is_trailing_metadata_chunk(cls, item: object) -> bool:
        """True for a chunk that carries only stream metadata (no choices, or a
        ``usage`` chunk whose deltas are empty); such chunks are replayed after
        the final text flush instead of being folded into the transform."""
        if not _chunk_choices(item):
            return True
        return (
            getattr(item, "usage", None) is not None
            and not cls._chunk_carries_text(item)
            and not cls._chunk_has_refusal(item)
            and not cls._chunk_has_finish_reason(item)
        )

    @classmethod
    def _trailing_metadata_chunks(cls, items: Sequence[object]) -> tuple[object, ...]:
        return tuple(item for item in items if cls._is_trailing_metadata_chunk(item))

    @staticmethod
    def _chunk_carries_text(item: object) -> bool:
        """True if any choice in this chunk has non-empty string ``delta.content``."""
        for choice in _chunk_choices(item):
            delta = getattr(choice, "delta", None)
            content = getattr(delta, "content", None)
            if (isinstance(content, str) and content != "") or message_commentary(delta):
                return True
        return False

    @staticmethod
    def _chunk_releases_held_notes(item: object) -> bool:
        content_is_notes: Final = content_is_commentary(item)
        return any(_choice_releases_held_notes(choice, content_is_notes) for choice in _chunk_choices(item))

    @staticmethod
    def _tool_call_passthrough_chunk(
        item: object,
        finish_reason_per_choice: "dict[int, str | None] | None" = None,
        held_choices: frozenset[int] = frozenset(),
    ) -> ModelResponseStream:
        """Copy of a chunk carrying tool calls with all text content stripped.

        Only tool_calls, role and finish_reason are forwarded; content is set to
        None so response text can never be delivered raw (it flows through the
        transform instead). Applies per choice so an n>1 chunk mixing a text
        choice and a tool-call choice does not leak the text choice.

        For a choice that carries BOTH text content AND tool_calls, or whose earlier
        text is still withheld (``held_choices``), ``finish_reason`` is suppressed on
        the passthrough and recorded on
        ``finish_reason_per_choice`` (when provided) so the final synthetic text
        chunk delivers it. Emitting the passthrough's ``finish_reason`` before the
        text flush would let a spec-compliant SSE client stop reading at
        ``finish_reason`` and silently drop the guardrailed text, defeating the
        redaction purpose.
        """
        synthetic_choices: Final[list[StreamingChoices]] = []
        for choice in _chunk_choices(item):
            delta = getattr(choice, "delta", None)
            idx = getattr(choice, "index", 0) or 0
            original_finish = getattr(choice, "finish_reason", None)
            has_text = isinstance(getattr(delta, "content", None), str) and getattr(delta, "content", "") != ""
            text_pending = has_text or message_commentary(delta) is not None or idx in held_choices
            if text_pending and original_finish is not None and finish_reason_per_choice is not None:
                finish_reason_per_choice[idx] = original_finish
                passthrough_finish: str | None = None
            else:
                passthrough_finish = original_finish
            synthetic_choices.append(
                StreamingChoices(
                    index=idx,
                    delta=_passthrough_delta(delta),
                    finish_reason=passthrough_finish,
                )
            )
        return ModelResponseStream(
            id=getattr(item, "id", None),
            created=getattr(item, "created", None),
            model=getattr(item, "model", None),
            choices=synthetic_choices,
        )

    @staticmethod
    def _record_finish_reasons(item: object, finish_reason_per_choice: dict[int, str | None]) -> None:
        for choice in _chunk_choices(item):
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason is not None:
                finish_reason_per_choice[getattr(choice, "index", 0) or 0] = finish_reason

    @staticmethod
    def _chunk_has_finish_reason(item: object) -> bool:
        choices: Final = _chunk_choices(item)
        return any(getattr(choice, "finish_reason", None) is not None for choice in choices)

    def resolve_streaming_flag(self, guardrail_to_apply: CustomGuardrail | None, name: str, default: object) -> object:
        """Streaming flag resolution order (later wins): default < guardrail
        attribute < guardrail_config dict < this callback's optional_params."""
        attribute_value: Final = default if guardrail_to_apply is None else getattr(guardrail_to_apply, name, default)
        config: Final = None if guardrail_to_apply is None else getattr(guardrail_to_apply, "guardrail_config", None)
        config_value: Final = config.get(name, attribute_value) if isinstance(config, dict) else attribute_value
        return self.optional_params.get(name, config_value)

    @staticmethod
    async def _scan_released_stream_after_disconnect(
        *,
        endpoint_translation: _EndpointTranslation,
        responses_released: Sequence[object],
        last_scan_key: "StreamingScanKey | None",
        guardrail_to_apply: CustomGuardrail,
        user_api_key_dict: UserAPIKeyAuth,
        request_data: _RequestData,
    ) -> None:
        scanned: Final = endpoint_translation.released_stream_as_ended(copy.deepcopy(tuple(responses_released)))
        if _is_redundant_scan(endpoint_translation.get_streaming_scan_key(scanned), last_scan_key):
            return
        recorded_before: Final = len(_recorded_guardrail_information(request_data))
        with anyio.CancelScope(shield=True):
            try:
                await endpoint_translation.process_output_streaming_response(
                    responses_so_far=scanned,
                    guardrail_to_apply=guardrail_to_apply,
                    litellm_logging_obj=request_data.get("litellm_logging_obj"),
                    user_api_key_dict=user_api_key_dict,
                    request_data=request_data,
                )
            except Exception as e:  # noqa: BLE001  # the client is gone, so the verdict can only be recorded
                verbose_proxy_logger.warning(
                    "UnifiedLLMGuardrails: %s scanned a stream the client disconnected from and raised %s",
                    guardrail_to_apply.guardrail_name,
                    type(e).__name__,
                )
                recorded_during_scan: Final = _recorded_guardrail_information(request_data)[recorded_before:]
                if any(entry.get("guardrail_status") != "success" for entry in recorded_during_scan):
                    return
                guardrail_to_apply.add_standard_logging_guardrail_information_to_request_data(
                    guardrail_json_response=e,
                    request_data=request_data,
                    guardrail_status="guardrail_failed_to_respond",
                    event_type=GuardrailEventHooks.post_call,
                )

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterable[object],
        request_data: dict,
        guardrail_to_apply: CustomGuardrail | None = None,
        buffer_until_moderated_default: bool = False,
        moderate_each_chunk_default: bool = False,
    ) -> AsyncGenerator[object, None]:
        """
        Passes the entire stream to the guardrail

        This is useful for guardrails that need to see the entire response, such as PII masking.

        See Aim guardrail implementation for an example - https://github.com/BerriAI/litellm/blob/d0e022cfacb8e9ebc5409bb652059b6fd97b45c0/litellm/proxy/guardrails/guardrail_hooks/aim.py#L168

        Triggered by mode: 'post_call'

        Supports sampling_rate parameter to control how often chunks are processed.
        sampling_rate=1 means every chunk, sampling_rate=5 means every 5th chunk, etc.
        """

        # Local import avoids a module-level cyclic import with
        # litellm.integrations.custom_guardrail.
        from litellm.integrations.custom_guardrail import ModifyResponseException
        from litellm.llms.base_llm.guardrail_translation.base_translation import StreamTransformSink

        if guardrail_to_apply is None:
            guardrail_to_apply = request_data.pop("guardrail_to_apply", None)
        typed_request_data: Final[_RequestData] = request_data

        def _streaming_setting(name: str, default: object) -> object:
            return self.resolve_streaming_flag(guardrail_to_apply, name, default)

        sampling_rate: Final = _streaming_setting("streaming_sampling_rate", 1 if moderate_each_chunk_default else 5)
        # Only apply the guardrail at end of stream (not per chunk).
        end_of_stream_only: object = _streaming_setting("streaming_end_of_stream_only", False)
        # "block_only" (default) drops guardrail text rewrites on the streaming
        # path; "incremental_diff" emits them as synthetic deltas (see
        # _run_incremental_transform_stream).
        streaming_transform_mode: Final = _streaming_setting("streaming_transform_mode", "block_only")
        # Withhold every chunk until end-of-stream moderation passes, then
        # release the original chunks (clean) or only the block message
        # (blocked) -- moderating the whole response *before* any content
        # reaches the client. Only safe for allow/block guardrails: on
        # release the original chunks are replayed as-is, so a
        # content-rewriting guardrail (e.g. PII masking) would leak
        # unredacted content. Guarded below via mask_response_content.
        configured_hold: Final = _streaming_setting("streaming_buffer_until_moderated", _UNSET_STREAMING_SETTING)
        holds_by_default: Final = configured_hold is _UNSET_STREAMING_SETTING
        buffer_until_moderated: object = buffer_until_moderated_default if holds_by_default else configured_hold
        release_on_scan: Final = _streaming_setting(
            "streaming_buffer_release_on_scan",
            moderate_each_chunk_default and buffer_until_moderated_default and holds_by_default,
        )
        # On a stream released before its end-of-stream verdict, hold everything from the first tool call
        # the client would run, so a blocked tool call never reaches the client. Text before it stays live.
        # A stream buffered until moderated already waits for a scan.
        hold_tool_calls: Final = bool(_streaming_setting("streaming_hold_tool_calls", False))

        if (
            buffer_until_moderated
            and guardrail_to_apply is not None
            and getattr(guardrail_to_apply, "mask_response_content", False)
        ):
            verbose_proxy_logger.warning(
                "UnifiedLLMGuardrails: streaming_buffer_until_moderated is disabled for %s "
                "because mask_response_content=True -- buffered replay would release "
                "unredacted original chunks instead of the moderated output.",
                guardrail_to_apply.guardrail_name,
            )
            buffer_until_moderated = False

        if buffer_until_moderated and not release_on_scan:
            end_of_stream_only = True

        # Run each sampled scan as a background task so the stream keeps flowing; a failed scan ends
        # the stream before the next chunk, and the terminal frames wait for the final verdict.
        # Buffered and end-only streams already scan before releasing.
        scan_in_background: Final = bool(_streaming_setting("streaming_scan_in_background", False)) and not (
            buffer_until_moderated or end_of_stream_only
        )

        if guardrail_to_apply is None:
            async for item in response:
                yield item
            return

        event_type: Final[GuardrailEventHooks] = GuardrailEventHooks.post_call
        if guardrail_to_apply.should_run_guardrail(data=request_data, event_type=event_type) is not True:
            verbose_proxy_logger.debug(
                "UnifiedLLMGuardrails: Post-call streaming scanning disabled for %s",
                guardrail_to_apply.guardrail_name,
            )
            async for item in response:
                yield item
            return

        mappings: Final = load_guardrail_translation_mappings()

        # Streaming text transformation (incremental_diff) diverges enough from the
        # block_only path that it runs as its own iterator. It requires a route we
        # can resolve up front to an OpenAI-chat handler (the only supported v1
        # surface); anything else falls back to the block_only behavior below.
        if streaming_transform_mode == "incremental_diff":
            transform_call_type: Final = self._resolve_transform_call_type(
                user_api_key_dict=user_api_key_dict,
                mappings=mappings,
            )
            if transform_call_type is not None:
                async with contextlib.aclosing(
                    self._run_incremental_transform_stream(
                        guardrail_to_apply=guardrail_to_apply,
                        response=response,
                        request_data=typed_request_data,
                        user_api_key_dict=user_api_key_dict,
                        call_type=transform_call_type,
                        sampling_rate=sampling_rate,
                        end_of_stream_only=end_of_stream_only,
                        mappings=mappings,
                        hold_tool_calls=hold_tool_calls,
                    )
                ) as transformed:
                    async for transformed_item in transformed:
                        yield transformed_item
                return
            verbose_proxy_logger.warning(
                "UnifiedLLMGuardrails: streaming_transform_mode=incremental_diff is only supported "
                "for the OpenAI chat completions streaming path with a resolvable request route; "
                "falling back to block_only for %s",
                getattr(guardrail_to_apply, "guardrail_name", None),
            )

        # Infer call type from first chunk
        call_type = None
        chunk_counter = 0
        responses_so_far: Final[list[object]] = []
        responses_yielded: Final[list[object]] = []
        withheld_items: Final[list[object]] = []  # mutable-ok: streaming window must be released incrementally
        pending_end_of_stream_items: Final[list[object]] = []
        # The stream is read in whole frames: a transport read that stops inside a frame would hide its text, the
        # start of a tool call, and the end of the stream from a check that reads one item at a time.
        holds_tool_calls: Final = hold_tool_calls and not buffer_until_moderated
        frame_tail: object | None = None  # rebind-ok: the unterminated end of the newest transport read
        # Whether any real response chunk has been forwarded to the client.
        # Drives how a block terminates the stream: continue the in-progress
        # message (True) vs emit a standalone block message (False, buffered).
        chunks_yielded = False
        last_scan_key: StreamingScanKey | None = None  # rebind-ok: replaced after every scan round
        tool_calls_in_flight = False  # rebind-ok: tracks the latest scan key's unscanned tool calls
        verdict_settled = False  # rebind-ok: set once the end-of-stream scan or a block owns the verdict
        reported_dropped_rewrite = False  # rebind-ok: the dropped-rewrite warning is logged once per stream
        pending_scan: asyncio.Task[object] | None = None  # rebind-ok: the one background scan in flight
        released_notes = _ReleasedNotes()  # rebind-ok: the newest released scan's notes
        noted_responses: Final[list[object]] = []  # mutable-ok: grows with the stream's noted chunks
        # Background scans read copies, because the translation rewrites the chunks it scans in place.
        # Each chunk is copied once, when a scan first covers it.
        scanned_responses: Final[list[object]] = []  # mutable-ok: grows with the scanned stream

        @functools.cache
        def stream_translation(stream_call_type: str) -> "BaseTranslation":
            return mappings[CallTypes(stream_call_type)]()

        try:
            async for item in response:
                responses_so_far.append(item)

                # Infer call type from first chunk if not already done
                if call_type is None and user_api_key_dict.request_route is not None:
                    call_types = get_call_types_for_route(user_api_key_dict.request_route)
                    if call_types is not None:
                        call_type = call_types[0].value

                if call_type is None:
                    call_type = infer_call_type(call_type=None, completion_response=item)

                # Provider passthrough routes (e.g. /bedrock/.../converse-stream) map to no call type, and their
                # frames carry none; the logging object names the passthrough, as on the non-streaming path.
                if call_type is None:
                    logging_call_type = getattr(typed_request_data.get("litellm_logging_obj"), "call_type", None)
                    if logging_call_type == CallTypes.allm_passthrough_route.value:
                        call_type = logging_call_type

                # If call type not supported, just pass through all chunks
                if call_type is None or CallTypes(call_type) not in mappings:
                    yield item
                    async for remaining_item in response:
                        yield remaining_item
                    return

                # Typed, so the type checker knows what the split returns.
                framing_translation: BaseTranslation = stream_translation(call_type)
                whole_frames, frame_tail = framing_translation.split_whole_stream_frames(frame_tail, item)
                responses_so_far.pop()
                if whole_frames is None:
                    continue
                responses_so_far.append(whole_frames)
                if any(note is not None for note in chunk_notes(whole_frames).values()):
                    noted_responses.append(whole_frames)
                item = whole_frames  # the rest of this round reads the item in whole frames
                _drop_citations_of_rewritten_notes((whole_frames,), released_notes.rewritten)
                chunk_counter += 1

                # If end_of_stream_only mode, yield chunks without processing.
                # When buffering, withhold them instead -- they are released (or
                # replaced by the block message) only after end-of-stream
                # moderation runs below.
                if end_of_stream_only:
                    if not buffer_until_moderated:
                        endpoint_translation = stream_translation(call_type)
                        if (
                            pending_end_of_stream_items
                            or _ends_stream(endpoint_translation, item)
                            or (holds_tool_calls and endpoint_translation.starts_client_tool_call(item))
                        ):
                            pending_end_of_stream_items.append(item)
                        else:
                            chunks_yielded = True
                            responses_yielded.append(item)
                            yield item
                    else:
                        withheld_items.append(item)
                    continue

                if scan_in_background and (
                    pending_end_of_stream_items or _ends_stream(stream_translation(call_type), item)
                ):
                    pending_end_of_stream_items.append(item)
                    continue

                if holds_tool_calls and (
                    pending_end_of_stream_items
                    or stream_translation(call_type).starts_client_tool_call(item)
                    or _ends_stream(stream_translation(call_type), item)
                ):
                    pending_end_of_stream_items.append(item)
                    continue

                if pending_scan is not None and pending_scan.done():
                    if pending_scan.exception() is not None:
                        break  # the end-of-stream handling below ends the stream with this scan's verdict
                    pending_scan = None

                # Process chunk based on sampling rate
                if buffer_until_moderated:
                    withheld_items.append(item)
                if (
                    _remainder(chunk_counter, sampling_rate) == 0 or self._chunk_releases_held_notes(item)
                ) and pending_scan is None:
                    endpoint_translation = stream_translation(call_type)
                    scan_key = endpoint_translation.get_streaming_scan_key(responses_so_far)
                    if scan_key is not None:
                        tool_calls_in_flight = scan_key.tool_calls_in_flight
                    hold_window = buffer_until_moderated and (scan_key is None or tool_calls_in_flight)
                    if _is_redundant_scan(scan_key, last_scan_key):
                        verbose_proxy_logger.debug(
                            "Skipping streaming chunk %s for guardrail %s: nothing new to scan since the last round",
                            chunk_counter,
                            guardrail_to_apply.guardrail_name,
                        )
                        if buffer_until_moderated:
                            if hold_window:
                                continue
                            for withheld_item in withheld_items:
                                chunks_yielded = True
                                responses_yielded.append(withheld_item)
                                yield withheld_item
                            withheld_items.clear()
                        else:
                            chunks_yielded = True
                            responses_yielded.append(item)
                            yield item
                        continue

                    verbose_proxy_logger.debug(
                        "Processing streaming chunk %s (sampling_rate=%s) with guardrail %s",
                        chunk_counter,
                        sampling_rate,
                        guardrail_to_apply.guardrail_name,
                    )

                    if scan_in_background:
                        scanned_responses.extend(copy.deepcopy(responses_so_far[len(scanned_responses) :]))
                    dropped_rewrites = StreamTransformSink() if moderate_each_chunk_default else None
                    scan_responses_so_far = functools.partial(
                        endpoint_translation.process_output_streaming_response,
                        responses_so_far=list(scanned_responses) if scan_in_background else responses_so_far,
                        guardrail_to_apply=guardrail_to_apply,
                        litellm_logging_obj=request_data.get("litellm_logging_obj"),
                        user_api_key_dict=user_api_key_dict,
                        request_data=request_data,
                    )
                    scan = (
                        scan_responses_so_far()
                        if dropped_rewrites is None
                        else scan_responses_so_far(stream_transform_sink=dropped_rewrites)
                    )
                    if scan_in_background:
                        pending_scan = asyncio.create_task(scan)
                        if scan_key is not None:
                            last_scan_key = scan_key
                        chunks_yielded = True
                        responses_yielded.append(item)
                        yield item
                        continue

                    original_items = (
                        tuple(copy.deepcopy(withheld_items)) if buffer_until_moderated else (copy.deepcopy(item),)
                    )
                    logged_before_scan = (
                        guardrail_log_entries(typed_request_data) if moderate_each_chunk_default else ()
                    )

                    try:
                        await scan
                    except ModifyResponseException as e:
                        verdict_settled = True
                        if e.original_response is None:
                            e.original_response = responses_so_far
                        # Guardrail blocked the response mid-stream. Emit a clean
                        # terminating SSE sequence delivering the block message
                        # instead of letting the exception propagate into a bare
                        # `data: {"error": ...}` blob (which truncates the stream).
                        # Chunks have already been forwarded here, so the block
                        # continues the in-progress message (stream_started=True).
                        # The current chunk was appended to responses_so_far but not
                        # yet yielded, so exclude it: the continuation must reflect
                        # only what the client has actually received.
                        async for block_chunk in self.handle_streaming_block(
                            e,
                            endpoint_translation,
                            stream_started=chunks_yielded,
                            responses_so_far=responses_yielded,
                        ):
                            yield block_chunk
                        return
                    except HTTPException as e:
                        verdict_settled = True
                        # Response already started (we already yielded chunks); cannot send 400.
                        async for error_item in self.emit_streaming_http_error(
                            e,
                            call_type,
                            responses_so_far,
                            typed_request_data,
                            endpoint_translation=endpoint_translation,
                            stream_started=chunks_yielded,
                            responses_yielded=responses_yielded,
                            guardrail_to_apply=guardrail_to_apply,
                        ):
                            yield error_item
                        return
                    if scan_key is not None:
                        last_scan_key = scan_key
                    rewrite_dropped = dropped_rewrites is not None and bool(dropped_rewrites.mutated_text_per_choice)
                    if rewrite_dropped:
                        clear_masked_entity_counts(
                            guardrail_log_entries_since(
                                typed_request_data, logged_before_scan, guardrail_to_apply.guardrail_name
                            )
                        )
                    if rewrite_dropped and not reported_dropped_rewrite:
                        reported_dropped_rewrite = True
                        verbose_proxy_logger.warning(
                            "UnifiedLLMGuardrails: %s changed the text of an A2A stream, but each event is sent "
                            "as soon as it is scanned, so the client gets the original text. Use a blocking "
                            "guardrail action on A2A streams.",
                            guardrail_to_apply.guardrail_name,
                        )
                    if hold_window:
                        verbose_proxy_logger.debug(
                            "Holding %s buffered chunks for guardrail %s: this round could not scan the whole window",
                            len(withheld_items),
                            guardrail_to_apply.guardrail_name,
                        )
                        withheld_items[:] = original_items
                        continue
                    released_notes = _release_scanned_notes(original_items, noted_responses, released_notes)
                    for original_item in original_items:
                        chunks_yielded = True
                        responses_yielded.append(original_item)
                        yield original_item
                    withheld_items.clear()
                else:
                    if not buffer_until_moderated:
                        chunks_yielded = True
                        responses_yielded.append(item)
                        yield item

            if frame_tail is not None:
                # The upstream closed inside a frame: what it sent of that frame waits for the verdict.
                responses_so_far.append(frame_tail)
                pending_end_of_stream_items.append(frame_tail)

            # Stream has ended - do final processing with all collected chunks
            if call_type is not None and CallTypes(call_type) in mappings:
                verbose_proxy_logger.debug(
                    "Processing final streaming response with all %s chunks for guardrail %s",
                    len(responses_so_far),
                    guardrail_to_apply.guardrail_name,
                )

                endpoint_translation = stream_translation(call_type)

                if pending_scan is not None:
                    await asyncio.wait((pending_scan,))
                background_scan_failed: Final = pending_scan is not None and pending_scan.exception() is not None

                buffers_copies: Final = buffer_until_moderated and release_on_scan and not end_of_stream_only
                buffered_items: Final = (
                    tuple(copy.deepcopy(withheld_items))
                    if buffers_copies
                    else tuple(withheld_items)
                    if buffer_until_moderated
                    else None
                )
                # A held tool call is released only on a verdict that covered it. A stream that stopped without
                # its terminal marker (an upstream error, a cut connection) is scanned closed the way this endpoint
                # ends a stream, as it is after a client disconnect.
                ended_responses: Final = (
                    list(endpoint_translation.released_stream_as_ended(responses_so_far))
                    if holds_tool_calls and pending_end_of_stream_items
                    else responses_so_far
                )
                # The end-of-stream round is never skipped as redundant while a tool call is held: a scan key
                # carries only what the translation fingerprints, so it can equal the last sampled round's key
                # although a held item arrived since.
                holds_a_tool_call: Final = holds_tool_calls and any(
                    endpoint_translation.starts_client_tool_call(pending_item)
                    for pending_item in pending_end_of_stream_items
                )
                end_scan_key: Final = endpoint_translation.get_streaming_scan_key(ended_responses)
                verdict_settled = True
                if (
                    not holds_a_tool_call
                    and _is_redundant_scan(end_scan_key, last_scan_key)
                    and not _owes_ended_scan(endpoint_translation, guardrail_to_apply, responses_so_far, last_scan_key)
                    and not background_scan_failed
                ):
                    verbose_proxy_logger.debug(
                        "Skipping end-of-stream scan for guardrail %s: the last sampled round already scanned it all",
                        guardrail_to_apply.guardrail_name,
                    )
                    if buffers_copies:
                        _release_scanned_notes(buffered_items or (), noted_responses, released_notes)
                    for buffered_item in buffered_items or ():
                        yield buffered_item
                    for pending_item in pending_end_of_stream_items:
                        responses_yielded.append(pending_item)
                        yield pending_item
                    return

                try:
                    with anyio.CancelScope(shield=chunks_yielded):
                        if pending_scan is not None:
                            pending_scan.result()  # a failed background scan raises into the handlers below
                        await endpoint_translation.process_output_streaming_response(
                            responses_so_far=ended_responses,
                            guardrail_to_apply=guardrail_to_apply,
                            litellm_logging_obj=request_data.get("litellm_logging_obj"),
                            user_api_key_dict=user_api_key_dict,
                            request_data=request_data,
                        )
                    # Moderation passed: release the withheld original chunks.
                    if buffers_copies:
                        _release_scanned_notes(buffered_items or (), noted_responses, released_notes)
                    if buffered_items is not None:
                        for buffered_item in buffered_items:
                            yield buffered_item
                    for pending_item in pending_end_of_stream_items:
                        responses_yielded.append(pending_item)
                        yield pending_item
                except ModifyResponseException as e:
                    if e.original_response is None:
                        e.original_response = responses_so_far
                    # Block detected during end-of-stream processing. Emit a clean
                    # terminating SSE sequence with the block message rather than
                    # propagating into a bare error blob that truncates the stream.
                    # The withheld original chunks are never released.
                    async for block_chunk in self.handle_streaming_block(
                        e,
                        endpoint_translation,
                        stream_started=bool(responses_yielded),
                        responses_so_far=responses_yielded,
                    ):
                        yield block_chunk
                    return
                except HTTPException as e:
                    async for error_item in self.emit_streaming_http_error(
                        e,
                        call_type,
                        responses_so_far,
                        request_data,
                        endpoint_translation=endpoint_translation,
                        stream_started=bool(responses_yielded),
                        responses_yielded=responses_yielded,
                        guardrail_to_apply=guardrail_to_apply,
                    ):
                        yield error_item
        except (GeneratorExit, asyncio.CancelledError):
            if pending_scan is not None:
                with anyio.CancelScope(shield=True):
                    await asyncio.wait((pending_scan,))
                if isinstance(pending_scan.exception(), (ModifyResponseException, HTTPException)):
                    verdict_settled = True  # rebind-ok: the background scan already reached a verdict
            translation_class: Final = None if call_type is None else mappings.get(CallTypes(call_type))
            if (
                chunks_yielded
                and not verdict_settled
                and translation_class is not None
                and isinstance(guardrail_to_apply, CustomGuardrail)
            ):
                await self._scan_released_stream_after_disconnect(
                    endpoint_translation=translation_class(),
                    responses_released=responses_yielded,
                    last_scan_key=last_scan_key,
                    guardrail_to_apply=guardrail_to_apply,
                    user_api_key_dict=user_api_key_dict,
                    request_data=typed_request_data,
                )
            raise
        except Exception:
            if pending_scan is not None:
                pending_scan.cancel()
                await asyncio.wait((pending_scan,))
            raise
