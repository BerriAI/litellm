import asyncio
import functools
import itertools
import json
import os
import re
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,  # pyright: ignore[reportUnknownVariableType]  # the decorator is untyped
)
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_async_httpx_client, httpxSpecialProvider
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.llm_shield_proxy.payload import (
    MAX_JSON_DEPTH,
    MutableRequest,
    RequestTooDeep,
    Slot,
    StreamStep,
    as_array,
    as_object,
    choice_index,
    collect_json_leaves,
    collect_response_item,
    detached,
    read_field,
    read_list,
    write_field,
)
from litellm.proxy.guardrails.guardrail_hooks.llm_shield_proxy.request_walk import (
    MAX_CONTENT_DEPTH,
    PRIVILEGED_ROLES,
    locate_request_texts,
)
from litellm.proxy.guardrails.guardrail_hooks.llm_shield_proxy.stream_restorers import (
    AnthropicSSERestorer,
    CarryKey,
    ResponsesStreamRestorer,
    carry_sort_key,
    continuation_delta,
    responses_event_type,
)
from litellm.types.guardrails import GuardrailEventHooks, Mode
from litellm.types.utils import CallTypes, Delta, LLMResponseTypes

if TYPE_CHECKING:
    from litellm.caching.caching import DualCache
    from litellm.types.proxy.guardrails.guardrail_hooks.opami_protect import OpamiProtectConfigModel

GUARDRAIL_NAME: Final = "opami_protect"
SEPARATOR: Final = "\n<<<OPAMI_SPLIT>>>\n"
MAX_CHARS_PER_CALL: Final = 18_000

_DEFAULT_API_BASE: Final = "https://api-protect.opami.ai"
_DEFAULT_MODEL: Final = "protect-v1"
_DEFAULT_TIMEOUT_SECONDS: Final = 30.0
_CONNECT_TIMEOUT_SECONDS: Final = 3.0
_MIN_RETRY_WAIT_SECONDS: Final = 0.1
_MAX_RETRY_WAIT_SECONDS: Final = 5.0
_SEAM_CHARS: Final = 200
_BREAKS: Final = (re.compile(r"\n"), re.compile(r"[.!?] |\u3002"), re.compile(r" "))
_THIS_MACHINE: Final = frozenset(("localhost", "127.0.0.1", "::1"))
_CHECKED_CALL_TYPES: Final = frozenset(
    (
        "completion",
        "acompletion",
        "text_completion",
        "atext_completion",
        "anthropic_messages",
        "responses",
        "aresponses",
    )
)
_ONLY_READS: Final = re.compile(
    r"^a?(get|list|retrieve|delete|cancel)_|^afile_|_(list|retrieve|delete|status)$|(file|video)_content$"
)
_ESCAPED_CHARACTER: Final = re.compile(
    r"(?<!\\)(?:\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4})"
)
_TABLE_TTL_SECONDS: Final = 900
_MAX_TABLES: Final = 10_000
_MAX_ENTRY_BYTES: Final = 1_000
_CALL_SLOTS: Final = asyncio.Semaphore(4)
_REF_KEY: Final = "opami_protect_ref"
_WITHHELD: Final = "[withheld by Opami Protect]"
_KEPT_ON_REFUSAL: Final = frozenset(
    (
        "model",
        "stream",
        "guardrails",
        "metadata",
        "litellm_metadata",
        "litellm_call_id",
        "litellm_trace_id",
        "litellm_session_id",
        "litellm_logging_obj",
        "proxy_server_request",
        "secret_fields",
    )
)
_IDENTIFIERS: Final = ("user", "safety_identifier")
# Skipped only on a message, an input item or a content part, never inside free-form JSON.
_ENVELOPE_KEYS: Final = frozenset(
    (
        "approval_request_id",
        "b64_json",
        "cache_control",
        "call_id",
        "encrypted_content",
        "encrypted_index",
        "file_data",
        "id",
        "image_url",
        "index",
        "input_audio",
        "role",
        "signature",
        "status",
        "thinking",
        "thinking_blocks",
        "tool_call_id",
        "tool_use_id",
        "type",
    )
)
# What more is protocol in a part, by its `type`. A type not listed here is read like free-form JSON.
_TYPED_PARTS: Final[Mapping[str, Sequence[str]]] = MappingProxyType(
    {
        **dict.fromkeys(
            (
                "compaction",
                "computer_call",
                "computer_call_output",
                "content",
                "custom_tool_call_output",
                "document",
                "file_search_call",
                "function_call_output",
                "image_url",
                "input_audio",
                "input_text",
                "local_shell_call",
                "local_shell_call_output",
                "logs",
                "message",
                "reasoning",
                "reasoning_text",
                "refusal",
                "search_result",
                "shell_call",
                "shell_call_output",
                "summary_text",
                "text",
                "tool_result",
                "web_search_call",
            ),
            (),
        ),
        **dict.fromkeys(
            (
                "bash_code_execution_tool_result",
                "code_execution_tool_result",
                "mcp_tool_result",
                "text_editor_code_execution_tool_result",
                "tool_search_tool_result",
                "web_fetch_tool_result",
                "web_search_tool_result",
            ),
            (),
        ),
        **dict.fromkeys(("custom_tool_call", "function_call", "server_tool_use", "tool_use"), ("name",)),
        "apply_patch_call": (),
        "base64": ("data", "media_type"),
        "code_interpreter_call": ("container_id",),
        "computer_screenshot": ("file_id",),
        "file": ("file_id",),
        "file_citation": ("file_id",),
        "image": ("url",),
        "image_generation_call": ("result",),
        "input_file": ("file_id", "file_url"),
        "input_image": ("detail", "file_id"),
        "mcp_approval_request": ("name", "server_label"),
        "mcp_approval_response": (),
        "mcp_call": ("name", "server_label"),
        "mcp_list_tools": ("server_label",),
        "mcp_tool_use": ("name", "server_name"),
        "output_text": ("logprobs",),
        "url": ("media_type", "url"),
        "url_citation": ("url",),
        "web_search_result": ("url",),
        "web_search_result_location": ("url",),
    }
)
# What is protocol in a part that needs no `type`, by the key it stands under.
_KEYED_PARTS: Final[Mapping[str, Sequence[str]]] = MappingProxyType(
    {
        "audio": ("data", "format"),
        "custom": ("name",),
        "file": ("file_id", "file_url", "format"),
        "function": ("name",),
        "function_call": ("name",),
        "provider_specific_fields": ("thought_signature", "thought_signatures"),
        "tool_calls": (),
        "tools": ("name",),
        "url_citation": ("url",),
    }
)
_FREE_FORM_KEYS: Final = frozenset(
    ("action", "actions", "arguments", "input", "input_schema", "operation", "parameters", "results")
)
_SPEND_ROW_KEYS: Final = frozenset(
    (
        "deployment",
        "endpoint",
        "inherited_tags",
        "litellm_api_version",
        "litellm_received_at",
        "model_group",
        "model_info",
        "requester_ip_address",
    )
)
_LABEL: Final = re.compile(r"\[[\w.\-]{1,48}_[0-9]{1,9}\]")
_JSON_STRING_OR_LABEL: Final = re.compile(rf'("(?:\\.|[^"\\])*")|{_LABEL.pattern}')
_CONTROL_CHARACTERS: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_FUNCTION_CALL_WINDOW: Final = -2
_REFUSAL_WINDOW: Final = -3
_JSON_STRING: Final = TypeAdapter(str)
_SECONDS: Final = TypeAdapter(float)


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True)

    placeholder: str
    text: str
    type: str | None = None


class _Table(BaseModel):
    model_config = ConfigDict(frozen=True)

    language: str | None = None
    entries: tuple[_Entry, ...] = ()


class _Detected(BaseModel):
    model_config = ConfigDict(frozen=True)

    placeholder_text: str
    labels: _Table


@dataclass(frozen=True, slots=True)
class _Issued:
    values: Mapping[str, str]


def _update_logged_copies(data: MutableRequest) -> None:
    """LiteLLM keeps its own copy of the request body and of the prompt for spend records and logging tools."""
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    refresh_proxy_server_request_body_snapshot(data, guardrails_applied=True)
    logging_obj: Final = data.get("litellm_logging_obj")
    logged: Final = data.get("messages") or data.get("input") or data.get("prompt")
    messages: Final = logged if isinstance(logged, str) else as_array(logged)
    if isinstance(logging_obj, Logging) and messages:
        logging_obj.update_messages(messages)


def _placeholders() -> Mapping[str, object]:
    """One harmless value of a valid shape for every request field that carries text."""
    return MappingProxyType(
        {
            "messages": [{"role": "user", "content": _WITHHELD}],
            "input": _WITHHELD,
            "prompt": _WITHHELD,
            "suffix": _WITHHELD,
            "system": _WITHHELD,
            "instructions": _WITHHELD,
            "tools": [],
            "functions": [],
            "prediction": {"type": "content", "content": _WITHHELD},
            "response_format": {"type": "text"},
            "text": {"format": {"type": "text"}},
            "web_search_options": {},
            "user": _WITHHELD,
            "safety_identifier": _WITHHELD,
            "extra_body": {},
            "stop": [],
            "stop_sequences": [],
            "contents": [],
            "systemInstruction": {},
            "system_instruction": {},
            "query": _WITHHELD,
            "documents": [],
        }
    )


def _stamped_user(data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth) -> str | None:
    """The key hash LiteLLM wrote into `user` itself. Anything else there is the caller's own text."""
    from litellm.proxy.litellm_pre_call_utils import (
        _stampable_key_hash,  # pyright: ignore[reportPrivateUsage]  # the rule for what LiteLLM stamps
    )

    if litellm.overwrite_user_with_key_hash is not True:
        return None
    key_hash: Final = _stampable_key_hash(user_api_key_dict)
    return key_hash if key_hash == data.get("user") else None


def _emptied(value: object) -> object:
    """An empty value of the same shape, which takes everything nested in it along."""
    if isinstance(value, str):
        return _WITHHELD
    if isinstance(value, (list, tuple)):
        return []
    return {} if isinstance(value, dict) else value


def _withhold_metadata(data: MutableRequest) -> None:
    """Empties all of metadata but what LiteLLM stamps itself and the spend row needs."""
    from litellm.proxy.litellm_pre_call_utils import (
        _is_proxy_owned_metadata_key,  # pyright: ignore[reportPrivateUsage]  # the keys no caller can set
    )

    for name in ("metadata", "litellm_metadata"):
        holder = as_object(data.get(name))
        if holder is None:
            continue
        inherited = read_list(holder, "inherited_tags")
        for key in tuple(holder):
            if key == "tags":
                holder[key] = [tag for tag in read_list(holder, key) if tag in inherited]
            elif not (key in _SPEND_ROW_KEYS or _is_proxy_owned_metadata_key(key)):
                holder[key] = _emptied(holder[key])


def _withhold(data: MutableRequest, key_hash: str | None) -> None:
    """LiteLLM logs a refused request as it stands, so all the caller sent is taken out first."""
    kept: Final = _KEPT_ON_REFUSAL if key_hash is None else _KEPT_ON_REFUSAL | {"user"}
    shapes: Final = _placeholders()
    for name, value in tuple(data.items()):
        if name not in kept and isinstance(value, (str, list, tuple, dict)):
            data[name] = shapes.get(name, _emptied(data[name]))  # rebind-ok: LiteLLM logs this same object
    _withhold_metadata(data)
    _update_logged_copies(data)


def _restorable(
    entries: Sequence[tuple[str, str]],
    said: tuple[str, str],
    caller: tuple[str, str],
    system_values: bool,
) -> Mapping[str, str]:
    """What each label goes back to: the caller's own spelling where their texts name the person.

    `said` holds every text a value may come back from, `caller` the part of it the caller can see, each
    as sent and as hidden. `system_values` decides about values only the system prompt or a tool holds.
    """
    first: Final[dict[str, str]] = {}  # mutable-ok: first spelling of each label
    own: Final[dict[str, str]] = {}  # mutable-ok: what the caller wrote, the longer form of a name
    for label, spelling in entries:
        if spelling in said[0]:
            first.setdefault(label, spelling)
        if spelling in caller[0] and label in caller[1] and own.get(label, "") in spelling:
            own[label] = spelling
    chosen: Final = {**first, **own} if system_values else own
    return {label: value for label, value in chosen.items() if label != value and label in said[1]}


def _sendable(entry: _Entry) -> _Entry:
    text: Final = _CONTROL_CHARACTERS.sub(" ", entry.text).encode()[:_MAX_ENTRY_BYTES].decode(errors="ignore")
    return entry.model_copy(update={"text": text})


def _cut_point(text: str) -> int:
    """Where to end a part: after a line, else a sentence, else a word, in the second half of the limit."""
    for pattern in _BREAKS:
        ends = [match.end() for match in pattern.finditer(text, MAX_CHARS_PER_CALL // 2, MAX_CHARS_PER_CALL)]
        if ends:
            return ends[-1]
    return MAX_CHARS_PER_CALL


def _clear_cut(text: str, cut: int, values: Sequence[str]) -> int:
    """Moves a cut that falls inside a detected value back to where that value starts."""
    while starts := [
        start
        for start in (text.find(value, max(cut - len(value) + 1, 0), cut + len(value) - 1) for value in values)
        if 0 < start < cut
    ]:
        cut = min(starts)  # rebind-ok: moves left until no value is cut
    return cut


def _batches(pieces: Sequence[str]) -> Iterator[Sequence[str]]:
    start = 0  # rebind-ok: first piece of the open batch
    size = 0  # rebind-ok: length of the open batch once joined
    for index, piece in enumerate(pieces):
        alone = SEPARATOR.strip() in piece
        grown = size + len(piece) + (len(SEPARATOR) if index > start else 0)
        if index > start and (alone or grown > MAX_CHARS_PER_CALL):
            yield pieces[start:index]
            start, size = index, len(piece)
        else:
            size = grown
        if alone:
            yield pieces[start : index + 1]
            start, size = index + 1, 0
    if start < len(pieces):
        yield pieces[start:]


def _is_json_document(text: str) -> bool:
    if not text.lstrip().startswith(("{", "[")):
        return False
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def _character(match: re.Match[str]) -> str:
    decoded: Final = _JSON_STRING.validate_python(json.loads(f'"{match.group(0)}"'))
    return match.group(0) if decoded in '"\\' or not decoded.isprintable() else decoded


def _readable(text: str) -> str:
    """JSON escapes such as \\u00e3 hide a name from detection, so a JSON document is rewritten without them."""
    if "\\u" not in text:
        return text
    if not _is_json_document(text):
        return _ESCAPED_CHARACTER.sub(_character, text)
    return json.dumps(json.loads(text), ensure_ascii=False)


def _quote_bare_labels(document: str) -> str:
    return _JSON_STRING_OR_LABEL.sub(lambda match: match.group(1) or f'"{match.group(0)}"', document)


def _unescaped(value: str, plain_texts: str) -> str:
    if "\\" not in value or value in plain_texts:
        return value
    try:
        return _JSON_STRING.validate_json(f'"{value}"')
    except ValueError:
        return value


def _restore(text: str, values: Mapping[str, str]) -> str:
    return _LABEL.sub(lambda match: values.get(match.group(0), match.group(0)), text)


def _json_escaped(values: Mapping[str, str]) -> Mapping[str, str]:
    return MappingProxyType({label: json.dumps(value, ensure_ascii=False)[1:-1] for label, value in values.items()})


def _restore_any(text: str, values: Mapping[str, str]) -> str:
    return _restore(text, _json_escaped(values) if _is_json_document(text) else values)


async def _restore_all(values: Mapping[str, str], texts: Sequence[str]) -> Sequence[str]:
    return tuple(_restore_any(text, values) for text in texts)


async def _step(values: Mapping[str, str], text: str, carry: str, final: bool) -> tuple[str, str]:
    combined: Final = carry + text
    bracket: Final = combined.rfind("[")
    tail: Final = combined[bracket:]
    unfinished: Final = not final and bracket >= 0 and any(label != tail and label.startswith(tail) for label in values)
    cut: Final = bracket if unfinished else len(combined)
    return _restore(combined[:cut], values), combined[cut:]


def _expects_json(data: Mapping[str, object]) -> bool:
    options: Final = as_object(data.get("text"))
    declared: Final = (data.get("response_format"), options.get("format") if options else None)
    return any(str((as_object(entry) or {}).get("type", "")).startswith("json") for entry in declared)


def _text_slot(holder: object, name: str) -> Iterator[Slot]:
    value: Final = read_field(holder, name)
    if isinstance(value, str) and value:
        yield value, functools.partial(write_field, holder, name)


def _place(write: Callable[[str], None]) -> tuple[int, object]:
    """Where a slot writes to, so that no text is collected twice."""
    if not isinstance(write, functools.partial):
        return id(write), None
    holder: Final[object] = getattr(write.func, "__self__", None)
    arguments: Final[tuple[object, ...]] = write.args
    if holder is None:
        return id(arguments[0]), arguments[1]
    return id(holder), arguments[0]


def _held_slots(
    held: Sequence[tuple[MutableRequest, str, object]], data: MutableRequest, key_hash: str | None
) -> Iterator[Slot]:
    """The identifiers of a request, bar the key hash LiteLLM wrote into `user` itself."""
    for payload, name, _ in held:
        if payload is not data or name != "user" or key_hash is None:
            yield from _text_slot(payload, name)


def _skipped_keys(fields: MutableRequest, key: object, free: bool) -> frozenset[str] | None:
    """The protocol and binary keys of this object. None where it is free-form, so all of it is text."""
    kind: Final = fields.get("type")
    if not free and kind in ("thinking", "redacted_thinking"):
        return frozenset(fields)
    if not free and isinstance(key, str) and key in _KEYED_PARTS:
        return _ENVELOPE_KEYS.union(_KEYED_PARTS[key])
    if not free and isinstance(kind, str) and kind in _TYPED_PARTS:
        return _ENVELOPE_KEYS.union(_TYPED_PARTS[kind])
    if not free and key is None:
        return _ENVELOPE_KEYS.union(("name",) if "role" in fields else ())  # the shared walker reads names
    return None


def _children(node: object, key: object, free: bool) -> Iterator[tuple[object, object, bool, Callable[[object], None]]]:
    """What a JSON object or list holds: key, value, whether it is free-form and the write that replaces it."""
    fields: Final = as_object(node)
    if fields is not None:
        skipped: Final = _skipped_keys(fields, key, free)
        inline: Final = ("data",) if fields.get("type") == "base64" and "media_type" in fields else ()
        for name, value in fields.items():
            if name not in (inline if skipped is None else skipped):
                unread = skipped is None or name in _FREE_FORM_KEYS
                yield name, value, unread, functools.partial(fields.__setitem__, name)
        return
    entries: Final = as_array(node)
    if entries is None:
        return
    for index, value in enumerate(entries):
        yield key, value, free, functools.partial(entries.__setitem__, index)


def _entry_slots(entry: object) -> Iterator[tuple[bool, Slot]]:
    """Every string of a message or input item except protocol and binary fields, and whether it is a tool
    definition. What is not a known part is read as free-form JSON, so a new kind of block is hidden too.
    """
    pending: Final[list[tuple[object, object, bool, bool, int, int]]] = [  # mutable-ok: local queue
        (entry, None, False, False, 0, 0)
    ]
    cursor = 0  # rebind-ok: advances through the queue
    while cursor < len(pending):
        node, key, free, definition, lists, depth = pending[cursor]
        cursor += 1
        nested = lists + (not free and as_array(node) is not None)
        if nested > MAX_CONTENT_DEPTH or depth > MAX_JSON_DEPTH:
            raise RequestTooDeep("content")
        for name, value, unread, write in _children(node, key, free):
            private = definition or name == "tools"
            if isinstance(value, str) and value:
                yield private, (value, write)
            elif value:
                pending.append((value, name, unread, private, nested, depth + 1))


def _metadata_slots(data: MutableRequest) -> Iterator[Slot]:
    """The caller's own metadata, which reaches the provider. LiteLLM lists it in `requester_metadata`."""
    own: Final = as_object(data.get("metadata"))
    extra: Final = as_object(data.get("extra_body"))
    leaves: Final[list[Slot]] = []  # mutable-ok: the shared walker appends to it
    collect_json_leaves(extra.get("metadata") if extra else None, leaves, strict=True)
    for name in ("metadata", "litellm_metadata"):
        holder = as_object(data.get(name))
        requester = as_object(holder.get("requester_metadata")) if holder else None
        if requester is None:
            continue
        collect_json_leaves(requester, leaves, strict=True)
        for key, value in requester.items():
            if own is not None and own is not requester and own.get(key) == value:
                leaves.extend(_text_slot(own, key))
                collect_json_leaves(own[key], leaves, strict=True)
    yield from leaves


def _unwalked_slots(data: MutableRequest) -> tuple[Sequence[Slot], Sequence[Slot]]:
    """Text the shared walker leaves out, split like it: what the caller can see, and what they cannot."""
    visible: Final[list[Slot]] = []  # mutable-ok: the shared walkers append to it
    privileged: Final[list[Slot]] = []  # mutable-ok: the shared walkers append to it
    for payload in (data, as_object(data.get("extra_body"))):
        for name in ("stop", "stop_sequences"):
            privileged.extend(_text_slot(payload, name))
            collect_json_leaves(read_field(payload, name), privileged, strict=True)
        for tool in read_list(payload, "tools"):
            privileged.extend(_text_slot(tool, "server_description"))
        collect_json_leaves(read_field(payload, "documents"), visible, strict=True)
        for entry in (*read_list(payload, "messages"), *read_list(payload, "input")):
            of_system = read_field(entry, "role") in PRIVILEGED_ROLES
            for definition, slot in _entry_slots(entry):
                (privileged if of_system or definition else visible).append(slot)
    return tuple(visible), tuple(privileged)


def _message_slots(message: object) -> Iterator[Slot]:
    yield from _text_slot(message, "content")
    yield from _text_slot(message, "refusal")
    for call in read_list(message, "tool_calls"):
        yield from _text_slot(read_field(call, "function"), "arguments")
    yield from _text_slot(read_field(message, "function_call"), "arguments")


def _reply_slots(reply: object) -> Sequence[Slot]:
    slots: Final[list[Slot]] = []  # mutable-ok: the shared walkers append to it
    for block in read_list(reply, "content"):
        if read_field(block, "type") == "text":
            slots.extend(_text_slot(block, "text"))
        elif read_field(block, "type") == "tool_use":
            collect_json_leaves(read_field(block, "input"), slots)
    for item in read_list(reply, "output"):
        collect_response_item(item, slots)
    for choice in read_list(reply, "choices"):
        slots.extend(_text_slot(choice, "text"))
        slots.extend(_message_slots(read_field(choice, "message")))
    return tuple(slots)


def _extend(holder: object, name: str, text: str) -> None:
    write_field(holder, name, f"{read_field(holder, name) or ''}{text}")


def _append(choice: object, window: int | None, text: str) -> None:
    delta: Final = read_field(choice, "delta")
    if delta is None:
        _extend(choice, "text", text)
    elif window is None:
        _extend(delta, "content", text)
    elif window == _REFUSAL_WINDOW:
        _extend(delta, "refusal", text)
    elif window == _FUNCTION_CALL_WINDOW:
        function_call: Final = read_field(delta, "function_call")
        if function_call is None:
            write_field(delta, "function_call", {"name": None, "arguments": text})
        else:
            _extend(function_call, "arguments", text)
    else:
        calls: Final = read_list(delta, "tool_calls")
        call: Final = next((entry for entry in calls if read_field(entry, "index") == window), None)
        if call is None:
            write_field(delta, "tool_calls", [*calls, *continuation_delta(window, text)])
        else:
            _extend(read_field(call, "function"), "arguments", text)


def _single_choice_copy(chunk: object, index: int) -> object:
    copied: Final = detached(chunk)
    choices: Final = read_list(copied, "choices")
    choice: Final = next((entry for entry in choices if choice_index(entry) == index), choices[0])
    write_field(choice, "index", index)
    write_field(choice, "finish_reason", None)
    if read_field(choice, "delta") is None:
        write_field(choice, "text", "")
    else:
        write_field(choice, "delta", Delta())
    write_field(copied, "choices", [choice])
    if hasattr(copied, "usage"):
        delattr(copied, "usage")
    return copied


class _StreamRestorer:
    """Restores one streamed answer, holding back only an unfinished label per text, tool call, and choice."""

    def __init__(self, values: Mapping[str, str], json_reply: bool) -> None:
        arguments_step: Final = functools.partial(_step, _json_escaped(values))
        text_step: Final = arguments_step if json_reply else functools.partial(_step, values)
        self._text_step: Final = text_step
        self._arguments_step: Final = arguments_step
        self._sse: Final = AnthropicSSERestorer(text_step, arguments_step)
        self._events: Final = ResponsesStreamRestorer(
            text_step, functools.partial(_restore_all, values), arguments_step
        )
        self._carries: Final[dict[CarryKey, tuple[str, StreamStep]]] = {}  # mutable-ok: windows advance per chunk
        self._last: object = None

    async def feed(self, chunk: object) -> Sequence[object]:
        if isinstance(chunk, (bytes, str)):
            return await self._sse.feed(chunk)
        if responses_event_type(chunk) is not None:
            return await self._events.restore(detached(chunk))
        restored: Final = detached(chunk)
        for choice in read_list(restored, "choices"):
            await self._restore_choice(choice)
        if read_list(restored, "choices"):
            self._last = restored
        return (restored,)

    async def finish(self) -> Sequence[object]:
        native: Final = (*await self._sse.finish(), *await self._events.finish())
        held: Final = tuple(sorted((key for key, (carry, _) in self._carries.items() if carry), key=carry_sort_key))
        trailing: Final = tuple([await self._trailing(index) for index in dict.fromkeys(key[0] for key in held)])
        return (*native, *trailing)

    async def _trailing(self, index: int) -> object:
        chunk: Final = _single_choice_copy(self._last, index)
        await self._flush(read_list(chunk, "choices")[0])
        return chunk

    def _windows(self, choice: object) -> Iterator[tuple[CarryKey, object, str, StreamStep]]:
        index: Final = choice_index(choice)
        delta: Final = read_field(choice, "delta")
        if delta is None:
            yield (index, None), choice, "text", self._text_step
            return
        yield (index, None), delta, "content", self._text_step
        yield (index, _REFUSAL_WINDOW), delta, "refusal", self._text_step
        function_call: Final = read_field(delta, "function_call")
        yield (index, _FUNCTION_CALL_WINDOW), function_call, "arguments", self._arguments_step
        for call in read_list(delta, "tool_calls"):
            position = read_field(call, "index")
            if isinstance(position, int):
                yield (index, position), read_field(call, "function"), "arguments", self._arguments_step

    async def _restore_choice(self, choice: object) -> None:
        for key, holder, name, step in self._windows(choice):
            text = read_field(holder, name)
            if not isinstance(text, str) or not text:
                continue
            emitted, carry = await step(text, self._carries.get(key, ("", step))[0], False)
            self._carries[key] = (carry, step)
            write_field(holder, name, emitted)
        if read_field(choice, "finish_reason"):
            await self._flush(choice)

    async def _flush(self, choice: object) -> None:
        index: Final = choice_index(choice)
        for key in sorted((key for key in self._carries if key[0] == index), key=carry_sort_key):
            carry, step = self._carries.pop(key)
            if carry:
                text, _ = await step("", carry, True)
                _append(choice, key[1], text)


class OpamiProtectGuardrail(CustomGuardrail):
    """Replaces private details with labels before the model is called and restores them in the answer.

    Each call sends a text and the request's label table so far, which holds the real values, to the
    Opami Protect API. This process keeps the table until the answer is restored.
    """

    use_native_lifecycle_hooks: ClassVar[bool] = True

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        opami_model: str | None = None,
        async_handler: AsyncHTTPHandler | None = None,
        call_slots: asyncio.Semaphore | None = None,
        tables: InMemoryCache | None = None,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        guardrail_name: str = GUARDRAIL_NAME,
        event_hook: GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None = None,  # mutable-ok: parent's type
        default_on: bool = False,
        timeout: float | None = None,
        restore_system_values: bool = True,
    ) -> None:
        key: Final = api_key or os.environ.get("OPAMI_API_KEY")
        if not key:
            raise ValueError("Opami Protect needs an API key. Set `api_key` or the OPAMI_API_KEY environment variable.")
        self.api_key: Final = key
        self.api_base: Final = (api_base or os.environ.get("OPAMI_BASE_URL") or _DEFAULT_API_BASE).rstrip("/")
        address: Final = httpx.URL(self.api_base)
        if address.scheme != "https" and address.host not in _THIS_MACHINE:
            raise ValueError("Opami Protect needs an https `api_base`: the key and the texts must travel encrypted.")
        self.opami_model: Final = opami_model or _DEFAULT_MODEL
        self.restore_system_values: Final = restore_system_values
        self._ref_key: Final = f"{_REF_KEY}:{guardrail_name}"
        self.async_handler: Final = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback
        )
        self._call_slots: Final = call_slots or _CALL_SLOTS
        self._tables: Final = tables or InMemoryCache(max_size_in_memory=_MAX_TABLES, default_ttl=_TABLE_TTL_SECONDS)
        self._sleep: Final = sleep
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # the parent takes untyped kwargs
            guardrail_name=guardrail_name,
            supported_event_hooks=self.get_supported_event_hooks(),
            event_hook=event_hook,
            default_on=default_on,
            timeout=timeout,
        )

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:  # mutable-ok: parent's signature
        return [GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call]

    @staticmethod
    def get_config_model() -> type["OpamiProtectConfigModel"]:
        from litellm.types.proxy.guardrails.guardrail_hooks.opami_protect import OpamiProtectConfigModel

        return OpamiProtectConfigModel

    def _runs(self, data: MutableRequest, event: GuardrailEventHooks) -> bool:
        return self.should_run_guardrail(data=data, event_type=event) is True  # pyright: ignore[reportUnknownMemberType]  # takes the untyped request dict

    def _refusal(self, reason: str) -> GuardrailRaisedException:
        verbose_proxy_logger.warning("Opami Protect refused a request: %s", reason)
        return GuardrailRaisedException(
            guardrail_name=self.guardrail_name,
            message=f"Opami Protect: {reason}, so the request was not sent to the model.",
        )

    async def _post(self, body: Mapping[str, object], seconds: float) -> httpx.Response:
        while True:
            try:
                async with self._call_slots:
                    return await self.async_handler.post(
                        url=f"{self.api_base}/v1/detect",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json=body,
                        timeout=httpx.Timeout(seconds, connect=min(_CONNECT_TIMEOUT_SECONDS, seconds)),
                        follow_redirects=False,
                    )
            except httpx.HTTPStatusError as error:
                if error.response.status_code != 429:
                    raise
                asked: object = error.response.headers.get("Retry-After", "1")  # pyright: ignore[reportAny]  # httpx header
                seconds_asked = max(_SECONDS.validate_python(asked), _MIN_RETRY_WAIT_SECONDS)
                await self._sleep(min(seconds_asked, _MAX_RETRY_WAIT_SECONDS))

    async def _detect(self, text: str, table: _Table, seconds: float) -> tuple[str, _Table]:
        sent: Final = table.model_copy(update={"entries": tuple(map(_sendable, table.entries))})
        response: Final = await self._post(
            {
                "model": self.opami_model,
                "text": text,
                "output": "placeholders",
                "labels": sent.model_dump(mode="json", exclude_none=True),
            },
            seconds,
        )
        answer: Final = _Detected.model_validate_json(response.content)
        known: Final = frozenset((entry.placeholder, entry.text) for entry in sent.entries)
        added: Final = tuple(entry for entry in answer.labels.entries if (entry.placeholder, entry.text) not in known)
        return answer.placeholder_text, _Table(language=answer.labels.language, entries=(*table.entries, *added))

    async def _detect_batch(self, batch: Sequence[str], table: _Table, seconds: float) -> tuple[Sequence[str], _Table]:
        if len(batch) > 1:
            joined, joined_table = await self._detect(SEPARATOR.join(batch), table, seconds)
            parts: Final = tuple(joined.split(SEPARATOR))
            if len(parts) == len(batch):
                return parts, joined_table
        hidden: Final[list[str]] = []  # mutable-ok: one result per piece, in order
        carried = table  # rebind-ok: each call extends the table of the one before
        for piece in batch:
            text, carried = await self._detect(piece, carried, seconds) if piece.strip() else (piece, carried)
            hidden.append(text)
        return tuple(hidden), carried

    async def _split(self, text: str, table: _Table, seconds: float) -> tuple[Sequence[str], _Table]:
        """Cuts a long text into parts. The text around each cut is checked first, so no value is cut in two."""
        parts: Final[list[str]] = []  # mutable-ok: one part per cut
        rest = text  # rebind-ok: shrinks by one part per cut
        carried = table  # rebind-ok: each check extends it
        while len(rest) > MAX_CHARS_PER_CALL:
            cut = _cut_point(rest)
            _, carried = await self._detect(rest[cut - _SEAM_CHARS : cut + _SEAM_CHARS], carried, seconds)
            cut = _clear_cut(rest, cut, tuple(entry.text for entry in carried.entries))
            parts.append(rest[:cut])
            rest = rest[cut:]
        return (*parts, rest), carried

    async def _detect_all(
        self, texts: Sequence[str], typed: Sequence[str], seconds: float
    ) -> tuple[Sequence[str], Sequence[tuple[str, str]]]:
        table = _Table(  # rebind-ok: carried from one call to the next
            entries=tuple(_Entry(placeholder=label, text=label) for label in typed)
        )
        pieces: Final[list[tuple[int, str]]] = []  # mutable-ok: the parts of every text, in order
        for index, text in enumerate(texts):
            parts, table = await self._split(text, table, seconds)
            pieces.extend((index, part) for part in parts)
        hidden: Final[list[str]] = []  # mutable-ok: one result per piece, in order
        for batch in _batches(tuple(piece for _, piece in pieces)):
            done, table = await self._detect_batch(batch, table, seconds)
            hidden.extend(done)
        owned: Final = itertools.groupby(zip(pieces, hidden), key=lambda pair: pair[0][0])
        joined: Final = tuple("".join(part for _, part in group) for _, group in owned)
        return joined, tuple((entry.placeholder, entry.text) for entry in table.entries)

    async def _detect_within_time(self, texts: Sequence[str]) -> tuple[Sequence[str], Sequence[tuple[str, str]]]:
        typed: Final = tuple(dict.fromkeys(itertools.chain.from_iterable(map(_LABEL.findall, texts))))
        seconds: Final = self.timeout if isinstance(self.timeout, (int, float)) else _DEFAULT_TIMEOUT_SECONDS
        try:
            return await asyncio.wait_for(self._detect_all(texts, typed, seconds), seconds)
        except httpx.HTTPStatusError as error:
            raise self._refusal(f"the API answered with status {error.response.status_code}") from None
        except (asyncio.TimeoutError, litellm.Timeout, httpx.TimeoutException):
            raise self._refusal("the API stayed busy or did not answer in time") from None
        except Exception:  # noqa: BLE001  # fail closed: any other failure must refuse the request
            raise self._refusal("the API could not be reached or its answer could not be read") from None

    def _locate(
        self, data: MutableRequest, key_hash: str | None
    ) -> tuple[Sequence[Slot], Sequence[Slot], Sequence[Slot]]:
        """The texts of a request: identifiers and metadata, what only the application wrote, what the caller sees."""
        payloads: Final = tuple(payload for payload in (data, as_object(data.get("extra_body"))) if payload)
        held: Final = tuple(
            (payload, name, payload.pop(name))
            for payload, name in itertools.product(payloads, _IDENTIFIERS)
            if name in payload
        )
        try:
            visible, privileged = locate_request_texts(data)
            other_visible, other_privileged = _unwalked_slots(data)
            metadata: Final = tuple(_metadata_slots(data))
        except RequestTooDeep:
            raise self._refusal("the request nests text too deep to check") from None
        finally:
            for payload, name, value in held:
                payload[name] = value
        identifiers: Final = tuple(_held_slots(held, data, key_hash))
        taken: Final = {_place(write) for _, write in (*visible, *privileged, *metadata)}
        return (
            (*identifiers, *metadata),
            (*privileged, *(slot for slot in other_privileged if _place(slot[1]) not in taken)),
            (*visible, *(slot for slot in other_visible if _place(slot[1]) not in taken)),
        )

    async def _hide(self, data: MutableRequest, user_api_key_dict: UserAPIKeyAuth, call_type: str) -> Mapping[str, str]:
        key_hash: Final = _stamped_user(data, user_api_key_dict)
        try:
            if call_type not in _CHECKED_CALL_TYPES:
                raise self._refusal(
                    "it does not check this route, only chat completions, messages, responses and completions"
                )
            return await self._hide_texts(data, key_hash)
        except BaseException:
            _withhold(data, key_hash)
            raise

    async def _hide_texts(self, data: MutableRequest, key_hash: str | None) -> Mapping[str, str]:
        """Writes the labelled texts into `data` and returns what may be restored in the answer."""
        sealed, privileged, visible = self._locate(data, key_hash)
        slots: Final = (*privileged, *sealed, *visible)
        if not slots:
            return MappingProxyType({})
        texts: Final = tuple(_readable(text) for text, _ in slots)
        replaced, entries = await self._detect_within_time(texts)
        checked: Final = tuple(map(self._checked, texts, replaced))
        for (_, write), text, replacement in zip(slots, texts, checked):
            if replacement != text:
                write(replacement)
        _update_logged_copies(data)
        shown: Final = len(privileged) + len(sealed)
        values: Final = _restorable(
            entries,
            (
                SEPARATOR.join((*texts[: len(privileged)], *texts[shown:])),
                SEPARATOR.join((*checked[: len(privileged)], *checked[shown:])),
            ),
            (SEPARATOR.join(texts[shown:]), SEPARATOR.join(checked[shown:])),
            self.restore_system_values,
        )
        plain: Final = SEPARATOR.join(text for text in texts if not _is_json_document(text))
        return MappingProxyType({label: _unescaped(value, plain) for label, value in values.items()})

    def _checked(self, original: str, replacement: str) -> str:
        if replacement == original or not _is_json_document(original):
            return replacement
        repaired: Final = _quote_bare_labels(replacement)
        if not _is_json_document(repaired):
            raise self._refusal("hiding a value would break a JSON text")
        return repaired

    def _table(self, data: Mapping[str, object]) -> Mapping[str, str] | None:
        metadata: Final = as_object(data.get("litellm_metadata"))
        ref: Final = metadata.get(self._ref_key) if metadata else None
        if not isinstance(ref, str):
            return None
        found: Final[object] = self._tables.get_cache(ref)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # untyped cache
        return found.values if isinstance(found, _Issued) else None

    def _drop_ref(self, data: Mapping[str, object]) -> object:
        metadata: Final = as_object(data.get("litellm_metadata"))
        return metadata.pop(self._ref_key, None) if metadata else None

    def _forget(self, data: Mapping[str, object]) -> None:
        ref: Final = self._drop_ref(data)
        if isinstance(ref, str):
            self._tables.delete_cache(ref)

    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: "DualCache",
        data: MutableRequest,
        call_type: str,
    ) -> MutableRequest:
        if not self._runs(data, GuardrailEventHooks.pre_call):
            return data
        if call_type not in _CHECKED_CALL_TYPES and _ONLY_READS.search(call_type):
            return data
        self._drop_ref(data)
        values: Final = await self._hide(data, user_api_key_dict, call_type)
        if values and self._runs(data, GuardrailEventHooks.post_call):
            ref: Final = uuid.uuid4().hex
            self._tables.set_cache(ref, _Issued(values))  # pyright: ignore[reportUnknownMemberType]  # untyped cache
            metadata: Final = data.setdefault("litellm_metadata", {})
            if isinstance(metadata, dict):
                metadata[self._ref_key] = ref
        return data

    async def async_post_call_success_hook(
        self,
        data: MutableRequest,
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
    ) -> object:
        if not self._runs(data, GuardrailEventHooks.post_call):
            return response
        values: Final = self._table(data)
        if values is None:
            return response
        reply: Final = detached(response)
        for text, write in _reply_slots(reply):
            write(_restore_any(text, values))
        self._forget(data)
        return reply

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterable[object],
        request_data: MutableRequest,
    ) -> AsyncGenerator[object, None]:
        runs: Final = self._runs(request_data, GuardrailEventHooks.post_call)
        values: Final = self._table(request_data) if runs else None
        if values is None:
            async for chunk in response:
                yield chunk
            return
        restorer: Final = _StreamRestorer(values, _expects_json(request_data))
        try:
            async for chunk in response:
                for item in await restorer.feed(chunk):
                    yield item
            for item in await restorer.finish():
                yield item
        finally:
            self._forget(request_data)

    async def async_post_call_failure_hook(
        self,
        request_data: MutableRequest,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self._forget(request_data)

    async def async_post_call_success_deployment_hook(
        self,
        request_data: MutableRequest,
        response: LLMResponseTypes,
        call_type: CallTypes | None,
    ) -> None:
        # LiteLLM caches what this hook returns, so restoring here would cache one caller's values for the next.
        return None
