import asyncio
import base64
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
        "metadata",
        "litellm_metadata",
        "litellm_call_id",
        "litellm_logging_obj",
        "proxy_server_request",
        "secret_fields",
    )
)
_LITELLM_IDS: Final = frozenset(("litellm_trace_id", "litellm_session_id"))
_SPEND_ROW_KEYS: Final = frozenset(
    ("endpoint", "inherited_tags", "litellm_api_version", "litellm_received_at", "requester_ip_address")
)
# Fields in LiteLLM's registries whose text does reach the model: in the prompt it builds, or from `extra_body`.
_SENT_ON_PARAMS: Final = frozenset(
    (
        "assistant_continue_message",
        "bos_token",
        "custom_prompt_dict",
        "eos_token",
        "final_prompt_value",
        "initial_prompt_value",
        "litellm_system_prompt",
        "metadata",
        "prompt_variables",
        "roles",
        "user_continue_message",
    )
)
# A caller may only name configured models here. Anything else is refused, not walked.
_FALLBACK_KEYS: Final = ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks")
_SEALED: Final = 0  # identifiers and metadata: never restored
_PRIVILEGED: Final = 1  # what only the application wrote
_VISIBLE: Final = 2  # what the caller sees: replies, tool calls and tool results
_USER: Final = 3  # what the user typed
_USER_KEYS: Final = frozenset(("input", "prompt", "suffix"))  # typed by the user where no role says otherwise
# No break inside a word. Scripts written without spaces (Thai, Lao, Myanmar, Khmer, Chinese, Japanese) are exempt.
_SPACED_LETTER: Final = r"[^\W\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u2e80-\U0003ffff]"
_WORD_BREAK: Final = rf"(?!(?<={_SPACED_LETTER})(?={_SPACED_LETTER}))"
_CALLER_KEYS: Final = frozenset(("contents", "documents", "input", "messages", "prediction", "query"))
_OPAQUE: Final = re.compile(r"[A-Za-z0-9+/_-]{32,}={0,2}")
_BINARY_MEDIA: Final = re.compile(
    r"image/(bmp|gif|heic|heif|jpeg|jpg|png|tiff|webp)|audio/(aac|flac|m4a|mp3|mp4|mpeg|ogg|opus|pcm16|wav|webm)"
    r"|application/pdf"
)
_MIN_BINARY_CHARS: Final = 64


@dataclass(frozen=True, slots=True)
class _Shape:
    """A known object of a request: its protocol values, and the shape of what its other keys hold.

    A protocol key starting with `~` is skipped where its value is a long opaque blob, with `^` where
    it is binary media, and with `!` always, whatever it holds: it is a credential or a server address.
    A key with no shape holds free-form JSON, where every string is text.
    """

    protocol: frozenset[str]
    holds: Mapping[str, str]


def _shape(protocol: str, holds: Mapping[str, str] = MappingProxyType({})) -> _Shape:
    return _Shape(frozenset(protocol.split()), holds)


def _each(types: str, shape: _Shape) -> Mapping[str, _Shape]:
    return MappingProxyType(dict.fromkeys(types.split(), shape))


# The shapes a position names. In a "message" or "part" position the object's `type` decides, see `_TYPED`.
_SHAPES: Final[Mapping[str, _Shape]] = MappingProxyType(
    {
        "request": _shape(
            "conversation include modalities model previous_response_id reasoning_effort service_tier "
            "tool_choice truncation",
            {
                "mcp_servers": "mcp_server",
                "audio": "options",
                "cache_control": "options",
                "extra_body": "request",
                "litellm_metadata": "metadata",
                "metadata": "metadata",
                "functions": "function",
                "input": "message",
                "messages": "message",
                "prompt": "prompt_reference",
                "reasoning": "options",
                "response_format": "format",
                "stream_options": "options",
                "system": "part",
                "text": "text_options",
                "thinking": "options",
                "tool_choice": "tool",
                "tools": "tool",
            },
        ),
        "message": _shape(
            "id role status tool_call_id type",
            {
                "audio": "stored_audio",
                "content": "part",
                "function_call": "function",
                "provider_specific_fields": "provider",
                "thinking_blocks": "part",
                "tool_calls": "tool",
            },
        ),
        "tool": _shape(
            "id index name server_label type !authorization !authorization_token !headers !server_url",
            {
                "cache_control": "options",
                "custom": "function",
                "function": "function",
                "provider_specific_fields": "provider",
            },
        ),
        "mcp_server": _shape("name type !authorization_token !headers !url"),
        "function": _shape("name", {"provider_specific_fields": "provider"}),
        "options": _shape("effort format summary ttl type voice"),
        "text_options": _shape("verbosity", {"format": "format"}),
        "format": _shape("name type", {"json_schema": "format"}),
        "prompt_reference": _shape("id version"),
        "media": _shape("detail format ^data ^url"),
        "file_reference": _shape("file_id format ^file_data"),
        "stored_audio": _shape("id"),
        "provider": _shape("~thought_signature ~thought_signatures"),
    }
)
_TYPED: Final[Mapping[str, _Shape]] = MappingProxyType(
    {
        **_each(
            "input_text output_text reasoning_text refusal summary_text text",
            _shape("type", {"annotations": "part", "cache_control": "options", "citations": "part"}),
        ),
        **_each(
            "bash_code_execution_tool_result code_execution_tool_result mcp_tool_result search_result "
            "text_editor_code_execution_tool_result tool_result tool_search_tool_result web_fetch_tool_result "
            "web_search_tool_result",
            _shape("tool_use_id type", {"cache_control": "options", "citations": "options", "content": "part"}),
        ),
        **_each("server_tool_use tool_use", _shape("id name type", {"cache_control": "options"})),
        **_each("custom_tool_call function_call", _shape("call_id id name status type")),
        **_each(
            "apply_patch_call_output computer_call_output custom_tool_call_output function_call_output "
            "local_shell_call_output shell_call_output",
            _shape("call_id id status type", {"output": "part"}),
        ),
        **_each("apply_patch_call computer_call local_shell_call shell_call", _shape("call_id id status type")),
        **_each("file_search_call web_search_call", _shape("id status type")),
        **_each(
            "char_location container_file_citation content_block_location file_citation page_location "
            "search_result_location url_citation",
            _shape("container_id file_id type"),
        ),
        "base64": _shape("media_type type ^data"),
        "code_interpreter_call": _shape("container_id id status type", {"outputs": "part"}),
        "compaction": _shape("id type ~encrypted_content"),
        "computer_screenshot": _shape("file_id type ^image_url"),
        "content": _shape("type", {"content": "part"}),
        "document": _shape("type", {"cache_control": "options", "citations": "options", "source": "part"}),
        "file": _shape("file_id type", {"file": "file_reference"}),
        "image": _shape("type", {"cache_control": "options", "source": "part"}),
        "image_generation_call": _shape("id status type ~result"),
        "image_url": _shape("type ^image_url", {"cache_control": "options", "image_url": "media"}),
        "input_audio": _shape("type", {"input_audio": "media"}),
        "input_file": _shape("file_id type ^file_data ^file_url"),
        "input_image": _shape("detail file_id type ^image_url"),
        "item_reference": _shape("id type"),
        "logs": _shape("type"),
        "mcp_approval_request": _shape("id name server_label type"),
        "mcp_approval_response": _shape("approval_request_id id type"),
        "mcp_call": _shape("approval_request_id id name server_label status type"),
        "mcp_list_tools": _shape("id server_label type", {"tools": "tool"}),
        "mcp_tool_use": _shape("id name server_name type"),
        "message": _SHAPES["message"],
        "reasoning": _shape("id status type ~encrypted_content", {"content": "part", "summary": "part"}),
        "redacted_thinking": _shape("type ~data"),
        "thinking": _shape("type ~signature"),
        "url": _shape("media_type type ^url"),
        "web_search_result": _shape("type ~encrypted_content"),
        "web_search_result_location": _shape("type ~encrypted_index"),
    }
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


def _update_logged_copies(data: MutableRequest, *, refused: bool = False) -> None:
    """LiteLLM keeps its own copy of the request body and of the prompt for spend records and logging tools."""
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    refresh_proxy_server_request_body_snapshot(data, guardrails_applied=True)
    logging_obj: Final = data.get("litellm_logging_obj")
    logged: Final = data.get("messages") or data.get("input") or data.get("prompt")
    messages: Final = logged if isinstance(logged, str) else as_array(logged)
    if isinstance(logging_obj, Logging) and (messages or refused):
        # a route with `contents` or `query` logs a prompt the body has no `messages` for
        logging_obj.update_messages(messages or _WITHHELD)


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
    """An empty value in place of one the caller sent, which takes everything nested in it along."""
    if isinstance(value, str):
        return _WITHHELD
    if isinstance(value, (list, tuple)):
        return []
    if isinstance(value, dict):
        return {}
    return None if isinstance(value, (int, float)) and not isinstance(value, bool) else value


def _stamped(holder: Mapping[str, object]) -> bool:
    """Whether this is the metadata LiteLLM wrote into. A caller cannot set these keys."""
    return any(key.startswith("user_api_key") for key in holder)


def _withhold_metadata(data: MutableRequest) -> None:
    """Leaves in metadata only what LiteLLM stamps itself, in the holder it stamped."""
    from litellm.proxy.litellm_pre_call_utils import (
        _is_proxy_owned_metadata_key,  # pyright: ignore[reportPrivateUsage]  # the keys no caller can set
    )

    for name in ("metadata", "litellm_metadata"):
        holder = as_object(data.get(name))
        if holder is None:
            continue
        if not _stamped(holder):
            holder.clear()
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
        if name in kept or (name in _LITELLM_IDS and _is_uuid(value)):
            continue
        data[name] = shapes.get(name, _emptied(value))  # rebind-ok: LiteLLM logs this same object
    snapshot: Final = as_object(data.get("proxy_server_request"))
    if snapshot is not None and "headers" in snapshot:
        snapshot["headers"] = {}
    _withhold_metadata(data)
    _update_logged_copies(data, refused=True)


def _is_uuid(value: object) -> bool:
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _typed(text: str, spellings: Sequence[str]) -> str | None:
    """The spelling that stands first in `text` as words of its own, the longest where two start together."""
    found: Final = tuple(
        (match.start(), -len(spelling), spelling)
        for spelling in spellings
        if (match := re.search(f"{_WORD_BREAK}{re.escape(spelling)}{_WORD_BREAK}", text))
    )
    return min(found)[2] if found else None


def _restorable(
    entries: Sequence[tuple[str, str]],
    said: Sequence[tuple[str, str]],
    system: tuple[str, str],
    system_values: bool,
) -> Mapping[str, str]:
    """What each label goes back to: the user's spelling, else another one the caller saw.

    `said` holds what the user typed and then what else the caller sees, `system` what only the application
    wrote, each as sent and as hidden. `system_values` decides about values only the latter holds.
    """
    spellings: Final[dict[str, list[str]]] = {}  # mutable-ok: the spellings of each label, in order
    for label, spelling in entries:
        spellings.setdefault(label, []).append(spelling)
    chosen: Final[dict[str, str]] = {}  # mutable-ok: filled label by label
    for label, known in spellings.items():
        typed = (_typed(plain, known) for plain, hidden in said if label in hidden)
        fallback = (spelling for spelling in known if system_values and spelling in system[0] and label in system[1])
        value = next(filter(None, itertools.chain(typed, fallback)), label)
        if value != label:
            chosen[label] = value
    return chosen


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


def _configured_models(team_id: str | None) -> frozenset[str]:
    """The model groups and aliases this proxy's router serves, none where it has no router."""
    from litellm.proxy.proxy_server import llm_router

    if llm_router is None:
        return frozenset()
    registry: Final = llm_router.registry()
    return frozenset((*registry.names(team_id=team_id), *registry.aliases()))


def _are_models(value: object, models: frozenset[str]) -> bool:
    entries: Final = as_array(value)
    return entries is not None and all(isinstance(entry, str) and entry in models for entry in entries)


def _maps_model_groups(value: object, models: frozenset[str]) -> bool:
    groups: Final = as_object(value)
    return groups is not None and all(
        group in models and _are_models(targets, models) for group, targets in groups.items()
    )


def _names_models_only(value: object, models: frozenset[str]) -> bool:
    """Whether a fallback setting names configured models only: names, or model groups mapped to lists of them."""
    if value is None:
        return True
    if isinstance(value, str):
        return value in models
    entries: Final = as_array(value)
    if entries is None:
        return _maps_model_groups(value, models)
    return all(entry in models if isinstance(entry, str) else _maps_model_groups(entry, models) for entry in entries)


def _declared_binary(fields: Mapping[str, object], name: str, value: str) -> tuple[str, str]:
    """The media type and payload of a value sent as a base64 data URL or beside its media type."""
    if value.startswith("data:"):
        url: Final = value.removeprefix("data:").partition(";base64,")
        return (url[0], url[2]) if url[1] else ("", "")
    if name == "data" and ("media_type" in fields or "format" in fields):
        return str(fields.get("media_type") or f"audio/{fields.get('format')}"), value
    return "", ""


def _is_binary(fields: Mapping[str, object], name: str, value: str) -> bool:
    """Strictly decodable base64 with a binary media type, too long to be a word someone typed."""
    media, payload = _declared_binary(fields, name, value)
    if len(payload) < _MIN_BINARY_CHARS or not _BINARY_MEDIA.fullmatch(media):
        return False
    try:
        base64.b64decode(payload, validate=True)
    except ValueError:
        return False
    return True


def _is_protocol(fields: Mapping[str, object], name: str, value: object, protocol: frozenset[str]) -> bool:
    """Whether this value stays as sent and is never read, at a position where `protocol` applies."""
    if f"!{name}" in protocol:
        return True
    if isinstance(value, str):
        opaque: Final = f"~{name}" in protocol and _OPAQUE.fullmatch(value) is not None
        media: Final = f"^{name}" in protocol and _is_binary(fields, name, value)
        return name in protocol or opaque or media
    entries: Final = as_array(value)
    return name in protocol and entries is not None and all(isinstance(entry, str) for entry in entries)


@functools.cache
def _secret_params() -> frozenset[str]:
    """The credential, endpoint and callback fields of a request, from LiteLLM's own registries."""
    from litellm.litellm_core_utils.clientside_credential_handler import clientside_credential_keys
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        _supported_callback_params,  # pyright: ignore[reportPrivateUsage]  # the one list of callback variables
    )
    from litellm.proxy.auth.auth_utils import (
        _BANNED_REQUEST_BODY_PARAMS,  # pyright: ignore[reportPrivateUsage]  # credentials and endpoints
    )
    from litellm.proxy.litellm_pre_call_utils import (
        _TEAM_CALLBACK_LIST_FIELDS,  # pyright: ignore[reportPrivateUsage]  # success_callback and its kin
    )
    from litellm.types.router import CredentialLiteLLMParams

    return frozenset(
        itertools.chain(
            _FALLBACK_KEYS,  # model names only, checked on their own
            clientside_credential_keys,
            CredentialLiteLLMParams.model_fields,
            _supported_callback_params,
            _BANNED_REQUEST_BODY_PARAMS,
            _TEAM_CALLBACK_LIST_FIELDS,
        )
    )


@functools.cache
def _control_params() -> frozenset[str]:
    """Headers, server credentials and the proxy's own copies of a request. Refused inside `extra_body`."""
    from litellm.types.utils import secret_bearing_wif_litellm_params, server_owned_wif_litellm_params

    return frozenset(
        itertools.chain(
            server_owned_wif_litellm_params,
            secret_bearing_wif_litellm_params,
            ("default_headers", "extra_headers", "extra_query", "headers", "provider_specific_header"),
            ("proxy_server_request", "secret_fields"),
        )
    )


@functools.cache
def _owned_params() -> frozenset[str]:
    """The fields LiteLLM keeps to itself at the root of a request and does not send on."""
    from litellm.proxy.litellm_pre_call_utils import (
        _UNTRUSTED_ROOT_CONTROL_FIELDS,  # pyright: ignore[reportPrivateUsage]  # control fields
    )
    from litellm.types.router import GenericLiteLLMParams
    from litellm.types.utils import all_litellm_params

    registries: Final = itertools.chain(
        all_litellm_params, GenericLiteLLMParams.model_fields, _UNTRUSTED_ROOT_CONTROL_FIELDS
    )
    return frozenset(registries) - _SENT_ON_PARAMS | _secret_params() | _control_params()


def _callback_params() -> frozenset[str]:
    """The callback variables, which LiteLLM also reads out of metadata."""
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        _supported_callback_params,  # pyright: ignore[reportPrivateUsage]  # the one list of callback variables
    )

    return frozenset(_supported_callback_params)


def _shape_of(fields: Mapping[str, object], position: str | None) -> _Shape | None:
    """The shape of an object standing in this position. None where it is free-form."""
    if position == "metadata":  # LiteLLM reads callback secrets out of metadata
        return _Shape(frozenset(f"!{name}" for name in _callback_params()), MappingProxyType({}))
    if position not in ("message", "part"):
        return None if position is None else _SHAPES[position]
    kind: Final = fields.get("type")
    if isinstance(kind, str) and kind in _TYPED:
        return _TYPED[kind]
    return _SHAPES["message"] if position == "message" and kind is None else None


def _sink_of(name: str, position: str | None, sink: int) -> int:
    """Who wrote the text under this key, which decides whether a value may be restored from it."""
    if position == "request":
        if name in ("litellm_metadata", "metadata", "safety_identifier", "user"):
            return _SEALED
        if name in _USER_KEYS:
            return _USER
        return _VISIBLE if name in _CALLER_KEYS else _PRIVILEGED
    if name == "tools" and sink != _SEALED:
        return _PRIVILEGED
    return _VISIBLE if position is None and name in ("const", "enum") and sink == _PRIVILEGED else sink


@dataclass(frozen=True, slots=True)
class _Node:
    value: object
    write: Callable[[object], None] | None  # None for signed text, which cannot be rewritten
    position: str | None
    sink: int


def _written_by(fields: Mapping[str, object], position: str | None, sink: int) -> int:
    """Who wrote what this object holds, by its role or by the kind of part it is."""
    kind: Final = str(fields.get("type") or "")
    if position == "message":
        role: Final = fields.get("role")
        if role in PRIVILEGED_ROLES:
            return _PRIVILEGED
        return _USER if role == "user" or (role is None and kind in ("", "message")) else _VISIBLE
    return _VISIBLE if sink == _USER and kind.endswith(("_output", "_result")) else sink


def _children(node: _Node, skipped: frozenset[str] = frozenset()) -> Iterator[_Node]:
    """What an object or a list holds, without the protocol values."""
    fields: Final = as_object(node.value)
    if fields is None:
        entries: Final = as_array(node.value)
        if entries is None:
            return
        for index, value in enumerate(entries):
            yield _Node(value, functools.partial(entries.__setitem__, index), node.position, node.sink)
        return
    shape: Final = _shape_of(fields, node.position)
    role: Final = fields.get("role") if node.position == "message" else None
    named: Final = frozenset(("name",)) if role in ("function", "tool") else frozenset[str]()
    protocol: Final = named if shape is None else shape.protocol | named
    holds: Final[Mapping[str, str]] = MappingProxyType({}) if shape is None else shape.holds
    sink: Final = _written_by(fields, node.position, node.sink)
    signed: Final = shape is not None and fields.get("type") == "thinking"
    secret: Final = _secret_params() if node.position == "request" else skipped  # in `extra_body` and fallbacks too
    for name, value in fields.items():
        if name not in skipped and name not in secret and not _is_protocol(fields, name, value, protocol):
            write = None if signed and name == "thinking" else functools.partial(fields.__setitem__, name)
            yield _Node(value, write, holds.get(name), _sink_of(name, node.position, sink))


def _strings(node: _Node, lists: int = 0, depth: int = 0) -> Iterator[_Node]:
    """Every string under this node, in the order of the request. Both bounds keep the recursion shallow."""
    if isinstance(node.value, str):
        if node.value:
            yield node
        return
    nested: Final = lists + (node.position is not None and as_array(node.value) is not None)
    if nested > MAX_CONTENT_DEPTH or depth > MAX_JSON_DEPTH:
        raise RequestTooDeep("content")
    for child in _children(node):
        yield from _strings(child, nested, depth + 1)


def _metadata_nodes(data: MutableRequest) -> Iterator[_Node]:
    """The caller's own metadata, which reaches the provider. LiteLLM lists it in `requester_metadata`."""
    own: Final = as_object(data.get("metadata"))
    secret: Final = _callback_params()
    for name in ("metadata", "litellm_metadata"):
        holder = as_object(data.get(name))
        if holder is None:
            continue
        if not _stamped(holder):
            yield from _children(_Node(holder, None, None, _SEALED), secret)
            continue
        requester = as_object(holder.get("requester_metadata"))
        if requester is None:
            continue
        yield from _children(_Node(requester, None, None, _SEALED), secret)
        if own is not None and own is not requester and _stamped(own):
            unsent = frozenset(key for key in own if key not in requester or own[key] != requester[key])
            yield from _children(_Node(own, None, None, _SEALED), unsent | secret)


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

    def _keep_signed(self, _: str) -> None:
        raise self._refusal("a value to hide stands in a signed thinking block")

    def _locate(self, data: MutableRequest, key_hash: str | None) -> Sequence[tuple[int, str, Callable[[str], None]]]:
        """Every text of a request and who wrote it: the application's first, the caller's in request order."""
        # `user` holding the key hash is LiteLLM's own stamp; metadata is read by `_metadata_nodes`
        stamped: Final = ("metadata",) if key_hash is None else ("metadata", "user")
        skipped: Final = _owned_params().union(stamped)
        request: Final = _Node(data, None, "request", _PRIVILEGED)
        try:
            roots: Final = itertools.chain(_children(request, skipped), _metadata_nodes(data))
            found: Final = tuple(itertools.chain.from_iterable(map(_strings, roots)))
        except RequestTooDeep:
            raise self._refusal("the request nests text too deep to check") from None
        order: Final = (_PRIVILEGED, _SEALED, _VISIBLE)
        return tuple(
            (node.sink, str(node.value), node.write or self._keep_signed)
            for node in sorted(found, key=lambda node: order.index(min(node.sink, _VISIBLE)))
        )

    def _check_request_form(self, data: MutableRequest, team_id: str | None) -> None:
        """Refuses the rare forms that would need a walk of their own, before anything reaches the API."""
        extra: Final = as_object(data.get("extra_body"))
        refused: Final = sorted((_control_params() | {"extra_body"}).intersection(extra or ()))
        if refused:
            raise self._refusal(f"it does not take `extra_body.{refused[0]}`")
        models: Final = _configured_models(team_id)
        payloads: Final = (data, extra) if extra else (data,)
        for payload, name in itertools.product(payloads, _FALLBACK_KEYS):
            if not _names_models_only(payload.get(name), models):
                raise self._refusal("it takes fallbacks only as models this proxy has configured")

    async def _hide(self, data: MutableRequest, user_api_key_dict: UserAPIKeyAuth, call_type: str) -> Mapping[str, str]:
        key_hash: Final = _stamped_user(data, user_api_key_dict)
        try:
            if call_type not in _CHECKED_CALL_TYPES:
                raise self._refusal(
                    "it does not check this route, only chat completions, messages, responses and completions"
                )
            self._check_request_form(data, user_api_key_dict.team_id)
            return await self._hide_texts(data, key_hash)
        except BaseException:
            _withhold(data, key_hash)
            raise

    async def _hide_texts(self, data: MutableRequest, key_hash: str | None) -> Mapping[str, str]:
        """Writes the labelled texts into `data` and returns what may be restored in the answer."""
        slots: Final = self._locate(data, key_hash)
        if not slots:
            return MappingProxyType({})
        texts: Final = tuple(_readable(text) for _, text, _ in slots)
        replaced, entries = await self._detect_within_time(texts)
        checked: Final = tuple(map(self._checked, texts, replaced))
        for (_, _, write), text, replacement in zip(slots, texts, checked):
            if replacement != text:
                write(replacement)
        _update_logged_copies(data)
        written: Final = MappingProxyType(
            {
                sink: (
                    SEPARATOR.join(text for (by, _, _), text in zip(slots, texts) if by == sink),
                    SEPARATOR.join(text for (by, _, _), text in zip(slots, checked) if by == sink),
                )
                for sink in (_PRIVILEGED, _VISIBLE, _USER)
            }
        )
        values: Final = _restorable(
            entries, (written[_USER], written[_VISIBLE]), written[_PRIVILEGED], self.restore_system_values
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
