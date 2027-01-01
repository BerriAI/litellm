import contextvars
import copy
import fnmatch
import json
import math
import os
import posixpath
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache, partial
from itertools import chain
from string import Formatter
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

import httpx
from fastapi import HTTPException
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    DEFAULT_ADVISORY_MESSAGE,
    CustomGuardrail,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.guardrail_translation.utils import (
    effective_skip_system_message_for_guardrail,
    effective_skip_tool_message_for_guardrail,
    filter_messages_by_skip_flags,
    merge_guardrailed_scoped_messages,
    stream_item_field,
    stream_item_items,
)
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails._content_utils import (
    _coerce_input_to_messages,
    _iter_text_parts_in_content,
    apply_redacted_messages_back,
    has_non_string_content,
)
from litellm.responses.litellm_completion_transformation.compaction_items import (
    input_items,
)
from litellm.responses.litellm_completion_transformation.reasoning_items import (
    thinking_block_texts,
    with_thinking_text,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.guardrails import GuardrailEventHooks, LitellmParams
from litellm.types.llms.openai import AllMessageValues, ResponsesAPIResponse
from litellm.types.proxy.guardrails.guardrail_hooks.lakera_ai_v2 import (
    LakeraAIBreakdownItem,
    LakeraAIRequest,
    LakeraAIResponse,
)
from litellm.types.utils import CallTypes, CallTypesLiteral, GuardrailStatus, ModelResponse

if TYPE_CHECKING:
    from litellm.types.utils import LLMResponseTypes


_DECODED_JSON: Final = TypeAdapter(object)
_ERROR_BODY: Final = TypeAdapter(dict[str, object])
_REPEATED_SLASHES: Final = re.compile(r"/+")
_VALID_FALLBACK_ON_ERROR: Final[frozenset[str]] = frozenset({"block", "allow"})
_RESPONSES_TOOL_OUTPUT_TYPES: Final[frozenset[str]] = frozenset({"function_call_output", "custom_tool_call_output"})
_PATH_ARGUMENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "path",
        "paths",
        "file",
        "files",
        "filepath",
        "file_path",
        "file_paths",
        "filepaths",
        "filename",
        "file_name",
        "dir",
        "dir_path",
        "directory",
        "directory_path",
        "folder",
        "notebook_path",
        "target_path",
        "source_path",
        "destination_path",
    }
)
_PATH_ARGUMENT_SUFFIXES: Final[tuple[str, ...]] = (
    "_path",
    "_paths",
    "_file",
    "_files",
    "_dir",
    "_directory",
)
_EXCLUDED_PATH_ARGUMENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "cwd",
        "workdir",
        "working_dir",
        "working_directory",
        "work_dir",
        "work_directory",
    }
)
_COMMAND_ARGUMENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "command",
        "cmd",
        "script",
        "shell",
        "shell_command",
        "bash",
    }
)
_STANDARD_REQUEST_METADATA_KEYS: Final[tuple[str, ...]] = (
    "user_id",
    "end_user_id",
    "team_id",
    "org_id",
    "key_alias",
    "session_id",
    "trace_id",
    "request_id",
    "model",
)
_SENSITIVE_METADATA_SUBSTRINGS: Final[tuple[str, ...]] = (
    "api_key",
    "authorization",
    "token",
    "secret",
    "password",
    "credential",
    "cookie",
    "headers",
)
_MAX_PATH_EXTRACT_DEPTH: Final = 16

_current_user_api_key: Final[contextvars.ContextVar[UserAPIKeyAuth | None]] = contextvars.ContextVar(
    "lakera_v2_current_user_api_key", default=None
)


@dataclass(frozen=True, slots=True)
class _ToolCallMetadata:
    name: str | None
    arguments: object
    ambiguous: bool = False


@dataclass(frozen=True, slots=True)
class _ScannedMessage:
    message: Mapping[str, str]
    original_message_index: int | None = None


def _normalize_pattern_sequence(patterns: Sequence[str] | None) -> tuple[str, ...] | None:
    if patterns is None:
        return None
    if isinstance(patterns, str):
        raise TypeError("Pattern setting must be a sequence of strings, not a single string.")
    normalized: Final = tuple(str(item) for item in patterns if str(item).strip())
    return normalized or None


def _normalize_metadata_pass_through(
    value: bool | Sequence[str] | None,
) -> bool | tuple[str, ...] | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        raise TypeError("metadata_pass_through must be a boolean or a sequence of metadata key names.")
    return tuple(str(item) for item in value)


def _normalize_tool_path(raw_path: str) -> str | None:
    """Normalize a tool argument path using POSIX rules. Returns None on blank/null-byte paths."""
    if "\x00" in raw_path:
        return None
    stripped: Final = raw_path.strip()
    if not stripped:
        return None
    collapsed: Final = _REPEATED_SLASHES.sub("/", stripped.replace("\\", "/"))
    normalized: Final = posixpath.normpath(collapsed)
    return _REPEATED_SLASHES.sub("/", normalized)


def _is_unsafe_relative_path(normalized_path: str) -> bool:
    return normalized_path == ".." or normalized_path.startswith("../")


@lru_cache(maxsize=256)
def _compile_path_glob(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX path glob (supporting ``**``, ``*``, and ``?``) into a full-match regex."""
    normalized_pattern: Final = _REPEATED_SLASHES.sub("/", pattern.replace("\\", "/"))
    parts: Final[list[str]] = []  # mutable-ok: builds regex fragments sequentially inside cached compiler
    idx = 0  # rebind-ok: cursor advancing across glob pattern characters
    length: Final = len(normalized_pattern)
    while idx < length:
        if normalized_pattern.startswith("/**/", idx):
            parts.append("/(?:.*/)?")
            idx += 4
        elif normalized_pattern.startswith("**/", idx):
            parts.append("(?:.*/)?")
            idx += 3
        elif idx + 3 == length and normalized_pattern.startswith("/**", idx):
            parts.append("(?:/.*)?")
            idx += 3
        elif normalized_pattern.startswith("**", idx):
            parts.append(".*")
            idx += 2
        elif normalized_pattern[idx] == "*":
            parts.append("[^/]*")
            idx += 1
        elif normalized_pattern[idx] == "?":
            parts.append("[^/]")
            idx += 1
        else:
            parts.append(re.escape(normalized_pattern[idx]))
            idx += 1
    return re.compile(r"\A" + "".join(parts) + r"\Z")


def _path_glob_matches(normalized_path: str, pattern: str) -> bool:
    return _compile_path_glob(pattern).match(normalized_path) is not None


def _is_path_argument_key(key: str) -> bool:
    lowered: Final = key.lower()
    if lowered in _EXCLUDED_PATH_ARGUMENT_KEYS:
        return False
    return lowered in _PATH_ARGUMENT_KEYS or lowered.endswith(_PATH_ARGUMENT_SUFFIXES)


def _reject_duplicate_json_keys(
    pairs: Sequence[tuple[str, object]],
) -> dict[str, object]:  # mutable-ok: json.loads object_pairs_hook must return a dict
    parsed: Final[dict[str, object]] = dict(pairs)  # mutable-ok: owned object_pairs_hook dict
    if len(parsed) != len(pairs):
        raise ValueError("Duplicate keys in tool call JSON arguments")
    return parsed


def _extract_path_value(value: object, depth: int) -> tuple[tuple[str, ...], bool, bool]:
    if depth > _MAX_PATH_EXTRACT_DEPTH:
        return (), True, False
    if value is None:
        return (), False, False
    if isinstance(value, str):
        normalized: Final = _normalize_tool_path(value)
        return ((), True, False) if normalized is None else ((normalized,), False, False)
    if isinstance(value, Mapping):
        return _extract_paths_from_mapping(value, depth + 1)
    if isinstance(value, list):
        collected: Final[list[str]] = []  # mutable-ok: accumulates normalized paths from list items
        ambiguous = False  # rebind-ok: records whether any item failed path validation
        has_command = False  # rebind-ok: records whether any nested mapping carries a command argument
        for item in value:
            if item is None:
                ambiguous = True
            else:
                item_paths, item_ambiguous, item_cmd = _extract_path_value(item, depth + 1)
                collected.extend(item_paths)
                ambiguous = ambiguous or item_ambiguous
                has_command = has_command or item_cmd
        return tuple(collected), ambiguous, has_command
    return (), True, False


def _extract_nested_non_path_value(value: object, depth: int) -> tuple[tuple[str, ...], bool, bool]:
    if depth > _MAX_PATH_EXTRACT_DEPTH:
        return (), True, False
    if isinstance(value, Mapping):
        return _extract_paths_from_mapping(value, depth + 1)
    if isinstance(value, list):
        collected: Final[list[str]] = []  # mutable-ok: accumulates paths from nested lists
        ambiguous = False  # rebind-ok: tracks ambiguity across nested list items
        has_command = False  # rebind-ok: tracks command keys inside nested list items
        for item in value:
            if isinstance(item, (Mapping, list)):
                nested_paths, nested_ambiguous, nested_cmd = _extract_nested_non_path_value(item, depth + 1)
                collected.extend(nested_paths)
                ambiguous = ambiguous or nested_ambiguous
                has_command = has_command or nested_cmd
        return tuple(collected), ambiguous, has_command
    return (), False, False


def _extract_paths_from_mapping(
    obj: Mapping[object, object],
    depth: int,
) -> tuple[tuple[str, ...], bool, bool]:
    if depth > _MAX_PATH_EXTRACT_DEPTH:
        return (), True, False
    collected: Final[list[str]] = []  # mutable-ok: accumulates normalized paths across nested dict keys
    ambiguous = False  # rebind-ok: tracks whether any path value failed validation
    has_command = False  # rebind-ok: tracks whether any command/script execution key is present
    for raw_key, value in obj.items():
        if not isinstance(raw_key, str):
            continue
        lowered_key = raw_key.lower()
        if lowered_key in _COMMAND_ARGUMENT_KEYS and value is not None:
            has_command = True
        if _is_path_argument_key(raw_key):
            paths, value_ambiguous, value_cmd = _extract_path_value(value, depth)
            collected.extend(paths)
            ambiguous = ambiguous or value_ambiguous
            has_command = has_command or value_cmd
        elif isinstance(value, (Mapping, list)):
            nested_paths, nested_ambiguous, nested_cmd = _extract_nested_non_path_value(value, depth)
            collected.extend(nested_paths)
            ambiguous = ambiguous or nested_ambiguous
            has_command = has_command or nested_cmd
    return tuple(collected), ambiguous, has_command


def _extract_tool_paths(arguments: object) -> tuple[tuple[str, ...], bool, bool]:
    """Return ``(normalized_paths, is_ambiguous, has_command_arg)`` extracted from tool call arguments."""
    if arguments is None:
        return (), False, False
    if isinstance(arguments, str):
        if not arguments.strip():
            return (), False, False
        try:
            parsed: Final = _DECODED_JSON.validate_python(
                json.loads(arguments, object_pairs_hook=_reject_duplicate_json_keys)
            )
        except (ValueError, RecursionError):
            return (), True, False
        if not isinstance(parsed, Mapping):
            return (), True, False
        return _extract_paths_from_mapping(parsed, depth=0)
    if isinstance(arguments, Mapping):
        return _extract_paths_from_mapping(arguments, depth=0)
    return (), True, False


def _iter_message_tool_calls(messages: object) -> tuple[tuple[object, object, object], ...]:
    if not isinstance(messages, list):
        return ()
    found: Final[list[tuple[object, object, object]]] = []  # mutable-ok: collects assistant tool calls in order
    for message in messages:
        if not isinstance(message, Mapping) or str(message.get("role") or "").lower() != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if not isinstance(call, Mapping):
                    continue
                function = call.get("function")
                if isinstance(function, Mapping):
                    found.append((call.get("id"), function.get("name"), function.get("arguments")))
                else:
                    found.append((call.get("id"), call.get("name"), call.get("arguments")))
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping) and block.get("type") in ("tool_use", "server_tool_use"):
                    found.append((block.get("id"), block.get("name"), block.get("input")))
    return tuple(found)


def _iter_responses_tool_calls(input_value: object) -> tuple[tuple[object, object, object], ...]:
    found: Final[list[tuple[object, object, object]]] = []  # mutable-ok: collects Responses tool calls in order
    for item in input_items(input_value):
        if not isinstance(item, Mapping):
            continue
        item_type = item.get("type")
        if item_type == "function_call":
            found.append((item.get("call_id") or item.get("id"), item.get("name"), item.get("arguments")))
        elif item_type == "custom_tool_call":
            found.append((item.get("call_id") or item.get("id"), item.get("name"), item.get("input")))
    return tuple(found)


def _build_tool_call_index(data: Mapping[str, object]) -> Mapping[str, _ToolCallMetadata]:
    """Index assistant tool calls by ``tool_call_id`` / ``tool_use_id`` / ``call_id``.

    Only assistant-originated tool calls (and Responses ``function_call`` /
    ``custom_tool_call`` items) are indexed so user messages cannot spoof
    tool metadata to evade scanning. Duplicate IDs with conflicting metadata
    are marked ambiguous and fail closed.
    """
    index: Final[dict[str, _ToolCallMetadata]] = {}  # mutable-ok: built once per request and returned as MappingProxy
    for call_id, name, arguments in (
        *_iter_message_tool_calls(data.get("messages")),
        *_iter_responses_tool_calls(data.get("input")),
    ):
        if not isinstance(call_id, str) or not call_id:
            continue
        resolved_name = name if isinstance(name, str) and name else None
        candidate = _ToolCallMetadata(name=resolved_name, arguments=arguments, ambiguous=resolved_name is None)
        existing = index.get(call_id)
        if existing is None:
            index[call_id] = candidate
        elif existing != candidate:
            index[call_id] = _ToolCallMetadata(name=None, arguments=None, ambiguous=True)
    return MappingProxyType(index)


def _should_scan_tool_result(
    tool_call_id: object,
    tool_call_index: Mapping[str, _ToolCallMetadata],
    scan_tool_results_matching: Sequence[str] | None,
    skip_tool_result_paths_matching: Sequence[str] | None,
    scan_tool_result_paths_matching: Sequence[str] | None,
) -> bool:
    """Decide whether a single tool result must be scanned (fail closed on any ambiguity)."""
    if (
        scan_tool_results_matching is None
        and skip_tool_result_paths_matching is None
        and scan_tool_result_paths_matching is None
    ):
        return True
    if not isinstance(tool_call_id, str) or not tool_call_id:
        return True
    call_meta: Final = tool_call_index.get(tool_call_id)
    if call_meta is None or call_meta.ambiguous or not call_meta.name:
        return True

    # Explicit tool-name scan matches take precedence over path allowlists.
    if scan_tool_results_matching is not None and any(
        fnmatch.fnmatchcase(call_meta.name, pattern) for pattern in scan_tool_results_matching
    ):
        return True

    if skip_tool_result_paths_matching is not None or scan_tool_result_paths_matching is not None:
        paths, paths_ambiguous, has_command_arg = _extract_tool_paths(call_meta.arguments)
        if paths_ambiguous or any(_is_unsafe_relative_path(path) for path in paths):
            return True
        if scan_tool_result_paths_matching and any(
            _path_glob_matches(path, pattern)
            for path in paths
            for pattern in scan_tool_result_paths_matching  # comprehension-ok: small pattern list per tool call
        ):
            return True
        if skip_tool_result_paths_matching is not None:
            if has_command_arg or not paths:
                return True
            all_allowed: Final = all(
                any(_path_glob_matches(path, pattern) for pattern in skip_tool_result_paths_matching) for path in paths
            )
            return not all_allowed

    return scan_tool_results_matching is None


def _non_empty_call_type(value: object) -> str | None:
    if isinstance(value, CallTypes):
        return value.value
    if isinstance(value, str):
        stripped: Final = value.strip()
        return stripped or None
    return None


def _resolve_call_type(call_type: object, data: Mapping[str, object]) -> str | None:
    """Resolve call type strictly from trusted internal sources (never untrusted caller metadata)."""
    litellm_meta: Final = data.get("litellm_metadata")
    candidates: Final = (
        call_type,
        getattr(data.get("litellm_logging_obj"), "call_type", None),
        litellm_meta.get("call_type") if isinstance(litellm_meta, Mapping) else None,
    )
    return next((resolved for value in candidates if (resolved := _non_empty_call_type(value)) is not None), None)


def _is_safe_metadata_key(key: str) -> bool:
    lowered: Final = key.lower()
    return not any(substr in lowered for substr in _SENSITIVE_METADATA_SUBSTRINGS)


def _scalar_metadata_value(value: object) -> str | int | float | bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str) and value:
        return value
    return None


def _first_present_scalar(*candidates: object) -> str | int | float | bool | None:
    for candidate in candidates:
        scalar = _scalar_metadata_value(candidate)
        if scalar is not None:
            return scalar
    return None


def _extract_request_metadata(
    request_data: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth | None,
    pass_through: bool | Sequence[str] | None,
) -> Mapping[str, object]:
    if not pass_through:
        return {}
    litellm_meta_raw: Final = request_data.get("litellm_metadata")
    litellm_meta: Final[Mapping[str, object]] = litellm_meta_raw if isinstance(litellm_meta_raw, Mapping) else {}
    meta_raw: Final = request_data.get("metadata")
    meta: Final[Mapping[str, object]] = meta_raw if isinstance(meta_raw, Mapping) else {}
    req_meta_raw: Final = litellm_meta.get("requester_metadata") or meta.get("requester_metadata")
    req_meta: Final[Mapping[str, object]] = req_meta_raw if isinstance(req_meta_raw, Mapping) else {}

    standard_values: Final[Mapping[str, object]] = {
        "user_id": _first_present_scalar(
            getattr(user_api_key_dict, "user_id", None),
            litellm_meta.get("user_api_key_user_id"),
            meta.get("user_api_key_user_id"),
            request_data.get("user"),
        ),
        "end_user_id": _first_present_scalar(
            getattr(user_api_key_dict, "end_user_id", None),
            litellm_meta.get("user_api_key_end_user_id"),
            meta.get("user_api_key_end_user_id"),
            request_data.get("user"),
        ),
        "team_id": _first_present_scalar(
            getattr(user_api_key_dict, "team_id", None),
            litellm_meta.get("user_api_key_team_id"),
            meta.get("user_api_key_team_id"),
        ),
        "org_id": _first_present_scalar(
            getattr(user_api_key_dict, "org_id", None),
            litellm_meta.get("user_api_key_org_id"),
            meta.get("user_api_key_org_id"),
        ),
        "key_alias": _first_present_scalar(
            getattr(user_api_key_dict, "key_alias", None),
            litellm_meta.get("user_api_key_alias"),
            meta.get("user_api_key_alias"),
        ),
        "session_id": _first_present_scalar(
            request_data.get("litellm_session_id"),
            litellm_meta.get("session_id"),
            litellm_meta.get("litellm_session_id"),
            meta.get("session_id"),
            meta.get("litellm_session_id"),
            req_meta.get("session_id"),
            req_meta.get("litellm_session_id"),
        ),
        "trace_id": _first_present_scalar(
            request_data.get("litellm_trace_id"),
            litellm_meta.get("trace_id"),
            litellm_meta.get("litellm_trace_id"),
            meta.get("trace_id"),
            meta.get("litellm_trace_id"),
            req_meta.get("trace_id"),
            req_meta.get("litellm_trace_id"),
        ),
        "request_id": _first_present_scalar(
            request_data.get("litellm_call_id"),
            litellm_meta.get("request_id"),
            litellm_meta.get("litellm_call_id"),
            meta.get("request_id"),
            meta.get("litellm_call_id"),
        ),
        "model": _first_present_scalar(request_data.get("model")),
    }

    keys: Final[Sequence[str]] = _STANDARD_REQUEST_METADATA_KEYS if pass_through is True else pass_through
    resolved: Final[dict[str, object]] = {}  # mutable-ok: builds forwarded metadata dict once per request
    for key in keys:
        if not key or not _is_safe_metadata_key(key):
            continue
        if key in standard_values:
            value = standard_values[key]
        else:
            value = _first_present_scalar(litellm_meta.get(key), meta.get(key), req_meta.get(key))
        if value is not None:
            resolved[key] = value
    return resolved


_DETECTOR_CATEGORY_PHRASES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "prompt_injection": "a potential prompt injection attempt",
        "prompt_attack": "a potential prompt injection attempt",
        "pii": "personally identifiable information",
        "moderated_content": "policy-violating content",
    }
)


def _lakera_error_reason(response: httpx.Response) -> str:
    """Lakera's error body without its per-response request id, so repeats of one failure read the same."""
    try:
        body: Final = _ERROR_BODY.validate_python(response.json())
    except ValueError:
        return response.text
    if "request_id" not in body:
        return response.text
    return json.dumps({key: value for key, value in body.items() if key != "request_id"}, separators=(",", ":"))


def humanize_lakera_block_reasons(breakdown: Sequence[LakeraAIBreakdownItem] | None) -> str:
    """
    Turn a Lakera v2 ``breakdown`` list into a plain-language reason string
    suitable for an advisory message shown to the LLM (e.g. "a potential
    prompt injection attempt, personally identifiable information").

    Falls back to a generic phrase when breakdown is empty or every detected
    detector_type is unrecognized.
    """
    if not breakdown:
        return "a content safety concern"

    categories: Final = (
        (item.get("detector_type") or "").split("/")[0] for item in breakdown if item.get("detected", False)
    )
    phrases: Final = tuple(
        dict.fromkeys(
            _DETECTOR_CATEGORY_PHRASES.get(category) or category.replace("_", " ")
            for category in categories
            if category
        )
    )
    return ", ".join(phrases) if phrases else "a content safety concern"


def _template_uses_reason_placeholder(template: str) -> bool:
    """True if ``template`` has a real ``{reason}`` format field, not just the
    literal substring -- an escaped ``{{reason}}`` contains the substring but
    formats to a literal "{reason}", never substituting the actual value."""
    return any(field_name == "reason" for _, field_name, _, _ in Formatter().parse(template))


def _pre_masking_scope_indices(
    guardrail: "LakeraAIGuardrail",
    messages: Sequence[object],
) -> tuple[int, ...]:
    """Indices into ``messages`` that mask-in-place can safely target: has
    non-empty string content, and survives the same skip_system_message_in_guardrail
    / skip_tool_message_in_guardrail scoping ``filter_messages_by_skip_flags``
    applies. Content is guaranteed to already be a plain string here -- masking
    is only attempted when ``has_non_string_content(data)`` is False.

    Preserved in original order, so it lines up positionally with the
    ``messages_for_lakera`` list _build_lakera_inspection_messages/skip-filtering
    produces from the same input: both apply the identical "has text" and
    "not skipped by role" predicates over the same original sequence. Role
    comparison is lowercased to match filter_messages_by_skip_flags's own
    normalization (via its _message_role helper) -- an uppercase-cased
    "System"/"TOOL" role must be excluded by both or the two lists disagree
    on length and the caller's strict positional zip raises."""
    skip_system: Final = effective_skip_system_message_for_guardrail(guardrail)
    skip_tool: Final = effective_skip_tool_message_for_guardrail(guardrail)
    return tuple(
        idx
        for idx, message in enumerate(messages)
        if isinstance(message, dict)
        and isinstance(message.get("content"), str)
        and message["content"]
        and not (skip_system and str(message.get("role") or "").lower() == "system")
        and not (skip_tool and str(message.get("role") or "").lower() == "tool")
    )


def _apply_redacted_messages_back_preserving_fields(
    guardrail: "LakeraAIGuardrail",
    data: dict[str, object],  # mutable-ok: writes the redacted result back into the caller's request dict in place
    redacted_messages: Sequence[AllMessageValues],
    scope_indices: Sequence[int] | None = None,
) -> None:
    """Write masked content back to ``data["messages"]`` without losing fields
    the synthetic role/content-only ``redacted_messages`` never carried (e.g. a
    tool message's tool_call_id, an assistant message's tool_calls, name,
    cache_control). Falls back to the shared, wholesale-replacing
    apply_redacted_messages_back when ``data["messages"]`` isn't a list (a pure
    Responses-API ``input`` string, with no chat messages to merge into)."""
    original_messages: Final = data.get("messages")
    if not isinstance(original_messages, list):
        redacted_list: Final = list(redacted_messages)
        apply_redacted_messages_back(data, redacted_list)
        return
    resolved_scope_indices: Final = (
        tuple(scope_indices) if scope_indices is not None else _pre_masking_scope_indices(guardrail, original_messages)
    )
    guardrailed_scoped: Final = tuple(
        {
            **original_messages[original_idx],
            "content": redacted["content"],
        }
        for original_idx, redacted in zip(resolved_scope_indices, redacted_messages, strict=True)
    )
    data["messages"] = merge_guardrailed_scoped_messages(
        full_messages=original_messages,
        scoped_indices=resolved_scope_indices,
        guardrailed_scoped=guardrailed_scoped,  # pyright: ignore[reportArgumentType]  # plain dicts satisfy AllMessageValues's TypedDict shape at runtime
    )


def _has_combined_messages_and_input(data: Mapping[str, object]) -> bool:
    """True if ``data`` carries both ``messages`` and ``input``.
    build_inspection_messages flattens both into one synthetic list, so
    mask-in-place would write input-derived content into data["messages"]
    (and vice versa) even when a message dropped for having no text
    coincidentally keeps the raw message count unchanged."""
    return isinstance(data.get("messages"), list) and data.get("input") is not None


def _has_responses_instructions(guardrail: "LakeraAIGuardrail", data: Mapping[str, object]) -> bool:
    """True if ``data`` carries a Responses-API ``instructions`` field that
    Lakera actually inspected. _build_lakera_inspection_messages includes
    ``instructions`` as a synthetic system message so Lakera can inspect it,
    but apply_redacted_messages_back has no path to rewrite
    ``data["instructions"]`` -- masking here would either leave unredacted
    content in the real instructions field the model reads, or write a
    redacted duplicate into data["messages"] instead, which the Responses
    API never consumes.

    When skip_system_message_in_guardrail excludes that synthetic system
    message before it ever reaches Lakera, none of this applies: Lakera never
    saw ``instructions``, so it can't have flagged anything there, and
    forcing a hard block anyway would defeat the whole point of the skip
    flag for a response that only carries PII in the (maskable) non-system
    content."""
    instructions: Final = data.get("instructions")
    return (
        isinstance(instructions, str)
        and bool(instructions)
        and not effective_skip_system_message_for_guardrail(guardrail)
    )


def _breakdown_has_pii_violation(lakera_response: LakeraAIResponse | None) -> bool:
    """True if any PII-category detector fired, regardless of whether other,
    non-PII detectors (prompt injection, moderated content) also fired.
    Unlike ``_is_only_pii_violation``, this doesn't require PII to be the
    *only* thing detected -- it's used to decide whether masking/blocking is
    even relevant at all before advisory mode's own logic runs."""
    if not lakera_response:
        return False
    breakdown: Final = lakera_response.get("breakdown") or ()
    return any(
        item.get("detected", False) and (item.get("detector_type") or "").startswith("pii/") for item in breakdown
    )


def _unmaskable_reason(
    guardrail: "LakeraAIGuardrail",
    data: dict[str, object],
    lakera_response: LakeraAIResponse | None,
) -> str | None:
    """Why a PII-only violation on ``data`` can't be masked in place, or None when it can."""
    if has_non_string_content(data):
        return "multimodal content, masking would drop the image/audio parts"
    if _has_combined_messages_and_input(data):
        return "messages and input are both present, so the write-back is positionally ambiguous"
    if "messages" in data and not isinstance(data.get("messages"), list):
        return "a messages key that isn't a list, so there's nothing to merge the redacted content into"
    if not _has_responses_instructions(guardrail, data):
        return "no write-back path for the redacted content"
    if not (lakera_response or {}).get("payload"):
        return "Lakera reported no locations to redact, so payload=true is likely off"
    return None


def _extract_anthropic_content_entries(
    role: str,
    content: Sequence[object],
    tool_call_index: Mapping[str, _ToolCallMetadata],
    scan_tool_results_matching: Sequence[str] | None,
    skip_tool_result_paths_matching: Sequence[str] | None,
    scan_tool_result_paths_matching: Sequence[str] | None,
) -> tuple[_ScannedMessage, ...]:
    """Flatten a message whose list content includes Anthropic ``tool_result`` blocks.

    Non-tool blocks stay under ``role`` while each scanned ``tool_result`` block
    is emitted as ``role: "tool"`` in document order so Lakera sees accurate role
    boundaries and ``skip_tool_message_in_guardrail`` can skip them cleanly.
    """
    entries: Final[list[_ScannedMessage]] = []  # mutable-ok: preserves document order across interleaved content blocks
    pending_parts: Final[list[object]] = []  # mutable-ok: batches adjacent non-tool blocks before flushing

    def _flush_pending() -> None:
        if not pending_parts:
            return
        text: Final = "\n".join(_iter_text_parts_in_content(pending_parts))
        pending_parts.clear()
        if text:
            entries.append(_ScannedMessage(message={"role": role, "content": text}, original_message_index=None))

    for part in content:
        if isinstance(part, Mapping) and part.get("type") == "tool_result":
            _flush_pending()
            if not _should_scan_tool_result(
                part.get("tool_use_id"),
                tool_call_index,
                scan_tool_results_matching,
                skip_tool_result_paths_matching,
                scan_tool_result_paths_matching,
            ):
                continue
            tool_text = "\n".join(_iter_text_parts_in_content(part.get("content")))
            if tool_text:
                entries.append(_ScannedMessage(message={"role": "tool", "content": tool_text}))
        else:
            pending_parts.append(part)
    _flush_pending()
    return tuple(entries)


def _build_message_entries(
    messages: object,
    tool_call_index: Mapping[str, _ToolCallMetadata],
    scan_tool_results_matching: Sequence[str] | None,
    skip_tool_result_paths_matching: Sequence[str] | None,
    scan_tool_result_paths_matching: Sequence[str] | None,
) -> tuple[_ScannedMessage, ...]:
    if not isinstance(messages, list):
        return ()
    entries: Final[list[_ScannedMessage]] = []  # mutable-ok: builds message entries in conversation order
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user")
        content = message.get("content")
        if role.lower() == "tool":
            if not _should_scan_tool_result(
                message.get("tool_call_id"),
                tool_call_index,
                scan_tool_results_matching,
                skip_tool_result_paths_matching,
                scan_tool_result_paths_matching,
            ):
                continue
        elif isinstance(content, list) and any(
            isinstance(part, Mapping) and part.get("type") == "tool_result" for part in content
        ):
            entries.extend(
                _extract_anthropic_content_entries(
                    role=role,
                    content=content,
                    tool_call_index=tool_call_index,
                    scan_tool_results_matching=scan_tool_results_matching,
                    skip_tool_result_paths_matching=skip_tool_result_paths_matching,
                    scan_tool_result_paths_matching=scan_tool_result_paths_matching,
                )
            )
            continue
        text = "\n".join(_iter_text_parts_in_content(content))
        if text:
            entries.append(
                _ScannedMessage(
                    message={"role": role, "content": text},
                    original_message_index=idx if isinstance(content, str) else None,
                )
            )
    return tuple(entries)


def _build_input_entries(
    input_value: object,
    tool_call_index: Mapping[str, _ToolCallMetadata],
    scan_tool_results_matching: Sequence[str] | None,
    skip_tool_result_paths_matching: Sequence[str] | None,
    scan_tool_result_paths_matching: Sequence[str] | None,
) -> tuple[_ScannedMessage, ...]:
    if input_value is None:
        return ()
    if isinstance(input_value, str):
        return (_ScannedMessage(message={"role": "user", "content": input_value}),) if input_value else ()
    entries: Final[list[_ScannedMessage]] = []  # mutable-ok: builds Responses input entries in order
    for item in input_items(input_value):
        if isinstance(item, Mapping) and item.get("type") in _RESPONSES_TOOL_OUTPUT_TYPES and "output" in item:
            if not _should_scan_tool_result(
                item.get("call_id") or item.get("id"),
                tool_call_index,
                scan_tool_results_matching,
                skip_tool_result_paths_matching,
                scan_tool_result_paths_matching,
            ):
                continue
            output_text = "\n".join(_iter_text_parts_in_content(item.get("output")))
            if output_text:
                entries.append(
                    _ScannedMessage(message={"role": str(item.get("role") or "tool"), "content": output_text})
                )
            continue
        for coerced in _coerce_input_to_messages([item]):
            coerced_text = "\n".join(_iter_text_parts_in_content(coerced.get("content")))
            if coerced_text:
                entries.append(
                    _ScannedMessage(message={"role": str(coerced.get("role") or "user"), "content": coerced_text})
                )
    return tuple(entries)


def _build_lakera_inspection_entries(
    data: Mapping[str, object],
    *,
    scan_tool_results_matching: Sequence[str] | None = None,
    skip_tool_result_paths_matching: Sequence[str] | None = None,
    scan_tool_result_paths_matching: Sequence[str] | None = None,
) -> tuple[_ScannedMessage, ...]:
    """Build Lakera inspection messages alongside their source index in ``data["messages"]``."""
    instructions: Final = data.get("instructions")
    leading: Final[tuple[_ScannedMessage, ...]] = (
        (_ScannedMessage(message={"role": "system", "content": instructions}),)
        if isinstance(instructions, str) and instructions
        else ()
    )
    filtering_tool_results: Final = (
        scan_tool_results_matching is not None
        or skip_tool_result_paths_matching is not None
        or scan_tool_result_paths_matching is not None
    )
    tool_call_index: Final[Mapping[str, _ToolCallMetadata]] = (
        _build_tool_call_index(data) if filtering_tool_results else {}
    )
    return (
        *leading,
        *_build_message_entries(
            messages=data.get("messages"),
            tool_call_index=tool_call_index,
            scan_tool_results_matching=scan_tool_results_matching,
            skip_tool_result_paths_matching=skip_tool_result_paths_matching,
            scan_tool_result_paths_matching=scan_tool_result_paths_matching,
        ),
        *_build_input_entries(
            input_value=data.get("input"),
            tool_call_index=tool_call_index,
            scan_tool_results_matching=scan_tool_results_matching,
            skip_tool_result_paths_matching=skip_tool_result_paths_matching,
            scan_tool_result_paths_matching=scan_tool_result_paths_matching,
        ),
    )


def _build_lakera_inspection_messages(
    data: Mapping[str, object],
    *,
    scan_tool_results_matching: Sequence[str] | None = None,
    skip_tool_result_paths_matching: Sequence[str] | None = None,
    scan_tool_result_paths_matching: Sequence[str] | None = None,
) -> list[dict[str, str]]:  # mutable-ok: public helper returns plain message list matching build_inspection_messages
    """Like build_inspection_messages, but also covers the Responses-API
    ``instructions`` field, Anthropic ``tool_result`` blocks, and optional
    selective tool-result filtering.

    Kept local to Lakera rather than folded into the shared
    _content_utils.build_inspection_messages helper: doing that once made
    ``instructions`` visible to every guardrail sharing that helper (AIM,
    presidio, bedrock, ...), but only Lakera has a masking-safety-guard
    (_has_responses_instructions) accounting for apply_redacted_messages_back
    having no write-back path for data["instructions"] -- other guardrails
    would have silently mishandled a PII/redaction hit found there."""
    entries: Final = _build_lakera_inspection_entries(
        data,
        scan_tool_results_matching=scan_tool_results_matching,
        skip_tool_result_paths_matching=skip_tool_result_paths_matching,
        scan_tool_result_paths_matching=scan_tool_result_paths_matching,
    )
    return [dict(entry.message) for entry in entries]


_NativeText: TypeAlias = tuple[Callable[[object], None], str]


def _write_field(block: object, field: str, text: object) -> None:
    if isinstance(block, dict):
        block[field] = text  # rebind-ok: masking rewrites the served response's text block in place
        return
    setattr(block, field, text)


def _write_thinking_text(item: object, block_index: int, text: object) -> None:
    encrypted_content: Final = stream_item_field(item, "encrypted_content")
    if isinstance(encrypted_content, str) and isinstance(text, str):
        _write_field(item, "encrypted_content", with_thinking_text(encrypted_content, block_index, text))


def _present_texts(blocks: Sequence[object], field: str) -> tuple[_NativeText, ...]:
    texts: Final = tuple((block, stream_item_field(block, field)) for block in blocks)
    return tuple((partial(_write_field, block, field), text) for block, text in texts if isinstance(text, str) and text)


def _text_blocks(container: object, text_type: str) -> tuple[_NativeText, ...]:
    blocks: Final = stream_item_items(container, "content")
    return _present_texts(tuple(block for block in blocks if stream_item_field(block, "type") == text_type), "text")


def _thinking_texts(item: object) -> tuple[_NativeText, ...]:
    texts: Final = thinking_block_texts(stream_item_field(item, "encrypted_content"))
    return tuple((partial(_write_thinking_text, item, index), text) for index, text in texts.items())


def _output_item_text_blocks(item: object) -> tuple[_NativeText, ...]:
    if stream_item_field(item, "type") == "reasoning":
        parts: Final = (*stream_item_items(item, "summary"), *stream_item_items(item, "content"))
        return (*_present_texts(parts, "text"), *_thinking_texts(item))
    return _text_blocks(item, "output_text")


def _native_output_text_blocks(response: object) -> tuple[_NativeText, ...] | None:
    if isinstance(response, ResponsesAPIResponse) or stream_item_field(response, "object") == "response":
        output: Final = stream_item_items(response, "output")
        item_texts: Final = tuple(chain.from_iterable(_output_item_text_blocks(item) for item in output))
        provider_fields: Final = stream_item_field(response, "provider_specific_fields")
        return (*item_texts, *_present_texts(stream_item_items(provider_fields, "thinking_blocks"), "thinking"))
    if stream_item_field(response, "type") == "message":
        return _text_blocks(response, "text")
    return None


def _write_choice_text(response: ModelResponse, choice_index: int, text: object) -> None:
    if isinstance(text, str):
        response.choices[choice_index].message.content = text  # rebind-ok: masking edits the served reply in place


class LakeraAIGuardrail(CustomGuardrail):
    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
        ]

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        project_id: str | None = None,
        payload: bool | None = True,
        breakdown: bool | None = True,
        metadata: dict | None = None,
        dev_info: bool | None = True,
        on_flagged: Literal["block", "mask", "monitor", "inject_system_message"] | None = "block",
        skip_system_message_in_guardrail: bool | None = None,
        skip_tool_message_in_guardrail: bool | None = None,
        advisory_system_message: str | None = None,
        scan_tool_results_matching: Sequence[str] | None = None,
        skip_tool_result_paths_matching: Sequence[str] | None = None,
        scan_tool_result_paths_matching: Sequence[str] | None = None,
        fallback_on_error: Literal["block", "allow"] | None = None,
        skip_call_types: Sequence[str] | None = None,
        metadata_pass_through: bool | Sequence[str] | None = None,
        **kwargs,
    ):
        """
        Initialize the LakeraAIGuardrail class.

        This calls: https://api.lakera.ai/v2/guard

        Args:
            api_key: Optional[str] = None,
            api_base: Optional[str] = None,
            project_id: Optional[str] = None,
            payload: Optional[bool] = True,
            breakdown: Optional[bool] = True,
            metadata: Optional[Dict] = None,
            dev_info: Optional[bool] = True,
            on_flagged: Optional[str] = "block", Action to take when content is flagged:
                "block", "mask", "monitor", or "inject_system_message"
            skip_system_message_in_guardrail: Optional[bool] = None,
            skip_tool_message_in_guardrail: Optional[bool] = None,
            advisory_system_message: Optional[str] = None, custom advisory message template
                (must contain a {reason} placeholder) used when on_flagged="inject_system_message".
                Defaults to a generic message when unset.
            scan_tool_results_matching: Optional[Sequence[str]] = None, tool-name glob patterns
                to scan; non-matching known tools are skipped, unknown/ambiguous tools fail closed.
            skip_tool_result_paths_matching: Optional[Sequence[str]] = None, normalized POSIX path
                globs whose tool results may be skipped unless matched by the denylist.
            scan_tool_result_paths_matching: Optional[Sequence[str]] = None, normalized POSIX path
                globs whose tool results are always scanned (takes precedence over allowlist/tool globs).
            fallback_on_error: Optional[Literal["block", "allow"]] = None, behavior when Lakera errors
                or times out ("block" by default; "allow" fails open).
            skip_call_types: Optional[Sequence[str]] = None, call types to skip guardrail inspection on.
            metadata_pass_through: Optional[bool | Sequence[str]] = None, forward request identifiers
                as Lakera request metadata.
        """
        self.async_handler = get_async_httpx_client(llm_provider=httpxSpecialProvider.GuardrailCallback)
        self.lakera_api_key = api_key or os.environ.get("LAKERA_API_KEY") or ""
        self.project_id = project_id
        self.api_base = api_base or get_secret_str("LAKERA_API_BASE") or "https://api.lakera.ai"
        self.payload: bool | None = payload
        self.breakdown: bool | None = breakdown
        self.metadata: dict | None = metadata
        self.dev_info: bool | None = dev_info
        self.skip_system_message_in_guardrail = skip_system_message_in_guardrail
        self.skip_tool_message_in_guardrail = skip_tool_message_in_guardrail
        self.on_flagged = on_flagged or "block"
        self.advisory_system_message = advisory_system_message
        self.scan_tool_results_matching: tuple[str, ...] | None = _normalize_pattern_sequence(
            scan_tool_results_matching
        )
        self.skip_tool_result_paths_matching: tuple[str, ...] | None = _normalize_pattern_sequence(
            skip_tool_result_paths_matching
        )
        self.scan_tool_result_paths_matching: tuple[str, ...] | None = _normalize_pattern_sequence(
            scan_tool_result_paths_matching
        )
        self.fallback_on_error: Literal["block", "allow"] = self._validate_fallback_on_error(fallback_on_error)
        self.skip_call_types: tuple[str, ...] | None = _normalize_pattern_sequence(skip_call_types)
        self.metadata_pass_through: bool | tuple[str, ...] | None = _normalize_metadata_pass_through(
            metadata_pass_through
        )
        kwargs.setdefault("supported_event_hooks", list(self.get_supported_event_hooks()))
        super().__init__(**kwargs)
        self._validate_advisory_config(
            on_flagged=self.on_flagged,
            advisory_system_message=self.advisory_system_message,
            payload=self.payload,
            breakdown=self.breakdown,
        )

    @staticmethod
    def _validate_fallback_on_error(fallback_on_error: str | None) -> Literal["block", "allow"]:
        if fallback_on_error is None:
            return "block"
        if fallback_on_error not in _VALID_FALLBACK_ON_ERROR:
            raise ValueError(f"Invalid fallback_on_error={fallback_on_error!r}: expected 'block' or 'allow'.")
        return "allow" if fallback_on_error == "allow" else "block"

    def update_in_memory_litellm_params(self, litellm_params: LitellmParams) -> None:
        """
        The base implementation blindly ``setattr``s every field on ``litellm_params``
        (including ``on_flagged``/``advisory_system_message``/``payload``/``breakdown``)
        onto this live instance with no revalidation, so an in-place config update (via
        the DB/UI, without a restart) could otherwise reintroduce the exact invalid
        on_flagged combinations __init__ rejects. Validate the prospective post-update
        state *before* mutating, so a rejected update leaves the live instance untouched
        instead of raising after it's already been corrupted.

        The base setattr also writes ``litellm_params.mode`` onto a new ``self.mode``
        attribute rather than the ``self.event_hook`` dispatch actually reads
        (LitellmParams has no field literally named ``event_hook``), so without the
        explicit sync below a hot reload that changes mode would pass validation but
        keep dispatching on the stale event_hook.
        """
        new_event_hook: Final = litellm_params.mode or self.event_hook
        prospective_payload: Final = litellm_params.payload
        prospective_breakdown: Final = litellm_params.breakdown
        validated_fallback: Final = self._validate_fallback_on_error(litellm_params.fallback_on_error)
        normalized_scan_tools: Final = _normalize_pattern_sequence(litellm_params.scan_tool_results_matching)
        normalized_skip_paths: Final = _normalize_pattern_sequence(litellm_params.skip_tool_result_paths_matching)
        normalized_scan_paths: Final = _normalize_pattern_sequence(litellm_params.scan_tool_result_paths_matching)
        normalized_skip_calls: Final = _normalize_pattern_sequence(litellm_params.skip_call_types)
        normalized_meta_pass_through: Final = _normalize_metadata_pass_through(litellm_params.metadata_pass_through)
        self._validate_advisory_config(
            on_flagged=litellm_params.on_flagged or self.on_flagged,
            advisory_system_message=litellm_params.advisory_system_message,
            payload=self.payload if prospective_payload is None else prospective_payload,
            breakdown=self.breakdown if prospective_breakdown is None else prospective_breakdown,
        )
        super().update_in_memory_litellm_params(litellm_params=litellm_params)
        self.event_hook = new_event_hook
        self.fallback_on_error = validated_fallback
        self.scan_tool_results_matching = normalized_scan_tools
        self.skip_tool_result_paths_matching = normalized_skip_paths
        self.scan_tool_result_paths_matching = normalized_scan_paths
        self.skip_call_types = normalized_skip_calls
        self.metadata_pass_through = normalized_meta_pass_through

    def _validate_advisory_config(
        self,
        on_flagged: str,
        advisory_system_message: str | None,
        payload: bool | None,
        breakdown: bool | None,
    ) -> None:
        if on_flagged == "inject_system_message" and advisory_system_message is not None:
            if not _template_uses_reason_placeholder(advisory_system_message):
                raise ValueError(
                    "Invalid advisory_system_message template: must include a real {reason} "
                    "placeholder (not an escaped {{reason}}) so the LLM sees why the request was flagged."
                )
            try:
                advisory_system_message.format(reason="placeholder")
            except (KeyError, IndexError, ValueError) as e:
                raise ValueError(
                    f"Invalid advisory_system_message template: {e}. The template must be a valid "
                    "str.format() string using only the {reason} placeholder."
                ) from e
        if on_flagged == "inject_system_message" and not (payload and breakdown):
            raise ValueError(
                "on_flagged='inject_system_message' requires payload=True and breakdown=True: advisory "
                "mode masks any detected PII before appending the advisory note, and that masking can "
                "only happen when Lakera's response carries both the violation breakdown and the "
                "payload location data. Without them, PII would be forwarded to the model unredacted."
            )
        if on_flagged == "mask" and not (payload and breakdown):
            raise ValueError(
                "on_flagged='mask' requires payload=True and breakdown=True: masking needs Lakera's violation "
                "breakdown and payload location data. Without them, PII would be forwarded to the model unredacted."
            )

    def _build_advisory_message(self, lakera_response: LakeraAIResponse | None) -> str:
        """Format the advisory message shown to the LLM when on_flagged='inject_system_message'."""
        reason: Final = humanize_lakera_block_reasons(lakera_response.get("breakdown") if lakera_response else None)
        template: Final = self.advisory_system_message or DEFAULT_ADVISORY_MESSAGE
        return template.format(reason=reason)

    def _filter_skipped_messages(
        self, messages: Sequence[AllMessageValues]
    ) -> tuple[tuple[AllMessageValues, ...], bool]:
        return filter_messages_by_skip_flags(self, messages)

    def _should_skip_call_type(self, call_type: object, data: Mapping[str, object]) -> bool:
        if not self.skip_call_types:
            return False
        effective_call_type: Final = _resolve_call_type(call_type, data)
        if effective_call_type is None:
            return False
        normalized_skip: Final = frozenset(item.strip().lower() for item in self.skip_call_types if item.strip())
        return effective_call_type.lower() in normalized_skip

    def _select_messages_to_scan(
        self, data: Mapping[str, object]
    ) -> tuple[tuple[AllMessageValues, ...], tuple[int | None, ...], bool]:
        """Build inspection messages and aligned source indices in lockstep.

        Returns ``(messages, source_indices, had_unfiltered_messages)`` so callers
        can distinguish an empty request from one whose content was fully excluded
        by skip flags or tool-result filters, and so PII masking only touches the
        exact messages sent to Lakera.
        """
        entries: Final = _build_lakera_inspection_entries(
            data,
            scan_tool_results_matching=self.scan_tool_results_matching,
            skip_tool_result_paths_matching=self.skip_tool_result_paths_matching,
            scan_tool_result_paths_matching=self.scan_tool_result_paths_matching,
        )
        if not entries:
            return (), (), False
        skip_system: Final = effective_skip_system_message_for_guardrail(self)
        skip_tool: Final = effective_skip_tool_message_for_guardrail(self)
        kept: Final = tuple(
            entry
            for entry in entries
            if not (skip_system and str(entry.message.get("role") or "").lower() == "system")
            and not (skip_tool and str(entry.message.get("role") or "").lower() == "tool")
        )
        messages: Final[tuple[AllMessageValues, ...]] = tuple(
            dict(entry.message)  # pyright: ignore[reportArgumentType]  # plain dicts satisfy AllMessageValues's TypedDict shape at runtime
            for entry in kept
        )
        indices: Final = tuple(entry.original_message_index for entry in kept)
        return messages, indices, True

    def _build_request_metadata(
        self,
        request_data: Mapping[str, object],
    ) -> dict[str, object] | None:  # mutable-ok: matches LakeraAIRequest.metadata TypedDict field
        forwarded: Final = _extract_request_metadata(
            request_data=request_data,
            user_api_key_dict=_current_user_api_key.get(),
            pass_through=self.metadata_pass_through,
        )
        if not forwarded:
            return self.metadata
        if self.metadata is None:
            return dict(forwarded)
        return {**forwarded, **self.metadata}

    async def call_v2_guard(
        self,
        messages: Sequence[AllMessageValues],
        request_data: dict[str, object],
        event_type: GuardrailEventHooks,
    ) -> tuple[LakeraAIResponse | None, dict[str, int]]:  # mutable-ok: callers populate masked_entity_count in place
        """
        Call the Lakera AI v2 guard API.
        """
        status: GuardrailStatus = "success"
        exception_str: str = ""
        start_time: Final[datetime] = datetime.now()
        lakera_response: LakeraAIResponse | None = None
        request: dict[str, object] = {}
        masked_entity_count: Final[dict[str, int]] = {}
        try:
            request_metadata: Final = self._build_request_metadata(request_data)
            request = dict(
                LakeraAIRequest(
                    messages=list(messages),
                    project_id=self.project_id,
                    payload=self.payload,
                    breakdown=self.breakdown,
                    metadata=request_metadata,
                    dev_info=self.dev_info,
                )
            )
            verbose_proxy_logger.debug("Lakera AI v2 guard request: %s", request)
            response: Final = await self.async_handler.post(
                url=f"{self.api_base}/v2/guard",
                headers={"Authorization": f"Bearer {self.lakera_api_key}"},
                json=request,
                timeout=self.timeout,
            )
            verbose_proxy_logger.debug(
                "Lakera AI v2 guard response: %s", _DECODED_JSON.validate_python(response.json())
            )
            decoded_response: Final[LakeraAIResponse] = response.json()
            lakera_response = LakeraAIResponse(**decoded_response)
            return lakera_response, masked_entity_count
        except Exception as e:
            status = "guardrail_failed_to_respond"
            exception_str = str(e)
            if self.fallback_on_error == "allow":
                verbose_proxy_logger.warning(
                    "Lakera AI v2 guardrail '%s' failed (%s: %s); allowing request because fallback_on_error='allow'",
                    self.guardrail_name,
                    type(e).__name__,
                    e,
                )
                return None, masked_entity_count
            if not isinstance(e, httpx.HTTPStatusError):
                raise e
            lakera_status: Final = e.response.status_code
            status_code: Final = (
                lakera_status if lakera_status in (401, 403, 408, 409, 429) or lakera_status >= 500 else 400
            )
            retry_after: Final = e.response.headers.get("retry-after")
            error_response: Final = httpx.Response(
                status_code,
                content=e.response.content,
                headers={"retry-after": retry_after} if retry_after else None,
                request=httpx.Request("POST", e.request.url),
            )
            _ = error_response.headers.pop("content-length", None)
            raise BaseLLMException(
                status_code=status_code,
                message=(
                    f"Guardrail '{self.guardrail_name}' failed: "
                    f"Lakera returned {lakera_status}: {_lakera_error_reason(e.response)}"
                ),
                response=error_response,
            ) from None
        finally:
            ####################################################
            # Create Guardrail Trace for logging on Langfuse, Datadog, etc.
            ####################################################
            guardrail_json_response: Exception | str | dict[str, object] | list[dict[str, object]] = {}
            if status == "success":
                copy_lakera_response_dict: Final = dict(copy.deepcopy(lakera_response)) if lakera_response else {}
                # payload contains PII, we don't want to log it
                copy_lakera_response_dict.pop("payload")
                guardrail_json_response = copy_lakera_response_dict
            else:
                guardrail_json_response = exception_str
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_json_response=guardrail_json_response,
                guardrail_status=status,
                request_data=request_data,
                start_time=start_time.timestamp(),
                end_time=datetime.now().timestamp(),
                duration=(datetime.now() - start_time).total_seconds(),
                masked_entity_count=masked_entity_count,
                event_type=event_type,
            )

    def _mask_pii_in_messages(
        self,
        messages: Sequence[AllMessageValues],
        lakera_response: LakeraAIResponse | None,
        masked_entity_count: dict[str, int],
    ) -> Sequence[AllMessageValues]:
        """
        Return a copy of messages with any detected PII replaced by
        “[MASKED <TYPE>]” tokens.
        """
        payload: Final = lakera_response.get("payload") if lakera_response else None
        if not payload:
            return messages

        messages = copy.deepcopy(messages)
        # For each message, find its detections on the fly
        for idx, msg in enumerate(messages):
            content = msg.get("content", "")
            if not content:
                continue

            # For v1, we only support masking content strings
            if not isinstance(content, str):
                continue

            # Filter only detections for this message
            detected_modifications = [d for d in payload if d.get("message_id") == idx]
            if not detected_modifications:
                continue

            # Apply masks from end to start so earlier indices remain valid after each replacement
            detected_modifications = sorted(
                detected_modifications,
                key=lambda d: (d.get("start", 0), d.get("end", 0)),
                reverse=True,
            )

            for modification in detected_modifications:
                start, end = modification.get("start", 0), modification.get("end", 0)

                # Extract the type (e.g. 'credit_card' → 'CREDIT_CARD')
                detector_type = modification.get("detector_type", "")
                if not detector_type:
                    continue

                typ = detector_type.split("/")[-1].upper() or "PII"
                mask = f"[MASKED {typ}]"
                if start is not None and end is not None:
                    content = self.mask_content_in_string(
                        content_string=content,
                        mask_string=mask,
                        start_index=start,
                        end_index=end,
                    )
                    masked_entity_count[typ] = masked_entity_count.get(typ, 0) + 1

            msg["content"] = content
        return messages

    def _mask_unwritable_instructions_pii_in_place(
        self,
        data: dict[str, object],  # mutable-ok: writes the redacted result back into the caller's request dict in place
        inspected_messages: Sequence[AllMessageValues],
        lakera_response: LakeraAIResponse | None,
        masked_entity_count: dict[str, int],
        scope_indices: Sequence[int | None] | None = None,
    ) -> bool:
        """Mask a body whose only obstacle to mask-in-place is the Responses-API
        ``instructions`` field, writing the redacted instructions straight into
        ``data["instructions"]``: apply_redacted_messages_back has no path for
        that field and would fold the instructions text into ``data["input"]``.
        Returns False without masking anything when _unmaskable_reason names an
        obstacle this can't get around."""
        if _unmaskable_reason(self, data, lakera_response) is not None:
            return False
        redacted: Final = self._mask_pii_in_messages(
            messages=inspected_messages,
            lakera_response=lakera_response,
            masked_entity_count=masked_entity_count,
        )
        # _build_lakera_inspection_messages puts instructions first and
        # _filter_skipped_messages kept it, so index 0 is the instructions.
        data["instructions"] = redacted[0]["content"]
        tail_indices: Final[tuple[int, ...] | None] = (
            tuple(idx for idx in scope_indices[1:] if idx is not None)
            if scope_indices is not None and isinstance(data.get("messages"), list)
            else None
        )
        _apply_redacted_messages_back_preserving_fields(self, data, redacted[1:], scope_indices=tail_indices)
        return True

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: litellm.DualCache,
        data: dict[str, object],
        call_type: CallTypesLiteral,
    ) -> Exception | str | dict[str, object] | None:
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        verbose_proxy_logger.debug("Lakera AI: pre_call_hook")

        event_type: Final[GuardrailEventHooks] = GuardrailEventHooks.pre_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            verbose_proxy_logger.debug("Lakera AI: not running guardrail. Guardrail is disabled.")
            return data

        if self._should_skip_call_type(call_type=call_type, data=data):
            verbose_proxy_logger.debug("Lakera AI: skipping guardrail for call_type=%s", call_type)
            return data

        # Covers multimodal list content + Responses-API input/instructions + selective tool filtering.
        new_messages, raw_scope_indices, had_unfiltered_messages = self._select_messages_to_scan(data)
        if not had_unfiltered_messages:
            verbose_proxy_logger.warning("Lakera AI: not running guardrail. No inspectable text in data")
            return data

        if not new_messages:
            verbose_proxy_logger.warning(
                "Lakera AI: not running guardrail. All inspectable text was excluded by "
                "skip_system_message_in_guardrail/skip_tool_message_in_guardrail"
            )
            return data

        # Mask-in-place can only preserve non-text parts (images, audio) when
        # the original content is a plain string, and can only merge a
        # redacted result back into data["messages"] by position when
        # messages and input aren't both present at once (build_inspection_messages
        # flattens both into one list, so a position could mean either).
        # Degrade to block-on-detect in either case. Skip-flag-excluded and
        # no-text messages, and messages carrying fields beyond role/content
        # (tool_call_id, name, tool_calls, cache_control), are otherwise
        # handled safely by _apply_redacted_messages_back_preserving_fields's
        # scope-index merge, which never touches a message outside the scope
        # it actually redacted instead of reconstructing the list from scratch.
        is_multimodal_input: Final = (
            has_non_string_content(data)
            or _has_combined_messages_and_input(data)
            or _has_responses_instructions(self, data)
        )
        message_scope_indices: Final[tuple[int, ...] | None] = (
            tuple(idx for idx in raw_scope_indices if idx is not None)
            if isinstance(data.get("messages"), list) and all(idx is not None for idx in raw_scope_indices)
            else None
        )

        #########################################################
        ########## 1. Make the Lakera AI v2 guard API request ##########
        #########################################################
        user_key_token: Final = _current_user_api_key.set(user_api_key_dict)
        try:
            lakera_guardrail_response, masked_entity_count = await self.call_v2_guard(
                messages=new_messages,
                request_data=data,
                event_type=GuardrailEventHooks.pre_call,
            )
        finally:
            _current_user_api_key.reset(user_key_token)

        if lakera_guardrail_response is None:
            return data

        #########################################################
        ########## 2. Handle flagged content ##########
        #########################################################
        if lakera_guardrail_response.get("flagged") is True:
            is_pii_only_violation: Final = self._is_only_pii_violation(lakera_guardrail_response)
            if is_pii_only_violation and not is_multimodal_input and self.on_flagged != "block":
                redacted_messages: Final = self._mask_pii_in_messages(
                    messages=new_messages,
                    lakera_response=lakera_guardrail_response,
                    masked_entity_count=masked_entity_count,
                )
                _apply_redacted_messages_back_preserving_fields(
                    self, data, redacted_messages, scope_indices=message_scope_indices
                )
                verbose_proxy_logger.debug("Lakera AI: Masked PII in messages instead of blocking request")
            elif self.on_flagged == "inject_system_message":
                if _breakdown_has_pii_violation(lakera_guardrail_response) and is_multimodal_input:
                    # There's PII in the mix and nothing here can be safely masked,
                    # so an advisory note next to this raw, unredacted PII would be
                    # no safer than a note next to nothing. Degrade to blocking
                    # instead, same as this on_flagged setting already does when
                    # the advisory itself has no field it can be delivered into.
                    raise self._get_http_exception_for_blocked_guardrail(lakera_guardrail_response)
                masked_pii_before_advisory: Final = _breakdown_has_pii_violation(lakera_guardrail_response)
                if masked_pii_before_advisory:
                    # A mixed violation (PII plus something else, e.g. prompt
                    # injection): mask whatever Lakera returned location data for
                    # before advising about what remains, so the advisory is never
                    # shown next to raw PII that could have been redacted.
                    mixed_redacted_messages: Final = self._mask_pii_in_messages(
                        messages=new_messages,
                        lakera_response=lakera_guardrail_response,
                        masked_entity_count=masked_entity_count,
                    )
                    _apply_redacted_messages_back_preserving_fields(
                        self, data, mixed_redacted_messages, scope_indices=message_scope_indices
                    )
                advisory_delivered: Final = self.inject_advisory_message(
                    data, self._build_advisory_message(lakera_guardrail_response)
                )
                if advisory_delivered:
                    verbose_proxy_logger.warning(
                        "Lakera Guardrail: Advisory mode - violation detected, %sappended advisory system message",
                        "masked PII and " if masked_pii_before_advisory else "",
                    )
                else:
                    # Structured Responses-API input (a list, not a plain string)
                    # has no field this can safely append into -- degrade to
                    # blocking rather than silently letting the flagged request
                    # through with no advisory ever reaching the model.
                    raise self._get_http_exception_for_blocked_guardrail(lakera_guardrail_response)
            elif self.on_flagged == "monitor":
                # Monitor means "don't block", not "don't redact": a PII-only
                # violation in a shape the mask branch above skips still gets
                # masked here when only the Responses instructions are in the way.
                masked_in_place: Final = is_pii_only_violation and self._mask_unwritable_instructions_pii_in_place(
                    data=data,
                    inspected_messages=new_messages,
                    lakera_response=lakera_guardrail_response,
                    masked_entity_count=masked_entity_count,
                    scope_indices=raw_scope_indices,
                )
                if masked_in_place:
                    verbose_proxy_logger.warning(
                        "Lakera Guardrail: Monitoring mode - PII detected, masked in place and allowing request"
                    )
                elif is_pii_only_violation:
                    verbose_proxy_logger.error(
                        "Lakera Guardrail: Monitoring mode - PII detected but NOT masked, forwarding unredacted "
                        "content to the model (reason: %s)",
                        _unmaskable_reason(self, data, lakera_guardrail_response),
                    )
                else:
                    verbose_proxy_logger.warning(
                        "Lakera Guardrail: Monitoring mode - violation detected but allowing request"
                    )
            else:
                raise self._get_http_exception_for_blocked_guardrail(lakera_guardrail_response)

        #########################################################
        ########## 3. Add the guardrail to the applied guardrails header ##########
        #########################################################
        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

        return data

    async def async_moderation_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        call_type: CallTypesLiteral,
    ):
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        event_type: Final[GuardrailEventHooks] = GuardrailEventHooks.during_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return

        if self._should_skip_call_type(call_type=call_type, data=data):
            verbose_proxy_logger.debug("Lakera AI: skipping guardrail for call_type=%s", call_type)
            return data

        # Covers multimodal list content + Responses-API input/instructions + selective tool filtering.
        new_messages, _, had_unfiltered_messages = self._select_messages_to_scan(data)
        if not had_unfiltered_messages:
            verbose_proxy_logger.warning("Lakera AI: not running guardrail. No inspectable text in data")
            return

        if not new_messages:
            verbose_proxy_logger.warning(
                "Lakera AI: not running guardrail. All inspectable text was excluded by "
                "skip_system_message_in_guardrail/skip_tool_message_in_guardrail"
            )
            return

        #########################################################
        ########## 1. Make the Lakera AI v2 guard API request ##########
        #########################################################
        user_key_token: Final = _current_user_api_key.set(user_api_key_dict)
        try:
            lakera_guardrail_response, _ = await self.call_v2_guard(
                messages=new_messages,
                request_data=data,
                event_type=GuardrailEventHooks.during_call,
            )
        finally:
            _current_user_api_key.reset(user_key_token)

        if lakera_guardrail_response is None:
            return data

        #########################################################
        ########## 2. Handle flagged content ##########
        #########################################################
        if lakera_guardrail_response.get("flagged") is True:
            # during_call runs concurrently with the LLM dispatch (see
            # ProxyLogging.during_call_hook / common_request_processing.py), with
            # no pre-call barrier: in the common path, the provider call already
            # binds its messages kwarg before this coroutine gets a chance to run,
            # let alone before the masking helper's own network round trip
            # completes. Unlike async_pre_call_hook, mask-in-place here can never
            # reliably reach the outgoing request, so PII is never masked in this
            # hook -- only blocked (which still works, since raising here blocks
            # the response from reaching the caller regardless of dispatch timing)
            # or, for non-PII violations, logged and allowed same as monitor mode.
            if self.on_flagged == "inject_system_message":
                if _breakdown_has_pii_violation(lakera_guardrail_response):
                    raise self._get_http_exception_for_blocked_guardrail(lakera_guardrail_response)
                verbose_proxy_logger.warning(
                    "Lakera Guardrail: Advisory mode has no effect during during_call; "
                    "violation detected but allowing request"
                )
            elif self.on_flagged == "monitor":
                verbose_proxy_logger.warning(
                    "Lakera Guardrail: Monitoring mode - violation detected but allowing request"
                )
            else:
                raise self._get_http_exception_for_blocked_guardrail(lakera_guardrail_response)

        #########################################################
        ########## 3. Add the guardrail to the applied guardrails header ##########
        #########################################################
        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

        return data

    async def async_post_call_success_hook(
        self,
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        response: "LLMResponseTypes",
    ):
        """
        Post-call hook for Lakera guardrail.
        """
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        event_type: Final[GuardrailEventHooks] = GuardrailEventHooks.post_call
        if self.should_run_guardrail(data=data, event_type=event_type) is not True:
            return response

        if self._should_skip_call_type(call_type=None, data=data):
            verbose_proxy_logger.debug("Lakera AI: skipping post_call guardrail for configured skip_call_types")
            return response

        original_messages, _, _ = self._select_messages_to_scan(data)

        # Extract assistant messages from the response, keeping only role/content.
        # Track choice indices so we write masked content back to the correct choice
        # when some choices have null content (e.g. tool-call-only).
        response_messages: Final[list[AllMessageValues]] = []
        choice_indices: Final[list[int]] = []
        response_dict: Final = response.model_dump() if hasattr(response, "model_dump") else {}
        for i, choice in enumerate(response_dict.get("choices", [])):
            msg = choice.get("message")
            if not msg:
                continue
            role = msg.get("role")
            content = msg.get("content")
            if role and content:
                response_messages.append({"role": role, "content": content})
                choice_indices.append(i)
        native_text_blocks: Final = _native_output_text_blocks(response)
        response_messages.extend({"role": "assistant", "content": text} for _, text in native_text_blocks or ())

        # Use a copy of original_messages so _mask_pii_in_messages does not mutate data["messages"]
        post_call_messages: Final = list(copy.deepcopy(original_messages)) + response_messages
        if not post_call_messages and (native_text_blocks is not None or isinstance(response, ModelResponse)):
            verbose_proxy_logger.warning("Lakera AI: not running guardrail. No inspectable text in request or response")
            return response

        # Call Lakera guardrail
        user_key_token: Final = _current_user_api_key.set(user_api_key_dict)
        try:
            lakera_guardrail_response, _ = await self.call_v2_guard(
                messages=post_call_messages,
                request_data=data,
                event_type=GuardrailEventHooks.post_call,
            )
        finally:
            _current_user_api_key.reset(user_key_token)

        if lakera_guardrail_response is None:
            return response

        # Handle flagged content
        if lakera_guardrail_response.get("flagged") is True:
            if self._is_only_pii_violation(lakera_guardrail_response) and self.on_flagged != "block":
                masked_entity_count: Final[dict[str, int]] = {}
                masked_messages: Final = self._mask_pii_in_messages(
                    messages=post_call_messages,
                    lakera_response=lakera_guardrail_response,
                    masked_entity_count=masked_entity_count,
                )
                assistant_messages: Final = masked_messages[len(original_messages) :]
                native_masked: Final = assistant_messages[len(choice_indices) :]
                for (write_text, _), masked in zip(native_text_blocks or (), native_masked, strict=True):
                    write_text(stream_item_field(masked, "content"))
                if isinstance(response, ModelResponse):
                    for choice_idx, masked_message in zip(choice_indices, assistant_messages, strict=True):
                        _write_choice_text(response, choice_idx, stream_item_field(masked_message, "content"))
                add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)
                return response

            # inject_system_message has nothing left to inject into once a response
            # already exists, so it is treated the same as monitor: log and allow.
            if self.on_flagged in ("monitor", "inject_system_message"):
                verbose_proxy_logger.warning(
                    "Lakera Guardrail: Post-call violation detected (on_flagged=%s) - allowing response",
                    self.on_flagged,
                )
            else:
                raise self._get_http_exception_for_blocked_guardrail(lakera_guardrail_response)

        # Record applied guardrail
        add_guardrail_to_applied_guardrails_header(request_data=data, guardrail_name=self.guardrail_name)

        return response

    def _is_only_pii_violation(self, lakera_response: LakeraAIResponse | None) -> bool:
        """
        Returns True if there are only PII violations in the response.
        """
        if not lakera_response:
            return False

        # Check breakdown field for detected violations
        breakdown: Final = lakera_response.get("breakdown", []) or []
        if not breakdown:
            return False

        has_violations = False
        for item in breakdown:
            if item.get("detected", False):
                has_violations = True
                detector_type = item.get("detector_type", "") or ""
                if not detector_type.startswith("pii/"):
                    return False

        # Return True only if there are violations and they are all PII
        return has_violations

    def _get_http_exception_for_blocked_guardrail(self, lakera_response: LakeraAIResponse | None) -> HTTPException:
        """
        Get the HTTP exception for a blocked guardrail, similar to Bedrock's implementation.
        """
        return HTTPException(
            status_code=400,
            detail={
                "error": "Violated guardrail policy",
                "lakera_guardrail_response": lakera_response,
            },
        )
