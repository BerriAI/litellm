import copy
import json
import os
import pickle
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from functools import reduce
from itertools import accumulate, chain, islice, pairwise, starmap
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, TypeVar, get_args

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import ReadOnly

import litellm
from litellm._logging import redact_string
from litellm.constants import (
    CALLER_SESSION_ID_METADATA_KEY,
    SESSION_ID_GENERATED_METADATA_KEY,
    SESSION_ID_INHERITED_METADATA_KEY,
    X_LITELLM_DISABLE_CALLBACKS,
)
from litellm.exceptions import BadRequestError, MalformedRequestFieldError, MissingMessageRoleError
from litellm.litellm_core_utils.core_helpers import as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.internal_call_metadata import minted_session_metadata, sanitize_user_api_key_auth
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import REASONING_EFFORT
from litellm.types.utils import (
    TRUSTED_CALLBACK_VARS_FIELD,
    ModelInfo,
    StandardCallbackDynamicParams,
    StandardLoggingRecoveredProviderError,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObject

OPENAI_MAX_PROMPT_CACHE_KEY_LENGTH: Final = 64

_EFFORT_DEGRADATION_CHAIN: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "max": ("max", "xhigh", "high"),
        "xhigh": ("xhigh", "high"),
        "minimal": ("minimal", "low"),
    }
)
REASONING_EFFORT_OFF: Final = "none"
KNOWN_REASONING_EFFORTS: Final = frozenset(get_args(REASONING_EFFORT))
RESPONSES_API_PROVIDERS: Final = frozenset({"openai"})
_PROVIDERS_ROUNDING_REASONING_EFFORT: Final = frozenset({"zai"})
_LOWEST_REASONING_TIERS: Final = ("minimal", "low")
_UNCONFIRMED_MINIMAL_LOWEST_TIERS: Final = ("low",)

_ANTHROPIC_TOOL_CHOICE_TYPES: Final = ("auto", "any", "tool", "none")
_MAX_ECHOED_TOOL_CHOICE_TYPE_LENGTH: Final = 64


def _malformed_tool_choice_message(tool_choice: object) -> str | None:
    choice: Final = as_str_mapping(tool_choice)
    if choice is None:
        return "tool_choice: Input should be a valid dictionary or object to extract fields from"
    if "type" not in choice:
        return "tool_choice.type: Field required"
    choice_type: Final = choice["type"]
    if isinstance(choice_type, str) and choice_type in _ANTHROPIC_TOOL_CHOICE_TYPES:
        return (
            "tool_choice.tool.name: Input should be a valid string"
            if choice_type == "tool" and not isinstance(choice.get("name", ""), str)
            else None
        )
    echoed: Final = (
        repr(choice_type)
        if isinstance(choice_type, str) and len(choice_type) <= _MAX_ECHOED_TOOL_CHOICE_TYPE_LENGTH
        else f"<{type(choice_type).__name__}>"
    )
    expected: Final = ", ".join(map(repr, _ANTHROPIC_TOOL_CHOICE_TYPES))
    return f"tool_choice: Input tag {echoed} found using 'type' does not match any of the expected tags: {expected}"


def reject_malformed_anthropic_tool_choice(
    tool_choice: object, *, model: str = "", llm_provider: str | None = "anthropic"
) -> None:
    message: Final = _malformed_tool_choice_message(tool_choice)
    if message is not None:
        raise MalformedRequestFieldError(
            message=message,
            model=model,
            llm_provider=llm_provider,
            body={"type": "invalid_request_error", "param": "tool_choice"},
        )


_ToolChoiceT = TypeVar("_ToolChoiceT")


def anthropic_tool_choice_to_send(
    tool_choice: _ToolChoiceT | None, *, dropped: bool, model: str, llm_provider: str | None
) -> _ToolChoiceT | None:
    if not tool_choice and tool_choice != {}:
        return None
    if dropped and _malformed_tool_choice_message(tool_choice) is not None:
        return None
    reject_malformed_anthropic_tool_choice(tool_choice, model=model, llm_provider=llm_provider)
    return tool_choice


def is_chat_format_named_function_choice(tool_choice: object) -> bool:
    """A deployment's saved ``tool_choice`` is in chat completions format, which the router fills into a
    ``/v1/messages`` request that sends none."""
    choice: Final = as_str_mapping(tool_choice)
    function: Final = as_str_mapping(choice.get("function")) if choice is not None else None
    return (
        choice is not None
        and choice.get("type") == "function"
        and function is not None
        and isinstance(function.get("name"), str)
    )


ThinkingOffSwitch: TypeAlias = Literal["disabled", "between_tools"]


class ClientEffort(Enum):
    DROPPED = "dropped"


_JsonValue = TypeVar("_JsonValue")


def json_copy_or_original(value: _JsonValue) -> _JsonValue:
    try:
        return json.loads(json.dumps(value, default=dict))
    except (TypeError, ValueError, RecursionError):
        return value


_SUBSCHEMA_LIST_KEYWORDS: Final = ("anyOf", "oneOf", "allOf")
_SUBSCHEMA_MAP_KEYWORDS: Final = ("$defs", "definitions")
_ANNOTATION_KEYWORDS: Final = frozenset({"title", "description", "default", "examples", "deprecated", "$comment"})


_JSON_ARRAY: Final = TypeAdapter(list[object])


def _json_array(value: object) -> Sequence[object] | None:
    try:
        return _JSON_ARRAY.validate_python(value, strict=True)
    except ValidationError:
        return None


_MAX_COPIED_DEFINITION_CHARS: Final = 1_000_000
_MAX_COPIES_INSIDE_EACH_OTHER: Final = 32
_MAX_ALIASES_FOLLOWED: Final = 16


@dataclass(frozen=True, slots=True)
class _SchemaRoot:
    schema: Mapping[str, object]
    copied_chars_left: Iterator[int]


def openai_strict_json_schema(schema: object) -> object:
    """New copy of a JSON schema where every object with properties forbids extra keys and requires all of them.

    OpenAI strict structured outputs rejects any schema that leaves an object open or a property optional, and any
    annotation next to a ``$ref`` below the root, such as the description the Anthropic SDK writes for a nested model.
    That ``$ref`` is replaced by the definition it points at, which is what the OpenAI SDK does with one. Definitions
    that refer to each other through such a ``$ref`` double the copy at every level, so once the copies add up to
    ``_MAX_COPIED_DEFINITION_CHARS``, or sit ``_MAX_COPIES_INSIDE_EACH_OTHER`` deep, the rest are left as sent. A
    definition that is itself such a ``$ref`` is followed through ``_MAX_ALIASES_FOLLOWED`` definitions.
    """
    return _strict_schema(
        schema, _SchemaRoot(object_mapping(schema) or {}, iter(range(_MAX_COPIED_DEFINITION_CHARS))), frozenset()
    )


def _strict_schema(schema: object, root: _SchemaRoot, inlined: frozenset[str]) -> object:
    source: Final = object_mapping(schema)
    if source is None:
        return copy.deepcopy(schema)
    properties: Final = object_mapping(source.get("properties"))
    closing: Final[Mapping[str, object]] = (
        {"required": list(properties), "additionalProperties": False}
        if properties is not None and _includes_type(source.get("type"), "object")
        else {}
    )
    return {**{key: _strict_subschema(key, value, root, inlined) for key, value in source.items()}, **closing}


def _strict_nested_schema(schema: object, root: _SchemaRoot, inlined: frozenset[str]) -> object:
    source: Final = object_mapping(schema)
    ref: Final = None if source is None else source.get("$ref")
    if source is None or not isinstance(ref, str) or ref in inlined:
        return _strict_schema(schema, root, inlined)
    described: Final = _described_ref_replaced(root.schema, source)
    if described is source or len(inlined) >= _MAX_COPIES_INSIDE_EACH_OTHER:
        return _strict_schema(schema, root, inlined)
    replaced: Final = _definition_behind(root.schema, described)
    if replaced is None or not _fits(replaced, root.copied_chars_left):
        return _strict_schema(schema, root, inlined)
    return _strict_schema(replaced, root, inlined | {ref})


def _definition_behind(root: Mapping[str, object], node: Mapping[str, object]) -> Mapping[str, object] | None:
    followed: Final = accumulate(
        range(_MAX_ALIASES_FOLLOWED), lambda found, _: _described_ref_replaced(root, found), initial=node
    )
    return next((found for previous, found in pairwise(followed) if found is previous), None)


def _fits(copy_of_definition: Mapping[str, object], chars_left: Iterator[int]) -> bool:
    if next(chars_left, None) is None:
        return False
    size: Final = len(json.dumps(copy_of_definition, default=str))
    return sum(1 for _ in islice(chars_left, size)) == size


def _described_ref_replaced(root: Mapping[str, object], node: Mapping[str, object]) -> Mapping[str, object]:
    ref: Final = node.get("$ref")
    annotations: Final = {key: value for key, value in node.items() if key != "$ref"}
    if not isinstance(ref, str) or not annotations or not _ANNOTATION_KEYWORDS.issuperset(annotations):
        return node
    target: Final = _definition(root, ref)
    return node if target is None else {**target, **annotations}


def _definition(root: Mapping[str, object], ref: str) -> Mapping[str, object] | None:
    if not ref.startswith("#/"):
        return None
    names: Final = (name.replace("~1", "/").replace("~0", "~") for name in ref[2:].split("/"))
    return reduce(lambda found, name: None if found is None else object_mapping(found.get(name)), names, root)


_OPENAI_STRICT_MODE_KEYWORDS: Final = frozenset(
    {
        "type",
        "enum",
        "const",
        "format",
        "pattern",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minItems",
        "maxItems",
        "items",
        "properties",
        "required",
        "additionalProperties",
        "anyOf",
        *_SUBSCHEMA_MAP_KEYWORDS,
        "title",
        "description",
        "default",
        "examples",
        "$schema",
        "$id",
        "$comment",
        "deprecated",
        "readOnly",
        "writeOnly",
        "nullable",
        "contentEncoding",
        "contentMediaType",
        "discriminator",
    }
)
_OPENAI_STRICT_MODE_FORMATS: Final = frozenset(
    {"date-time", "time", "date", "duration", "email", "hostname", "ipv4", "ipv6", "uuid"}
)
_OPENAI_STRICT_MODE_TYPE_KEYWORDS: Final = frozenset({"type", "anyOf", "enum"})


def fits_openai_strict_mode(schema: object) -> bool:
    source: Final = object_mapping(schema)
    if source is None:
        return False
    if "$ref" in source:
        return all(key == "$ref" or key in _SUBSCHEMA_MAP_KEYWORDS for key in source) and _subschemas_fit(source)
    return (
        all(key in _OPENAI_STRICT_MODE_KEYWORDS or key.startswith("x-") for key in source)
        and not _OPENAI_STRICT_MODE_TYPE_KEYWORDS.isdisjoint(source)
        and _has_strict_mode_format(source)
        and _has_strict_mode_shape(source)
        and _subschemas_fit(source)
    )


def _has_strict_mode_format(source: Mapping[str, object]) -> bool:
    if "format" not in source:
        return True
    schema_format: Final = source["format"]
    return isinstance(schema_format, str) and schema_format in _OPENAI_STRICT_MODE_FORMATS


def _has_strict_mode_shape(source: Mapping[str, object]) -> bool:
    schema_type: Final = source.get("type")
    if _includes_type(schema_type, "array") and "items" not in source:
        return False
    return not _includes_type(schema_type, "object") or object_mapping(source.get("properties")) is not None


def _subschemas_fit(source: Mapping[str, object]) -> bool:
    subschemas: Final = chain.from_iterable(_subschemas(key, value) for key, value in source.items())
    return all(fits_openai_strict_mode(subschema) for subschema in subschemas)


def _subschemas(key: str, value: object) -> tuple[object, ...]:
    if key == "items":
        return (value,)
    if key == "properties" or key in _SUBSCHEMA_MAP_KEYWORDS:
        named: Final = object_mapping(value)
        return (None,) if named is None else tuple(named.values())
    if key in _SUBSCHEMA_LIST_KEYWORDS:
        variants: Final = _json_array(value)
        return (None,) if variants is None else tuple(variants)
    return ()


def _includes_type(schema_type: object, name: str) -> bool:
    types: Final = _json_array(schema_type)
    return schema_type == name if types is None else name in types


def _strict_subschema(key: str, value: object, root: _SchemaRoot, inlined: frozenset[str]) -> object:
    if key == "items":
        return _strict_nested_schema(value, root, inlined)
    if key == "properties" or key in _SUBSCHEMA_MAP_KEYWORDS:
        named: Final = object_mapping(value)
        return (
            copy.deepcopy(value)
            if named is None
            else {name: _strict_nested_schema(subschema, root, inlined) for name, subschema in named.items()}
        )
    if key in _SUBSCHEMA_LIST_KEYWORDS:
        variants: Final = _json_array(value)
        return (
            copy.deepcopy(value)
            if variants is None
            else [_strict_nested_schema(variant, root, inlined) for variant in variants]
        )
    return copy.deepcopy(value)


class _ClaudeCodeUserId(LiteLLMBaseModel):
    """The JSON Claude Code packs into ``metadata.user_id``; only ``session_id`` is per conversation."""

    model_config = ConfigDict(frozen=True)

    session_id: str


@dataclass(frozen=True, slots=True)
class MessagesKeyHashStamp:
    key_hash: str
    cache_key_hint: str | None


_messages_key_hash_stamp: Final[ContextVar[MessagesKeyHashStamp | None]] = ContextVar(
    "messages_key_hash_stamp", default=None
)


@contextmanager
def messages_key_hash_stamp(stamp: MessagesKeyHashStamp | None) -> Generator[None]:
    token: Final = _messages_key_hash_stamp.set(stamp)
    try:
        yield
    finally:
        _messages_key_hash_stamp.reset(token)


def current_messages_key_hash_stamp() -> MessagesKeyHashStamp | None:
    return _messages_key_hash_stamp.get()


def prompt_cache_key_from_user_id(user_id: object) -> str | None:
    """The per-session key Claude Code carries inside ``metadata.user_id``, or nothing.

    Anthropic defines ``user_id`` as an opaque end-user id, so a plain string names a person, not
    a conversation. Keying the provider cache on it pins every parallel session and subagent of that
    person to one slot, which caches worse than the provider's own prompt-prefix hashing does.
    """
    if not isinstance(user_id, str):
        return None
    try:
        return _ClaudeCodeUserId.model_validate_json(user_id).session_id[:OPENAI_MAX_PROMPT_CACHE_KEY_LENGTH] or None
    except ValidationError:
        return None


PROXY_SUB_CALL_METADATA_KEYS: Final = (
    "user_api_key",
    "user_api_key_hash",
    "user_api_key_alias",
    "user_api_key_team_id",
    "user_api_key_team_alias",
    "user_api_key_user_id",
    "user_api_key_user_email",
    "user_api_key_org_id",
    "user_api_key_project_id",
    "user_api_key_end_user_id",
    "user_api_end_user_max_budget",
    "user_api_key_model_max_budget",
    "user_api_key_team_model_max_budget",
    "user_api_key_user_model_max_budget",
    "user_api_key_team_member_model_max_budget",
    "user_api_key_end_user_model_max_budget",
    "user_api_key_organization_model_max_budgets",
    "user_api_key_project_model_max_budgets",
    "user_api_key_tag_model_max_budgets",
    "litellm_call_id",
    "litellm_parent_otel_span",
    "headers",
    SESSION_ID_GENERATED_METADATA_KEY,
    CALLER_SESSION_ID_METADATA_KEY,
)
_LANGFUSE_EXISTING_TRACE_HEADER: Final = "langfuse_existing_trace_id"
_USER_API_KEY_AUTH_METADATA_KEY: Final = "user_api_key_auth"
_OBJECT_MAPPING: Final = TypeAdapter(Mapping[str, object])
_OBJECT_LIST: Final = TypeAdapter(list[object])


_NO_SETTINGS: Final[Mapping[str, object]] = MappingProxyType({})


def proxy_general_settings() -> Mapping[str, object]:
    """The running proxy's ``general_settings``; empty for SDK callers and before the proxy config loads."""
    try:
        from litellm.proxy.proxy_server import general_settings
    except ImportError:
        return _NO_SETTINGS
    return general_settings or _NO_SETTINGS


def proxy_sub_call_metadata(
    parent_litellm_metadata: Mapping[str, object] | None,
) -> dict[str, object]:  # mutable-ok: the router writes model_group and fallback keys into the metadata it is handed
    """The parent request's auth, budget, and header fields, so a sub-call bills the same key, team, and end
    user, the router filters deployments by the caller's access groups, and header-driven logging options
    such as message redaction apply to it, plus a session the proxy minted together with its marker, so session
    totals, OTel conversation ids, and provider affinity headers treat that session on the sub-call as no caller's
    just as they do on the parent, and the caller's session an ``x-litellm-trace-id`` header displaced, so the
    sub-call logs in the session the parent does. The sub-call is marked as inheriting that session, so session-keyed
    routers never count it as a turn of the parent's conversation. The caller's auth object goes without its budget
    reservation, which belongs to the parent request."""
    if not parent_litellm_metadata:
        return {SESSION_ID_INHERITED_METADATA_KEY: True}
    carried: Final = {
        **{key: parent_litellm_metadata[key] for key in PROXY_SUB_CALL_METADATA_KEYS if key in parent_litellm_metadata},
        **minted_session_metadata(parent_litellm_metadata),
        SESSION_ID_INHERITED_METADATA_KEY: True,
    }
    caller: Final = parent_litellm_metadata.get(_USER_API_KEY_AUTH_METADATA_KEY)
    if caller is None:
        return carried
    return {**carried, _USER_API_KEY_AUTH_METADATA_KEY: sanitize_user_api_key_auth(caller)}


class ProxySubCallLoggingKwargs(StandardCallbackDynamicParams, total=False):
    litellm_trusted_callback_vars: ReadOnly[Mapping[str, object]]
    proxy_server_request: ReadOnly[Mapping[str, Mapping[str, str]]]
    litellm_session_id: ReadOnly[str]
    litellm_trace_id: ReadOnly[str]


def proxy_sub_call_logging_kwargs(parent_kwargs: Mapping[str, object]) -> ProxySubCallLoggingKwargs:
    """The parent request's callback params, proxy-stamped callback vars, and session and trace ids, so a sub-call
    logs in the same session and under the same message-logging and callback-disable settings as the request it
    serves. The session, sent top-level or in ``litellm_metadata``, goes as the top-level ``litellm_session_id``,
    while metadata ``session_id``, which deployment affinity and complexity router tier pins read, carries only a
    session the proxy minted, beside its marker, through ``proxy_sub_call_metadata``. Of the parent's
    ``proxy_server_request`` only the ``x-litellm-disable-callbacks`` header is carried, since dispatch reads it there:
    the router reads per-request routing inputs from the rest, such as the Claude Code session that would pull a
    sub-call off its configured model, and redaction headers already ride in ``proxy_sub_call_metadata``. Beside it
    goes the Langfuse trace the parent logs to, as ``langfuse_existing_trace_id``, so the sub-call lands in that trace
    without renaming it."""
    parent_logging: Final = litellm_logging_obj_from_kwargs(parent_kwargs)
    session: Final = _parent_session(parent_kwargs)
    parent_params: Final[ProxySubCallLoggingKwargs] = (
        {**parent_logging.standard_callback_dynamic_params, **session} if parent_logging is not None else session
    )
    disable_header: Final = _disable_callbacks_header(parent_kwargs)
    sub_call_headers: Final = {
        **({} if disable_header is None else {X_LITELLM_DISABLE_CALLBACKS: disable_header}),
        **_parent_langfuse_trace_header(parent_kwargs, parent_logging),
    }
    dynamic_params: Final[ProxySubCallLoggingKwargs] = (
        {**parent_params, "proxy_server_request": {"headers": sub_call_headers}} if sub_call_headers else parent_params
    )
    trusted_vars: Final = object_mapping(parent_kwargs.get(TRUSTED_CALLBACK_VARS_FIELD))
    if trusted_vars is None:
        return dynamic_params
    return {**dynamic_params, "litellm_trusted_callback_vars": trusted_vars}


def proxy_sub_call_trace_id(parent_kwargs: Mapping[str, object]) -> str | None:
    """The trace id the parent call resolved, whether the caller sent it in the body or the proxy minted it, so a
    sub-call passes a team's ``require_trace_id`` check whenever the parent did."""
    body_trace_id: Final = parent_kwargs.get("litellm_trace_id")
    if isinstance(body_trace_id, str) and body_trace_id:
        return body_trace_id
    parent_logging: Final = litellm_logging_obj_from_kwargs(parent_kwargs)
    logged_trace_id: Final = parent_logging.litellm_trace_id if parent_logging is not None else None
    return logged_trace_id if isinstance(logged_trace_id, str) and logged_trace_id else None


def _parent_session(parent_kwargs: Mapping[str, object]) -> ProxySubCallLoggingKwargs:
    session_id: Final = _parent_session_id(parent_kwargs)
    trace_id: Final = proxy_sub_call_trace_id(parent_kwargs)
    session: Final[ProxySubCallLoggingKwargs] = {"litellm_session_id": session_id} if session_id else {}
    return session if trace_id is None else {**session, "litellm_trace_id": trace_id}


def _parent_session_id(parent_kwargs: Mapping[str, object]) -> str | None:
    top_level: Final = parent_kwargs.get("litellm_session_id")
    if isinstance(top_level, str) and top_level:
        return top_level
    litellm_metadata: Final = object_mapping(parent_kwargs.get("litellm_metadata"))
    in_metadata: Final = litellm_metadata.get("session_id") if litellm_metadata is not None else None
    return in_metadata if isinstance(in_metadata, str) and in_metadata else None


def _parent_langfuse_trace_header(
    parent_kwargs: Mapping[str, object], parent_logging: "LiteLLMLoggingObject | None"
) -> Mapping[str, str]:
    if parent_logging is None:
        return {}
    from litellm.integrations.langfuse.langfuse import request_langfuse_trace_id
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    parent_logged_params: Final = object_mapping(
        parent_logging.litellm_params  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # Logging.litellm_params is untyped
    )
    logged_params: Final = {**(parent_logged_params or {}), **parent_kwargs}
    params: Final = {
        **logged_params,
        "metadata": parent_kwargs["litellm_metadata"]
        if "litellm_metadata" in parent_kwargs
        else logged_params.get("metadata"),
    }
    trace_id: Final = request_langfuse_trace_id(
        params,
        standard_trace_id=StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(parent_logging, params),
        litellm_trace_id=parent_logging.litellm_trace_id,
        litellm_call_id=parent_logging.litellm_call_id,
    )
    return {} if trace_id is None else {_LANGFUSE_EXISTING_TRACE_HEADER: trace_id}


def _disable_callbacks_header(parent_kwargs: Mapping[str, object]) -> str | None:
    parent_request: Final = object_mapping(parent_kwargs.get("proxy_server_request"))
    headers: Final = object_mapping(parent_request.get("headers")) if parent_request is not None else None
    header: Final = headers.get(X_LITELLM_DISABLE_CALLBACKS) if headers is not None else None
    return header if isinstance(header, str) else None


def object_mapping(value: object) -> Mapping[str, object] | None:
    try:
        return _OBJECT_MAPPING.validate_python(value)
    except ValidationError:
        return None


def litellm_logging_obj_from_kwargs(kwargs: Mapping[str, object]) -> "LiteLLMLoggingObject | None":
    """The logging object the bridged call logs through, when the caller supplied one."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    candidate: Final = kwargs.get("litellm_logging_obj")
    return candidate if isinstance(candidate, Logging) else None


_RECOVERED_REQUEST_BODY_FIELDS: Final = frozenset(
    {
        "model",
        "messages",
        "input",
        "instructions",
        "system",
        "max_tokens",
        "max_output_tokens",
        "temperature",
        "top_p",
        "top_k",
        "stream",
        "tools",
        "tool_choice",
        "reasoning",
        "reasoning_effort",
        "reasoning_summary",
        "thinking",
        "include",
        "metadata",
        "store",
        "stop",
        "stop_sequences",
        "text",
        "output_format",
        "output_config",
        "context_management",
        "extra_body",
        "service_tier",
        "prompt_cache_key",
        "truncation",
        "conversation",
        "parallel_tool_calls",
        "response_format",
    }
)


def _recovered_error_fields(error: BadRequestError) -> tuple[int, str | None, str]:
    raw_status: Final[object] = getattr(error, "status_code", 400)
    status_code: Final[int] = raw_status if isinstance(raw_status, int) else 400
    body: Final = as_str_mapping(getattr(error, "body", None))
    nested: Final = as_str_mapping(body.get("error")) if body is not None else None
    raw_type: Final[object] = (
        nested.get("type")
        if nested is not None
        else (body.get("type") if body is not None else getattr(error, "type", None))
    )
    error_type: Final[str | None] = raw_type if isinstance(raw_type, str) and raw_type and raw_type != "error" else None
    nested_message: Final[object] = nested.get("message") if nested is not None else None
    body_message: Final[object] = body.get("message") if body is not None else None
    raw_message: Final[str] = (
        nested_message
        if isinstance(nested_message, str) and nested_message
        else (body_message if isinstance(body_message, str) and body_message else (error.message or str(error)))
    )
    return status_code, error_type, redact_string(raw_message)[:1000]


_UNCOPYABLE_ERRORS: Final = (
    TypeError,
    copy.Error,
    pickle.PickleError,
    AttributeError,
    RecursionError,
    NotImplementedError,
)
_CopyT = TypeVar("_CopyT")


def _try_deepcopy(value: _CopyT) -> _CopyT:
    try:
        return copy.deepcopy(value)
    except _UNCOPYABLE_ERRORS:
        try:
            return copy.copy(value)
        except _UNCOPYABLE_ERRORS:
            return value


def _retried_request_body_snapshot(request_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    return {
        key: _try_deepcopy(value)
        for key, value in request_kwargs.items()
        if key in _RECOVERED_REQUEST_BODY_FIELDS and value is not None
    }


def preserving_original_request_for_replay(
    logging_obj: "LiteLLMLoggingObject | None",
) -> AbstractContextManager[None]:
    if logging_obj is None:
        return nullcontext()
    return logging_obj.preserving_original_request_for_replay()


def record_recovered_messages_adapter_error(
    *,
    logging_obj: "LiteLLMLoggingObject | None",
    error: BadRequestError,
    trigger: str,
    model: str,
    retried_request_kwargs: Mapping[str, object],
) -> StandardLoggingRecoveredProviderError:
    status_code, error_type, error_message = _recovered_error_fields(error)
    existing: Final[tuple[StandardLoggingRecoveredProviderError, ...]] = (
        tuple(logging_obj.recovered_provider_errors or ()) if logging_obj is not None else ()
    )
    attempt: Final = len(existing) + 1
    litellm.verbose_logger.warning(
        "Anthropic /v1/messages: retrying after a recoverable HTTP error "
        "(status=%s, trigger=%s, model=%s, attempt=%s).",
        status_code,
        trigger,
        model,
        attempt,
    )
    entry: Final = StandardLoggingRecoveredProviderError(
        attempt=attempt,
        status_code=status_code,
        trigger=trigger,
        error_type=error_type,
        error_message=error_message,
    )
    if logging_obj is not None:
        logging_obj.record_recovered_provider_errors(
            (*existing, entry),
            retried_request_body=_retried_request_body_snapshot(retried_request_kwargs),
        )
    return entry


def anthropic_sse_frame(event: Mapping[str, object]) -> bytes:
    return f"event: {event.get('type', 'message')}\ndata: {json.dumps(event)}\n\n".encode()


def local_model_name(model: str, custom_llm_provider: object) -> str:
    """The id the provider itself knows, for reporting back to the caller in ``message_start``."""
    return model.removeprefix(f"{custom_llm_provider}/") if isinstance(custom_llm_provider, str) else model


def is_reasoning_auto_summary_enabled() -> bool:
    """Check whether the default 'summary: detailed' injection is enabled (opt-in)."""
    return litellm.reasoning_auto_summary or os.getenv("LITELLM_REASONING_AUTO_SUMMARY", "false").lower() == "true"


def requested_reasoning_summary(thinking: Mapping[str, object]) -> str | None:
    if thinking.get("type") == "disabled":
        return None
    summary: Final = thinking.get("summary")
    if isinstance(summary, str):
        return summary
    display: Final = thinking.get("display")
    if display is not None:
        return None if display == "omitted" else "auto"
    return "auto" if thinking.get("type") == "between_tools" else None


def _list_items(value: object) -> Sequence[object]:
    try:
        return _OBJECT_LIST.validate_python(value, strict=True)
    except ValidationError:
        return ()


def content_blocks(content: object) -> tuple[Mapping[str, object], ...]:
    return tuple(block for block in map(as_str_mapping, _list_items(content)) if block is not None)


def _final_user_turn(messages: object) -> Iterator[Mapping[str, object]]:
    for message in map(as_str_mapping, reversed(_list_items(messages))):
        if message is None or message.get("role") != "user":
            return
        yield message


def is_between_tool_calls(request: Mapping[str, object]) -> bool:
    blocks: Final = chain.from_iterable(
        content_blocks(message.get("content")) for message in _final_user_turn(request.get("messages"))
    )
    return any(block.get("type") == "tool_result" for block in blocks)


def thinking_off_switch(request: Mapping[str, object]) -> ThinkingOffSwitch | None:
    thinking: Final = as_str_mapping(request.get("thinking"))
    thinking_type: Final = thinking.get("type") if thinking is not None else None
    if thinking_type == "disabled":
        return "disabled"
    if thinking_type == "between_tools" and not is_between_tool_calls(request):
        return "between_tools"
    return None


def _mapped_model_info(model: str, custom_llm_provider: str | None) -> ModelInfo | None:
    from litellm.utils import get_model_info

    try:
        return get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:
        return None


def _deployment_model_info(
    model: str, custom_llm_provider: str | None, deployment_model_info: object
) -> Mapping[str, object] | None:
    from litellm.utils import catalog_entry, is_generalized_model_info

    own_info: Final = as_str_mapping(deployment_model_info)
    if own_info is None:
        model_info: Final = _mapped_model_info(model, custom_llm_provider)
        return None if model_info is None or is_generalized_model_info(model_info) else model_info
    declared: Final = {key: value for key, value in own_info.items() if value is not None}
    return {**(catalog_entry(model, custom_llm_provider) or {}), **declared}


def _resolved_reasoning_efforts(
    model_info: Mapping[str, object] | None, model: str, custom_llm_provider: str | None
) -> tuple[str, ...] | None:
    from litellm.litellm_core_utils.reasoning_effort_capability import resolve_supported_reasoning_efforts
    from litellm.utils import has_catalog_entry

    if model_info is None:
        return None
    return resolve_supported_reasoning_efforts(
        model_info, deployment_is_mapped=has_catalog_entry(model, custom_llm_provider)
    )


def model_reasoning_efforts(model: str, custom_llm_provider: str | None) -> tuple[str, ...] | None:
    return _resolved_reasoning_efforts(_mapped_model_info(model, custom_llm_provider), model, custom_llm_provider)


def deployment_reasoning_efforts(
    model: str, custom_llm_provider: str | None, deployment_model_info: object
) -> tuple[str, ...] | None:
    return _resolved_reasoning_efforts(
        _deployment_model_info(model, custom_llm_provider, deployment_model_info), model, custom_llm_provider
    )


def _declares(model_info: Mapping[str, object] | None, capability: str) -> bool:
    return model_info is not None and model_info.get(capability) is True


def _confirms_minimal(model_info: Mapping[str, object] | None) -> bool:
    from litellm.litellm_core_utils.reasoning_effort_capability import declared_reasoning_efforts

    return model_info is not None and (
        declared_reasoning_efforts(model_info) is not None or _declares(model_info, "supports_minimal_reasoning_effort")
    )


def _lowest_tier_instead_of_off(levels: tuple[str, ...] | None, model_info: Mapping[str, object] | None) -> str | None:
    if not levels or REASONING_EFFORT_OFF in levels:
        return None
    tiers: Final = _LOWEST_REASONING_TIERS if _confirms_minimal(model_info) else _UNCONFIRMED_MINIMAL_LOWEST_TIERS
    return next((tier for tier in tiers if tier in levels), None)


def reasoning_off_level(
    model: str,
    custom_llm_provider: str | None,
    *,
    deployment_model_info: object,
    drop_params: bool,
    between_tools: bool,
) -> str | ClientEffort | None:
    model_info: Final = _deployment_model_info(model, custom_llm_provider, deployment_model_info)
    levels: Final = _resolved_reasoning_efforts(model_info, model, custom_llm_provider)
    if levels == () or (between_tools and levels is None):
        return None
    lowest_tier: Final = _lowest_tier_instead_of_off(levels, model_info)
    if lowest_tier is not None:
        return lowest_tier
    if not drop_params or not _reasons_without_confirming_none(model_info):
        return REASONING_EFFORT_OFF
    return ClientEffort.DROPPED


def drops_off_switch(
    request: Mapping[str, object],
    model: str,
    custom_llm_provider: str | None,
    *,
    deployment_model_info: object,
    drop_params: bool,
) -> bool:
    off_switch: Final = thinking_off_switch(request)
    return (
        off_switch is not None
        and reasoning_off_level(
            model,
            custom_llm_provider,
            deployment_model_info=deployment_model_info,
            drop_params=drop_params,
            between_tools=off_switch == "between_tools",
        )
        is ClientEffort.DROPPED
    )


def _reasons_without_confirming_none(model_info: Mapping[str, object] | None) -> bool:
    return _declares(model_info, "supports_reasoning") and not _declares(model_info, "supports_none_reasoning_effort")


def is_unconfirmed_none(
    effort: object, model: str, custom_llm_provider: str | None, *, deployment_model_info: object
) -> bool:
    if effort != REASONING_EFFORT_OFF:
        return False
    model_info: Final = _deployment_model_info(model, custom_llm_provider, deployment_model_info)
    return _resolved_reasoning_efforts(
        model_info, model, custom_llm_provider
    ) is None and _reasons_without_confirming_none(model_info)


def model_excludes_effort(
    effort: str, *, model: str, custom_llm_provider: str | None, deployment_model_info: object
) -> bool:
    from litellm.litellm_core_utils.reasoning_effort_capability import deployment_rounds_reasoning_effort

    if deployment_rounds_reasoning_effort(deployment_model_info):
        return False
    row_model: Final = _cost_map_model(model, deployment_model_info)
    levels: Final = deployment_reasoning_efforts(row_model, custom_llm_provider, deployment_model_info) or ()
    return (bool(levels) and effort not in levels) or is_unconfirmed_none(
        effort, row_model, custom_llm_provider, deployment_model_info=deployment_model_info
    )


def deployment_base_model(deployment_model_info: object) -> str | None:
    own_info: Final = as_str_mapping(deployment_model_info)
    base_model: Final = own_info.get("base_model") if own_info is not None else None
    return base_model if isinstance(base_model, str) and base_model else None


def _cost_map_model(model: str, deployment_model_info: object) -> str:
    return deployment_base_model(deployment_model_info) or model


def maps_bare_output_effort(model: str, custom_llm_provider: str | None, *, deployment_model_info: object) -> bool:
    from litellm.litellm_core_utils.reasoning_effort_capability import (
        deployment_rounds_reasoning_effort,
        resolve_supported_reasoning_efforts,
    )

    model_info: Final = _deployment_model_info(
        _cost_map_model(model, deployment_model_info), custom_llm_provider, deployment_model_info
    )
    return (
        model_info is not None
        and model_info.get("default_reasoning_effort") != REASONING_EFFORT_OFF
        and model_info.get("supports_reasoning") is not False
        and (
            deployment_rounds_reasoning_effort(deployment_model_info)
            or resolve_supported_reasoning_efforts(model_info, deployment_is_mapped=True) != ()
        )
    )


def unset_reasoning_effort(model: str, custom_llm_provider: str | None, *, deployment_model_info: object) -> str:
    from litellm.litellm_core_utils.reasoning_effort_utils import ANTHROPIC_DEFAULT_EFFORT

    model_info: Final = _deployment_model_info(
        _cost_map_model(model, deployment_model_info), custom_llm_provider, deployment_model_info
    )
    declared: Final = model_info.get("default_reasoning_effort") if model_info is not None else None
    return (
        declared
        if isinstance(declared, str) and declared in KNOWN_REASONING_EFFORTS and declared != REASONING_EFFORT_OFF
        else ANTHROPIC_DEFAULT_EFFORT
    )


def _provider_rounds_reasoning_effort(model: str, custom_llm_provider: str | None) -> bool:
    try:
        _, provider, _, _ = litellm.get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)
    except litellm.exceptions.BadRequestError:
        return False
    return provider in _PROVIDERS_ROUNDING_REASONING_EFFORT


def normalize_reasoning_effort_value(
    effort: str,
    model: str,
    custom_llm_provider: str | None = None,
    deployment_model_info: object = None,
) -> str:
    """Lower a tier the deployment does not accept to the nearest one it does, leaving others alone.

    A deployment whose own reasoning_effort_levels name a strength tier keeps the tier as sent, since
    completion() and responses() round it onto those levels. So does a provider whose chat config rounds
    the tier onto its models' levels itself, like zai.

    The accepted set is resolved by the same owner that answers ``/model_group/info``, so a level
    the proxy advertises is a level this path forwards.

    A deployment that refuses every step of a chain falls back to an accepted level read off that
    same set rather than to an assumed one, since an entry naming its levels outright can exclude
    the tiers the per-level flags treat as unconditional. ``none`` is never that fallback and is
    never degraded to, being an off switch rather than a tier; an always-on-thinking model is
    handled where the thinking block is built. A deployment accepting no tier at all keeps the
    chain's floor, which is what every deployment degraded to before there was anything to ask.
    """
    chain: Final = _EFFORT_DEGRADATION_CHAIN.get(effort)
    if chain is None:
        return effort

    from litellm.litellm_core_utils.reasoning_effort_capability import deployment_rounds_reasoning_effort

    if deployment_rounds_reasoning_effort(deployment_model_info) or _provider_rounds_reasoning_effort(
        model, custom_llm_provider
    ):
        return effort

    supported: Final = model_reasoning_efforts(_cost_map_model(model, deployment_model_info), custom_llm_provider)
    if not supported:
        return chain[-1]

    accepted_tiers: Final = tuple(level for level in supported if level != REASONING_EFFORT_OFF)
    return next((level for level in (*chain, *accepted_tiers) if level in supported), chain[-1])


_MESSAGE_ROLES: Final = frozenset({"user", "assistant", "system"})
_DROP_MALFORMED_MESSAGES_WARNING: Final = (
    "Dropping %d message(s) with an unsupported role for model=%s (drop_params=True), the first at %s. The provider "
    "never sees them, so the reply ignores what they held."
)
_Message = TypeVar("_Message")


@dataclass(frozen=True, slots=True)
class _MalformedMessage:
    param: str
    message: str
    droppable: bool = False


def _not_an_object(index: int) -> _MalformedMessage:
    return _MalformedMessage(f"messages.{index}", f"messages.{index}: Input does not match the expected shape.")


def message_fields(message: object) -> Mapping[str, object] | None:
    return as_str_mapping(message.model_dump() if isinstance(message, BaseModel) else message)


def _malformed_message(index: int, message: object) -> _MalformedMessage | None:
    match message_fields(message):
        case None:
            return _not_an_object(index)
        case {"role": str() as role} if role in _MESSAGE_ROLES:
            return None
        case {"role": str() as role} if role:
            return _MalformedMessage(
                f"messages.{index}.role",
                f'messages: Unexpected role "{role}". Allowed roles are "user", "assistant" or "system"',
                droppable=True,
            )
        case {"role": _}:
            return _MalformedMessage(
                f"messages.{index}.role", f"messages.{index}.role: Input should be 'user', 'assistant', 'system'"
            )
        case _:
            return _MalformedMessage(f"messages.{index}.role", f"messages.{index}.role: Field required")


def has_valid_role(message: object) -> bool:
    return _malformed_message(0, message) is None


def _rejection(error: _MalformedMessage, model: str, custom_llm_provider: str | None) -> MissingMessageRoleError:
    return MissingMessageRoleError(
        message=error.message,
        model=model,
        llm_provider=custom_llm_provider,
        body={"type": "invalid_request_error", "param": error.param},
    )


def reject_messages_that_are_not_objects(messages: Sequence[object], model: str) -> None:
    index: Final = next((index for index, message in enumerate(messages) if message_fields(message) is None), None)
    if index is not None:
        raise _rejection(_not_an_object(index), model, None)


def messages_with_valid_roles(
    messages: Sequence[_Message], model: str, custom_llm_provider: str | None, drop_params: object
) -> Sequence[_Message]:
    malformed: Final = tuple(starmap(_malformed_message, enumerate(messages)))
    first_malformed: Final = next((error for error in malformed if error is not None), None)
    if first_malformed is None:
        return messages
    kept: Final = tuple(message for message, error in zip(messages, malformed, strict=True) if error is None)
    drops: Final = drops_unsupported_params(drop_params)
    first_undroppable: Final = next(
        (error for error in malformed if error is not None and not (drops and error.droppable)), None
    )
    if kept and first_undroppable is None:
        litellm.verbose_logger.warning(
            _DROP_MALFORMED_MESSAGES_WARNING, len(messages) - len(kept), model, first_malformed.param
        )
        return kept
    raise _rejection(first_undroppable or first_malformed, model, custom_llm_provider)
