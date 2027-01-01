import asyncio
import copy
import hashlib
import itertools
import json
import os
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    Protocol,
    TypeAlias,
    cast,  # noqa: TID251  # narrows untyped deployment and credential payloads
)
from urllib.parse import parse_qsl, unquote_plus, urlencode, urlsplit, urlunsplit
from weakref import WeakSet

from fastapi import HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, TypeAdapter
from pydantic import ValidationError as PydanticValidationError
from starlette.datastructures import Headers
from starlette.requests import HTTPConnection
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger, verbose_proxy_logger
from litellm._service_logger import ServiceLogging
from litellm._uuid import uuid
from litellm.constants import (
    BAGGAGE_MAPPED_TAGS_METADATA_KEY,
    BILLED_RETRY_ATTEMPT_METADATA_KEY,
    CALLER_SESSION_ID_METADATA_KEY,
    CLIENT_OUTPUT_CEILING_METADATA_KEY,
    COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY,
    CONSUMED_REQUEST_TAGS_METADATA_KEY,
    DEFAULT_MAX_RECURSE_DEPTH,
    EXACT_CACHE_NO_PARTITION,
    EXACT_CACHE_PARTITION_METADATA_KEY,
    GOOGLE_DECISIONS_REQUEST_KWARG,
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    LITELLM_PROXY_MASTER_KEY_ALIAS,
    LITELLM_TRACE_CONTROL_METADATA_FIELDS,
    MANAGED_BACKGROUND_RESPONSE_METADATA_KEY,
    OTEL_SERVICE_NAME_METADATA_KEYS,
    PRE_CALL_EXECUTED_GUARDRAILS_KEY,
    PREVIOUS_RESPONSE_IDS_METADATA_KEY,
    PROXY_STAMPED_AGENT_METADATA_KEYS,
    REDACTED_HEADER_VALUE,
    ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY,
    ROUTING_REQUEST_TAGS_METADATA_KEY,
    SEMANTIC_CACHE_POLICY_KEY,
    SENT_SESSION_ID_PARAM_KEY,
    SESSION_DEPLOYMENT_AFFINITY_CONVERSATION_METADATA_KEY,
    SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY,
    SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY,
    SESSION_ID_GENERATED_METADATA_KEY,
    SESSION_ID_INHERITED_METADATA_KEY,
    SESSION_ID_OMITTED_METADATA_KEY,
    TYPESAFE_DANGER_ZONE_HEADER_PREFIX,
    UI_SESSION_TOKEN_TEAM_ID,
    USAGE_BASED_ROUTING_COUNTED_TOKENS_METADATA_KEY,
    VECTOR_STORE_CALLER_METADATA_KWARG,
    WEBSOCKET_SUBPROTOCOL_API_KEY_PREFIX,
    X_LITELLM_DISABLE_CALLBACKS,
)
from litellm.cost.shared.guardrail_cost import object_mapping
from litellm.integrations.custom_guardrail import merged_guardrail_entries, without_server_streaming_classification
from litellm.integrations.custom_logger_v2.dispatcher import RequestScope
from litellm.integrations.custom_logger_v2.host import enter_request_scope
from litellm.integrations.custom_logger_v2.logger import CustomLoggerV2
from litellm.integrations.custom_logger_v2.selection import RequestSelection
from litellm.litellm_core_utils.clientside_credential_handler import (
    FALLBACK_ENTRY_CREDENTIALS_KWARG,
    is_blank_configurable_credential,
    is_blank_credential,
    is_whitespace_only,
)
from litellm.litellm_core_utils.core_helpers import (
    apply_best_effort_alias,
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    decoded_json_object,
    is_codex_user_agent,
    is_github_copilot_chat_user_agent,
    is_opencode_user_agent,
    iter_items,
    normalize_drop_params,
    require_attributes,
)
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.get_provider_specific_headers import ANTHROPIC_USER_PROFILE_ID_PROVIDERS
from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
    REQUEST_READABLE_CALLBACK_PARAMS,
    TRUSTED_CALLBACK_VARS_FIELD,
    _request_blocked_callback_params,
    is_callback_env_reference,
    iter_client_callback_metadata_dicts,
)
from litellm.litellm_core_utils.internal_call_metadata import MODEL_ACCESS_GROUP_METADATA_KEY
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.redact_messages import is_redacted_no_log_call, redacts_no_log_request
from litellm.litellm_core_utils.safe_json_loads import safe_json_loads, safe_json_loads_value
from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker, mask_credentials_in_payload
from litellm.litellm_core_utils.url_utils import (
    is_url_destination_allowed_by_host,
    provider_url_destination_candidates,
)
from litellm.llms.anthropic.common_utils import ANTHROPIC_OAUTH_FORWARD_PROVIDERS, anthropic_oauth_token_from_header
from litellm.llms.anthropic.messages.utils import (
    MessagesKeyHashStamp,
    prompt_cache_key_from_user_id,
)
from litellm.llms.sap.credentials import reject_credential_document_naming_server_files
from litellm.proxy._types import (
    STORED_CALLBACK_ENTRY,
    AddTeamCallback,
    CommonProxyErrors,
    LitellmDataForBackendLLMCall,
    LiteLLMRoutes,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    SpecialHeaders,
    TeamCallbackMetadata,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_utils import (
    caller_aws_field_paths,
    coerce_user_id_to_str,
    get_request_route,
    get_request_route_template,
    is_valid_anthropic_user_profile_id,
    reject_unopted_credential_document,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.common_utils.ai_tool_identity import ai_tool_budget_tags, is_system_tag
from litellm.proxy.common_utils.callback_config_validation import has_invalid_logging_callback_vars, object_sequence
from litellm.proxy.common_utils.callback_utils import (
    decrypted_callback_metadata,
    get_metadata_variable_name_from_kwargs,
    key_logging_entries,
    stored_logging_entries,
    strip_callback_config,
)
from litellm.proxy.common_utils.customer_usage import (
    CUSTOMER_USAGE_METADATA_KEY,
    CustomerUsageDatabase,
    CustomerUsageFailure,
    ResolvedCustomerUsage,
    customer_usage_fields,
    customer_usage_http_status,
    customer_usage_key_fields,
    customer_usage_requested,
    resolve_customer_usage,
)
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    DecodedJson,
    JsonNestedTooDeep,
    _safe_get_request_headers,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    decode_json_within_nesting_limit,
    detach_request_parsed_body,
    safe_get_request_headers,
)
from litellm.proxy.spend_tracking.carried_budget_state import carried_budget_metadata
from litellm.types.caching import ExactCacheScope
from litellm.types.integrations.anthropic_cache_control_hook import GATEWAY_INJECTED_CACHE_METADATA_KEY
from litellm.types.proxy.auth.customer_hierarchy import customer_budget_scopes_metadata
from litellm.types.proxy.auth.user_api_key_auth import jwt_session_key
from litellm.types.semantic_cache import (
    CachePolicyScope,
    SemanticCacheParams,
    SemanticCachePolicy,
    semantic_cache_params,
)

# Cache special headers as a frozenset for O(1) lookup performance
_SPECIAL_HEADERS_CACHE: Final = frozenset(str(v.value).lower() for v in SpecialHeaders)

_DECODED_JSON: Final = TypeAdapter(object)


def resolve_response_cache_policy(auth: UserAPIKeyAuth, *, semantic: bool) -> SemanticCachePolicy:
    scoped: Final[tuple[tuple[CachePolicyScope, SemanticCacheParams | None], ...]] = (
        ("key", semantic_cache_params(attribute_or_none(auth, "metadata"))),
        ("user", auth.user_semantic_cache_params),
        ("team", semantic_cache_params(auth.team_metadata)),
    )
    policy: Final = next(
        (
            SemanticCachePolicy(scope=scope, params=params)
            for scope, params in scoped
            if params is not None and (semantic or params.enabled is not None or params.ttl is not None)
        ),
        SemanticCachePolicy(scope="global"),
    )
    if semantic or policy.params is None:
        return policy
    enabled: Final = next(
        (params.enabled for _, params in scoped if params is not None and params.enabled is not None), None
    )
    ttl: Final = next((params.ttl for _, params in scoped if params is not None and params.ttl is not None), None)
    return SemanticCachePolicy(scope=policy.scope, params=SemanticCacheParams(enabled=enabled, ttl=ttl))


def _response_cache_fields(request: object, auth: UserAPIKeyAuth) -> Mapping[str, object]:
    response_cache: Final = litellm.cache
    if response_cache is None:
        return MappingProxyType({})
    semantic: Final = response_cache.is_semantic_cache()
    policy: Final = resolve_response_cache_policy(auth, semantic=semantic)
    if not semantic and policy.scope == "global":
        return MappingProxyType({})
    request_fields: Final = as_str_mapping(request)
    cache_controls: Final = _request_fields(request_fields.get("cache") if request_fields is not None else None)
    key_metadata: Final = as_str_mapping(attribute_or_none(auth, "metadata"))
    key_controls: Final = as_str_mapping(key_metadata.get("cache")) if key_metadata is not None else None
    key_opts_out: Final = (
        not semantic
        and key_controls is not None
        and (key_controls.get("use-cache", True) is not True or key_controls.get("no-cache", False) is not False)
    )
    effective_policy: Final = (
        SemanticCachePolicy(scope=policy.scope, params=policy.params, key_opted_out=True) if key_opts_out else policy
    )
    return {"cache": {**cache_controls, SEMANTIC_CACHE_POLICY_KEY: effective_policy}}


_OBJECT_LIST_ADAPTER: Final = TypeAdapter(list[object])
_STR_TUPLE_ADAPTER: Final = TypeAdapter(tuple[str, ...])
_CREDENTIAL_HEADER_NAMES: Final = SpecialHeaders.litellm_credential_header_names() | frozenset(
    {"cookie", "proxy-authorization", "x-amz-security-token"}
)
_TRANSPORT_ONLY_CREDENTIAL_KEYS: Final = frozenset({"provider_specific_header", "headers", "api_key"})
_REQUEST_FIELDS: Final = TypeAdapter(Mapping[str, object])


class _CustomerPolicyCarrier(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_api_key_auth: object = None


_CUSTOMER_REQUEST_MODELS: Final[TypeAdapter[str | tuple[str, ...] | None]] = TypeAdapter(str | tuple[str, ...] | None)


def customer_request_auth(data: Mapping[str, object]) -> UserAPIKeyAuth | None:
    carriers: Final = tuple(
        _CustomerPolicyCarrier.model_validate(customer_usage_fields(data.get(field)))
        for field in ("metadata", "litellm_metadata")
    )
    return next(
        (carrier.user_api_key_auth for carrier in carriers if isinstance(carrier.user_api_key_auth, UserAPIKeyAuth)),
        None,
    )


def check_customer_request_model_access(
    data: Mapping[str, object], auth: UserAPIKeyAuth | None, llm_router: "Router | None"
) -> None:
    if auth is None or not auth.customer_model_scopes:
        return
    from litellm.proxy.auth.auth_checks import check_customer_model_access
    from litellm.proxy.auth.auth_utils import request_fallback_model_names

    requested: Final = _CUSTOMER_REQUEST_MODELS.validate_python(data.get("model"))
    names: Final = (requested,) if isinstance(requested, str) else (requested or ())
    for model in (*names, *request_fallback_model_names(data)):
        check_customer_model_access(model=model, valid_token=auth, llm_router=llm_router)


async def resolve_customer_request_usage(
    metadata: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth
) -> ResolvedCustomerUsage | None:
    from litellm.proxy.proxy_server import prisma_client

    key_metadata: Final = customer_usage_key_fields(user_api_key_dict)
    usage: Final = await resolve_customer_usage(
        metadata=metadata,
        key_metadata=key_metadata,
        administrator=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
        database=require_attributes(
            prisma_client.db,
            CustomerUsageDatabase,
            "litellm_customerorganizationtable",
            "litellm_customerteamtable",
            "litellm_customermembertable",
        )
        if prisma_client is not None and customer_usage_requested(metadata, key_metadata)
        else None,
    )
    if isinstance(usage, CustomerUsageFailure):
        raise HTTPException(status_code=customer_usage_http_status(usage.error), detail=usage.error.value)
    return usage


_REQUEST_ENTRIES: Final = TypeAdapter(tuple[object, ...])

# Matches any header of the form x-<something>-session-id (case-insensitive).
# Excludes the two explicit litellm headers which are handled with higher priority.
_GENERIC_SESSION_ID_HEADER_RE: Final = re.compile(r"^x-.+-session-id$", re.IGNORECASE)
_EXPLICIT_SESSION_HEADERS: Final = frozenset({"x-litellm-trace-id", "x-litellm-session-id"})
# Codex carries its conversation uuid in unprefixed headers, so the
# x-<vendor>-session-id convention above never matches it. Current builds send
# ``session-id``/``thread-id``; builds before the codex-api split sent
# ``session_id``/``conversation_id``. Ordered session before thread.
_CODEX_SESSION_ID_HEADERS: Final = ("session-id", "session_id", "thread-id", "conversation_id")
_BEDROCK_SESSION_ID_METADATA_KEYS: Final = ("sessionId", "threadId", "conversationId")
# Session-id values must be non-empty strings of alphanumerics, hyphens, or underscores
# (covers UUIDs and most common session-id formats).
_SESSION_ID_VALUE_RE: Final = re.compile(r"^[a-zA-Z0-9_\-]{8,}$")

_SHA256_HEX_RE: Final = re.compile(r"^[0-9a-f]{64}$")

SCHEDULER_PRIORITY_HEADER: Final = "x-litellm-priority"
ROUTER_SCHEDULED_ROUTE_TYPES: Final = frozenset({"acompletion", "atext_completion"})

# W3C Trace Context traceparent header: https://www.w3.org/TR/trace-context/
# e.g. "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
_TRACEPARENT_RE: Final = re.compile(r"^[0-9a-f]{2}-([0-9a-f]{32})-[0-9a-f]{16}-[0-9a-f]{2}$", re.IGNORECASE)


def _trace_id_from_traceparent(traceparent: str) -> str | None:
    """Extract the trace-id from a W3C Trace Context traceparent header, e.g.
    "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01" -> the 32-hex
    trace-id in the middle. An all-zero trace-id is invalid per spec and is
    rejected, matching how the OpenTelemetry SDK itself treats it."""
    match: Final = _TRACEPARENT_RE.match(traceparent.strip())
    if not match:
        return None
    trace_id: Final = match.group(1).lower()
    return trace_id if trace_id != "0" * 32 else None


def _trace_id_from_otel_span(span: "OtelSpan | None") -> str | None:
    if span is None:
        return None
    try:
        span_context: Final = span.get_span_context()
        is_valid: Final = span_context.is_valid
        trace_id: Final = cast(object, span_context.trace_id)  # cast-ok: trace_id is int at runtime; tests mock it
    except AttributeError:
        return None
    if not is_valid or not isinstance(trace_id, int):
        return None
    return format(trace_id, "032x")


def _ignored_caller_trace_id(span: "OtelSpan | None") -> str | None:
    """The caller's trace id the request's server span did not continue because the proxy ignores context
    propagation, so LiteLLM's trace id still follows the caller."""
    if str_to_bool(os.getenv("OTEL_IGNORE_CONTEXT_PROPAGATION")) is not True:
        return None
    try:
        from litellm.integrations.otel.plumbing.named_trace import ignored_caller_trace_id
    except ImportError:
        return None
    trace_id: Final = ignored_caller_trace_id(span)
    return None if trace_id is None else format(trace_id, "032x")


def _caller_trace_id_in_tracestate(headers: Mapping[str, object]) -> str | None:
    """The trace id of the original caller that a proxy ignoring context propagation wrote into the ``tracestate``
    of a call it sent upstream, when that upstream calls the proxy back with it."""
    tracestate: Final = headers.get("tracestate")
    if not isinstance(tracestate, str) or str_to_bool(os.getenv("OTEL_IGNORE_CONTEXT_PROPAGATION")) is not True:
        return None
    try:
        from litellm.integrations.otel.model.config import caller_trace_id_in_tracestate, ignores_context_propagation
    except ImportError:
        return None
    return caller_trace_id_in_tracestate(tracestate) if ignores_context_propagation() else None


def add_otel_trace_id_to_request(
    data: dict[str, object], _metadata_variable_name: str, parent_otel_span: "OtelSpan | None"
) -> None:
    if data.get("litellm_trace_id"):
        return
    metadata: Final = data.get(_metadata_variable_name)
    requester_metadata: Final = data.get("metadata")
    if any(isinstance(m, dict) and m.get("trace_id") for m in (metadata, requester_metadata)):
        return
    trace_id: Final = _ignored_caller_trace_id(parent_otel_span) or _trace_id_from_otel_span(parent_otel_span)
    if trace_id is None:
        return
    data["litellm_trace_id"] = trace_id  # rebind-ok: data is an out-param
    if isinstance(metadata, dict):
        metadata["trace_id"] = trace_id


def _session_id_from_baggage(baggage: str) -> str | None:
    """Extract a session.id entry from a W3C Baggage header
    (https://www.w3.org/TR/baggage/), e.g. "session.id=abc-123,user.id=42"."""
    for pair in baggage.split(","):
        key, _, value = pair.strip().partition("=")
        if key.strip() == "session.id" and value.strip():
            return value.strip()
    return None


def _caller_trace_field(data: Mapping[str, object], metadata_variable_name: str, field: str) -> str | None:
    """The caller's value for a trace-control field, counted only when it is a
    usable id: a non-empty string. An explicitly empty/unusable value on the
    active metadata container still shadows the promoted requester value, but
    neither ever counts as "the caller supplied this field" on its own, so a
    numeric session id or an empty string cannot suppress the W3C header
    fallback or satisfy a missing-session-id policy."""
    active: Final = data.get(metadata_variable_name)
    if isinstance(active, Mapping) and field in active:
        active_map: Final = cast(Mapping[str, object], active)  # cast-ok: isinstance above, free-form JSON values
        active_value: Final = active_map[field]
        return active_value if isinstance(active_value, str) and active_value else None
    promoted: Final = metadata_variable_name == "litellm_metadata" and field in LITELLM_TRACE_CONTROL_METADATA_FIELDS
    requester: Final = data.get("metadata")
    if not promoted or not isinstance(requester, Mapping):
        return None
    requester_map: Final = cast(Mapping[str, object], requester)  # cast-ok: isinstance above, free-form JSON values
    requester_value: Final = requester_map.get(field)
    return requester_value if isinstance(requester_value, str) and requester_value else None


def _caller_body_session_id(data: Mapping[str, object], metadata_variable_name: str) -> str | None:
    top_level: Final = data.get("litellm_session_id")
    if isinstance(top_level, str) and top_level:
        return top_level
    return _caller_trace_field(data, metadata_variable_name, "session_id")


def _caller_session_beside_trace_header(
    normalized_headers: Mapping[str, str], data: Mapping[str, object], metadata_variable_name: str
) -> str | None:
    session_headers: Final = {key: value for key, value in normalized_headers.items() if key != "x-litellm-trace-id"}
    return get_chain_id_from_headers(session_headers) or _caller_body_session_id(data, metadata_variable_name)


def _claude_code_subagent_tier_session(normalized_headers: Mapping[str, str]) -> str | None:
    session: Final = normalized_headers.get("x-claude-code-session-id", "")
    agent: Final = normalized_headers.get("x-claude-code-agent-id", "")
    if not _SESSION_ID_VALUE_RE.fullmatch(session) or not _SESSION_ID_VALUE_RE.fullmatch(agent):
        return None
    return f"{session}:{agent}"


def _child_tier_session_metadata(
    normalized_headers: Mapping[str, str], data: Mapping[str, object], metadata_variable_name: str
) -> Mapping[str, str | None]:
    parent: Final = normalized_headers.get("x-parent-session-id")
    if not parent or not _SESSION_ID_VALUE_RE.fullmatch(parent):
        claude_code_subagent: Final = _claude_code_subagent_tier_session(normalized_headers)
        return {COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY: claude_code_subagent} if claude_code_subagent else {}
    own_headers: Final = {
        key: value
        for key, value in normalized_headers.items()
        if key not in ("x-parent-session-id", "x-litellm-trace-id")
    }
    active: Final = data.get(metadata_variable_name)
    inactive: Final = data.get("litellm_metadata")
    inactive_session: Final = (
        _caller_body_session_id(data, "litellm_metadata")
        if metadata_variable_name == "metadata"
        and not (isinstance(active, Mapping) and "session_id" in active)
        and isinstance(inactive, Mapping)
        else None
    )
    own_session: Final = (
        get_chain_id_from_headers(own_headers)
        or _get_anthropic_session_id_from_metadata(data.get("metadata"))
        or _caller_body_session_id(data, metadata_variable_name)
        or inactive_session
        or _session_id_from_baggage(normalized_headers.get("baggage", ""))
    )
    return {COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY: own_session if own_session != parent else None}


def _drop_client_session_metadata(request_body: Mapping[str, object]) -> None:
    for metadata_key in ("metadata", "litellm_metadata"):
        if isinstance(metadata := request_body.get(metadata_key), dict):
            for key in (CALLER_SESSION_ID_METADATA_KEY, COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY):
                cast(dict[str, object], metadata).pop(key, None)  # cast-ok: request metadata is a str-keyed JSON object


_PROXY_SET_METADATA_KEYS: Final = frozenset(
    {CALLER_SESSION_ID_METADATA_KEY, BAGGAGE_MAPPED_TAGS_METADATA_KEY, COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY}
)
_METADATA_TAGS_ADAPTER: Final = TypeAdapter(tuple[object, ...])


def _requester_metadata_snapshot(metadata: Mapping[str, object]) -> Mapping[str, object]:
    requester: Final = {key: value for key, value in metadata.items() if key not in _PROXY_SET_METADATA_KEYS}
    stamp: Final = metadata.get(BAGGAGE_MAPPED_TAGS_METADATA_KEY)
    tags: Final = requester.get("tags")
    if not isinstance(stamp, BaggageMappedTagsStamp) or not isinstance(tags, list):
        return copy.deepcopy(requester)
    sent_tags: Final = [tag for tag in _METADATA_TAGS_ADAPTER.validate_python(tags) if tag not in stamp.tags]
    without_tags: Final = {key: value for key, value in requester.items() if key != "tags"}
    return copy.deepcopy({**without_tags, "tags": sent_tags} if sent_tags else without_tags)


def _stampable_key_hash(user_api_key_dict: UserAPIKeyAuth) -> str | None:
    """Only proxy-validated keys are stamped, proven by the unforgeable
    via_virtual_key marker AND a known non-secret shape: the sha256 hex digest
    UserAPIKeyAuth stores virtual keys in, or the master key's stable alias.
    Custom-auth credentials arrive raw (never forward auth material) and hashed
    JWTs rotate on re-issue (useless as a stable ban id), so both are skipped."""
    api_key: Final = user_api_key_dict.api_key
    if not user_api_key_dict.via_virtual_key or api_key is None:
        return None
    if api_key == LITELLM_PROXY_MASTER_KEY_ALIAS or _SHA256_HEX_RE.fullmatch(api_key):
        return api_key
    return None


_ANTHROPIC_SESSION_ID_VALUE_RE: Final = re.compile(r"^[a-zA-Z0-9_\-]+$")


def _sanitize_for_log(value: object) -> str:
    """
    Basic log sanitization helper to reduce log-injection risk.

    Removes newline and carriage-return characters so user-controlled
    values cannot forge additional log lines when written to text logs.
    """
    try:
        text = str(value)
    except Exception:
        # Fallback to repr if str() fails for any reason
        text = repr(value)
    # Strip CR/LF characters commonly used for log injection
    return text.replace("\r", "").replace("\n", "")


def sanitize_for_log(value: object) -> str:
    return _sanitize_for_log(value)


from litellm.litellm_core_utils.routing_common_utils import (
    metadata_defaults_under_request,
    resolve_model_group_alias,
)
from litellm.proxy.pricing_currency import (
    PRICING_CURRENCY_FIELD,
    PricingCurrencyRejected,
    ReferenceRateLookup,
    reference_rates,
    usd_request_prices,
)
from litellm.router import Router
from litellm.secret_managers.main import get_secret_bool, str_to_bool
from litellm.types.litellm_params import (
    AGENTIC_LOOP_KWARG_NAMES,
    PROMPT_MANAGEMENT_APPLIED_FIELD,
    STREAM_USAGE_INJECTED_FIELD,
)
from litellm.types.llms.anthropic import (
    ANTHROPIC_ADVISOR_TOOL_TYPE,
    ANTHROPIC_API_HEADERS,
    ANTHROPIC_OAUTH_TOKEN_PREFIX,
    ANTHROPIC_USER_PROFILE_ID_HEADER,
    ANTHROPIC_USER_PROFILE_ID_METADATA_KEY,
    FORWARD_ANTHROPIC_USER_PROFILE_ID_SETTING,
)
from litellm.types.router import (
    BaggageMappedTagsStamp,
    ForwardedClientHeaders,
    holds_api_key_secret_reference,
)
from litellm.types.services import ServiceTypes
from litellm.types.utils import (
    API_KEY_SECRET_REFERENCE_REJECTION,
    BAGGAGE_METADATA_KEYS_VAR,
    CAPTURE_MESSAGE_CONTENT_VAR,
    EXCLUDED_SERVICES_VAR,
    OTEL_DESTINATION_VARS,
    CustomPricingLiteLLMParams,
    LlmProviders,
    ProviderSpecificHeader,
    StandardCallbackDynamicParams,
    StandardLoggingUserAPIKeyMetadata,
    SupportedCacheControls,
)

_DESTINATION_ONLY_CALLBACK_VARS: Final[frozenset[str]] = frozenset(OTEL_DESTINATION_VARS)

_CALLBACK_CREDENTIAL_KEYS: Final = frozenset(StandardCallbackDynamicParams.__annotations__) | frozenset(
    {TRUSTED_CALLBACK_VARS_FIELD}
)
_HEADERS_THAT_CANNOT_CHANGE_PROVIDER_AUTH: Final = frozenset(
    {
        *(f"x-litellm-{key}" for key in StandardLoggingUserAPIKeyMetadata.__annotations__),
        *ANTHROPIC_API_HEADERS,
        ANTHROPIC_USER_PROFILE_ID_HEADER,
    }
)
service_logger_obj: Final = ServiceLogging()  # used for tracking latency on OTEL
# Bounded dedup for stale-alias warnings (FIFO eviction when over cap).
_MAX_STALE_ALIAS_WARNING_KEYS: Final = 10_000
_STALE_TEAM_ALIAS_WARNING_KEYS: Final[OrderedDict[str, None]] = OrderedDict()
# Cache the stale alias bypass flag at module load to avoid hot-path secret lookups
_ENABLE_TEAM_STALE_ALIAS_BYPASS: bool | None = None


if TYPE_CHECKING:
    from opentelemetry.trace import Span as OtelSpan

    from litellm.integrations.otel.model.destination import OtelDestination
    from litellm.models.tag import LiteLLM_TagTable
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.policy_engine.attachment_registry import AttachmentRegistry
    from litellm.proxy.proxy_server import ProxyConfig as _ProxyConfig
    from litellm.proxy.utils import PrismaClient
    from litellm.types.proxy.policy_engine import Policy, PolicyMatchContext

    ProxyConfig = _ProxyConfig
else:
    ProxyConfig = Any
    PolicyMatchContext = Any


def parse_cache_control(cache_control: str) -> Mapping[str, str | bool]:
    directives: Final = (directive.partition("=") for directive in cache_control.split(","))
    return MappingProxyType(
        {
            key.strip().lower(): value.strip() if separator else True
            for key, separator, value in directives
            if key.strip()
        }
    )


def _header_cache_controls(
    cache_dict: Mapping[str, str | bool], allowed_cache_controls: Sequence[object] | None
) -> Mapping[str, bool]:
    return MappingProxyType(
        {
            directive: True
            for directive in ("no-cache", "no-store")
            if cache_dict.get(directive) and (not allowed_cache_controls or directive in allowed_cache_controls)
        }
    )


LITELLM_METADATA_ROUTES: Final = (
    "batches",
    "bedrock",
    "/v1/messages",
    "responses",
    "files",
    "interactions",
    "/decisions",
    "/systemone",
    "/extraction",
)

CURSOR_CHAT_COMPLETIONS_ROUTE: Final = "/cursor/chat/completions"


def _exact_cache_partition_digest(tenant: tuple[str | None, ...]) -> str:
    return hashlib.sha256(json.dumps(tenant).encode("utf-8")).hexdigest()


_UNTRUSTED_ROOT_CONTROL_FIELDS: Final = (
    "weights",
    "_router_weights",
    "_encrypted_content_affinity_pinned",
    "fallback_depth",
    "_target_order",
    "attempted_targets",
    "_excluded_deployment_ids",
    "_retry_skipped_deployment_ids",
    "proxy_server_request",
    "_litellm_messages_prompt_cache_key_hint",
    "_litellm_messages_key_hash_stamp",
    "standard_logging_object",
    "secret_fields",
    "github_copilot_user_session",
    "mock_response",
    "mock_tool_calls",
    "disable_global_guardrails",
    "disable_global_guardrail",
    "enable_prompt_caching",
    "opted_out_global_guardrails",
    "applied_guardrails",
    "applied_policies",
    "policy_sources",
    "guardrail_scan_ids",
    "guardrail_scan_metadata",
    "routing_decision",
    GATEWAY_INJECTED_CACHE_METADATA_KEY,
    PROMPT_MANAGEMENT_APPLIED_FIELD,
    "pillar_response_headers",
    "_guardrail_pipelines",
    "_pipeline_managed_guardrails",
    FALLBACK_ENTRY_CREDENTIALS_KWARG,
    # Callback-registration fields. ``callbacks``, ``service_callback``,
    # and ``logger_fn`` are read by ``litellm.utils.function_setup`` and
    # appended to process-wide ``litellm.{input,success,failure,_async_*,
    # service}_callback`` lists / ``litellm.user_logger_fn`` — one request
    # poisons the worker for every subsequent caller.
    # ``litellm_disabled_callbacks`` is the inverse primitive: the
    # legitimate path reads it from key/team metadata, the request-body
    # version silently turns off admin-configured audit/observability
    # for the caller's request.
    "callbacks",
    "service_callback",
    "logger_fn",
    "litellm_disabled_callbacks",
    # Agentic-loop control fields. These bound or drive an interceptor's agentic
    # loop (web search, compression, code interpreter) and are server-controlled.
    # A client-supplied value would forge loop depth/cycle state, mark an
    # interception as active (triggering sandbox code execution without the
    # native tool ever being present), force the completed response to be
    # re-wrapped as a synthetic stream the caller never asked for, or raise the
    # loop ceiling to drive many upstream model calls and sandbox executions
    # from a single request.
    *AGENTIC_LOOP_KWARG_NAMES,
    # Recomputed below from the actual caller-controlled timeout sources (headers and
    # body fields); a client-forged value here would let a request either dodge cooldown
    # protection on a real deployment failure or force a false "not caller-controlled"
    # reading that lets its own bad timeout cool down deployments other tenants rely on.
    "client_side_timeout",
    # Recomputed from the TTFT request field so clients cannot forge a cooldown exemption.
    "client_side_stream_ttft_timeout",
    "keepalive_timeout",
)

_UNTRUSTED_METADATA_CONTROL_FIELDS: Final = (
    "user_api_key",
    "used_client_oauth_token",
    "claude_subscription_usage",
    "disable_global_guardrails",
    "disable_global_guardrail",
    "opted_out_global_guardrails",
    "pillar_response_headers",
    "_pillar_response_headers_trusted",
    "pillar_flagged",
    "pillar_scanners",
    "pillar_evidence",
    "pillar_evidence_truncated",
    "pillar_session_id_response",
    "applied_guardrails",
    "applied_policies",
    "policy_sources",
    "guardrail_scan_ids",
    "guardrail_scan_metadata",
    "routing_decision",
    GATEWAY_INJECTED_CACHE_METADATA_KEY,
    SESSION_DEPLOYMENT_AFFINITY_TTL_METADATA_KEY,
    SESSION_DEPLOYMENT_AFFINITY_CONVERSATION_METADATA_KEY,
    SESSION_DEPLOYMENT_AFFINITY_DECLINED_METADATA_KEY,
    CONSUMED_REQUEST_TAGS_METADATA_KEY,
    ROUTING_REQUEST_TAGS_METADATA_KEY,
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    SESSION_ID_INHERITED_METADATA_KEY,
    BILLED_RETRY_ATTEMPT_METADATA_KEY,
    MANAGED_BACKGROUND_RESPONSE_METADATA_KEY,
    PREVIOUS_RESPONSE_IDS_METADATA_KEY,
    "standard_logging_object",
    "litellm_roi_estimator",
    "proxy_server_request",
    "secret_fields",
    "_guardrail_pipelines",
    "_pipeline_managed_guardrails",
    "client_disconnected",
    "error_information",
    "_failover_excluded_ids",
    PRE_CALL_EXECUTED_GUARDRAILS_KEY,
    "_agentic_loop_depth",
    "max_agentic_loops",
    *PROXY_STAMPED_AGENT_METADATA_KEYS,
)


def _is_proxy_owned_metadata_key(key: str) -> bool:
    return key.startswith("user_api_key_") or key in _UNTRUSTED_METADATA_CONTROL_FIELDS


UNTRUSTED_REQUEST_HEADER_CONTROL_FIELDS: Final = frozenset(
    {
        "litellm-disable-message-redaction",
    }
)
_CLIENT_MOCK_CONTROL_FIELDS: Final = frozenset({"mock_response", "mock_tool_calls"})
_ALLOW_CLIENT_MOCK_RESPONSE_METADATA_KEY: Final = "allow_client_mock_response"
_ALLOW_CLIENT_MESSAGE_REDACTION_OPT_OUT_METADATA_KEY: Final = "allow_client_message_redaction_opt_out"

# Per-request pricing parameters mutate cost-tracking output and (via
# ``litellm.completion`` → ``register_model``) the process-wide
# ``litellm.model_cost`` map. Both effects belong to deployment configuration,
# not to user-supplied request bodies, so the proxy strips them before they
# reach the call path. Built from the Pydantic model so newly-added pricing
# fields are covered automatically. ``base_model`` selects which cost-map entry
# prices the row, so a caller naming a cheaper model lowers their own spend.
_CLIENT_PRICING_CONTROL_FIELDS: Final = frozenset(CustomPricingLiteLLMParams.model_fields.keys()) | {
    "base_model",
    PRICING_CURRENCY_FIELD,
}
# ``model_info`` carries the same pricing fields when read by
# ``use_custom_pricing_for_model``; strip from metadata for the same reason.
_CLIENT_PRICING_METADATA_FIELDS: Final = frozenset({"model_info"})
# ``attempted_fallbacks`` and ``original_model_group`` are written by the router
# and read by spend logs as fact; a client value has no legitimate meaning and no
# key or team setting keeps it, so the strip is never gated.
ROUTER_RESERVED_METADATA_FIELDS: Final = frozenset(
    {
        "attempted_fallbacks",
        "client_seen_attempt",
        "deployment_model_name",
        "failed_fallback_attempts",
        "original_model_group",
        "previous_models",
        "rate_limit_fallback",
        "request_retry_count",
        CLIENT_OUTPUT_CEILING_METADATA_KEY,
        ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY,
        USAGE_BASED_ROUTING_COUNTED_TOKENS_METADATA_KEY,
    }
)
_ALLOW_CLIENT_PRICING_OVERRIDE_METADATA_KEY: Final = "allow_client_pricing_override"

# Request fields whose value, when URL-valued, becomes the outbound destination
# for a provider call. Letting a proxy caller pin the destination is an SSRF
# primitive (HuggingFace/Oobabooga `model`, Gemini files `file_id`); guard
# them centrally so SDK users keep working but proxy users default-deny.
_URL_DESTINATION_REQUEST_FIELDS: Final = ("model", "file_id")


def _reject_url_valued_destinations(data: dict[str, object]) -> None:
    """Reject URL-valued ``model``/``file_id`` unless admin-allowlisted.

    Some providers (HuggingFace, Oobabooga, Gemini files) accept a URL in the
    identifier field and use it as the outbound destination. On the proxy that
    is an SSRF primitive — a low-privilege caller can point traffic at any
    host the proxy can reach, including internal services. Reject here at the
    proxy boundary so SDK users (who legitimately pass URL-valued identifiers)
    are unaffected, while admins can opt specific hosts back in via
    ``litellm.provider_url_destination_allowed_hosts``.
    """
    for field in _URL_DESTINATION_REQUEST_FIELDS:
        value = data.get(field)
        if isinstance(value, str):
            reject_url_valued_destination(field, value)


def reject_url_valued_destination(field: str, value: str) -> None:
    """Reject a URL-valued destination identifier unless admin-allowlisted.

    Operates on one field/value pair. ``_reject_url_valued_destinations`` applies
    it across ``_URL_DESTINATION_REQUEST_FIELDS`` for a request body.
    """
    allowed_hosts: Final = getattr(litellm, "provider_url_destination_allowed_hosts", []) or []
    for candidate in provider_url_destination_candidates(value):
        if not candidate.lower().startswith(("http://", "https://")):
            continue
        if is_url_destination_allowed_by_host(candidate, allowed_hosts):
            continue
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_request",
                "param": field,
                "message": (
                    f"URL-valued '{field}' is not allowed. Configure custom "
                    "endpoints with api_base instead, or add the destination "
                    "host to `provider_url_destination_allowed_hosts` in "
                    "litellm_settings."
                ),
            },
        )


_METADATA_JSON_TYPE_NAMES: Final[Mapping[type, str]] = MappingProxyType(
    {bool: "a boolean", int: "an integer", float: "a number", str: "a string", list: "an array"}
)


def _invalid_metadata_type_error(field: str, value: object) -> ProxyException:
    received_type: Final = _METADATA_JSON_TYPE_NAMES.get(type(value), f"a {type(value).__name__}")
    return ProxyException(
        message=f"Invalid type for '{field}': expected an object, but got {received_type} instead.",
        type=ProxyErrorTypes.bad_request_error,
        param=field,
        code=400,
    )


def normalized_metadata_object(field: str, value: object) -> Mapping[str, object]:
    """Return ``value`` as a metadata object or raise a 400 like OpenAI does.

    A JSON string that parses to an object is accepted because multipart/form-data
    and ``extra_body`` callers can only send metadata as a string. The caller pops
    the raw value from the request body before validating so the failure-logging
    hooks that inspect the body afterwards don't crash on it and mask the 400 as a 500.
    """
    if isinstance(value, dict):
        return value
    match decode_json_within_nesting_limit(value) if isinstance(value, str) else None:
        case DecodedJson(value=parsed) if (metadata := as_str_mapping(parsed)) is not None:
            return metadata
        case JsonNestedTooDeep(reason=reason):
            raise _nested_too_deep_error(field=field, reason=reason)
        case _:
            raise _invalid_metadata_type_error(field=field, value=value)


_SPEND_LOGS_METADATA_HEADER: Final = "x-litellm-spend-logs-metadata"


def _nested_too_deep_error(field: str, reason: str) -> ProxyException:
    return ProxyException(
        message=f"Invalid '{field}': {reason}", type=ProxyErrorTypes.bad_request_error, param=field, code=400
    )


def _metadata_json(text: str) -> object:
    decoded: Final = decode_json_within_nesting_limit(text)
    return decoded.value if isinstance(decoded, DecodedJson) else None


def _caller_metadata_json(field: str, text: str) -> object:
    decoded: Final = decode_json_within_nesting_limit(text)
    if isinstance(decoded, JsonNestedTooDeep):
        raise _nested_too_deep_error(field=field, reason=decoded.reason)
    return decoded.value if isinstance(decoded, DecodedJson) else None


def _caller_spend_logs_metadata(headers: Mapping[str, str]) -> object:
    header: Final = headers.get(_SPEND_LOGS_METADATA_HEADER)
    return None if header is None else _caller_metadata_json(_SPEND_LOGS_METADATA_HEADER, header)


def _serves_through_db_outage() -> bool:
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    return PrismaDBExceptionHandler.should_allow_request_on_db_unavailable()


def _tag_budgets_unavailable(message: str) -> ProxyException:
    return ProxyException(
        message=message, type=ProxyErrorTypes.no_db_connection, param=None, code=status.HTTP_503_SERVICE_UNAVAILABLE
    )


async def _unbudgeted_mapped_tag(
    budgeted_tags: tuple[str, ...], prisma_client: "PrismaClient | None", user_api_key_cache: "UserApiKeyCache"
) -> str | ProxyException | None:
    from litellm.proxy.auth.auth_checks import read_tag_objects_batch

    if prisma_client is None:
        return _tag_budgets_unavailable("Baggage tag mappings require a database to check budgeted tags")
    tag_objects: Final = await read_tag_objects_batch(
        tag_names=budgeted_tags, prisma_client=prisma_client, user_api_key_cache=user_api_key_cache
    )
    if isinstance(tag_objects, Exception):
        return _tag_budgets_unavailable("Baggage tag mappings could not read tag budgets from the database")
    return next((tag for tag in budgeted_tags if not _has_tag_budget(tag_objects.get(tag))), None)


def _has_tag_budget(tag: "LiteLLM_TagTable | None") -> bool:
    if tag is None or tag.litellm_budget_table is None:
        return False
    return tag.litellm_budget_table.max_budget is not None


def normalized_metadata_slot(
    request_data: MutableMapping[str, object], metadata_variable_name: str
) -> dict[str, object]:
    """Return the request's metadata slot as a dict, normalising it in place first.

    Metadata can arrive as a JSON string (multipart/form-data, ``extra_body``). Parsing it here keeps
    existing entries alive through a merge instead of silently overwriting them with an empty dict.
    """
    raw: Final = request_data.get(metadata_variable_name)
    if isinstance(raw, dict):
        return raw
    parsed: Final = _metadata_json(raw) if isinstance(raw, str) else None
    normalized: Final[dict[str, object]] = parsed if isinstance(parsed, dict) else {}
    request_data[metadata_variable_name] = normalized
    return normalized


def _holds_metadata_object(field: str, value: object) -> bool:
    if value is None or isinstance(value, dict):
        return True
    return isinstance(value, str) and isinstance(_caller_metadata_json(field, value), dict)


def _metadata_object_or_error(field: str, value: object) -> Mapping[str, object] | ProxyException:
    if value is None:
        return {}
    try:
        return dict(normalized_metadata_object(field, value))
    except ProxyException as invalid_type:
        return invalid_type


@dataclass(frozen=True, slots=True)
class _BaggageClientBody:
    body: dict[str, object]  # mutable-ok: the client's cached body, which the base tag merges write into


def _detach_auth_metadata_from_client_body(
    request: Request,
    request_data: MutableMapping[str, object],  # mutable-ok: auth's own copy takes the normalized metadata objects
) -> None:
    client_body: Final = detach_request_parsed_body(request, request_data)
    request.state.litellm_baggage_client_body = _BaggageClientBody(client_body)  # rebind-ok: mirror tag merges
    slots: Final = tuple(
        (field, _metadata_object_or_error(field, request_data[field]))
        for field in ("metadata", "litellm_metadata")
        if field in request_data
    )
    for field, normalized in slots:
        request_data[field] = {} if isinstance(normalized, ProxyException) else normalized  # rebind-ok: auth's copy


def _metadata_string_tags(metadata_objects: Iterable[Mapping[str, object]]) -> tuple[str, ...]:
    tag_lists: Final = (metadata.get("tags") for metadata in metadata_objects)
    tags: Final = itertools.chain.from_iterable(
        _OBJECT_LIST_ADAPTER.validate_python(tag_list) for tag_list in tag_lists if isinstance(tag_list, list)
    )
    return tuple(tag for tag in tags if isinstance(tag, str))


def _strip_system_tags(fields: MutableMapping[str, object]) -> None:  # mutable-ok: sanitize the shared request
    raw: Final = fields.get("tags")
    if not isinstance(raw, list):
        return
    tags: Final = _OBJECT_LIST_ADAPTER.validate_python(raw)
    if any(is_system_tag(tag) for tag in tags):
        fields["tags"] = [tag for tag in tags if not is_system_tag(tag)]  # rebind-ok: drop caller system tags


def strip_caller_system_tags(data: MutableMapping[str, object]) -> None:  # mutable-ok: sanitize the shared request
    _strip_system_tags(data)
    for slot in ("metadata", "litellm_metadata"):
        if (raw := data.get(slot)) is not None and _holds_metadata_object(slot, raw):
            _strip_system_tags(normalized_metadata_slot(data, slot))


def _strip_untrusted_request_header_controls(
    headers: object,
    *,
    allow_client_message_redaction_opt_out: bool = False,
) -> None:
    if not isinstance(headers, dict):
        return

    for header_name in list(headers.keys()):
        if isinstance(header_name, str) and header_name.lower() in UNTRUSTED_REQUEST_HEADER_CONTROL_FIELDS:
            if allow_client_message_redaction_opt_out:
                continue
            headers.pop(header_name, None)


def _is_false_like(value: object) -> bool:
    if isinstance(value, bool):
        return value is False
    if isinstance(value, str):
        return value.strip().lower() in {"false", "0", "no", "off"}
    return False


def _key_then_team_metadata_values(user_api_key_dict: UserAPIKeyAuth, metadata_key: str) -> Iterator[object]:
    return (
        (as_str_mapping(source) or {}).get(metadata_key)  # pyright: ignore[reportUnknownArgumentType]  # bare dict field
        for source in (user_api_key_dict.metadata, user_api_key_dict.team_metadata)  # pyright: ignore[reportUnknownVariableType]  # bare dict field
    )


def _key_or_team_metadata_flag_is_true(
    user_api_key_dict: UserAPIKeyAuth,
    metadata_key: str,
) -> bool:
    return any(value is True for value in _key_then_team_metadata_values(user_api_key_dict, metadata_key))


def pinned_anthropic_user_profile_id(user_api_key_dict: UserAPIKeyAuth) -> str | None:
    admin_mapped: Final = _key_then_team_metadata_values(user_api_key_dict, ANTHROPIC_USER_PROFILE_ID_METADATA_KEY)
    return next((value for value in admin_mapped if isinstance(value, str) and _usable_profile_pin(value)), None)


def _usable_profile_pin(value: object) -> bool:
    return isinstance(value, str) and bool(value) and is_valid_anthropic_user_profile_id(value)


def _warn_on_unusable_profile_pins(user_api_key_dict: UserAPIKeyAuth) -> None:
    unusable: Final = sum(
        1
        for value in _key_then_team_metadata_values(user_api_key_dict, ANTHROPIC_USER_PROFILE_ID_METADATA_KEY)
        if value not in (None, "") and not _usable_profile_pin(value)
    )
    if unusable:
        verbose_proxy_logger.warning(
            "Skipping %d stored %s value(s) on key alias %s / team %s that are not valid Anthropic user profile ids",
            unusable,
            ANTHROPIC_USER_PROFILE_ID_METADATA_KEY,
            user_api_key_dict.key_alias,
            user_api_key_dict.team_id,
        )


def forwards_client_anthropic_user_profile_id(general_settings: Mapping[str, object] | None) -> bool:
    return general_settings is not None and general_settings.get(FORWARD_ANTHROPIC_USER_PROFILE_ID_SETTING) is True


def anthropic_user_profile_id(
    user_api_key_dict: UserAPIKeyAuth, headers: Mapping[str, str], caller_credential: bool = False
) -> str | None:
    client_profile_id: Final = headers.get(ANTHROPIC_USER_PROFILE_ID_HEADER)
    if caller_credential:
        return client_profile_id
    return pinned_anthropic_user_profile_id(user_api_key_dict) or client_profile_id


def _without_caller_profile_body_fields(fields: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(
        {
            **{
                name: value
                for name, value in fields.items()
                if name not in ("user_profile_id", "additionalModelRequestFields")
            },
            **(
                {
                    "additionalModelRequestFields": {
                        name: value
                        for name, value in _request_fields(fields["additionalModelRequestFields"]).items()
                        if name != "user_profile_id"
                    }
                }
                if "additionalModelRequestFields" in fields
                else {}
            ),
        }
    )


def _key_or_team_allows_client_mock_response(
    user_api_key_dict: UserAPIKeyAuth,
) -> bool:
    return _key_or_team_metadata_flag_is_true(
        user_api_key_dict=user_api_key_dict,
        metadata_key=_ALLOW_CLIENT_MOCK_RESPONSE_METADATA_KEY,
    )


def drop_client_set_user_api_key_fields(
    fields: MutableMapping[str, object],  # mutable-ok: strips the request dict later hooks and logging share
) -> None:
    user_api_key_fields: Final = tuple(key for key in fields if key.startswith("user_api_key_"))
    for key in user_api_key_fields:
        fields.pop(key)


def drop_client_set_user_api_key_metadata_fields(
    data: MutableMapping[str, object],  # mutable-ok: strips the metadata the request carries on
) -> None:
    for slot in ("metadata", "litellm_metadata"):
        if (raw := data.get(slot)) is not None and _holds_metadata_object(slot, raw):
            drop_client_set_user_api_key_fields(normalized_metadata_slot(data, slot))


def _key_or_team_allows_client_message_redaction_opt_out(
    user_api_key_dict: UserAPIKeyAuth,
) -> bool:
    return _key_or_team_metadata_flag_is_true(
        user_api_key_dict=user_api_key_dict,
        metadata_key=_ALLOW_CLIENT_MESSAGE_REDACTION_OPT_OUT_METADATA_KEY,
    )


def _key_or_team_allows_client_pricing_override(
    user_api_key_dict: UserAPIKeyAuth,
) -> bool:
    return _key_or_team_metadata_flag_is_true(
        user_api_key_dict=user_api_key_dict,
        metadata_key=_ALLOW_CLIENT_PRICING_OVERRIDE_METADATA_KEY,
    )


def client_pricing_fields_stripped_for(user_api_key_dict: UserAPIKeyAuth) -> frozenset[str]:
    return (
        frozenset()
        if _key_or_team_allows_client_pricing_override(user_api_key_dict)
        else _CLIENT_PRICING_CONTROL_FIELDS
    )


def client_pricing_metadata_fields_stripped_for(user_api_key_dict: UserAPIKeyAuth) -> frozenset[str]:
    return (
        frozenset()
        if _key_or_team_allows_client_pricing_override(user_api_key_dict)
        else _CLIENT_PRICING_METADATA_FIELDS
    )


def without_client_callback_credentials(body: Mapping[str, object]) -> Mapping[str, object]:
    cleaned: Final[dict[str, object]] = copy.deepcopy(  # mutable-ok: _strip_client_callback_credentials strips in place
        dict(body)
    )
    _strip_client_callback_credentials(cleaned)
    return MappingProxyType(cleaned)


def _opts_out_of_message_redaction(fields: Mapping[str, object]) -> bool:
    return "turn_off_message_logging" in fields and _is_false_like(fields["turn_off_message_logging"])


def client_message_redaction_fields(
    fields: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth
) -> Mapping[str, object]:
    if "turn_off_message_logging" not in fields:
        return {}
    opt_out_refused: Final = (
        _opts_out_of_message_redaction(fields)
        and litellm.turn_off_message_logging is True
        and not _key_or_team_allows_client_message_redaction_opt_out(user_api_key_dict)
    )
    return {} if opt_out_refused else {"turn_off_message_logging": fields["turn_off_message_logging"]}


def _strip_client_message_redaction_opt_out(data: dict[str, object]) -> None:
    stripped: Final[list[str]] = []
    if _opts_out_of_message_redaction(data):
        stripped.append("turn_off_message_logging")
        data.pop("turn_off_message_logging", None)
    for slot_label, metadata in iter_client_callback_metadata_dicts(data):
        if _opts_out_of_message_redaction(metadata):
            stripped.append(f"{slot_label}.turn_off_message_logging")
            metadata.pop("turn_off_message_logging", None)
    if stripped:
        verbose_proxy_logger.debug(
            "Stripped client-supplied message-redaction opt-out fields from request body: %s. "
            "Set `allow_client_message_redaction_opt_out: true` on the key or team metadata "
            "to keep these values.",
            ", ".join(stripped),
        )


def _strip_client_callback_credentials(
    data: dict[str, object],  # mutable-ok: strips in place on the request body the pre-call pipeline threads through
) -> None:
    """Drop callback credentials and destinations supplied by the caller.

    ``_request_blocked_callback_params`` (Datadog + GCS credentials, sites and agent
    hosts) are already ignored when building ``standard_callback_dynamic_params``.
    Strip them from the body and every client metadata slot as well, so a caller
    cannot pair its own ``dd_site``/``dd_agent_host`` with the team's admin-configured
    ``dd_api_key`` and have the resulting logs shipped to a host it controls.

    ``TRUSTED_CALLBACK_VARS_FIELD`` is proxy-owned; it is cleared here and repopulated
    from team/key callback settings in ``add_litellm_data_to_request``.
    """
    containers: Final = (("body", data), *iter_client_callback_metadata_dicts(data))
    stripped: Final = tuple(
        f"{label}.{field}"
        for label, container in containers
        for field in _request_blocked_callback_params
        if field in container
    )
    for _, container in containers:
        for field in _request_blocked_callback_params:
            container.pop(field, None)
    data.pop(TRUSTED_CALLBACK_VARS_FIELD, None)
    if stripped:
        verbose_proxy_logger.debug(
            "Stripped client-supplied callback credentials from request: %s. "
            "Configure these on the team or key callback settings instead.",
            ", ".join(sorted(stripped)),
        )


def strip_queued_request_callback_credentials(
    data: dict[str, object],  # mutable-ok: strips in place on the queued request body before it is scheduled
) -> None:
    _strip_client_callback_credentials(data)


async def _usd_request_prices(
    data: Mapping[str, object], route: str, rates: ReferenceRateLookup
) -> Mapping[str, float]:
    if data.get(PRICING_CURRENCY_FIELD) is None:
        return MappingProxyType({})
    prices: Final = await usd_request_prices(data, route, rates)
    if isinstance(prices, PricingCurrencyRejected):
        raise ProxyException(
            message=prices.message,
            type=ProxyErrorTypes.bad_request_error
            if prices.status_code == 400
            else ProxyErrorTypes.internal_server_error,
            param=PRICING_CURRENCY_FIELD,
            code=prices.status_code,
        )
    return prices


def _strip_client_pricing_overrides(data: dict[str, object]) -> None:
    """Drop pricing overrides from the request body and any metadata variant.

    Skipped only when the calling key/team carries
    ``allow_client_pricing_override: True`` in its metadata. Emits a
    ``debug``-level log line naming the dropped fields so operators can
    trace why a client-supplied pricing override stopped being applied
    (otherwise the strip is invisible from the caller's perspective).
    """
    stripped: Final[list[str]] = []
    for field in _CLIENT_PRICING_CONTROL_FIELDS:
        if field in data:
            stripped.append(field)
            data.pop(field, None)
    for metadata_key in ("metadata", "litellm_metadata"):
        metadata = data.get(metadata_key)
        if not isinstance(metadata, dict):
            continue
        for field in _CLIENT_PRICING_METADATA_FIELDS:
            if field in metadata:
                stripped.append(f"{metadata_key}.{field}")
                metadata.pop(field, None)
    if stripped:
        verbose_proxy_logger.debug(
            "Stripped client-supplied pricing fields from request body: %s. "
            "Set `allow_client_pricing_override: true` on the key or team "
            "metadata to keep these values.",
            ", ".join(stripped),
        )


_GUARDRAIL_BILLING_BUCKETS: Final = ("metadata", "litellm_metadata", "proxy_server_request")
_PREPARED_LOGGING_OBJS: Final[WeakSet[LiteLLMLoggingObj]] = WeakSet()


class GuardrailBillingMetadata(dict[str, object]):
    """A metadata or request-context bucket marked after incoming guardrail entries were removed."""


def prepare_custom_guardrail_billing(data: dict[str, object]) -> None:  # mutable-ok: prepares the hook input in place
    for name in ("metadata", "litellm_metadata"):
        if (bucket := object_mapping(data.get(name))) is not None:
            data[name] = GuardrailBillingMetadata(  # rebind-ok: subsequent hooks write charges into this clean bucket
                (key, value) for key, value in bucket.items() if key != "standard_logging_guardrail_information"
            )
    if (proxy_req := object_mapping(data.get("proxy_server_request"))) is not None:
        data["proxy_server_request"] = GuardrailBillingMetadata(proxy_req)  # rebind-ok: survives metadata reassignment
    if isinstance(logging_obj := data.get("litellm_logging_obj"), LiteLLMLoggingObj):
        _PREPARED_LOGGING_OBJS.add(logging_obj)


def is_custom_guardrail_billing_prepared(fields: Mapping[str, object]) -> bool:
    if any(isinstance(fields.get(name), GuardrailBillingMetadata) for name in _GUARDRAIL_BILLING_BUCKETS):
        return True
    litellm_params: Final = object_mapping(fields.get("litellm_params"))
    if litellm_params is not None and isinstance(litellm_params.get("proxy_server_request"), GuardrailBillingMetadata):
        return True
    logging_obj: Final = fields.get("litellm_logging_obj")
    return isinstance(logging_obj, LiteLLMLoggingObj) and logging_obj in _PREPARED_LOGGING_OBJS


def carry_custom_guardrail_billing_provenance(
    request_data: dict[str, object],  # mutable-ok: preserves provenance on failure hook input
    logging_obj: object,
) -> None:
    """Keep prepared-request provenance on ``request_data`` after ``litellm_logging_obj`` is popped."""
    if not (isinstance(logging_obj, LiteLLMLoggingObj) and logging_obj in _PREPARED_LOGGING_OBJS):
        return
    if any(isinstance(request_data.get(name), GuardrailBillingMetadata) for name in _GUARDRAIL_BILLING_BUCKETS):
        return
    proxy_req: Final = object_mapping(request_data.get("proxy_server_request"))
    request_data["proxy_server_request"] = GuardrailBillingMetadata(proxy_req or {})  # rebind-ok: keep provenance


def strip_client_guardrail_information(data: dict[str, object]) -> None:  # mutable-ok: strips the request body in place
    """Guardrail hooks write this field and its cost is billed, so no key or team setting keeps a caller's value."""
    for metadata_key in ("metadata", "litellm_metadata"):
        if (
            isinstance(metadata := data.get(metadata_key), dict)
            and "standard_logging_guardrail_information" in metadata
        ):
            del metadata["standard_logging_guardrail_information"]
            verbose_proxy_logger.debug(
                "Stripped client-supplied guardrail information from request body: %s", metadata_key
            )


def _strip_router_reserved_metadata(
    data: dict[str, object],  # mutable-ok: strips in place on the request body the pre-call pipeline threads through
) -> None:
    """Drop the router-owned fallback stamps from any client-supplied metadata bucket."""
    for metadata_key in ("metadata", "litellm_metadata"):
        if not isinstance(metadata := data.get(metadata_key), dict):
            continue
        for field in ROUTER_RESERVED_METADATA_FIELDS & metadata.keys():
            metadata.pop(field)
            verbose_proxy_logger.debug(
                "Stripped router-reserved metadata field from request body: %s.%s", metadata_key, field
            )


_METADATA_SLOTS: Final = ("metadata", "litellm_metadata")
_FALLBACK_LIST_KEYS: Final = ("fallbacks", "default_fallbacks", "context_window_fallbacks", "content_policy_fallbacks")
_CALLER_UNSETTABLE_METADATA_FIELDS: Final = ROUTER_RESERVED_METADATA_FIELDS | frozenset(
    {"standard_logging_guardrail_information", "user_api_end_user_max_budget", "headers", "requester_metadata"}
)


def _is_proxy_or_router_owned_metadata_key(key: str) -> bool:
    return _is_proxy_owned_metadata_key(key) or key in _CALLER_UNSETTABLE_METADATA_FIELDS


def _without_system_tags(tags: object) -> object:
    entries: Final = as_object_list(tags)
    if entries is None:
        return tags
    return [tag for tag in entries if not is_system_tag(tag)]


def _caller_settable_metadata(metadata: object) -> object:
    fields: Final = as_str_mapping(metadata)
    if fields is None:
        return metadata
    return {
        key: _without_system_tags(value) if key == "tags" else value
        for key, value in fields.items()
        if not _is_proxy_or_router_owned_metadata_key(key)
    }


def _fallbacks_without_target_metadata(fallbacks: object, depth: int = 0) -> object:
    entries: Final = as_object_list(fallbacks)
    if entries is None:
        return fallbacks
    if depth > 2 * litellm.ROUTER_MAX_FALLBACKS:
        return []
    return [_fallback_entry_without_target_metadata(entry, depth) for entry in entries]


def _fallback_entry_without_target_metadata(entry: object, depth: int) -> object:
    fields: Final = as_str_mapping(entry)
    if fields is None:
        return entry
    if isinstance(fields.get("model"), str):
        return {
            key: _fallbacks_without_target_metadata(value, depth + 1) if key in _FALLBACK_LIST_KEYS else value
            for key, value in fields.items()
            if key not in _METADATA_SLOTS
        }
    return {
        key: value if as_object_list(value) is None else _fallbacks_without_target_metadata(value, depth + 1)
        for key, value in fields.items()
        if key not in _METADATA_SLOTS or as_object_list(value) is not None
    }


def _caller_settable_param(key: str, value: object) -> object:
    if key in _METADATA_SLOTS:
        return _caller_settable_metadata(value)
    if key == "tags":
        return _without_system_tags(value)
    if key in _FALLBACK_LIST_KEYS:
        return _fallbacks_without_target_metadata(value)
    return value


def _with_litellm_metadata_under_metadata(params: Mapping[str, object]) -> Mapping[str, object]:
    litellm_metadata: Final = as_str_mapping(params.get("litellm_metadata"))
    if litellm_metadata is None:
        return params
    metadata: Final = as_str_mapping(params.get("metadata")) or {}
    merged: Final = {
        **metadata,
        **metadata_defaults_under_request(defaults=litellm_metadata, request_metadata=metadata),
    }
    return {**{key: value for key, value in params.items() if key != "litellm_metadata"}, "metadata": merged}


def _default_params_without_proxy_owned_metadata(default_params: object) -> object:
    params: Final = as_str_mapping(default_params)
    if params is None:
        return default_params
    return {
        key: _caller_settable_param(key, value) for key, value in _with_litellm_metadata_under_metadata(params).items()
    }


def _deployment_without_proxy_owned_metadata(deployment: object) -> object:
    fields: Final = as_str_mapping(deployment)
    params: Final = as_str_mapping(fields.get("litellm_params")) if fields is not None else None
    if fields is None or params is None:
        return deployment
    return {
        **fields,
        "litellm_params": {
            key: _caller_settable_param(key, value) for key, value in params.items() if key != "litellm_metadata"
        },
    }


def _user_config_entry_without_proxy_owned_metadata(key: str, value: object) -> object:
    if key == "default_litellm_params":
        return _default_params_without_proxy_owned_metadata(value)
    if key in _FALLBACK_LIST_KEYS:
        return _fallbacks_without_target_metadata(value)
    deployments: Final = as_object_list(value) if key == "model_list" else None
    if deployments is None:
        return value
    return [_deployment_without_proxy_owned_metadata(deployment) for deployment in deployments]


def _user_config_without_proxy_owned_metadata(user_config: object) -> Mapping[str, object] | None:
    """The router fills request metadata from a client ``user_config``'s defaults, deployments and fallback targets
    after the request's own metadata strip, so the names, guardrail results and system tags that strip drops are
    dropped from those slots too. A default ``litellm_metadata`` folds under the default ``metadata`` as the request's
    own does. A deployment's ``litellm_metadata`` is dropped and its ``metadata`` filtered, since the former reaches
    nothing but a second logging bucket. A fallback target's metadata is dropped, since it replaces the request's own.
    Like the auth check's walk, an entry with a string ``model`` is a target and any other entry also maps groups to
    nested target lists through its list values."""
    fields: Final = as_str_mapping(user_config)
    if fields is None:
        return None
    return {key: _user_config_entry_without_proxy_owned_metadata(key, value) for key, value in fields.items()}


def get_metadata_variable_name(request: Request, data: Mapping[str, object] | None = None) -> str:
    """
    Helper to return what the "metadata" field should be called in the request data

    For all /thread or /assistant endpoints we need to call this "litellm_metadata"

    For ALL other endpoints we call this "metadata"
    """
    # Inline imports — auth_utils/route_checks participate in a proxy import cycle.
    from litellm.proxy.auth.auth_utils import get_request_route  # noqa: PLC0415

    route: Final = get_request_route(request)
    if data is None:
        return metadata_variable_name_for_route(route)
    return metadata_variable_name_for_request(route, data)


_get_metadata_variable_name: Final = get_metadata_variable_name


def metadata_variable_name_for_route(route: str) -> Literal["metadata", "litellm_metadata"]:
    if "thread" in route or "assistant" in route:
        return "litellm_metadata"

    if any(metadata_route in route for metadata_route in LITELLM_METADATA_ROUTES):
        return "litellm_metadata"

    return "metadata"


def is_chat_completions_body(data: Mapping[str, object]) -> bool:
    messages: Final = data.get("messages")
    if isinstance(messages, list) and messages:
        return True
    return "messages" in data and "input" not in data


def is_cursor_responses_request(route: str, body: Mapping[str, object]) -> bool:
    return CURSOR_CHAT_COMPLETIONS_ROUTE in route and not is_chat_completions_body(body)


def metadata_variable_name_for_request(
    route: str, body: Mapping[str, object]
) -> Literal["metadata", "litellm_metadata"]:
    if is_cursor_responses_request(route, body):
        return "litellm_metadata"
    return metadata_variable_name_for_route(route)


def _promoted_trace_control_fields(
    requester_metadata: Mapping[str, object],
    litellm_metadata: Mapping[str, object],
) -> tuple[tuple[str, object], ...]:
    """Return the caller's trace-control fields that ``litellm_metadata`` does not already set."""
    return tuple(
        (key, value)
        for key, value in requester_metadata.items()
        if key in LITELLM_TRACE_CONTROL_METADATA_FIELDS and key not in litellm_metadata
    )


def _extract_generic_session_id_from_headers(
    normalized: dict[str, str],
) -> str | None:
    """
    Scan a normalised (lower-cased keys) header dict for any header that looks
    like ``x-<vendor>-session-id`` and whose value is a plausible session/trace
    identifier (alphanumeric + hyphens/underscores, at least 8 chars).

    The two explicit LiteLLM headers (``x-litellm-trace-id`` /
    ``x-litellm-session-id``) are excluded here because they are handled with
    higher priority by the caller.

    Example: ``x-claude-code-session-id: e96634a3-fa28-4083-b354-55542e2dca01``
    """
    for key, value in normalized.items():
        if (
            key not in _EXPLICIT_SESSION_HEADERS
            and _GENERIC_SESSION_ID_HEADER_RE.match(key)
            and isinstance(value, str)
            and _SESSION_ID_VALUE_RE.match(value)
        ):
            return value
    return None


def _extract_codex_session_id_from_headers(
    normalized: Mapping[str, str],
) -> str | None:
    """
    Read Codex's conversation uuid off one of ``_CODEX_SESSION_ID_HEADERS``.

    Codex sends no request metadata the Anthropic path could parse and no
    ``x-``-prefixed session header, so without this every turn of a Codex session
    falls through to a freshly generated per-call trace id and lands as its own
    row in the logs instead of grouping.

    Unprefixed names like ``session-id`` are generic enough that another client
    could send one meaning something unrelated, and colliding values across
    callers would merge their traces, so this only applies to callers that
    identify as Codex.
    """
    user_agent: Final = normalized.get("user-agent")
    if not isinstance(user_agent, str) or not is_codex_user_agent(user_agent):
        return None
    return next(
        (
            value
            for value in (normalized.get(header) for header in _CODEX_SESSION_ID_HEADERS)
            if isinstance(value, str) and _SESSION_ID_VALUE_RE.match(value)
        ),
        None,
    )


def _extract_bare_session_id_from_headers(
    normalized: Mapping[str, str],
) -> str | None:
    """
    Read a vendor-less ``x-session-id`` header (opencode sends ``X-Session-Id``
    alongside ``x-session-affinity`` on every turn of a session). Checked after
    the ``x-<vendor>-session-id`` scan so a more specific header such as
    opencode's ``x-parent-session-id`` on subagent calls keeps winning.
    """
    value: Final = normalized.get("x-session-id")
    if isinstance(value, str) and _SESSION_ID_VALUE_RE.match(value):
        return value
    return None


def get_chain_id_from_headers(headers: dict[str, str] | None) -> str | None:
    """
    Extract chain id for call chaining from request headers.

    Priority order:
    1. ``x-litellm-trace-id`` (explicit, highest priority)
    2. ``x-litellm-session-id`` (explicit)
    3. Any ``x-<vendor>-session-id`` header whose value looks like a session id
       (alphanumeric / UUID, at least 8 chars).  E.g. ``x-claude-code-session-id``.
    4. Codex's unprefixed ``session-id`` / ``thread-id``, for Codex callers only.
    5. A vendor-less ``x-session-id`` header (e.g. opencode), same value rules.

    Header keys are matched case-insensitively so this works with raw header
    dicts from any transport.

    Used by MCP (and other paths that have raw_headers but no Request) to set
    litellm_trace_id/litellm_session_id for spend logs and logging consistency.
    """
    if not headers:
        return None
    normalized: Final = {k.lower(): v for k, v in headers.items() if isinstance(k, str)}
    return (
        normalized.get("x-litellm-trace-id")
        or normalized.get("x-litellm-session-id")
        or _extract_generic_session_id_from_headers(normalized)
        or _extract_codex_session_id_from_headers(normalized)
        or _extract_bare_session_id_from_headers(normalized)
    )


def _get_anthropic_session_id_from_metadata(metadata: object) -> str | None:
    if not isinstance(metadata, dict):
        return None

    user_id: Final = metadata.get("user_id")
    if isinstance(user_id, dict):
        session_id = user_id.get("session_id")
        if isinstance(session_id, str) and _ANTHROPIC_SESSION_ID_VALUE_RE.fullmatch(session_id):
            return session_id
        return None
    if not isinstance(user_id, str):
        return None

    session_marker: Final = "_session_"
    session_marker_index: Final = user_id.rfind(session_marker)
    if session_marker_index == -1:
        return None

    session_id = user_id[session_marker_index + len(session_marker) :]
    if not session_id or not _ANTHROPIC_SESSION_ID_VALUE_RE.fullmatch(session_id):
        return None
    return session_id


def _get_bedrock_session_id_from_request_metadata(
    normalized_headers: Mapping[str, str], request_body: Mapping[str, object]
) -> str | None:
    """Read the conversation id a Bedrock SDK client tags its calls with: Converse's ``requestMetadata``
    body field or InvokeModel's ``X-Amzn-Bedrock-Request-Metadata`` JSON header. Only the Bedrock
    pass-through route nests the client's body under ``data``."""
    if request_body.get("custom_llm_provider") != "bedrock" or not isinstance(request_body.get("data"), Mapping):
        return None
    header: Final = normalized_headers.get("x-amzn-bedrock-request-metadata")
    body_tags: Final = _request_fields(_request_fields(request_body.get("data")).get("requestMetadata"))
    header_tags: Final = _request_fields(safe_json_loads(header) if header else None)
    tag_sources: Final = itertools.product((body_tags, header_tags), _BEDROCK_SESSION_ID_METADATA_KEYS)
    values: Final = (tags.get(key) for tags, key in tag_sources)
    return next((value for value in values if isinstance(value, str) and value), None)


def _is_llm_inference_route(request: Request) -> bool:
    route: Final = get_request_route(request)
    return RouteChecks.is_llm_api_route(route=route) and not RouteChecks.check_route_access(
        route=route, allowed_routes=LiteLLMRoutes.mcp_routes.value
    )


def apply_missing_session_id_policy(
    data: dict[str, object],  # mutable-ok: stamps session ids in place on the request body the pipeline threads through
    _metadata_variable_name: str,
    general_settings: Mapping[str, object] | None,
    request: Request,
) -> None:
    for metadata_key in ("metadata", "litellm_metadata"):
        if isinstance(client_metadata := data.get(metadata_key), dict):
            client_metadata.pop(SESSION_ID_OMITTED_METADATA_KEY, None)
    metadata: Final = data.get(_metadata_variable_name)
    policy: Final = general_settings.get("missing_session_id") if general_settings else None
    if policy is None or not _is_llm_inference_route(request):
        return
    if not isinstance(metadata, dict):
        return
    if policy == "omit":
        metadata[SESSION_ID_OMITTED_METADATA_KEY] = True
        requester_metadata: Final = data.get("metadata")
        requester_session_id: Final = (
            requester_metadata.get("session_id") if isinstance(requester_metadata, dict) else None
        )
        if (
            (body_session_id := data.get("litellm_session_id"))
            and not metadata.get("session_id")
            and not requester_session_id
        ):
            metadata["session_id"] = body_session_id
        return
    caller_session_id: Final = _caller_trace_field(data, _metadata_variable_name, "session_id")
    if caller_session_id is not None:
        # Consumers that read the root field (router fallbacks, spend logs,
        # sandbox reuse) otherwise see no session and mint a uuid4 per request.
        if not data.get("litellm_session_id"):
            data["litellm_session_id"] = caller_session_id  # rebind-ok: data is an out-param
        return
    if data.get("litellm_session_id"):
        return
    match policy:
        case "generate":
            session_id: Final = str(
                data.get("litellm_trace_id")
                or _caller_trace_field(data, _metadata_variable_name, "trace_id")
                or uuid.uuid4()
            )
            data["litellm_session_id"] = session_id  # rebind-ok: data is an out-param
            data.setdefault("litellm_trace_id", session_id)
            metadata["session_id"] = session_id
            metadata[SESSION_ID_GENERATED_METADATA_KEY] = True
        case "reject":
            raise ProxyException(
                message=(
                    "Request has no session id. Send an `x-litellm-session-id` header or `metadata.session_id`. "
                    "Required by `general_settings.missing_session_id: reject`."
                ),
                type=ProxyErrorTypes.bad_request_error,
                param="session_id",
                code=400,
            )
        case _:
            verbose_proxy_logger.warning(
                "Ignoring unknown general_settings.missing_session_id=%r; expected 'generate', 'reject' or 'omit'",
                policy,
            )


def should_auto_drop_params_for_agentic_cli(
    user_agent: str, caller_set_drop_params: bool, proxy_config: ProxyConfig
) -> bool:
    """drop_params defaults to on for agentic coding clients so their client-specific
    params (e.g. Claude Code's thinking, Codex's service_tier, Copilot Chat's cot_id
    on old assistant turns, opencode's configured model options) don't fail requests routed to providers that reject them.
    A drop_params from the caller wins over this default, and the operator's
    ``litellm_settings`` turns it off only with a value that reads as false."""
    from litellm.llms.anthropic.common_utils import is_claude_code_user_agent

    if not (
        is_claude_code_user_agent(user_agent)
        or is_codex_user_agent(user_agent)
        or is_github_copilot_chat_user_agent(user_agent)
        or is_opencode_user_agent(user_agent)
    ):
        return False
    if caller_set_drop_params:
        return False
    litellm_settings: Final = _request_fields(proxy_config.config.get("litellm_settings"))
    configured: Final = litellm_settings.get("drop_params", litellm_settings.get("best_effort"))
    return normalize_drop_params(configured) is not False


def parse_litellm_settings_drop_params(value: object) -> bool:
    normalized: Final = normalize_drop_params(value)
    if normalized is None and value is not None:
        verbose_proxy_logger.warning(
            "litellm_settings.drop_params=%r is not a flag value, treating it as off, except for Claude Code, "
            "Codex, VS Code Copilot Chat, and opencode requests, which keep their drop_params default on. "
            "Set it to true or false",
            value,
        )
    return normalized is True


def safe_add_api_version_from_query_params(data: dict[str, object], request: Request):
    try:
        if hasattr(request, "query_params"):
            query_params: Final = dict(request.query_params)
            if "api-version" in query_params:
                data["api_version"] = query_params["api-version"]
    except KeyError:
        pass
    except Exception as e:
        verbose_logger.exception("error checking api version in query params: %s", str(e))


def convert_key_logging_metadata_to_callback(
    data: AddTeamCallback,
    team_callback_settings_obj: TeamCallbackMetadata | None,
) -> TeamCallbackMetadata:
    if team_callback_settings_obj is None:
        team_callback_settings_obj = TeamCallbackMetadata()
    if data.callback_type == "success":
        if team_callback_settings_obj.success_callback is None:
            team_callback_settings_obj.success_callback = []

        if data.callback_name not in team_callback_settings_obj.success_callback:
            team_callback_settings_obj.success_callback.append(data.callback_name)
    elif data.callback_type == "failure":
        if team_callback_settings_obj.failure_callback is None:
            team_callback_settings_obj.failure_callback = []

        if data.callback_name not in team_callback_settings_obj.failure_callback:
            team_callback_settings_obj.failure_callback.append(data.callback_name)
    elif (
        not data.callback_type or data.callback_type == "success_and_failure"
    ):  # assume 'success_and_failure' = litellm.callbacks
        if team_callback_settings_obj.success_callback is None:
            team_callback_settings_obj.success_callback = []
        if team_callback_settings_obj.failure_callback is None:
            team_callback_settings_obj.failure_callback = []
        if team_callback_settings_obj.callbacks is None:
            team_callback_settings_obj.callbacks = []

        if data.callback_name not in team_callback_settings_obj.success_callback:
            team_callback_settings_obj.success_callback.append(data.callback_name)

        if data.callback_name not in team_callback_settings_obj.failure_callback:
            team_callback_settings_obj.failure_callback.append(data.callback_name)

        if data.callback_name not in team_callback_settings_obj.callbacks:
            team_callback_settings_obj.callbacks.append(data.callback_name)

    for var, value in data.callback_vars.items():
        if var in _DESTINATION_ONLY_CALLBACK_VARS:
            continue
        # New Relic routing reads these from the trusted-vars overlay with no
        # callback-name check, so scope them to the newrelic entry: a team that
        # put newrelic_* under a different callback never asked for New Relic and
        # must not export to it.
        if var.startswith("newrelic_") and data.callback_name != "newrelic":
            continue
        if var.startswith("signoz_") and data.callback_name != "signoz":
            continue
        if var.startswith("mixpanel_") and data.callback_name != "mixpanel":
            continue
        if team_callback_settings_obj.callback_vars is None:
            team_callback_settings_obj.callback_vars = {}
        team_callback_settings_obj.callback_vars[var] = str(value)

    return team_callback_settings_obj


def _is_valid_logging_callback_var(name: str, value: object) -> bool:
    try:
        AddTeamCallback.model_validate(
            {"callback_name": "", "callback_vars": {name: value}}, context={STORED_CALLBACK_ENTRY: True}
        )
    except PydanticValidationError:
        return False
    return True


def _invalid_logging_callback_fields(error: PydanticValidationError, item: Mapping[str, object]) -> str:
    located: Final = tuple(
        ".".join(str(part) for part in detail["loc"])
        for detail in error.errors(include_url=False, include_context=False, include_input=False)
        if detail["loc"]
    )
    variables: Final = as_str_mapping(item.get("callback_vars")) or {}
    invalid_vars: Final = tuple(
        f"callback_vars.{name}" for name, value in variables.items() if not _is_valid_logging_callback_var(name, value)
    )
    return _sanitize_for_log(", ".join((*located, *invalid_vars)) or "callback_vars")


def _detached_logging_entry(entry: Mapping[str, object]) -> Mapping[str, object]:
    variables: Final = as_str_mapping(entry.get("callback_vars"))
    return entry if variables is None else {**entry, "callback_vars": dict(variables)}


def get_validated_callback_metadata(item: object, *, source: str) -> AddTeamCallback | None:
    entry: Final = as_str_mapping(item)
    if entry is None:
        verbose_proxy_logger.warning("Ignoring invalid %s callback metadata, expected an object", source)
        return None
    if has_invalid_logging_callback_vars(entry):
        verbose_proxy_logger.warning(
            "Ignoring invalid %s callback metadata, expected callback_vars to be an object", source
        )
        return None
    try:
        return AddTeamCallback.model_validate(_detached_logging_entry(entry), context={STORED_CALLBACK_ENTRY: True})
    except PydanticValidationError as e:
        verbose_proxy_logger.warning(
            "Ignoring invalid %s callback metadata, invalid fields: %s",
            source,
            _invalid_logging_callback_fields(e, entry),
        )
        return None


_TEAM_CALLBACK_LIST_FIELDS: Final = ("success_callback", "failure_callback", "callbacks")
_TEAM_CALLBACK_VAR_NAMES: Final = frozenset(StandardCallbackDynamicParams.__annotations__)


def _team_callback_names(value: object) -> tuple[str, ...] | None:
    if isinstance(value, str):
        return (value,)
    items: Final = object_sequence(value)
    return None if items is None else tuple(name for name in items if isinstance(name, str))


def _drops_team_callback_names(value: object) -> bool:
    if value is None or isinstance(value, str):
        return False
    items: Final = object_sequence(value)
    return items is None or not all(isinstance(name, str) for name in items)


def _team_redaction_flag(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return "True" if is_callback_env_reference(value) else value
    if isinstance(value, (bool, int, float)):
        return str(bool(value))
    return "True"


def _team_callback_var(name: str, value: object) -> str | None:
    if name == "turn_off_message_logging":
        return _team_redaction_flag(value)
    if is_callback_env_reference(value) and name in REQUEST_READABLE_CALLBACK_PARAMS:
        return None
    if name in _TEAM_CALLBACK_VAR_NAMES and isinstance(value, (str, bool, int, float)):
        return str(value)
    return None


def _team_callback_vars(value: object) -> Mapping[str, str]:
    variables: Final = as_str_mapping(value) or {}
    return MappingProxyType(
        {name: kept for name, raw in variables.items() if (kept := _team_callback_var(name, raw)) is not None}
    )


def _dropped_team_callback_vars(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    variables: Final = as_str_mapping(value)
    if variables is None:
        return ("callback_vars",)
    return tuple(f"callback_vars.{name}" for name, raw in variables.items() if _team_callback_var(name, raw) is None)


def _team_redaction_only_vars(fields: Mapping[str, object]) -> Mapping[str, str]:
    variables: Final = as_str_mapping(fields.get("callback_vars")) or {}
    flag: Final = _team_redaction_flag(variables.get("turn_off_message_logging"))
    return MappingProxyType({"turn_off_message_logging": flag} if flag is not None and str_to_bool(flag) else {})


def _is_guessed_redaction_flag(value: object) -> bool:
    if value is None or isinstance(value, (bool, int, float)):
        return False
    return not isinstance(value, str) or is_callback_env_reference(value)


def _with_redaction_of_invalid_entry(
    item: object, settings: TeamCallbackMetadata | None
) -> TeamCallbackMetadata | None:
    redaction: Final = _team_redaction_only_vars(as_str_mapping(item) or {})
    if not redaction:
        return settings
    current: Final = settings or TeamCallbackMetadata()
    return current.model_copy(update={"callback_vars": {**(current.callback_vars or {}), **redaction}})


def _parsed_team_callbacks(owner: str, fields: Mapping[str, object]) -> TeamCallbackMetadata | None:
    variables: Final = as_str_mapping(fields.get("callback_vars")) or {}
    if _is_guessed_redaction_flag(variables.get("turn_off_message_logging")):
        verbose_proxy_logger.warning(
            "Treating callback_vars.turn_off_message_logging of %s as on, expected a boolean", _sanitize_for_log(owner)
        )
    dropped_vars: Final = _dropped_team_callback_vars(fields.get("callback_vars"))
    if dropped_vars:
        verbose_proxy_logger.warning(
            "Ignoring the callbacks and callback_vars of %s except turn_off_message_logging, invalid fields: %s",
            _sanitize_for_log(owner),
            _sanitize_for_log(", ".join(dropped_vars)),
        )
        return None
    dropped_names: Final = tuple(
        name for name in _TEAM_CALLBACK_LIST_FIELDS if _drops_team_callback_names(fields.get(name))
    )
    if dropped_names:
        verbose_proxy_logger.warning(
            "Ignoring invalid callback names of %s, fields: %s",
            _sanitize_for_log(owner),
            _sanitize_for_log(", ".join(dropped_names)),
        )
    return TeamCallbackMetadata.model_validate(
        {
            **{
                name: names
                for name in _TEAM_CALLBACK_LIST_FIELDS
                if (names := _team_callback_names(fields.get(name))) is not None
            },
            "callback_vars": dict(_team_callback_vars(fields.get("callback_vars"))),
        }
    )


_CONFIG_TEAM_SETTING_NAMES: Final = frozenset({"team_id", "success_callback", "failure_callback", "max_budget"})


def _resolved_config_callback_var(value: object) -> str:
    if not isinstance(value, str):
        return str(value)
    resolved: Final = litellm.utils.get_secret(value, default_value=value)
    return str(resolved) if isinstance(resolved, bool) else resolved or value


@dataclass(frozen=True, slots=True)
class IgnoredTeamCallbackSettings:
    fallback: TeamCallbackMetadata | None


def _kept_team_callback_settings(
    resolved: TeamCallbackMetadata | IgnoredTeamCallbackSettings | None,
) -> TeamCallbackMetadata | None:
    return resolved.fallback if isinstance(resolved, IgnoredTeamCallbackSettings) else resolved


def _usable_config_team_callbacks(
    team_id: str, team_config: Mapping[str, object], callback_vars: object
) -> TeamCallbackMetadata | IgnoredTeamCallbackSettings:
    fields: Final = {
        "success_callback": team_config.get("success_callback"),
        "failure_callback": team_config.get("failure_callback"),
        "callback_vars": callback_vars,
    }
    parsed: Final = _parsed_team_callbacks(f"config.yaml team {team_id}", fields)
    if parsed is not None:
        return parsed
    return IgnoredTeamCallbackSettings(
        fallback=TeamCallbackMetadata.model_validate({"callback_vars": dict(_team_redaction_only_vars(fields))})
    )


def _config_team_callback_settings(
    team_id: str | None, proxy_config: ProxyConfig
) -> TeamCallbackMetadata | IgnoredTeamCallbackSettings | None:
    if team_id is None:
        return None
    return LiteLLMProxyRequestSetup.team_callbacks_from_config(team_id=team_id, proxy_config=proxy_config)


def _fallback_beside_invalid_team_vars(
    fields: Mapping[str, object], team_id: str | None, proxy_config: ProxyConfig
) -> TeamCallbackMetadata:
    redaction: Final = _team_redaction_only_vars(fields)
    config: Final = _kept_team_callback_settings(_config_team_callback_settings(team_id, proxy_config))
    if config is None:
        return TeamCallbackMetadata.model_validate({"callback_vars": dict(redaction)})
    return config.model_copy(update={"callback_vars": {**(config.callback_vars or {}), **redaction}})


def _stored_team_callback_settings(
    team_metadata: Mapping[str, object], team_id: str | None, proxy_config: ProxyConfig
) -> TeamCallbackMetadata | IgnoredTeamCallbackSettings:
    if team_metadata["callback_settings"] and as_str_mapping(team_metadata["callback_settings"]) is None:
        verbose_proxy_logger.warning(
            "Ignoring invalid callback_settings of team %s, expected an object", _sanitize_for_log(str(team_id))
        )
        return IgnoredTeamCallbackSettings(
            fallback=_kept_team_callback_settings(_config_team_callback_settings(team_id, proxy_config))
        )
    decrypted: Final = decoded_json_object(decrypted_callback_metadata(team_metadata))
    fields: Final = decoded_json_object(decrypted.get("callback_settings") or {})
    parsed: Final = _parsed_team_callbacks(f"team {team_id}", fields)
    if parsed is None:
        return IgnoredTeamCallbackSettings(fallback=_fallback_beside_invalid_team_vars(fields, team_id, proxy_config))
    return parsed


_get_validated_callback_metadata: Final = get_validated_callback_metadata


class KeyAndTeamLoggingSettings:
    """
    Helper class to get the dynamic logging settings for the key and team
    """

    @staticmethod
    def get_key_dynamic_logging_settings(user_api_key_dict: UserAPIKeyAuth) -> tuple[Mapping[str, object], ...] | None:
        if user_api_key_dict.metadata is not None and "logging" in user_api_key_dict.metadata:
            return key_logging_entries(user_api_key_dict.metadata)
        return None

    @staticmethod
    def get_team_dynamic_logging_settings(user_api_key_dict: UserAPIKeyAuth) -> object:
        if user_api_key_dict.team_metadata is not None and "logging" in user_api_key_dict.team_metadata:
            entries: Final = stored_logging_entries(user_api_key_dict.team_metadata)
            return list(entries) if entries is not None else None
        return None


def resolve_dynamic_logging_metadata(
    user_api_key_dict: UserAPIKeyAuth, proxy_config: ProxyConfig
) -> TeamCallbackMetadata | IgnoredTeamCallbackSettings | None:
    callback_settings_obj: TeamCallbackMetadata | None = None
    key_dynamic_logging_settings: Final = KeyAndTeamLoggingSettings.get_key_dynamic_logging_settings(user_api_key_dict)
    team_dynamic_logging_settings: Final = KeyAndTeamLoggingSettings.get_team_dynamic_logging_settings(
        user_api_key_dict
    )
    #########################################################################################
    # Key-based callbacks
    #########################################################################################
    if key_dynamic_logging_settings is not None:
        for item in iter_items(key_dynamic_logging_settings):
            callback = get_validated_callback_metadata(item=item, source="key-level")
            if callback is None:
                callback_settings_obj = _with_redaction_of_invalid_entry(item, callback_settings_obj)
                continue
            callback_settings_obj = convert_key_logging_metadata_to_callback(
                data=callback,
                team_callback_settings_obj=callback_settings_obj,
            )
    #########################################################################################
    # Team-based callbacks
    #########################################################################################
    elif team_dynamic_logging_settings is not None:
        for item in iter_items(team_dynamic_logging_settings):
            callback = get_validated_callback_metadata(item=item, source="team-level")
            if callback is None:
                callback_settings_obj = _with_redaction_of_invalid_entry(item, callback_settings_obj)
                continue
            callback_settings_obj = convert_key_logging_metadata_to_callback(
                data=callback,
                team_callback_settings_obj=callback_settings_obj,
            )
    #########################################################################################
    # Deprecated format - maintained for backwards compatibility
    #########################################################################################
    elif user_api_key_dict.team_metadata is not None and "callback_settings" in user_api_key_dict.team_metadata:
        return _stored_team_callback_settings(user_api_key_dict.team_metadata, user_api_key_dict.team_id, proxy_config)
    #########################################################################################
    # Enter here when configured on the config.yaml file.
    #########################################################################################
    else:
        return _config_team_callback_settings(user_api_key_dict.team_id, proxy_config)
    return callback_settings_obj


def get_dynamic_logging_metadata(
    user_api_key_dict: UserAPIKeyAuth, proxy_config: ProxyConfig
) -> TeamCallbackMetadata | None:
    return _kept_team_callback_settings(resolve_dynamic_logging_metadata(user_api_key_dict, proxy_config))


def _callback_settings_fields(callback_settings_obj: TeamCallbackMetadata) -> Mapping[str, object]:
    callback_vars: Final = callback_settings_obj.callback_vars
    return {
        "success_callback": callback_settings_obj.success_callback,
        "failure_callback": callback_settings_obj.failure_callback,
        **({**callback_vars, TRUSTED_CALLBACK_VARS_FIELD: callback_vars} if callback_vars is not None else {}),
    }


def refused_request_logging_fields(
    user_api_key_dict: UserAPIKeyAuth, proxy_config: ProxyConfig
) -> Mapping[str, object]:
    try:
        return key_and_team_logging_fields(user_api_key_dict=user_api_key_dict, proxy_config=proxy_config)
    except Exception as e:  # noqa: BLE001  # a refused request keeps its 401 or 429 whatever the logging settings raise
        verbose_proxy_logger.warning(
            "Logging a refused request of team %s with message logging off, its logging settings failed to load: %s",
            _sanitize_for_log(str(user_api_key_dict.team_id)),
            type(e).__name__,
        )
        return MappingProxyType(
            {
                **_callback_settings_fields(TeamCallbackMetadata(callback_vars={"turn_off_message_logging": "True"})),
                **key_disabled_callbacks_fields(user_api_key_dict),
            }
        )


def key_and_team_logging_fields(user_api_key_dict: UserAPIKeyAuth, proxy_config: ProxyConfig) -> Mapping[str, object]:
    callback_settings_obj: Final = get_dynamic_logging_metadata(
        user_api_key_dict=user_api_key_dict, proxy_config=proxy_config
    )
    return MappingProxyType(
        {
            **(_callback_settings_fields(callback_settings_obj) if callback_settings_obj is not None else {}),
            **key_disabled_callbacks_fields(user_api_key_dict),
        }
    )


def key_disabled_callbacks_fields(user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, object]:
    disabled_callbacks: Final = (user_api_key_dict.metadata or {}).get("litellm_disabled_callbacks")
    if disabled_callbacks and isinstance(disabled_callbacks, list):
        return MappingProxyType({"litellm_disabled_callbacks": disabled_callbacks})
    return MappingProxyType({})


_get_dynamic_logging_metadata: Final = get_dynamic_logging_metadata


_TENANT_OTEL_PARAMS: Final = TypeAdapter(StandardCallbackDynamicParams)
_STRING_TAGS_ADAPTER: Final = TypeAdapter(tuple[str, ...])
_CLIENT_TAGS_ADAPTER: Final = TypeAdapter(tuple[object, ...])


def _tenant_otel_params(callback_vars: Mapping[str, str]) -> StandardCallbackDynamicParams:
    try:
        return _TENANT_OTEL_PARAMS.validate_python(callback_vars)
    except PydanticValidationError:
        return StandardCallbackDynamicParams()


_NO_REQUEST_HEADERS: Final[Mapping[str, str]] = MappingProxyType({})


def _dynamically_disabled_backends(
    user_api_key_dict: UserAPIKeyAuth,
    request_headers: Mapping[str, str] | None,
) -> frozenset[str]:
    """The callbacks this request turned off, read the way dispatch reads them.

    Same sources, precedence, and premium gate ``EnterpriseCallbackControls`` applies
    before it skips a callback: the ``x-litellm-disable-callbacks`` header adds to the
    key's stored list and can never re-enable what the key turned off, team settings are
    not a source, and a non-premium proxy honours neither. A destination has to agree with
    that decision, or a backend the key turned off would still be exported to, now through
    the fan-out instead of the callback.
    """
    from litellm.proxy.proxy_server import premium_user

    if litellm.allow_dynamic_callback_disabling is not True or not premium_user:
        return frozenset()
    header: Final = (request_headers if request_headers is not None else _NO_REQUEST_HEADERS).get(
        X_LITELLM_DISABLE_CALLBACKS
    )
    from_header: Final = (
        frozenset(name.strip().lower() for name in header.split(",")) if header is not None else frozenset[str]()
    )
    metadata: Final = user_api_key_dict.metadata
    disabled: Final = metadata.get("litellm_disabled_callbacks") if metadata else None
    if not isinstance(disabled, list):
        return from_header
    return from_header | frozenset(name.strip().lower() for name in disabled if isinstance(name, str))


def bind_v2_request_scope(
    data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth, request_headers: Mapping[str, str]
) -> RequestScope | None:
    if not CustomLoggerV2.declared_hooks:
        return None
    scope: Final = enter_request_scope(
        RequestSelection(
            caller_opt_outs=_dynamically_disabled_backends(user_api_key_dict, request_headers),
            no_log=(data.get("no-log") is True and not litellm.global_disable_no_log_param)
            or is_redacted_no_log_call(data),
        )
    )
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj: Final = data.get("litellm_logging_obj")
    if isinstance(logging_obj, Logging):
        logging_obj.v2_scope = scope
        logging_obj.v2_auth = user_api_key_dict
    return scope


def resolve_tenant_otel_destinations(
    user_api_key_dict: UserAPIKeyAuth,
    request_headers: Mapping[str, str] | None = None,
) -> "tuple[OtelDestination, ...]":
    """The OTLP destinations this request's key or team config overrides its traces to.

    Key settings win over team settings outright, the same precedence
    ``_get_dynamic_logging_metadata`` applies, so one caller never exports the same
    backend to two accounts. An empty key-level list counts as configured, since that
    is what disabling a key's callbacks writes. Returns empty when OTEL V2 is off, when
    neither level named a destination-capable backend, or when the config is
    incomplete, and the request then keeps the operator's own exporters.

    Two entries naming the same backend merge their ``callback_vars`` last-wins, the
    way ``convert_key_logging_metadata_to_callback`` merges them, so the destination
    and the per-request tracer routing cannot read one config two ways.

    A ``failure``-only entry is skipped: a destination is resolved during auth, before
    the request has an outcome, so honouring the filter would mean holding every span
    back until the call finishes. Those entries keep today's behaviour instead, where
    the tenant's credentials reach the backend through per-request tracer routing and
    the operator's exporter is left alone. Its ``callback_vars`` still take part in the
    merge for a backend another entry made eligible, so the destination carries the
    same credentials the runtime parser resolves for that request.

    A backend the request disabled dynamically, through the key's
    ``litellm_disabled_callbacks`` or the ``x-litellm-disable-callbacks`` header in
    ``request_headers``, resolves to no destination, so the fan-out never carries the
    request tree to that account and the operator's exporter is never suppressed for
    it. That leaves the request exactly where it stood before destinations existed:
    the OTel V2 logger itself is not on the disable list's class registry, so its own
    span still routes to the tenant's credentials the way it did then.
    """
    from litellm.integrations.otel.model.config import is_otel_v2_enabled

    if not is_otel_v2_enabled():
        return ()
    key_entries: Final = KeyAndTeamLoggingSettings.get_key_dynamic_logging_settings(user_api_key_dict)
    entries: Final = (
        key_entries
        if key_entries is not None
        else KeyAndTeamLoggingSettings.get_team_dynamic_logging_settings(user_api_key_dict)
    )
    if not entries:
        return ()
    disabled: Final = _dynamically_disabled_backends(user_api_key_dict, request_headers)
    callbacks: Final = tuple(
        callback
        for item in iter_items(entries)
        if (callback := get_validated_callback_metadata(item=item, source="otel-destination")) is not None
        if callback.callback_name.lower() not in disabled
    )
    return tuple(
        destination
        for name in dict.fromkeys(
            callback.callback_name for callback in callbacks if callback.callback_type != "failure"
        )
        if (destination := _tenant_destination(name, callbacks, _tenant_service_name(user_api_key_dict))) is not None
    )


def _tenant_destination(
    name: str, callbacks: Sequence[AddTeamCallback], service_name: str | None
) -> "OtelDestination | None":
    from litellm.integrations.otel.model.baggage import parse_destination_metadata_keys
    from litellm.integrations.otel.model.config import (
        langfuse_destination_span_scope,
        parse_capture_message_content,
        parse_excluded_services,
    )
    from litellm.integrations.otel.presets.destinations import destination_for

    callback_vars: Final = MappingProxyType(
        dict(
            itertools.chain.from_iterable(
                callback.callback_vars.items() for callback in callbacks if callback.callback_name == name
            )
        )
    )
    otel_settings: Final = as_str_mapping((litellm.callback_settings or {}).get("otel")) or {}
    return destination_for(
        name,
        _tenant_otel_params(callback_vars),
        service_name,
        parse_capture_message_content(callback_vars.get(CAPTURE_MESSAGE_CONTENT_VAR)),
        parse_excluded_services(callback_vars.get(EXCLUDED_SERVICES_VAR)),
        parse_destination_metadata_keys(callback_vars.get(BAGGAGE_METADATA_KEYS_VAR)),
        langfuse_destination_span_scope=langfuse_destination_span_scope(
            otel_settings.get("langfuse_destination_span_scope")
        ),
    )


def _tenant_service_name(user_api_key_dict: UserAPIKeyAuth) -> str | None:
    """The ``service.name`` this key or team configured, the key winning over its team.

    Same fields and same precedence the request-metadata build applies, read straight
    off the auth object because destinations resolve during auth, before that metadata
    is assembled.
    """
    sources: Final = (user_api_key_dict.metadata, user_api_key_dict.team_metadata)
    return next(
        (
            stripped
            for source in sources
            if source
            for field in OTEL_SERVICE_NAME_METADATA_KEYS
            if isinstance(value := source.get(field), str) and (stripped := value.strip())
        ),
        None,
    )


def configured_proxy_auth_header(headers: Headers, configured: object) -> str | None:
    return configured.lower() if isinstance(configured, str) and configured in headers else None


def litellm_auth_header_name(headers: Headers, configured: object = None) -> str:
    if (selected := configured_proxy_auth_header(headers, configured)) is not None:
        return selected
    if "x-litellm-api-key" in headers:
        return "x-litellm-api-key"
    if "authorization" in headers:
        return "authorization"
    return "x-api-key"


def forwarded_anthropic_oauth_token(
    headers: Headers, litellm_key_header_name: object = None, *, iap_authenticated: bool = False
) -> str | None:
    forwarded: Final = clean_headers(
        headers,
        litellm_key_header_name=litellm_key_header_name,
        authenticated_with_header=litellm_auth_header_name(
            headers, litellm_key_header_name if iap_authenticated else None
        ),
    )
    return next(
        (
            token
            for header, value in forwarded.items()
            if header.lower() == "authorization" and (token := anthropic_oauth_token_from_header(value)) is not None
        ),
        None,
    )


async def forwarded_request_anthropic_oauth_token(request: Request, settings: Mapping[str, object]) -> str | None:
    from litellm.proxy.auth.user_api_key_auth import is_iap_authenticated

    iap_authenticated: Final = is_iap_authenticated(request)
    token: Final = forwarded_anthropic_oauth_token(
        request.headers, settings.get("litellm_key_header_name"), iap_authenticated=iap_authenticated
    )
    if token is None or not iap_authenticated:
        return token
    if await _is_iap_provider_credential(request, settings, token):
        return None
    return token


async def _is_iap_provider_credential(request: HTTPConnection, settings: Mapping[str, object], value: str) -> bool:
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (  # noqa: PLC0415  # MCP auth imports this module
        _bearer_is_litellm_credential,  # pyright: ignore[reportPrivateUsage]  # shared credential classification
        _normalize_caller_admission_credential,  # pyright: ignore[reportPrivateUsage]  # shared credential normalization
    )

    token: Final = _normalize_caller_admission_credential(value)
    iap_header: Final = configured_proxy_auth_header(request.headers, settings.get("litellm_key_header_name"))
    if iap_header is not None and secrets.compare_digest(
        token.encode(), _normalize_caller_admission_credential(request.headers[iap_header]).encode()
    ):
        return True
    return await _bearer_is_litellm_credential(
        token, check_virtual_keys=proxy_server.prisma_client is not None or proxy_server.database_url_configured
    )


async def _is_iap_provider_header_credential(
    request: HTTPConnection, settings: Mapping[str, object], name: str, value: str
) -> bool:
    if await _is_iap_provider_credential(request, settings, value):
        return True
    values: Final = request.headers.getlist(name)
    if len(values) > 1 and values[0] == value:
        for entry in values[1:]:
            if await _is_iap_provider_credential(request, settings, entry):
                return True
    return False


async def filter_iap_provider_headers(
    request: HTTPConnection, headers: Mapping[str, str], settings: Mapping[str, object]
) -> dict[str, str]:
    from litellm.proxy.auth.user_api_key_auth import is_iap_authenticated

    if not is_iap_authenticated(request):
        return dict(headers)
    configured: Final = settings.get("litellm_key_header_name")
    assertion_header: Final = configured.lower() if isinstance(configured, str) else None
    return {
        name: value
        for name, value in headers.items()
        if not matches_proxy_key_header(name, assertion_header)
        and not matches_proxy_key_header(name, "cookie")
        and not await _is_iap_provider_header_credential(request, settings, name, value)
    }


async def filter_iap_provider_query(
    request: Request, query: Mapping[str, object], settings: Mapping[str, object]
) -> Mapping[str, object]:
    from litellm.proxy.auth.user_api_key_auth import is_iap_authenticated

    if not is_iap_authenticated(request):
        return query
    return {
        name: value
        for name, value in query.items()
        if not isinstance(value, str) or not await _is_iap_provider_credential(request, settings, value)
    }


async def _reject_iap_proxy_credentials_in_body(
    request: Request, data: Mapping[str, object], settings: Mapping[str, object]
) -> None:
    api_key: Final = data.get("api_key")
    header_maps: Final = (
        data.get("headers"),
        data.get("extra_headers"),
        *(
            _request_fields(entry).get("extra_headers")
            for entry in _request_entries(data.get("provider_specific_header"))
        ),
    )
    values: Final = itertools.chain((api_key,), *(_request_fields(headers).values() for headers in header_maps))
    for value in values:
        if isinstance(value, str) and await _is_iap_provider_credential(request, settings, value):
            raise HTTPException(status_code=400, detail="LiteLLM and provider credentials must be separate")


class _SupportsLower(Protocol):
    def lower(self) -> object: ...


def clean_headers(
    headers: Headers,
    litellm_key_header_name: object = None,
    forward_llm_provider_auth_headers: bool = False,
    authenticated_with_header: str | None = None,
    *,
    iap_authenticated: bool = False,
) -> dict[str, str]:
    """
    Removes litellm api key from headers

    Args:
        headers: Request headers
        litellm_key_header_name: Custom header name for LiteLLM API key
        forward_llm_provider_auth_headers: Whether to forward provider auth headers
        authenticated_with_header: Which header was used for LiteLLM authentication
            (e.g., "x-litellm-api-key", "authorization", "x-api-key")
        iap_authenticated: Whether the configured header supplied the IAP JWT.

    Returns:
        Cleaned headers dict
    """
    from litellm.llms.anthropic.common_utils import is_anthropic_oauth_key
    from litellm.llms.chatgpt.common_utils import is_chatgpt_oauth_key

    clean_headers: Final = {}
    litellm_key_lower: Final = (
        require_attributes(litellm_key_header_name, _SupportsLower, "lower").lower()
        if litellm_key_header_name is not None
        else None
    )
    separate_configured_credential: Final = (
        iap_authenticated
        and authenticated_with_header is not None
        and authenticated_with_header.lower() == litellm_key_lower
    )
    for header, value in headers.items():
        header_lower = header.lower()
        if matches_proxy_key_header(header, litellm_key_lower):
            continue

        if header_lower == "authorization" and forward_llm_provider_auth_headers and separate_configured_credential:
            clean_headers[header] = value
            continue

        if header_lower == "authorization" and (is_anthropic_oauth_key(value) or is_chatgpt_oauth_key(value)):
            if authenticated_with_header is None or authenticated_with_header.lower() != "authorization":
                clean_headers[header] = value
            continue
        # Special handling for x-api-key: forward it based on authenticated_with_header
        elif header_lower == "x-api-key":
            if forward_llm_provider_auth_headers and (
                authenticated_with_header is None or authenticated_with_header.lower() != "x-api-key"
            ):
                clean_headers[header] = value
        elif forward_llm_provider_auth_headers and header_lower in _SPECIAL_HEADERS_CACHE:
            if header_lower == "authorization":
                continue
            if header_lower in ("x-litellm-api-key", "x-litellm-claude-connection-token"):
                continue
            clean_headers[header] = value
        elif header_lower not in _SPECIAL_HEADERS_CACHE:
            clean_headers[header] = value
    return clean_headers


def _request_fields(value: object) -> Mapping[str, object]:
    try:
        return _REQUEST_FIELDS.validate_python(value)
    except PydanticValidationError:
        return MappingProxyType({})


def _request_entries(value: object) -> tuple[object, ...]:
    if value is None:
        return ()
    try:
        return _REQUEST_ENTRIES.validate_python(value)
    except PydanticValidationError:
        return (value,)


def _carries_a_caller_header(headers: object) -> bool:
    return any(name.lower() not in _HEADERS_THAT_CANNOT_CHANGE_PROVIDER_AUTH for name in _request_fields(headers))


def caller_credential_fields(data: Mapping[str, object]) -> tuple[str, ...]:
    """Names of the request fields through which the caller can change how the provider authenticates the call:
    ``api_key``, ``organization``, and ``headers``, ``extra_headers`` or a ``provider_specific_header`` entry's
    ``extra_headers`` that carry any header besides the key and user details the proxy adds under
    ``add_user_information_to_llm_headers`` and the ``anthropic-version`` and ``anthropic-beta`` headers.
    """
    carried: Final = {
        "api_key": not is_blank_credential(data.get("api_key")),
        "extra_headers": _carries_a_caller_header(data.get("extra_headers")),
        "headers": _carries_a_caller_header(data.get("headers")),
        "organization": not is_blank_credential(data.get("organization")),
        "provider_specific_header": any(
            _carries_a_caller_header(_request_fields(entry).get("extra_headers"))
            for entry in _request_entries(data.get("provider_specific_header"))
        ),
    }
    return tuple(name for name, sent in sorted(carried.items()) if sent)


def _is_credential_header(header: str) -> bool:
    """Whether `header` carries a caller credential rather than request context."""
    return header.lower().removeprefix("x-pass-") in _CREDENTIAL_HEADER_NAMES


def configured_proxy_key_header() -> str | None:
    from litellm.proxy import proxy_server

    settings: Final = as_str_mapping(attribute_or_none(proxy_server, "general_settings"))
    configured: Final = settings.get("litellm_key_header_name") if settings is not None else None
    return configured.lower() if isinstance(configured, str) else None


def redact_credential_headers(headers: Mapping[str, str]) -> Mapping[str, str]:
    """Return a copy of `headers` with credential-bearing values masked.

    `clean_headers` deliberately preserves some credential headers so they can be
    forwarded to the upstream provider; an Anthropic subscription OAuth token in
    `Authorization`, or a client-supplied provider key in `x-api-key`. Those values
    must never reach a logging callback or a spend log, so every observability-facing
    copy of the header dict is built through this helper while the copy that is
    forwarded upstream keeps the real values.

    The returned object is a plain dict; guardrail hooks stamp their own headers onto
    the stored copy and the logging callbacks JSON-serialize it.
    """
    custom: Final = configured_proxy_key_header()
    return {
        header: (
            REDACTED_HEADER_VALUE
            if _is_credential_header(header) or matches_proxy_key_header(header, custom)
            else _without_subprotocol_api_keys(value)
            if header.lower() == "sec-websocket-protocol"
            else value
        )
        for header, value in headers.items()
    }


def _without_subprotocol_api_keys(protocols: str) -> str:
    entries: Final = tuple(map(str.strip, protocols.split(",")))
    if not any(entry.startswith(WEBSOCKET_SUBPROTOCOL_API_KEY_PREFIX) for entry in entries):
        return protocols
    return ", ".join(
        f"{WEBSOCKET_SUBPROTOCOL_API_KEY_PREFIX}{REDACTED_HEADER_VALUE}"
        if entry.startswith(WEBSOCKET_SUBPROTOCOL_API_KEY_PREFIX)
        else entry
        for entry in entries
    )


def matches_proxy_key_header(header: str, configured: object) -> bool:
    name: Final = header.lower()
    return name == configured or name.removeprefix("x-pass-") == configured


def without_configured_proxy_header(headers: Mapping[str, str], configured: str | None) -> dict[str, str]:
    return {name: value for name, value in dict(headers).items() if not matches_proxy_key_header(name, configured)}


async def passthrough_request_headers(
    request: Request, headers: Mapping[str, str]
) -> dict[str, str]:  # mutable-ok: the passthrough relay removes and merges headers in this copy
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.user_api_key_auth import has_iap_jwt

    settings: Final = as_str_mapping(attribute_or_none(proxy_server, "general_settings")) or {}
    cookie_header: Final = "cookie" if has_iap_jwt(request, settings) else None
    configured: Final = configured_proxy_key_header()
    incoming: Final = {
        name: value
        for name, value in headers.items()
        if not matches_proxy_key_header(name, configured) and not matches_proxy_key_header(name, cookie_header)
    }
    return await filter_iap_provider_headers(request, incoming, settings)


def without_credential_headers(headers: Mapping[str, str]) -> Mapping[str, str]:
    custom: Final = configured_proxy_key_header()
    return {
        header: value
        for header, value in headers.items()
        if not _is_credential_header(header) and not matches_proxy_key_header(header, custom)
    }


class TenantLoggingMetadata(TypedDict):
    user_api_key_metadata: ReadOnly[Mapping[str, object] | None]
    user_api_key_team_metadata: ReadOnly[Mapping[str, object] | None]


def _signed_in_without_a_key(caller: UserAPIKeyAuth) -> bool:
    return caller.jwt_claims is not None or caller.authenticated_by_custom_auth or caller.via_trusted_header


class LiteLLMProxyRequestSetup:
    @staticmethod
    def get_tenant_logging_metadata(user_api_key_dict: UserAPIKeyAuth) -> TenantLoggingMetadata:
        return {
            "user_api_key_metadata": strip_callback_config(user_api_key_dict.metadata),
            "user_api_key_team_metadata": strip_callback_config(user_api_key_dict.team_metadata),
        }

    @staticmethod
    def _get_timeout_from_request(headers: Mapping[str, str]) -> float | None:
        """
        Workaround for client request from Vercel's AI SDK.

        Allow's user to set a timeout in the request headers.

        Example:

        ```js
        const openaiProvider = createOpenAI({
            baseURL: liteLLM.baseURL,
            apiKey: liteLLM.apiKey,
            compatibility: "compatible",
            headers: {
                "x-litellm-timeout": "90"
            },
        });
        ```
        """
        timeout_header: Final = headers.get("x-litellm-timeout", None)
        if timeout_header is not None:
            return float(timeout_header)
        return None

    @staticmethod
    def _get_stream_timeout_from_request(headers: Mapping[str, str]) -> float | None:
        """
        Get the `stream_timeout` from the request headers.
        """
        stream_timeout_header: Final = headers.get("x-litellm-stream-timeout", None)
        if stream_timeout_header is not None:
            return float(stream_timeout_header)
        return None

    @staticmethod
    def _get_keepalive_seconds_from_request(headers: Mapping[str, str]) -> float | None:
        """
        Get `keepalive_seconds` from the request headers, for clients (e.g. the
        Vercel AI SDK) that can set custom headers more easily than extra body
        fields. Subject to the same deployment-level allow_client_keepalive_override
        gate as the request body field: see _resolve_keepalive_seconds.
        """
        keepalive_seconds_header: Final = headers.get("x-litellm-keepalive-seconds", None)
        if keepalive_seconds_header is not None:
            return float(keepalive_seconds_header)
        return None

    @staticmethod
    def _get_num_retries_from_request(headers: Mapping[str, str]) -> int | None:
        """
        Workaround for client request from Vercel's AI SDK.
        """
        num_retries_header: Final = headers.get("x-litellm-num-retries", None)
        if num_retries_header is None:
            return None
        try:
            return int(num_retries_header)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid x-litellm-num-retries header: {num_retries_header!r}. Expected an integer.",
            ) from None

    @staticmethod
    def get_spend_logs_metadata_from_request_headers(headers: Mapping[str, str]) -> object:
        """
        Get the `spend_logs_metadata` from the request headers.
        """
        spend_logs_metadata_header: Final = headers.get("x-litellm-spend-logs-metadata", None)
        if spend_logs_metadata_header is not None:
            return _metadata_json(spend_logs_metadata_header)
        return None

    @staticmethod
    def _get_forwardable_headers(
        headers: Headers | Mapping[str, str],
    ) -> dict[str, str | bytes]:
        """
        Get the headers that should be forwarded to the LLM Provider.

        Looks for any `x-` headers and sends them to the LLM Provider.

        [07/09/2025] - Support 'anthropic-beta' header as well.
        """
        forwarded_headers: Final[dict[str, str | bytes]] = {}
        for header, value in headers.items():
            if (
                header.lower().startswith("x-")
                and not header.lower().startswith("x-stainless")
                or header.lower().startswith("anthropic-beta")
            ):  # causes openai sdk to fail
                forwarded_headers[header] = value

        return forwarded_headers

    @staticmethod
    def _get_case_insensitive_header(headers: Mapping[str, str], key: str) -> str | None:
        """
        Get a case-insensitive header from the headers dictionary.
        """
        for header, value in headers.items():
            if header.lower() == key.lower():
                return value
        return None

    @staticmethod
    def add_internal_user_from_user_mapping(
        general_settings: Mapping[str, object] | None,
        user_api_key_dict: UserAPIKeyAuth,
        headers: Mapping[str, str],
    ) -> UserAPIKeyAuth:
        if general_settings is None:
            return user_api_key_dict
        user_header_mapping: Final = general_settings.get("user_header_mappings")
        if not user_header_mapping:
            return user_api_key_dict
        header_name: Final = LiteLLMProxyRequestSetup.get_internal_user_header_from_mapping(user_header_mapping)
        if not header_name:
            return user_api_key_dict
        header_value: Final = LiteLLMProxyRequestSetup._get_case_insensitive_header(headers, header_name)
        if header_value:
            user_api_key_dict.apply_user_attribution(header_value)
            return user_api_key_dict
        return user_api_key_dict

    @staticmethod
    def get_user_from_headers(
        headers: Mapping[str, str], general_settings: Mapping[str, object] | None = None
    ) -> str | None:
        """
        Get the user from the specified header if `general_settings.user_header_name` is set.
        """
        if general_settings is None:
            return None

        header_name: Final = general_settings.get("user_header_name")
        if header_name is None or header_name == "":
            return None

        if not isinstance(header_name, str):
            raise TypeError(f"Expected user_header_name to be a str but got {type(header_name)}")

        user: Final = LiteLLMProxyRequestSetup._get_case_insensitive_header(headers, header_name)
        if user is not None:
            verbose_logger.info('found user "%s" in header "%s"', user, header_name)

        return user

    @staticmethod
    def get_openai_org_id_from_headers(
        headers: Mapping[str, str], general_settings: Mapping[str, object] | None = None
    ) -> str | None:
        """
        Get the OpenAI Org ID from the headers.
        """
        if general_settings is not None and general_settings.get("forward_openai_org_id") is not True:
            return None
        for header, value in headers.items():
            if header.lower() == "openai-organization":
                verbose_logger.info("found openai org id: %s, sending to llm", value)
                return value
        return None

    @staticmethod
    def add_headers_to_llm_call(
        headers: Mapping[str, str], user_api_key_dict: UserAPIKeyAuth
    ) -> dict[str, str | bytes]:
        """
        Add headers to the LLM call

        - Checks request headers for forwardable headers
        - Checks if user information should be added to the headers
        """

        returned_headers: Final = LiteLLMProxyRequestSetup._get_forwardable_headers(headers)

        if litellm.add_user_information_to_llm_headers is True:
            litellm_logging_metadata_headers: Final = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(
                user_api_key_dict=user_api_key_dict
            )
            for k, v in litellm_logging_metadata_headers.items():
                if v is None:
                    continue
                # httpx requires header values to be str or bytes; coerce numbers/bools
                # to str and JSON-encode dict/list (e.g. user_api_key_spend is float,
                # user_api_key_auth_metadata is dict). See #27458.
                if isinstance(v, (dict, list)):
                    returned_headers[f"x-litellm-{k}"] = json.dumps(v)
                elif isinstance(v, (str, bytes)):
                    returned_headers[f"x-litellm-{k}"] = v
                else:
                    returned_headers[f"x-litellm-{k}"] = str(v)

        return returned_headers

    @staticmethod
    def add_headers_to_llm_call_by_model_group(
        data: dict, headers: Mapping[str, str], user_api_key_dict: UserAPIKeyAuth
    ) -> dict:
        """
        Add headers to the LLM call by model group
        """
        from litellm.proxy.auth.auth_checks import check_model_access_helper
        from litellm.proxy.proxy_server import llm_router

        data_model: Final = data.get("model")

        if (
            data_model is not None
            and litellm.model_group_settings is not None
            and litellm.model_group_settings.forward_client_headers_to_llm_api is not None
            and check_model_access_helper(
                model=data_model,
                llm_router=llm_router,
                models=litellm.model_group_settings.forward_client_headers_to_llm_api,
                team_model_aliases=user_api_key_dict.team_model_aliases,
                team_id=user_api_key_dict.team_id,
            )  # handles aliases, wildcards, etc.
        ):
            _headers: Final = LiteLLMProxyRequestSetup.add_headers_to_llm_call(headers, user_api_key_dict)
            if _headers != {}:
                data["headers"] = _headers
        return data

    @staticmethod
    def get_internal_user_header_from_mapping(user_header_mapping: object) -> str | None:
        if not user_header_mapping:
            return None
        items: Final = user_header_mapping if isinstance(user_header_mapping, list) else [user_header_mapping]
        for item in items:
            if not isinstance(item, dict):
                continue
            role = item.get("litellm_user_role")
            header_name = item.get("header_name")
            if role is None or not header_name:
                continue
            if str(role).lower() == str(LitellmUserRoles.INTERNAL_USER).lower():
                return header_name
        return None

    @staticmethod
    def add_litellm_data_for_backend_llm_call(
        *,
        headers: Mapping[str, str],
        request_data: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        general_settings: Mapping[str, object] | None = None,
    ) -> LitellmDataForBackendLLMCall:
        """
        - Adds user from headers
        - Adds forwardable headers
        - Adds org id
        """
        data: Final = LitellmDataForBackendLLMCall()

        if general_settings and general_settings.get("forward_client_headers_to_llm_api") is True:
            _headers: Final = LiteLLMProxyRequestSetup.add_headers_to_llm_call(headers, user_api_key_dict)
            if _headers != {}:
                data["headers"] = _headers
        _organization: Final = LiteLLMProxyRequestSetup.get_openai_org_id_from_headers(headers, general_settings)
        if _organization is not None:
            data["organization"] = _organization

        header_timeout: Final = LiteLLMProxyRequestSetup._get_timeout_from_request(headers)
        if header_timeout is not None:
            data["timeout"] = header_timeout

        header_stream_timeout: Final = LiteLLMProxyRequestSetup._get_stream_timeout_from_request(headers)
        if header_stream_timeout is not None:
            data["stream_timeout"] = header_stream_timeout

        # Router._get_timeout resolves the effective per-attempt timeout from any of
        # kwargs["timeout"], kwargs["request_timeout"], or kwargs["stream_timeout"], and a
        # caller can supply any of those via the request body as well as the headers above.
        # A deliberately tiny value can force a 408 on every deployment in a fallback chain,
        # so this marker (never trusted verbatim from the client; stripped above) must cover
        # every source router_rust.surface.health.RustHealthCallbacks.blocked_failure_exempt needs to
        # distinguish from a real deployment health signal.
        if (
            header_timeout is not None
            or header_stream_timeout is not None
            or request_data.get("timeout") is not None
            or request_data.get("request_timeout") is not None
            or request_data.get("stream_timeout") is not None
        ):
            data["client_side_timeout"] = True
        # This marker records that the caller chose the value. Cooldown exemption also requires the router's TTFT expiry.
        from litellm.router_rust.invoke.shaping import is_requested_stream_ttft_timeout

        if is_requested_stream_ttft_timeout(request_data.get("stream_ttft_timeout")):
            data["client_side_stream_ttft_timeout"] = True

        num_retries: Final = LiteLLMProxyRequestSetup._get_num_retries_from_request(headers)
        if num_retries is not None:
            data["num_retries"] = num_retries

        keepalive_seconds: Final = LiteLLMProxyRequestSetup._get_keepalive_seconds_from_request(headers)
        if keepalive_seconds is not None:
            data["keepalive_seconds"] = keepalive_seconds

        return data

    @staticmethod
    def add_litellm_metadata_from_request_headers(
        headers: dict,
        data: dict,
        _metadata_variable_name: str,
    ) -> dict:
        """
        Add litellm metadata from request headers

        Relevant issue: https://github.com/BerriAI/litellm/issues/14008
        """
        from litellm.proxy._types import LitellmMetadataFromRequestHeaders

        request_body: Final = cast(Mapping[str, object], data)  # cast-ok: request body is a str-keyed JSON object
        _drop_client_session_metadata(request_body)
        spend_logs_metadata: Final = _caller_spend_logs_metadata(headers)
        metadata_from_headers: Final = (
            LitellmMetadataFromRequestHeaders(spend_logs_metadata=spend_logs_metadata)
            if spend_logs_metadata is not None
            else LitellmMetadataFromRequestHeaders()
        )

        #########################################################################################
        # Finally update the requests metadata with the `metadata_from_headers`
        #########################################################################################

        normalized_headers: Final = MappingProxyType(
            {k.lower(): v for k, v in headers.items() if isinstance(k, str) and isinstance(v, str)}
        )
        agent_id_from_header: Final = headers.get("x-litellm-agent-id")
        # Explicit litellm headers take precedence; fall back to any x-*-session-id header.
        chain_id: Final = get_chain_id_from_headers(dict(headers))
        child_tier_metadata: Final = _child_tier_session_metadata(
            normalized_headers, request_body, _metadata_variable_name
        )

        if agent_id_from_header:
            metadata_from_headers["agent_id"] = agent_id_from_header
            verbose_proxy_logger.debug("Extracted agent_id from header: %s", agent_id_from_header)

        caller_session_beside_trace: Final = (
            _caller_session_beside_trace_header(normalized_headers, request_body, _metadata_variable_name)
            if chain_id is not None and chain_id == normalized_headers.get("x-litellm-trace-id")
            else None
        )
        if chain_id:
            metadata_from_headers["trace_id"] = chain_id
            metadata_from_headers["session_id"] = chain_id
            data["litellm_session_id"] = chain_id
            data["litellm_trace_id"] = chain_id
            verbose_proxy_logger.debug("Extracted chain_id from header (trace-id/session-id): %s", chain_id)
        else:
            body_metadata: Final = data.get("metadata")
            session_id: Final = _get_anthropic_session_id_from_metadata(body_metadata)
            if session_id:
                metadata_from_headers["session_id"] = session_id
                data["litellm_session_id"] = session_id
                if isinstance(body_metadata, dict) and isinstance(body_metadata.get("user_id"), dict):
                    body_metadata["user_id"] = session_id
                verbose_proxy_logger.debug("Extracted session_id from Anthropic metadata.user_id")

        if "litellm_session_id" not in data:
            bedrock_session_id: Final = _get_bedrock_session_id_from_request_metadata(normalized_headers, request_body)
            metadata_session_id: Final = _caller_trace_field(request_body, _metadata_variable_name, "session_id")
            if bedrock_session_id and metadata_session_id in (None, bedrock_session_id):
                metadata_from_headers["session_id"] = bedrock_session_id
                data["litellm_session_id"] = bedrock_session_id  # rebind-ok: data is an out-param
                verbose_proxy_logger.debug("Extracted session_id from Bedrock request metadata")

        # Last-resort fallback: the W3C standards for trace/session propagation
        # (https://www.w3.org/TR/trace-context/, https://www.w3.org/TR/baggage/).
        # Lower priority than everything above - only fires when neither the
        # explicit litellm headers, the Anthropic-metadata path, nor the
        # caller's own request metadata set the field to a DIFFERENT usable id
        # - but lets a caller's existing traceparent/baggage headers (from
        # real OTel instrumentation) correlate with litellm's own logs instead
        # of generating an unrelated trace_id.
        if "litellm_trace_id" not in data:
            traceparent: Final = normalized_headers.get("traceparent")
            if isinstance(traceparent, str):
                trace_id_from_traceparent: Final = _caller_trace_id_in_tracestate(
                    normalized_headers
                ) or _trace_id_from_traceparent(traceparent)
                # The caller's metadata wins over the header fallback unless
                # both carry the same id: stamping the root field then claims
                # nothing the caller did not already ask for, and keeps the
                # W3C-correlated root trace id instead of a generated uuid4.
                caller_trace_id: Final = _caller_trace_field(
                    cast(Mapping[str, object], data),  # cast-ok: request body is a str-keyed JSON object
                    _metadata_variable_name,
                    "trace_id",
                )
                if trace_id_from_traceparent and (
                    caller_trace_id is None or caller_trace_id == trace_id_from_traceparent
                ):
                    metadata_from_headers["trace_id"] = trace_id_from_traceparent
                    data["litellm_trace_id"] = trace_id_from_traceparent  # rebind-ok: data is an out-param
                    verbose_proxy_logger.debug(
                        "Extracted trace_id from W3C traceparent header: %s", trace_id_from_traceparent
                    )
        if "litellm_session_id" not in data:
            baggage: Final = normalized_headers.get("baggage")
            if isinstance(baggage, str):
                session_id_from_baggage: Final = _session_id_from_baggage(baggage)
                caller_session_id: Final = _caller_trace_field(request_body, _metadata_variable_name, "session_id")
                if session_id_from_baggage and (
                    caller_session_id is None or caller_session_id == session_id_from_baggage
                ):
                    metadata_from_headers["session_id"] = session_id_from_baggage
                    data["litellm_session_id"] = session_id_from_baggage  # rebind-ok: data is an out-param
                    verbose_proxy_logger.debug("Extracted session_id from W3C baggage header")

        if isinstance(data[_metadata_variable_name], dict):
            data[_metadata_variable_name].update(
                {
                    **metadata_from_headers,
                    **child_tier_metadata,
                    **(
                        {CALLER_SESSION_ID_METADATA_KEY: caller_session_beside_trace}
                        if caller_session_beside_trace
                        else {}
                    ),
                }
            )
        return data

    @staticmethod
    def get_own_api_key(user_api_key_dict: UserAPIKeyAuth) -> str | None:
        if user_api_key_dict.is_session_token and user_api_key_dict.key_alias:
            return user_api_key_dict.key_alias
        return user_api_key_dict.api_key

    @staticmethod
    def get_logged_api_key(user_api_key_dict: UserAPIKeyAuth) -> str | None:
        own_api_key: Final = LiteLLMProxyRequestSetup.get_own_api_key(user_api_key_dict)
        if own_api_key is None and _signed_in_without_a_key(user_api_key_dict):
            return jwt_session_key(user_api_key_dict.user_id)
        return own_api_key

    @staticmethod
    def get_sanitized_user_information_from_key(
        user_api_key_dict: UserAPIKeyAuth,
    ) -> StandardLoggingUserAPIKeyMetadata:
        stripped_metadata: Final = strip_callback_config(user_api_key_dict.metadata)
        auth_metadata: Final = cast("dict[str, str] | None", stripped_metadata)  # cast-ok: metadata is free-form JSON
        customer: Final = user_api_key_dict.customer_hierarchy
        user_api_key_logged_metadata: Final = StandardLoggingUserAPIKeyMetadata(
            user_api_key_hash=LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict),
            user_api_key_alias=user_api_key_dict.key_alias,
            user_api_key_spend=user_api_key_dict.spend,
            user_api_key_max_budget=user_api_key_dict.max_budget,
            user_api_key_user_spend=user_api_key_dict.user_spend,
            user_api_key_user_max_budget=user_api_key_dict.user_max_budget,
            user_api_key_team_spend=user_api_key_dict.team_spend,
            user_api_key_team_max_budget=user_api_key_dict.team_max_budget,
            user_api_key_team_id=user_api_key_dict.team_id or user_api_key_dict.mcp_passthrough_team_id,
            user_api_key_project_id=user_api_key_dict.project_id,
            user_api_key_project_alias=user_api_key_dict.project_alias,
            user_api_key_user_id=user_api_key_dict.user_id,
            user_api_key_org_id=user_api_key_dict.org_id,
            user_api_key_org_alias=user_api_key_dict.organization_alias,
            user_api_key_team_alias=user_api_key_dict.team_alias,
            user_api_key_end_user_id=user_api_key_dict.end_user_id,
            user_api_key_customer_member_id=(customer.customer_member_id if customer else None),
            user_api_key_customer_team_id=(customer.customer_team_id if customer else None),
            user_api_key_customer_org_id=customer.customer_org_id if customer else None,
            user_api_key_customer_org_alias=(customer.customer_org_alias if customer else None),
            user_api_key_customer_team_alias=(customer.customer_team_alias if customer else None),
            user_api_key_customer_member_alias=(customer.customer_member_alias if customer else None),
            user_api_key_customer_budget_scopes=customer_budget_scopes_metadata(customer),
            user_api_key_customer_hierarchy=(customer.model_dump(mode="json") if customer else None),
            **(
                {
                    "user_api_key_app_id": customer.app_id,
                    **(
                        {"user_api_key_app_group_id": customer.app_group_id}
                        if customer.app_group_id is not None
                        else {}
                    ),
                    "user_api_key_app_alias": customer.app_alias,
                }
                if customer is not None and customer.app_id is not None and customer.app_alias is not None
                else {}
            ),
            user_api_key_user_email=user_api_key_dict.user_email,
            user_api_key_request_route=user_api_key_dict.request_route,
            user_api_key_budget_reset_at=(
                user_api_key_dict.budget_reset_at.isoformat() if user_api_key_dict.budget_reset_at else None
            ),
            user_api_key_auth_metadata=auth_metadata,
        )
        return user_api_key_logged_metadata

    @staticmethod
    def get_inherited_tags(user_api_key_dict: UserAPIKeyAuth) -> tuple[str, ...]:
        """Every tag key, team and project policy contributes, in that order, without repeats"""
        key_tags: Final = (user_api_key_dict.metadata or MappingProxyType({})).get("tags") or ()  # pyright: ignore[reportUnknownMemberType]  # key metadata is an untyped dict
        team_tags: Final = (user_api_key_dict.team_metadata or {}).get("tags") or ()
        project_tags: Final = (user_api_key_dict.project_metadata or {}).get("tags") or ()
        inherited: Final = _OBJECT_LIST_ADAPTER.validate_python(
            [*dict.fromkeys((*key_tags, *team_tags, *project_tags))]
        )
        return tuple(tag for tag in inherited if isinstance(tag, str) and not is_system_tag(tag))

    @staticmethod
    def caller_metadata(value: object) -> dict[str, object]:
        if not isinstance(value, dict):
            return {}
        return {
            key: field
            for key, field in _REQUEST_FIELDS.validate_python(value).items()
            if not _is_proxy_owned_metadata_key(key)
        }

    @staticmethod
    def merged_request_tags(
        request: Request,
        metadata_buckets: tuple[Mapping[str, object], ...],
        body_tags: object,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> tuple[str, ...]:
        header: Final = request.headers.get("x-litellm-tags") or ""
        body_string_tags: Final = _metadata_string_tags(({"tags": body_tags},))
        caller_tags: Final = (
            body_string_tags
            if isinstance(body_tags, list)
            else tuple(tag.strip() for tag in header.split(",") if tag.strip())
        )
        return tuple(
            dict.fromkeys(
                (
                    *_metadata_string_tags(metadata_buckets),
                    *LiteLLMProxyRequestSetup.get_inherited_tags(user_api_key_dict),
                    *caller_tags,
                )
            )
        )

    @staticmethod
    def proxy_stamped_agent_fields(user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, object]:
        managed_context: Final = user_api_key_dict.managed_agent_context
        return MappingProxyType(
            {
                "actor_agent_id": user_api_key_dict.agent_id,
                "target_agent_id": user_api_key_dict.invoked_agent_id,
                "billing_agent_id": user_api_key_dict.agent_id or user_api_key_dict.invoked_agent_id,
                "agent_execution_mode": managed_context.mode if managed_context else None,
                "verified_human_user_id": managed_context.user_id if managed_context else None,
                **(
                    {"agent_actor_chain": ",".join(managed_context.actor_chain)}
                    if managed_context and managed_context.actor_chain
                    else {}
                ),
            }
        )

    @staticmethod
    def get_exact_cache_partition(user_api_key_dict: UserAPIKeyAuth, scope: ExactCacheScope) -> str:
        """The caller's exact-cache partition, or ``EXACT_CACHE_NO_PARTITION`` for a caller with no key or user."""
        team: Final = user_api_key_dict.team_id or user_api_key_dict.mcp_passthrough_team_id
        if scope == ExactCacheScope.TEAM and team and team != UI_SESSION_TOKEN_TEAM_ID:
            return _exact_cache_partition_digest((scope.value, team))
        api_key: Final = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict)
        if not (api_key or user_api_key_dict.user_id or user_api_key_dict.user_email):
            return EXACT_CACHE_NO_PARTITION
        return _exact_cache_partition_digest(
            (
                ExactCacheScope.KEY.value,
                user_api_key_dict.org_id,
                team,
                api_key,
                user_api_key_dict.user_id,
                user_api_key_dict.user_email,
            )
        )

    @staticmethod
    def get_configured_exact_cache_partition(user_api_key_dict: UserAPIKeyAuth, proxy_config: object) -> str:
        """The partition for ``user_api_key_dict`` under the proxy's ``exact_cache_scope``; read it before header mappings."""
        configured: Final[object] = getattr(proxy_config, "exact_cache_scope", None)
        return LiteLLMProxyRequestSetup.get_exact_cache_partition(
            user_api_key_dict, configured if isinstance(configured, ExactCacheScope) else ExactCacheScope.KEY
        )

    @staticmethod
    def add_user_api_key_auth_to_request_metadata(
        data: dict,
        user_api_key_dict: UserAPIKeyAuth,
        _metadata_variable_name: str,
    ) -> dict:
        """
        Adds the `UserAPIKeyAuth` object to the request metadata.
        """
        user_api_key_logged_metadata: Final = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(
            user_api_key_dict=user_api_key_dict
        )
        protected_keys: Final = (
            "user_api_key_app_id",
            "user_api_key_app_alias",
            "user_api_key_app_group_id",
            "agent_actor_chain",
        )
        if any(key in data[_metadata_variable_name] for key in protected_keys):
            incoming_metadata: Final = TypeAdapter(Mapping[str, object]).validate_python(data[_metadata_variable_name])
            data[_metadata_variable_name] = {  # rebind-ok: sanitize the legacy request metadata before trusted stamping
                key: value for key, value in incoming_metadata.items() if key not in protected_keys
            }
        data[_metadata_variable_name].update(user_api_key_logged_metadata)
        data[_metadata_variable_name]["user_api_key"] = LiteLLMProxyRequestSetup.get_logged_api_key(user_api_key_dict)

        # Key-owned agent_id for spend attribution; keep existing (e.g. from header) if key has none
        _key_agent_id: Final = getattr(user_api_key_dict, "agent_id", None)
        _existing_agent_id: Final = data[_metadata_variable_name].get("agent_id")
        _resolved_agent_id: Final = _key_agent_id or _existing_agent_id
        data[_metadata_variable_name]["agent_id"] = user_api_key_dict.invoked_agent_id or _resolved_agent_id
        data[_metadata_variable_name].update(LiteLLMProxyRequestSetup.proxy_stamped_agent_fields(user_api_key_dict))

        data[_metadata_variable_name]["user_api_end_user_max_budget"] = getattr(
            user_api_key_dict, "end_user_max_budget", None
        )
        if user_api_key_dict.budget_reservation is not None:
            data[_metadata_variable_name]["user_api_key_budget_reservation"] = user_api_key_dict.budget_reservation
        if user_api_key_dict.matched_model_access_groups:
            data[_metadata_variable_name][MODEL_ACCESS_GROUP_METADATA_KEY] = (
                user_api_key_dict.matched_model_access_groups
            )
        # UserAPIKeyAuth object for MCP server access control
        data[_metadata_variable_name]["user_api_key_auth"] = LiteLLMProxyRequestSetup.auth_for_request_metadata(
            user_api_key_dict
        )
        return data

    @staticmethod
    def auth_for_request_metadata(user_api_key_dict: UserAPIKeyAuth) -> UserAPIKeyAuth:
        return user_api_key_dict.model_copy(
            update={
                "metadata": strip_callback_config(user_api_key_dict.metadata),
                "team_metadata": strip_callback_config(user_api_key_dict.team_metadata),
                "project_metadata": strip_callback_config(user_api_key_dict.project_metadata),
                "organization_metadata": strip_callback_config(user_api_key_dict.organization_metadata),
            }
        )

    @staticmethod
    def add_management_endpoint_metadata_to_request_metadata(
        data: dict,
        management_endpoint_metadata: dict,
        _metadata_variable_name: str,
    ) -> dict:
        """
        Adds the `UserAPIKeyAuth` metadata to the request metadata.

        ignore any sensitive fields like logging, api_key, etc.
        """
        if _metadata_variable_name not in data:
            return data
        from litellm.proxy._types import (
            LiteLLM_ManagementEndpoint_MetadataFields,
            LiteLLM_ManagementEndpoint_MetadataFields_Premium,
        )

        # ignore any special fields
        added_metadata: Final = {
            k: v
            for k, v in (strip_callback_config(management_endpoint_metadata) or {}).items()
            if k not in (LiteLLM_ManagementEndpoint_MetadataFields_Premium + LiteLLM_ManagementEndpoint_MetadataFields)
        }
        if data[_metadata_variable_name].get("user_api_key_auth_metadata") is None:
            data[_metadata_variable_name]["user_api_key_auth_metadata"] = {}
        data[_metadata_variable_name]["user_api_key_auth_metadata"].update(added_metadata)
        return data

    @staticmethod
    def _request_cache_kept_for_key(
        request_cache: Mapping[str, object],
        key_cache: Mapping[str, object],
        allowed_cache_controls: Sequence[object] | None,
    ) -> Mapping[str, object]:
        key_opts_out: Final = (
            key_cache.get("no-cache", False) is not False or key_cache.get("use-cache", True) is not True
        )
        request_is_allowed: Final = not allowed_cache_controls or all(
            control in allowed_cache_controls for control in request_cache
        )
        if key_opts_out or request_cache.get("use-cache") is not True or not request_is_allowed:
            return MappingProxyType({})
        return {
            k: v
            for k, v in request_cache.items()
            if k != "namespace" and not (k == "s-max-age" and "s-maxage" in key_cache)
        }

    @staticmethod
    def add_key_level_controls(
        key_metadata: dict | None,
        data: dict,
        _metadata_variable_name: str,
        allowed_cache_controls: Sequence[object] | None = None,
    ):
        if key_metadata is None:
            return data
        if "cache" in key_metadata and not isinstance(key_metadata["cache"], dict):
            data["cache"] = {}  # rebind-ok: data is an out-param
        elif "cache" in key_metadata:
            request_cache: Final = _DECODED_JSON.validate_python(data["cache"]) if "cache" in data else None
            key_cache: Final = _request_fields(_DECODED_JSON.validate_python(key_metadata["cache"]))
            data["cache"] = {  # rebind-ok: data is an out-param
                **LiteLLMProxyRequestSetup._request_cache_kept_for_key(
                    _request_fields(request_cache), key_cache, allowed_cache_controls
                ),
                **{k: v for k, v in key_cache.items() if k in SupportedCacheControls},
            }

        ## KEY-LEVEL SPEND LOGS / TAGS
        if "tags" in key_metadata and key_metadata["tags"] is not None:
            data[_metadata_variable_name]["tags"] = LiteLLMProxyRequestSetup.merge_tags(
                request_tags=data[_metadata_variable_name].get("tags"),
                tags_to_add=key_metadata["tags"],
            )
        if "disable_global_guardrails" in key_metadata and isinstance(key_metadata["disable_global_guardrails"], bool):
            data[_metadata_variable_name]["disable_global_guardrails"] = key_metadata["disable_global_guardrails"]
        if "spend_logs_metadata" in key_metadata and isinstance(key_metadata["spend_logs_metadata"], dict):
            if "spend_logs_metadata" in data[_metadata_variable_name] and isinstance(
                data[_metadata_variable_name]["spend_logs_metadata"], dict
            ):
                for key, value in key_metadata["spend_logs_metadata"].items():
                    if (
                        key not in data[_metadata_variable_name]["spend_logs_metadata"]
                    ):  # don't override k-v pair sent by request (user request)
                        data[_metadata_variable_name]["spend_logs_metadata"][key] = value
            else:
                data[_metadata_variable_name]["spend_logs_metadata"] = dict(key_metadata["spend_logs_metadata"])

        ## KEY-LEVEL DISABLE FALLBACKS
        if "disable_fallbacks" in key_metadata and isinstance(key_metadata["disable_fallbacks"], bool):
            data["disable_fallbacks"] = key_metadata["disable_fallbacks"]

        if isinstance(key_metadata.get("enable_prompt_caching"), bool):
            data["enable_prompt_caching"] = key_metadata["enable_prompt_caching"]  # rebind-ok: data is an out-param

        ## KEY-LEVEL METADATA
        data = LiteLLMProxyRequestSetup.add_management_endpoint_metadata_to_request_metadata(
            data=data,
            management_endpoint_metadata=key_metadata,
            _metadata_variable_name=_metadata_variable_name,
        )
        return data

    @staticmethod
    def add_team_and_project_level_controls(
        user_api_key_dict: UserAPIKeyAuth, metadata: dict[str, object]
    ) -> dict[str, object]:
        team_metadata: Final = user_api_key_dict.team_metadata or MappingProxyType({})
        project_metadata: Final = user_api_key_dict.project_metadata or MappingProxyType({})
        request_tags: Final = metadata.get("tags")
        team_tags: Final = team_metadata.get("tags")
        project_tags: Final = project_metadata.get("tags")
        disable_global_guardrails: Final = team_metadata.get("disable_global_guardrails")
        opted_out_global_guardrails: Final = team_metadata.get("opted_out_global_guardrails")
        spend_logs_metadata: Final = LiteLLMProxyRequestSetup._merge_spend_logs_metadata(
            team_spend_logs_metadata=team_metadata.get("spend_logs_metadata"),
            request_spend_logs_metadata=metadata.get("spend_logs_metadata"),
        )
        tags: Final = LiteLLMProxyRequestSetup.merge_tags(
            request_tags=LiteLLMProxyRequestSetup.merge_tags(
                request_tags=request_tags if isinstance(request_tags, list) else None,
                tags_to_add=team_tags if isinstance(team_tags, list) else None,
            ),
            tags_to_add=project_tags if isinstance(project_tags, list) else None,
        )
        controls: Final = (
            ("tags", tags or None),
            ("spend_logs_metadata", spend_logs_metadata),
            (
                "disable_global_guardrails",
                disable_global_guardrails if isinstance(disable_global_guardrails, bool) else None,
            ),
            (
                "opted_out_global_guardrails",
                opted_out_global_guardrails if isinstance(opted_out_global_guardrails, list) else None,
            ),
        )
        return {**metadata, **{key: value for key, value in controls if value is not None}}

    @staticmethod
    def _merge_spend_logs_metadata(
        team_spend_logs_metadata: object, request_spend_logs_metadata: object
    ) -> dict[str, object] | None:
        """Team values as defaults, the request's own values win on the same key. None when neither is a dict"""
        team_values: Final = team_spend_logs_metadata if isinstance(team_spend_logs_metadata, dict) else None
        request_values: Final = request_spend_logs_metadata if isinstance(request_spend_logs_metadata, dict) else None
        if team_values is None and request_values is None:
            return None
        return {**(team_values or {}), **(request_values or {})}

    @staticmethod
    def merge_tags(request_tags: Sequence[object] | None, tags_to_add: Sequence[object] | None) -> list[object]:
        """
        Helper function to merge two lists of tags, ensuring no duplicates.

        Args:
            request_tags (Optional[list]): List of tags from the original request
            tags_to_add (Optional[list]): List of tags to add

        Returns:
            list: Combined list of unique tags
        """
        final_tags: Final[list[object]] = []

        if request_tags and isinstance(request_tags, list):
            final_tags.extend(request_tags)

        if tags_to_add and isinstance(tags_to_add, list):
            for tag in tags_to_add:
                if tag not in final_tags:
                    final_tags.append(tag)

        return final_tags

    _merge_tags = merge_tags

    @staticmethod
    def team_callbacks_from_config(
        team_id: str,
        proxy_config: ProxyConfig,
    ) -> TeamCallbackMetadata | IgnoredTeamCallbackSettings | None:
        team_config: Final = as_str_mapping(proxy_config.load_team_config(team_id=team_id))
        if not team_config:
            return None
        raw_vars: Final = team_config.get("callback_vars", team_config)
        variables: Final = as_str_mapping({} if raw_vars is None else raw_vars)
        if variables is None:
            return _usable_config_team_callbacks(team_id, team_config, raw_vars)
        resolved_vars: Final = {
            key: _resolved_config_callback_var(value)
            for key, value in variables.items()
            if key not in _CONFIG_TEAM_SETTING_NAMES
        }
        return _usable_config_team_callbacks(team_id, team_config, resolved_vars)

    @staticmethod
    def add_request_tag_to_metadata(
        llm_router: Router | None,
        headers: Mapping[str, str],
        data: dict[str, object],
    ) -> list[str] | None:
        tags = None
        _strip_system_tags(data)

        # Check request headers for tags
        if "x-litellm-tags" in headers:
            if isinstance(headers["x-litellm-tags"], str):
                _tags: Final = headers["x-litellm-tags"].split(",")
                tags = [tag.strip() for tag in _tags if not is_system_tag(tag.strip())]
            elif isinstance(headers["x-litellm-tags"], list):
                tags = headers["x-litellm-tags"]
        # Check request body for tags
        if "tags" in data and isinstance(data["tags"], list):
            tags = data["tags"]

        return tags

    @staticmethod
    def pre_seed_litellm_metadata_for_route(
        request_data: MutableMapping[str, object],  # mutable-ok: seed shared request metadata before admission
        route: str,
    ) -> None:
        """Pre-seed ``litellm_metadata`` for routes that track tags there.

        Routes in ``LITELLM_METADATA_ROUTES`` (e.g. Bedrock, ``/v1/messages``,
        responses, batches, files) store request-scoped tag metadata in
        ``litellm_metadata`` rather than the provider-facing ``metadata``
        field. ``get_metadata_variable_name_from_kwargs`` picks the target
        based on whether ``litellm_metadata`` is present, so it must be
        seeded BEFORE any tag merge runs; otherwise header tags from
        ``apply_client_tag_policy_pre_auth`` land in ``metadata`` while
        key tags from ``apply_key_tags_pre_auth`` and the read in
        ``_tag_max_budget_check`` resolve to ``litellm_metadata``, leaving
        header tags invisible to per-tag budget enforcement.
        """
        if any(metadata_route in route for metadata_route in LITELLM_METADATA_ROUTES) or is_cursor_responses_request(
            route, request_data
        ):
            request_data.setdefault("litellm_metadata", {})

    @staticmethod
    def pre_auth_tag_merge_targets(
        request: Request | None,
        request_data: dict[str, object],  # mutable-ok: auth's request body, which the tag merges write into
    ) -> tuple[dict[str, object], ...]:  # mutable-ok: every body the base tag merges write into
        client_body: Final[object] = getattr(getattr(request, "state", None), "litellm_baggage_client_body", None)
        if not isinstance(client_body, _BaggageClientBody) or client_body.body is request_data:
            return (request_data,)
        return (request_data, client_body.body)

    @staticmethod
    async def apply_baggage_tag_mappings_pre_auth(
        request: Request,
        request_data: MutableMapping[str, object],  # mutable-ok: enrich the shared request before budget admission
        general_settings: Mapping[str, object],
        prisma_client: "PrismaClient | None",
        user_api_key_cache: "UserApiKeyCache",
    ) -> None:
        """Resolve configured baggage tags before the existing tag-budget gate."""
        from litellm.proxy.common_utils.request_tag_mappings import (
            REQUEST_TAG_MAPPINGS_ADAPTER,
            mapping_rejection,
            resolve_baggage_tag_mappings,
        )

        raw_rules: Final = general_settings.get("request_tag_mappings")
        if not isinstance(raw_rules, list) or not raw_rules:
            return
        rules: Final = REQUEST_TAG_MAPPINGS_ADAPTER.validate_python(raw_rules)
        header: Final = ",".join(request.headers.getlist("baggage"))
        try:
            mapped: Final = tuple(
                (tag, needs_budget)
                for tag, needs_budget in resolve_baggage_tag_mappings(header, rules)
                if not is_system_tag(tag)
            )
        except ProxyException:
            _detach_auth_metadata_from_client_body(request, request_data)
            raise
        if not mapped:
            return
        _detach_auth_metadata_from_client_body(request, request_data)
        client_metadata: Final[object] = request_data.get("metadata")
        budgeted_tags: Final = tuple(tag for tag, require_budget in mapped if require_budget)
        unbudgeted_tag: Final = (
            await _unbudgeted_mapped_tag(budgeted_tags, prisma_client, user_api_key_cache) if budgeted_tags else None
        )
        if isinstance(unbudgeted_tag, ProxyException) and not _serves_through_db_outage():
            raise unbudgeted_tag
        if isinstance(unbudgeted_tag, str):
            raise mapping_rejection(f"Mapped tag {unbudgeted_tag} requires an existing tag budget")
        client_has_tags: Final = (isinstance(client_metadata, dict) and "tags" in client_metadata) or (
            get_metadata_variable_name_from_kwargs(request_data) == "metadata"
            and any(member.strip() for member in request.headers.get("x-litellm-tags", "").split(","))
        )
        mapped_tags: Final = tuple(tag for tag, _ in mapped)
        request.state.litellm_baggage_client_metadata_tags = client_has_tags  # rebind-ok: request input flag
        request.state.litellm_baggage_mapped_tags = mapped_tags  # rebind-ok: per-request immutable mapped tags
        LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, request_data)

    @staticmethod
    def apply_authenticated_baggage_tags(
        request: Request,
        request_data: MutableMapping[str, object],  # mutable-ok: restore authenticated tags in downstream metadata
        metadata_key: str | None = None,
    ) -> None:
        request_state: Final[object] = getattr(request, "state", None)
        raw_tags: Final[object] = getattr(request_state, "litellm_baggage_mapped_tags", None)
        if not isinstance(raw_tags, tuple) or not raw_tags:
            return
        tags: Final = _STRING_TAGS_ADAPTER.validate_python(raw_tags)
        slot: Final = metadata_key if metadata_key is not None else get_metadata_variable_name_from_kwargs(request_data)
        metadata: Final = normalized_metadata_slot(request_data, slot)
        existing: Final = metadata.get("tags")
        if existing and not isinstance(existing, list):
            return
        existing_tags: Final = _CLIENT_TAGS_ADAPTER.validate_python(existing) if isinstance(existing, list) else ()
        prior_stamp: Final = metadata.get(BAGGAGE_MAPPED_TAGS_METADATA_KEY)
        prior_mapped: Final = prior_stamp.tags if isinstance(prior_stamp, BaggageMappedTagsStamp) else ()
        sent_tags: Final = tuple(tag for tag in existing_tags if tag not in prior_mapped)
        metadata["tags"] = [*existing_tags, *(tag for tag in tags if tag not in existing_tags)]
        metadata[BAGGAGE_MAPPED_TAGS_METADATA_KEY] = BaggageMappedTagsStamp(
            tags=tuple(tag for tag in tags if tag not in sent_tags)
        )

    @staticmethod
    def merge_caller_body_tags(
        request_data: MutableMapping[str, object],  # mutable-ok: the request body the tag merges write into
        metadata_variable_name: str | None = None,
    ) -> None:
        slot: Final = (
            metadata_variable_name
            if metadata_variable_name is not None
            else get_metadata_variable_name_from_kwargs(request_data)
        )
        if slot == "metadata" or not _holds_metadata_object(slot, request_data.get(slot)):
            return
        raw_caller_metadata: Final = request_data.get("metadata")
        caller_metadata: Final = (
            _caller_metadata_json("metadata", raw_caller_metadata)
            if isinstance(raw_caller_metadata, str)
            else raw_caller_metadata
        )
        caller_tags: Final = caller_metadata.get("tags") if isinstance(caller_metadata, dict) else None
        if not isinstance(caller_tags, list) or not caller_tags:
            return
        metadata: Final = normalized_metadata_slot(request_data, slot)
        existing_tags: Final = metadata.get("tags")
        metadata["tags"] = LiteLLMProxyRequestSetup.merge_tags(
            request_tags=existing_tags if isinstance(existing_tags, list) else None,
            tags_to_add=caller_tags,
        )

    @staticmethod
    def apply_key_tags_pre_auth(
        request_data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> None:
        """Merge key metadata tags into request_data before _tag_max_budget_check."""
        key_metadata: Final = user_api_key_dict.metadata
        if not key_metadata:
            return

        raw_key_tags: Final = key_metadata.get("tags")
        if not isinstance(raw_key_tags, list):
            return
        key_tags: Final = [tag for tag in _OBJECT_LIST_ADAPTER.validate_python(raw_key_tags) if not is_system_tag(tag)]
        if not key_tags:
            return

        _metadata_variable_name: Final = get_metadata_variable_name_from_kwargs(request_data)
        metadata: Final = normalized_metadata_slot(request_data, _metadata_variable_name)

        existing_tags: Final = metadata.get("tags")
        metadata["tags"] = LiteLLMProxyRequestSetup.merge_tags(
            request_tags=existing_tags if isinstance(existing_tags, list) else None,
            tags_to_add=key_tags,
        )

    @staticmethod
    def apply_client_tag_policy_pre_auth(
        request: Request,
        request_data: dict[str, object],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> None:
        """
        Merge ``x-litellm-tags`` header tags into ``request_data`` BEFORE
        auth budget gates run, so ``_tag_max_budget_check`` (which only
        inspects ``request_data``) sees them. Without this, header-tagged
        requests silently bypass per-tag budget enforcement.

        Why: ``add_litellm_data_to_request`` runs the equivalent merge
        post-auth, after ``_tag_max_budget_check`` has already executed.
        Header-supplied tags merged there are invisible to that check.
        Running the merge here closes that gap; the post-auth merge in
        ``add_litellm_data_to_request`` remains as defense-in-depth.

        How to apply: invoked from the auth chain just before
        ``common_checks``. Mutates ``request_data`` in place; idempotent
        when followed by ``add_litellm_data_to_request``.
        """
        # No allow_client_tags opt-in: caller-supplied tags always flow
        # into metadata.tags (see add_litellm_data_to_request). The pre-auth
        # merge mirrors that so _tag_max_budget_check sees the same tags.
        headers: Final = safe_get_request_headers(request=request)
        raw_header_tags: Final = headers.get("x-litellm-tags")
        if not raw_header_tags:
            return

        header_tags: Final = [t.strip() for t in raw_header_tags.split(",") if t.strip()]
        client_tags: Final = [tag for tag in header_tags if not is_system_tag(tag)]
        if not client_tags:
            return

        # Match the metadata key that get_tags_from_request_body will read
        # from (litellm_metadata vs metadata) so the merged tags are visible
        # to _tag_max_budget_check.
        _metadata_variable_name: Final = get_metadata_variable_name_from_kwargs(request_data)
        metadata: Final = normalized_metadata_slot(request_data, _metadata_variable_name)

        existing_tags: Final = metadata.get("tags")
        metadata["tags"] = LiteLLMProxyRequestSetup.merge_tags(
            request_tags=existing_tags if isinstance(existing_tags, list) else None,
            tags_to_add=client_tags,
        )

    @staticmethod
    async def apply_ai_tool_budget_tags_pre_auth(
        request: Request,
        request_data: dict[str, object],  # mutable-ok: auth's request body, which the tag budget gate reads
        user_api_key_dict: UserAPIKeyAuth,
        prisma_client: "PrismaClient | None",
        user_api_key_cache: "UserApiKeyCache",
    ) -> None:
        from litellm.proxy.auth.auth_checks import get_tag_objects_batch

        candidates: Final = ai_tool_budget_tags(
            request.headers.get("user-agent") if "headers" in request.scope else None,
            user_api_key_dict.team_id,
            user_api_key_dict.user_id,
        )
        if not candidates or prisma_client is None:
            return
        configured: Final = await get_tag_objects_batch(
            tag_names=candidates, prisma_client=prisma_client, user_api_key_cache=user_api_key_cache
        )
        tags: Final = tuple(tag for tag in candidates if tag in configured)
        request.state.litellm_ai_tool_budget_tags = tags  # rebind-ok: add_litellm_data_to_request re-adds these
        if tags:
            if not isinstance(getattr(request.state, "litellm_baggage_client_metadata_tags", None), bool):
                client_metadata: Final = request_data.get("metadata")
                request.state.litellm_baggage_client_metadata_tags = (  # rebind-ok: request input flag
                    isinstance(client_metadata, dict) and "tags" in client_metadata
                )
            LiteLLMProxyRequestSetup.add_ai_tool_budget_tags(
                normalized_metadata_slot(request_data, get_metadata_variable_name_from_kwargs(request_data)), tags
            )

    @staticmethod
    def add_ai_tool_budget_tags(
        metadata: MutableMapping[str, object],  # mutable-ok: the trusted metadata slot the spend path reads
        tags: Sequence[str],
    ) -> None:
        existing_tags: Final = metadata.get("tags")
        metadata["tags"] = LiteLLMProxyRequestSetup.merge_tags(  # rebind-ok: matches the other tag merges
            request_tags=_OBJECT_LIST_ADAPTER.validate_python(existing_tags)
            if isinstance(existing_tags, list)
            else None,
            tags_to_add=list(tags),
        )


_USER_CONFIG_LOG_MASKER: Final = SensitiveDataMasker(
    non_sensitive_overrides=frozenset(
        {"cost", "url", "endpoint", "type", "name", "limit", "cache", "groups", "params", "mode", "bos", "eos"}
    ),
    extra_sensitive_patterns=frozenset({"apikey"}),
    split_camel_case=True,
)
_URL_QUERY_CREDENTIAL_NAMES: Final = frozenset({"sig", "signature", "code"})
_URL_PARAM_SEPARATORS: Final = re.compile(r"([&;])")


def with_masked_user_config(body: Mapping[str, object]) -> Mapping[str, object]:
    return {key: _logged_body_value(key, value) for key, value in body.items()}


def _logged_body_value(key: str, value: object) -> object:
    if key == "user_config":
        return _logged_user_config(value)
    if key.startswith("user_config["):
        return _logged_user_config_form_field(key, value)
    return value


def _logged_user_config_form_field(key: str, value: object) -> object:
    field_name: Final = next(
        (name for name in reversed(key.replace("]", "").split("[")[1:]) if name and not name.isdigit()), ""
    )
    masked: Final = as_str_mapping(_masked_user_config_value({field_name: value}))
    return value if masked is None else masked.get(field_name, value)


def _logged_user_config(user_config: object) -> object:
    if isinstance(user_config, str):
        return _logged_user_config_text(user_config)
    return _masked_user_config_value(user_config)


def _logged_user_config_text(text: str) -> str:
    parsed: Final = safe_json_loads_value(text)
    if as_str_mapping(parsed) is None and as_object_list(parsed) is None:
        return _USER_CONFIG_LOG_MASKER.mask_value(text)
    return json.dumps(_masked_user_config_value(parsed), default=str)


def _masked_user_config_value(user_config: object) -> object:
    return _with_masked_url_credentials(
        mask_credentials_in_payload(user_config, _USER_CONFIG_LOG_MASKER, max_depth=DEFAULT_MAX_RECURSE_DEPTH)
    )


def _with_masked_url_credentials(node: object) -> object:
    if isinstance(node, str):
        return _masked_url_credentials(node) if "://" in node else node
    mapping: Final = as_str_mapping(node)
    if mapping is not None:
        return {key: _with_masked_url_credentials(value) for key, value in mapping.items()}
    items: Final = as_object_list(node)
    return node if items is None else [_with_masked_url_credentials(item) for item in items]


def _masked_url_credentials(url: str) -> str:
    try:
        parts: Final = urlsplit(url)
    except ValueError:
        return _USER_CONFIG_LOG_MASKER.mask_value(url)
    query: Final = _masked_url_params(parts.query)
    fragment: Final = _masked_url_params(parts.fragment)
    netloc: Final = _masked_userinfo(parts.netloc)
    if (query, fragment, netloc) == (parts.query, parts.fragment, parts.netloc):
        return url
    return urlunsplit((parts.scheme, netloc, parts.path, query, fragment))


def _masked_url_params(params: str) -> str:
    return "".join(_masked_url_param(piece) for piece in _URL_PARAM_SEPARATORS.split(params))


def _masked_url_param(param: str) -> str:
    name, separator, value = param.partition("=")
    if not separator:
        return param
    decoded_name: Final = unquote_plus(name)
    name_segments: Final = frozenset(decoded_name.lower().replace("-", "_").split("_"))
    if name_segments & _URL_QUERY_CREDENTIAL_NAMES or _USER_CONFIG_LOG_MASKER.is_sensitive_key(decoded_name):
        return f"{name}={_USER_CONFIG_LOG_MASKER.mask_value(value)}"
    return param


def _masked_userinfo(netloc: str) -> str:
    userinfo, at, host = netloc.rpartition("@")
    if not at:
        return netloc
    user, colon, password = userinfo.partition(":")
    masked_userinfo: Final = (
        f"{user}:{_USER_CONFIG_LOG_MASKER.mask_value(password)}"
        if colon
        else _USER_CONFIG_LOG_MASKER.mask_value(userinfo)
    )
    return f"{masked_userinfo}@{host}"


def refresh_proxy_server_request_body_snapshot(
    data: MutableMapping[str, object],
    *,
    guardrails_applied: bool = False,
) -> None:
    """
    Re-snapshot ``data["proxy_server_request"]["body"]`` from the current state of ``data``.

    ``add_litellm_data_to_request`` takes the initial snapshot before guardrails
    (pre_call_hook) run. A guardrail that masks PII/PCI in place (e.g. Presidio)
    mutates ``data`` afterward, so callers that persist ``proxy_server_request.body``
    for audit/spend-tracking purposes must call this again post-guardrail, or the
    persisted body silently bypasses whatever masking the guardrail applied.

    By the time a caller refreshes post-guardrail, ``litellm.utils.function_setup``
    has already stamped ``data["litellm_logging_obj"]`` with a live (non-serializable)
    ``Logging`` instance, so it must be excluded here the same way ``secret_fields``
    and ``proxy_server_request`` are.
    """
    from litellm.integrations.shadow_eval_logger import GuardrailRequestSnapshot
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj: Final = data.get("litellm_logging_obj")
    if isinstance(logging_obj, Logging):
        logging_obj.shadow_eval_request_snapshot = None
    proxy_server_request: Final = data.get("proxy_server_request")
    if not isinstance(proxy_server_request, dict):
        return
    _body_snapshot_exclude: Final = (
        frozenset(
            {
                "secret_fields",
                "proxy_server_request",
                "litellm_logging_obj",
                VECTOR_STORE_CALLER_METADATA_KWARG,
                GOOGLE_DECISIONS_REQUEST_KWARG,
                STREAM_USAGE_INJECTED_FIELD,
                "_litellm_strip_stream_usage",
                "_headroom_request_context",
                SENT_SESSION_ID_PARAM_KEY,
                FALLBACK_ENTRY_CREDENTIALS_KWARG,
            }
        )
        | _TRANSPORT_ONLY_CREDENTIAL_KEYS
        | _CALLBACK_CREDENTIAL_KEYS
    )
    body: Final = {
        **with_masked_user_config(
            {k: v for k, v in without_server_streaming_classification(data).items() if k not in _body_snapshot_exclude}
        ),
        **({"no-log": True} if is_redacted_no_log_call(data) else {}),
    }
    proxy_server_request["body"] = body
    blank_fields: Final = frozenset(key for key, value in body.items() if is_blank_configurable_credential(key, value))
    if blank_fields:
        proxy_server_request["body_fields"] = tuple(sorted(frozenset(body) - blank_fields))
    else:
        proxy_server_request.pop("body_fields", None)
    if guardrails_applied and isinstance(logging_obj, Logging):
        metadata: Final = data.get(get_metadata_variable_name_from_kwargs(data))
        logging_obj.shadow_eval_request_snapshot = GuardrailRequestSnapshot.capture(
            body, metadata if isinstance(metadata, Mapping) else MappingProxyType({})
        )


def _reject_unopted_credential_document(api_key: str, general_settings: Mapping[str, object] | None) -> None:
    try:
        reject_unopted_credential_document(api_key, general_settings or {})
        reject_credential_document_naming_server_files(api_key)
    except ValueError as e:
        raise ProxyException(
            message=f"Authentication Error, {e}", type=ProxyErrorTypes.auth_error, param=None, code=401
        )


def _forwards_llm_provider_auth_headers(general_settings: Mapping[str, object] | None) -> bool:
    general_settings_view: Final = as_str_mapping(general_settings)
    return bool(
        (general_settings_view.get("forward_llm_provider_auth_headers", False) if general_settings_view else False)
        or attribute_or_none(litellm, "forward_llm_provider_auth_headers")
    )


def _cleaned_request_headers(
    request: HTTPConnection,
    general_settings: Mapping[str, object] | None,
    *,
    allow_client_message_redaction_opt_out: bool,
    iap_authenticated: bool = False,
) -> Mapping[str, str]:
    custom_header: Final = general_settings.get("litellm_key_header_name") if general_settings is not None else None
    headers: Final = clean_headers(
        request.headers,
        litellm_key_header_name=custom_header,
        forward_llm_provider_auth_headers=_forwards_llm_provider_auth_headers(general_settings),
        authenticated_with_header=litellm_auth_header_name(
            request.headers, custom_header if iap_authenticated else None
        ),
        iap_authenticated=iap_authenticated,
    )
    _strip_untrusted_request_header_controls(
        headers,
        allow_client_message_redaction_opt_out=allow_client_message_redaction_opt_out,
    )
    return headers


def _logging_safe_headers_from(headers: Mapping[str, str]) -> Mapping[str, str]:
    from litellm.proxy.mcp_server.utils import upstream_credential_headers

    mcp_credential_headers: Final = upstream_credential_headers(headers)
    return redact_credential_headers(
        MappingProxyType({name: value for name, value in headers.items() if name.lower() not in mcp_credential_headers})
    )


def logging_safe_request_headers(
    request: Request,
    general_settings: Mapping[str, object] | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> Mapping[str, str]:
    """The caller's headers as logging callbacks may see them, with proxy and provider credentials removed or masked."""
    return _logging_safe_headers_from(
        _cleaned_request_headers(
            request,
            general_settings,
            allow_client_message_redaction_opt_out=_key_or_team_allows_client_message_redaction_opt_out(
                user_api_key_dict
            ),
        )
    )


class GuardrailRequestContext(TypedDict):
    url: ReadOnly[str]
    method: ReadOnly[str]
    headers: ReadOnly[Mapping[str, str]]


def _url_with_redacted_query_values(request: HTTPConnection) -> str:
    parts: Final = urlsplit(str(request.url))
    redacted_query: Final = urlencode(
        [(name, REDACTED_HEADER_VALUE) for name, _ in parse_qsl(parts.query, keep_blank_values=True)], safe="*"
    )
    return urlunsplit((parts.scheme, parts.netloc, parts.path, redacted_query, parts.fragment))


def guardrail_request_context(
    request: HTTPConnection,
    general_settings: Mapping[str, object] | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> GuardrailRequestContext:
    from litellm.proxy.auth.user_api_key_auth import is_iap_authenticated

    headers: Final = _cleaned_request_headers(
        request,
        general_settings,
        allow_client_message_redaction_opt_out=_key_or_team_allows_client_message_redaction_opt_out(user_api_key_dict),
        iap_authenticated=is_iap_authenticated(request),
    )
    return {
        "url": _url_with_redacted_query_values(request),
        "method": request.method if isinstance(request, Request) else "GET",
        "headers": _logging_safe_headers_from(headers),
    }


async def _validated_header_end_user_id(header_user: str, user_api_key_dict: UserAPIKeyAuth) -> str | None:
    from litellm.proxy.auth.auth_checks import get_key_end_user_budget_id, resolve_and_validate_end_user_id
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    end_user_id: Final = coerce_user_id_to_str(header_user) if litellm.validate_end_user_id_in_db else header_user
    if end_user_id is None:
        return None
    return await resolve_and_validate_end_user_id(
        raw_end_user_id=end_user_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=user_api_key_dict.parent_otel_span,
        proxy_logging_obj=proxy_logging_obj,
        key_end_user_budget_id=get_key_end_user_budget_id(
            user_api_key_dict.metadata  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # untyped base field
        ),
    )


async def add_litellm_data_to_request(
    data: dict,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth,
    proxy_config: ProxyConfig,
    general_settings: dict[str, object] | None = None,
    version: str | None = None,
    pricing_rates: ReferenceRateLookup = reference_rates,
    *,
    route_type: str | None = None,
):
    """
    Adds LiteLLM-specific data to the request.

    Args:
        data (dict): The data dictionary to be modified.
        request (Request): The incoming request.
        user_api_key_dict (UserAPIKeyAuth): The user API key dictionary.
        general_settings (Optional[Dict[str, Any]], optional): General settings. Defaults to None.
        version (Optional[str], optional): Version. Defaults to None.
        route_type: The dispatch type supplied by the proxy handler.

    Returns:
        dict: The modified data dictionary.

    """

    from litellm.proxy.auth.user_api_key_auth import is_iap_authenticated
    from litellm.proxy.proxy_server import llm_router, premium_user
    from litellm.types.proxy.litellm_pre_call_utils import RedactedDict, SecretFields

    _body: Final = cast("dict[str, object]", data)  # cast-ok: JSON request keys are strings
    apply_best_effort_alias(_body)
    # Strip internal-only keys from user input before the proxy sets its own.
    # These keys are injected by the proxy itself below — user-supplied values
    # must not be trusted.
    _allow_client_mock_response: Final = _key_or_team_allows_client_mock_response(user_api_key_dict)
    _redacts_no_log: Final = redacts_no_log_request(as_str_mapping(_DECODED_JSON.validate_python(data)))
    _allow_client_message_redaction_opt_out = (
        not _redacts_no_log and _key_or_team_allows_client_message_redaction_opt_out(user_api_key_dict)
    )
    drop_client_set_user_api_key_fields(_body)
    for _internal_key in _UNTRUSTED_ROOT_CONTROL_FIELDS:
        if _allow_client_mock_response and _internal_key in _CLIENT_MOCK_CONTROL_FIELDS:
            continue
        data.pop(_internal_key, None)
    _reject_url_valued_destinations(data)
    _raw_metadata_by_field: Final = {
        _metadata_field: _DECODED_JSON.validate_python(data.pop(_metadata_field))
        for _metadata_field in ("metadata", "litellm_metadata")
        if data.get(_metadata_field) is not None
    }
    _normalized_metadata_by_field: Final = {
        _metadata_field: normalized_metadata_object(_metadata_field, _raw_metadata)
        for _metadata_field, _raw_metadata in _raw_metadata_by_field.items()
    }
    data.update(_normalized_metadata_by_field)
    _client_sent_metadata_tags: Final = tuple(
        tag for tag in _metadata_string_tags(_normalized_metadata_by_field.values()) if not is_system_tag(tag)
    )
    # Strip spoofable auth metadata from user-supplied metadata dict
    _user_metadata = data.get("metadata")
    if isinstance(_user_metadata, dict):
        for _mk in list(_user_metadata.keys()):
            if _mk.startswith("user_api_key_"):
                del _user_metadata[_mk]

    general_settings_view: Final = as_str_mapping(general_settings)
    iap_authenticated: Final = is_iap_authenticated(request)
    if iap_authenticated:
        await _reject_iap_proxy_credentials_in_body(request, data, general_settings_view or {})
    _raw_headers: Final = RedactedDict(safe_get_request_headers(request))
    forward_llm_auth: Final = _forwards_llm_provider_auth_headers(general_settings)
    _headers: Final = await filter_iap_provider_headers(
        request,
        _cleaned_request_headers(
            request,
            general_settings,
            allow_client_message_redaction_opt_out=_allow_client_message_redaction_opt_out,
            iap_authenticated=iap_authenticated,
        ),
        general_settings_view or {},
    )
    _logging_safe_headers: Final = _logging_safe_headers_from(_headers)
    verbose_proxy_logger.debug("Request Headers: %s", _logging_safe_headers)
    verbose_proxy_logger.debug("Raw Headers: %s", _raw_headers)

    if forward_llm_auth and "x-api-key" in _headers:
        _reject_unopted_credential_document(_headers["x-api-key"], general_settings)
        data["api_key"] = _headers["x-api-key"]
        verbose_proxy_logger.debug(
            "Setting client-provided x-api-key as api_key parameter (will override deployment key)"
        )

    ##########################################################
    # Init - Proxy Server Request
    # we do this as soon as entering so we track the original request
    ##########################################################
    # Track arrival time for queue time metric. Prefer the timestamp stamped at
    # the top of user_api_key_auth (request.state.litellm_received_at): by the
    # time this function runs, auth has already completed, so time.time() here
    # would silently exclude the entire auth phase from the queue-time window.
    # Falls back to time.time() for callers that never went through
    # user_api_key_auth. The body snapshot is filled in after the
    # admin-injection strip below so the audit / spend-tracking consumers of
    # proxy_server_request["body"] see the cleaned metadata rather than
    # attacker-forged user_api_key_* fields.
    _litellm_received_at: Final[datetime | None] = getattr(request.state, "litellm_received_at", None)
    arrival_time: Final = _litellm_received_at.timestamp() if _litellm_received_at is not None else time.time()
    sent_fields: Final = _REQUEST_FIELDS.validate_python(data)
    data["proxy_server_request"] = {
        "url": str(request.url),
        "method": request.method,
        "headers": _logging_safe_headers,
        "body": None,  # filled in post-strip; see below
        "credential_fields": tuple(
            sorted(
                name
                for name in _TRANSPORT_ONLY_CREDENTIAL_KEYS
                if name in sent_fields and not is_blank_configurable_credential(name, sent_fields[name])
            )
        ),
        "arrival_time": arrival_time,  # Track when request arrived at proxy
    }

    safe_add_api_version_from_query_params(data, request)
    _metadata_variable_name: Final = get_metadata_variable_name(request, _REQUEST_FIELDS.validate_python(data))
    if data.get(_metadata_variable_name, None) is None:
        data[_metadata_variable_name] = {}

    _headers_before_forwarding: Final = _REQUEST_FIELDS.validate_python(data).get("headers")
    data.update(
        LiteLLMProxyRequestSetup.add_litellm_data_for_backend_llm_call(
            headers=_headers,
            request_data=data,
            user_api_key_dict=user_api_key_dict,
            general_settings=general_settings,
        )
    )
    _headers_after_global_forwarding: Final = _REQUEST_FIELDS.validate_python(data).get("headers")

    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=_headers,
        data=data,
        _metadata_variable_name=_metadata_variable_name,
    )
    add_otel_trace_id_to_request(
        data=data,
        _metadata_variable_name=_metadata_variable_name,
        parent_otel_span=user_api_key_dict.parent_otel_span
        if user_api_key_dict.parent_otel_span is not None
        else getattr(request.state, "parent_otel_span", None),
    )
    apply_missing_session_id_policy(
        data=data,
        _metadata_variable_name=_metadata_variable_name,
        general_settings=general_settings,
        request=request,
    )

    # Expose request headers under the metadata field for guardrails (fixes #17477)
    if _metadata_variable_name in data and isinstance(data[_metadata_variable_name], dict):
        data[_metadata_variable_name]["headers"] = _logging_safe_headers

    # check for forwardable headers
    data = LiteLLMProxyRequestSetup.add_headers_to_llm_call_by_model_group(
        data=data, headers=_headers, user_api_key_dict=user_api_key_dict
    )
    _forwarded_headers: Final = _REQUEST_FIELDS.validate_python(data).get("headers")
    _forwarded_headers_stamp: Final = forwarded_client_headers_stamp(
        _forwarded_headers,
        forwarded_globally=_headers_after_global_forwarding is not _headers_before_forwarding,
        forwarded_for_model_group=_forwarded_headers is not _headers_after_global_forwarding,
    )
    if _forwarded_headers_stamp is not None:
        data["proxy_server_request"]["forwarded_client_headers"] = (  # rebind-ok: data is an out-param
            _forwarded_headers_stamp
        )

    # Header mappings can overwrite user_id below; the key/JWT identity is the only
    # one allowed to load per-user provider credentials or choose the cache partition.
    authenticated_user_id: Final = user_api_key_dict.user_id
    exact_cache_partition: Final = (
        None
        if litellm.cache is None
        else LiteLLMProxyRequestSetup.get_configured_exact_cache_partition(user_api_key_dict, proxy_config)
    )
    user_api_key_dict = LiteLLMProxyRequestSetup.add_internal_user_from_user_mapping(
        general_settings, user_api_key_dict, _headers
    )

    # Parse user info from headers (fallback to general_settings.user_header_name)
    user: Final = LiteLLMProxyRequestSetup.get_user_from_headers(_headers, general_settings)
    if user is not None:
        if user_api_key_dict.end_user_id is None:
            user_api_key_dict.end_user_id = await _validated_header_end_user_id(user, user_api_key_dict)
        if "user" not in data:
            data["user"] = user

    stampable_hash: Final = (
        _stampable_key_hash(user_api_key_dict) if litellm.overwrite_user_with_key_hash is True else None
    )
    if stampable_hash is not None:
        data["user"] = stampable_hash  # rebind-ok: data is an out-param

    data["secret_fields"] = SecretFields(raw_headers=_raw_headers)

    ## Dynamic api version (Azure OpenAI endpoints) ##
    try:
        query_params: Final = request.query_params
        # Convert query parameters to a dictionary (optional)
        query_dict = dict(query_params)
    except KeyError:
        query_dict = {}

    ## check for api version in query params
    dynamic_api_version: Final[str | None] = query_dict.get("api-version")

    if dynamic_api_version is not None:  # only pass, if set
        data["api_version"] = dynamic_api_version

    _warn_on_unusable_profile_pins(user_api_key_dict)
    caller_body_profile: Final = _caller_anthropic_user_profile_id(_REQUEST_FIELDS.validate_python(data))
    if anthropic_user_profile_id(user_api_key_dict, {}) is not None:
        for field in ("extra_headers", "headers"):
            if field in data:
                data[field] = {  # rebind-ok: data is an out-param
                    name: value
                    for name, value in _request_fields(data[field]).items()  # pyright: ignore[reportUnknownArgumentType]  # legacy request data is a bare dict
                    if name.lower() != ANTHROPIC_USER_PROFILE_ID_HEADER
                }
        caller_body: Final = _without_caller_profile_body_fields(_REQUEST_FIELDS.validate_python(data))
        data.pop("user_profile_id", None)
        if "additionalModelRequestFields" in data:
            data["additionalModelRequestFields"] = (  # rebind-ok: data is an out-param
                caller_body["additionalModelRequestFields"]
            )
        if "extra_body" in data:
            data["extra_body"] = dict(  # rebind-ok: data is an out-param
                _without_caller_profile_body_fields(_request_fields(caller_body.get("extra_body")))
            )

    ## Forward any LLM API Provider specific headers in extra_headers
    used_client_oauth_token: Final = add_provider_specific_headers_to_request(
        data=data,
        headers=_headers,
        user_profile_id=pinned_anthropic_user_profile_id(user_api_key_dict),
        caller_user_profile_id=caller_body_profile,
        forwards_client_user_profile_id=forwards_client_anthropic_user_profile_id(general_settings),
    )
    caller_fields: Final = caller_credential_fields(_REQUEST_FIELDS.validate_python(data))
    data["proxy_server_request"]["caller_credential_fields"] = caller_fields  # rebind-ok: data is an out-param
    data["proxy_server_request"]["caller_aws_fields"] = caller_aws_field_paths(  # rebind-ok: data is an out-param
        _REQUEST_FIELDS.validate_python(data)
    )

    ## Cache Controls
    cache_control_header: Final[str | None] = _headers.get("cache-control")
    if cache_control_header:
        cache_dict: Final = parse_cache_control(cache_control_header)
        header_cache_controls: Final = _header_cache_controls(cache_dict, user_api_key_dict.allowed_cache_controls)
        if header_cache_controls:
            request_cache: Final = data.get("cache")
            data["cache"] = {  # rebind-ok: data is an out-param
                **header_cache_controls,
                **(request_cache if isinstance(request_cache, dict) else {}),
            }

    # requester_metadata is snapshotted AFTER the strip below so
    # downstream consumers (e.g. PANW guardrail reading user_ip /
    # profile_id) don't see attacker-injected admin slots preserved in
    # the deepcopy.

    # Strip internal pipeline state and admin-injection slots from user input.
    # Runs AFTER the string-to-dict parse above so JSON-string metadata (sent
    # via multipart/form-data or extra_body) cannot smuggle admin fields past
    # the isinstance(dict) guard.
    #
    # The proxy populates a family of ``user_api_key_*`` fields below
    # (user_api_key_metadata, user_api_key_user_id, user_api_key_alias,
    # user_api_key_spend, user_api_key_team_metadata, …) into
    # data[_metadata_variable_name]. Because the proxy only writes to ONE of
    # the two metadata dicts, a caller pre-populating any of these keys on
    # the OTHER metadata dict would have their forged values surface in
    # guardrails, spend tracking, audit logs, and identity resolution. Strip
    # by prefix so new ``user_api_key_*`` fields added in the future are
    # covered without per-key maintenance.
    for _meta_key in ("metadata", "litellm_metadata"):
        _user_meta = data.get(_meta_key)
        if isinstance(_user_meta, dict):
            _strip_untrusted_request_header_controls(
                _user_meta.get("headers"),
                allow_client_message_redaction_opt_out=(_allow_client_message_redaction_opt_out),
            )
            for _k in [k for k in _user_meta if isinstance(k, str) and _is_proxy_owned_metadata_key(k)]:
                _user_meta.pop(_k, None)

    data[_metadata_variable_name]["used_client_oauth_token"] = used_client_oauth_token

    # Strip pricing overrides AFTER the litellm_metadata string-to-dict parse
    # above, for the same reason as the user_api_key_* strip — JSON-string
    # metadata (sent via multipart/form-data or extra_body) wouldn't be a
    # dict yet at the earlier strip point and the isinstance(dict) guard
    # would silently skip the field.
    if not _key_or_team_allows_client_pricing_override(user_api_key_dict):
        _strip_client_pricing_overrides(data)
    if PRICING_CURRENCY_FIELD in data:
        usd_prices: Final = await _usd_request_prices(
            _REQUEST_FIELDS.validate_python(data),
            get_request_route_template(request) or get_request_route(request),
            pricing_rates,
        )
        del data[PRICING_CURRENCY_FIELD]  # rebind-ok: data is an out-param
        for field, price in usd_prices.items():
            data[field] = price  # rebind-ok: data is an out-param
    strip_client_guardrail_information(data)
    _strip_router_reserved_metadata(data)
    sanitized_user_config: Final = _user_config_without_proxy_owned_metadata(
        _DECODED_JSON.validate_python(data["user_config"]) if "user_config" in data else None
    )
    if sanitized_user_config is not None:
        data["user_config"] = sanitized_user_config  # rebind-ok: data is an out-param

    # Same reason as the strips above: runs after the metadata string-to-dict parse
    # so JSON-string metadata cannot smuggle callback credentials past the dict guard.
    _strip_client_callback_credentials(data)

    if not _allow_client_message_redaction_opt_out and litellm.turn_off_message_logging is True:
        _strip_client_message_redaction_opt_out(data)

    # Fill in the proxy_server_request body snapshot now that metadata has
    # been parsed. Consumers (standard_logging_payload, lago,
    # spend_tracking_utils, streaming_iterator) read `body` to audit the
    # request; taking the snapshot here ensures they see cleaned metadata.
    #
    # Exclude:
    #   - secret_fields: contains raw_headers with Authorization tokens; must
    #     never be persisted in spend logs or any other audit trail.
    #   - proxy_server_request: already a key on `data` at this point (set
    #     earlier in this function); including it would make the snapshot
    #     self-reference — body.proxy_server_request.body would be the same
    #     dict as body, producing an infinite traversal loop for any consumer
    #     that walks the structure.
    refresh_proxy_server_request_body_snapshot(data)

    # Snapshot the requester-supplied metadata for downstream consumers.
    # Taking the deepcopy after the user_api_key_* / _pipeline_managed_guardrails
    # strip above prevents those proxy-internal slots — if a caller forged
    # them — from leaking into requester_metadata where guardrails and audit
    # paths may read from it.
    if "metadata" in data and isinstance(data["metadata"], dict):
        data[_metadata_variable_name]["requester_metadata"] = _requester_metadata_snapshot(data["metadata"])
        if _metadata_variable_name == "litellm_metadata":
            data[_metadata_variable_name].update(
                _promoted_trace_control_fields(
                    requester_metadata=data[_metadata_variable_name]["requester_metadata"],
                    litellm_metadata=data[_metadata_variable_name],
                )
            )

    # Merge litellm_metadata into the metadata variable (preserving existing
    # values). Runs after the user_api_key_* / _pipeline_managed_guardrails
    # strip above so those proxy-internal slots — if a caller forged them
    # into litellm_metadata — cannot cross-contaminate the admin-authoritative
    # metadata dict.
    if "litellm_metadata" in data and isinstance(data["litellm_metadata"], dict):
        for key, value in data["litellm_metadata"].items():
            if key not in data[_metadata_variable_name]:
                data[_metadata_variable_name][key] = value
        if _metadata_variable_name == "metadata":
            data["metadata"]["tags"] = LiteLLMProxyRequestSetup._merge_tags(  # pyright: ignore[reportPrivateUsage]  # same-module helper, budget blocks the unsuppressed idiom sibling call sites use
                request_tags=data["metadata"].get("tags"),
                tags_to_add=data["litellm_metadata"].get("tags"),
            )
    if _metadata_variable_name == "metadata":
        data.pop("litellm_metadata", None)

    _customer_metadata: Final = customer_usage_fields(_REQUEST_FIELDS.validate_python(data)[_metadata_variable_name])
    _customer_usage: Final = await resolve_customer_request_usage(_customer_metadata, user_api_key_dict)
    if _customer_usage is not None:
        data[_metadata_variable_name][CUSTOMER_USAGE_METADATA_KEY] = (  # rebind-ok: data is an out-param
            _customer_usage.attribution.model_dump_json()
        )

    _customer_request_auth: Final = user_api_key_dict.with_customer_model_scopes(
        _customer_usage.model_scopes if _customer_usage is not None else ()
    )

    data = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data=data,
        user_api_key_dict=_customer_request_auth,
        _metadata_variable_name=_metadata_variable_name,
    )
    if exact_cache_partition is not None:
        data[_metadata_variable_name][EXACT_CACHE_PARTITION_METADATA_KEY] = (  # rebind-ok: data is an out-param
            exact_cache_partition
        )
    data[_metadata_variable_name]["litellm_api_version"] = version

    if general_settings is not None:
        data[_metadata_variable_name]["global_max_parallel_requests"] = general_settings.get(
            "global_max_parallel_requests", None
        )

    ### KEY-LEVEL Controls
    key_metadata: Final = user_api_key_dict.metadata
    data = LiteLLMProxyRequestSetup.add_key_level_controls(
        key_metadata=key_metadata,
        data=data,
        _metadata_variable_name=_metadata_variable_name,
        allowed_cache_controls=user_api_key_dict.allowed_cache_controls,
    )
    data[_metadata_variable_name] = LiteLLMProxyRequestSetup.add_team_and_project_level_controls(
        user_api_key_dict=user_api_key_dict,
        metadata=data[_metadata_variable_name],
    )
    team_metadata: Final = user_api_key_dict.team_metadata or {}

    # inherited_tags: every tag key/team/project policy contributed, read
    # directly from those three sources rather than snapshotted off the shared
    # "tags" list. A pre-auth pass (apply_client_tag_policy_pre_auth, run from
    # user_api_key_auth for _tag_max_budget_check) may already have merged the
    # caller's own header tags into that same list before this function ever
    # runs, so a snapshot taken here -- at any point in this function -- would
    # misattribute caller-supplied tags as policy-backed. tag_based_routing.py's
    # allow_fail_open reads this (rather than subtracting caller_tags from the
    # final merged set) so a caller can't strip an inherited "!"/"&"
    # constraint's protection just by resubmitting its exact value alongside a
    # conflicting one, and its tag_routing_prefix filter keeps these tags routing
    # when they are unprefixed.
    data[_metadata_variable_name]["inherited_tags"] = (  # rebind-ok: matches this file's data[...] mutation idiom
        LiteLLMProxyRequestSetup.get_inherited_tags(user_api_key_dict)
    )

    ## TEAM-LEVEL METADATA
    data = LiteLLMProxyRequestSetup.add_management_endpoint_metadata_to_request_metadata(
        data=data,
        management_endpoint_metadata=team_metadata,
        _metadata_variable_name=_metadata_variable_name,
    )

    # A key's OTel service name outranks its team's, so the key's values are
    # re-applied after the last-writer-wins team metadata merge above
    _key_otel_service_names: Final = {
        field: value
        for field, value in (key_metadata or {}).items()
        if field in OTEL_SERVICE_NAME_METADATA_KEYS and isinstance(value, str) and value.strip()
    }
    data = LiteLLMProxyRequestSetup.add_management_endpoint_metadata_to_request_metadata(
        data=data,
        management_endpoint_metadata=_key_otel_service_names,
        _metadata_variable_name=_metadata_variable_name,
    )

    # Team spend, budget - used by prometheus.py
    data[_metadata_variable_name]["user_api_key_team_max_budget"] = user_api_key_dict.team_max_budget
    data[_metadata_variable_name]["user_api_key_team_spend"] = user_api_key_dict.team_spend
    data[_metadata_variable_name]["user_api_key_team_model_max_budget"] = user_api_key_dict.team_model_max_budget
    data[_metadata_variable_name]["user_api_key_request_route"] = user_api_key_dict.request_route

    # API Key spend, budget - used by prometheus.py
    data[_metadata_variable_name]["user_api_key_spend"] = user_api_key_dict.spend
    data[_metadata_variable_name]["user_api_key_max_budget"] = user_api_key_dict.max_budget
    data[_metadata_variable_name]["user_api_key_model_max_budget"] = user_api_key_dict.model_max_budget
    data[_metadata_variable_name]["user_api_key_end_user_model_max_budget"] = (
        user_api_key_dict.end_user_model_max_budget
    )

    # User spend, budget - used by prometheus.py
    # Follow same pattern as team and API key budgets
    data[_metadata_variable_name]["user_api_key_user_spend"] = user_api_key_dict.user_spend
    data[_metadata_variable_name]["user_api_key_user_max_budget"] = user_api_key_dict.user_max_budget
    user_model_budget: Final = user_api_key_dict.user_model_max_budget
    data[_metadata_variable_name]["user_api_key_user_model_max_budget"] = user_model_budget  # rebind-ok: out-param
    data[_metadata_variable_name][  # rebind-ok: adds member budget for spend tracking
        "user_api_key_team_member_model_max_budget"
    ] = user_api_key_dict.team_member_model_max_budget
    org_budgets: Final = user_api_key_dict.organization_model_max_budgets
    data[_metadata_variable_name]["user_api_key_organization_model_max_budgets"] = org_budgets  # rebind-ok: out-param
    project_budgets: Final = user_api_key_dict.project_model_max_budgets
    data[_metadata_variable_name]["user_api_key_project_model_max_budgets"] = project_budgets  # rebind-ok: out-param
    tag_model_budgets: Final = user_api_key_dict.tag_model_max_budgets
    data[_metadata_variable_name]["user_api_key_tag_model_max_budgets"] = tag_model_budgets  # rebind-ok: out-param
    data[_metadata_variable_name].update(carried_budget_metadata(user_api_key_dict))

    data[_metadata_variable_name]["user_api_key_metadata"] = strip_callback_config(user_api_key_dict.metadata)
    data[_metadata_variable_name]["user_api_key_team_metadata"] = strip_callback_config(user_api_key_dict.team_metadata)
    data[_metadata_variable_name]["user_api_key_object_permission_id"] = getattr(
        user_api_key_dict, "object_permission_id", None
    )
    data[_metadata_variable_name]["user_api_key_team_object_permission_id"] = getattr(
        user_api_key_dict, "team_object_permission_id", None
    )
    data[_metadata_variable_name]["headers"] = _logging_safe_headers
    data[_metadata_variable_name]["endpoint"] = str(request.url)
    # Carry the proxy-receive instant via metadata (like `endpoint`) so the
    # OTel layer can compute pre-request latency, including on the failure
    # path after the logging object is popped.
    data[_metadata_variable_name]["litellm_received_at"] = getattr(request.state, "litellm_received_at", None)
    data[_metadata_variable_name]["llm_api_timing_windows"] = ()

    # OTEL Controls / Tracing
    # Add the OTEL Parent Trace before sending it LiteLLM
    data[_metadata_variable_name]["litellm_parent_otel_span"] = user_api_key_dict.parent_otel_span
    _add_otel_traceparent_to_data(data, request=request)

    ### END-USER SPECIFIC PARAMS ###
    if user_api_key_dict.allowed_model_region is not None:
        data["allowed_model_region"] = user_api_key_dict.allowed_model_region
    start_time: Final = time.time()
    requester_ip_address = ""
    if (
        general_settings is not None
        and general_settings.get("use_x_forwarded_for") is True
        and hasattr(request, "headers")
        and "x-forwarded-for" in request.headers
    ):
        requester_ip_address = request.headers["x-forwarded-for"]
    elif hasattr(request, "client") and hasattr(request.client, "host") and request.client is not None:
        requester_ip_address = request.client.host
    data[_metadata_variable_name]["requester_ip_address"] = requester_ip_address

    # Add User-Agent
    user_agent = ""
    if hasattr(request, "headers") and "user-agent" in request.headers:
        user_agent = request.headers["user-agent"]
    data[_metadata_variable_name]["user_agent"] = user_agent

    if should_auto_drop_params_for_agentic_cli(user_agent, "drop_params" in data, proxy_config):
        data["drop_params"] = True

    # Merge caller-supplied tags (x-litellm-tags header, data["tags"] root-level)
    # into request metadata for tag-based routing and spend attribution.
    tags: Final = LiteLLMProxyRequestSetup.add_request_tag_to_metadata(
        llm_router=llm_router,
        headers=_headers,
        data=data,
    )

    if tags is not None:
        data[_metadata_variable_name]["tags"] = LiteLLMProxyRequestSetup.merge_tags(
            request_tags=data[_metadata_variable_name].get("tags"),
            tags_to_add=tags,
        )

    LiteLLMProxyRequestSetup.merge_caller_body_tags(request_data=data, metadata_variable_name=_metadata_variable_name)

    # caller_tags: the tags the request's headers and body carry (x-litellm-tags, body "tags", and body
    # "metadata.tags" / "litellm_metadata.tags" read before the mapped tags are added below),
    # never derived from the shared "tags" list.
    data[_metadata_variable_name]["caller_tags"] = tuple(  # rebind-ok: matches file idiom
        dict.fromkeys((*(tags or ()), *_client_sent_metadata_tags))
    )
    LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(
        request=request, request_data=data, metadata_key=_metadata_variable_name
    )
    trusted_metadata: Final = cast(  # cast-ok: the metadata slot was normalized to a dict above
        "dict[str, object]", data[_metadata_variable_name]
    )
    _strip_system_tags(trusted_metadata)
    ai_tool_tags: Final[object] = getattr(request.state, "litellm_ai_tool_budget_tags", ())
    if ai_tool_tags:
        LiteLLMProxyRequestSetup.add_ai_tool_budget_tags(
            trusted_metadata, _STR_TUPLE_ADAPTER.validate_python(ai_tool_tags)
        )

    data.update(
        {
            **key_and_team_logging_fields(user_api_key_dict=user_api_key_dict, proxy_config=proxy_config),
            **_response_cache_fields(_DECODED_JSON.validate_python(data), user_api_key_dict),
            **({"no-log": False, "turn_off_message_logging": True} if _redacts_no_log else {}),
        }
    )

    # Guardrails from key/team metadata and policy engine
    await move_guardrails_to_metadata(
        data=data,
        _metadata_variable_name=_metadata_variable_name,
        user_api_key_dict=user_api_key_dict,
    )

    # Save pre-alias model name for credential override lookup
    _pre_alias_model: Final = data.get("model")

    # Team Model Aliases
    _update_model_if_team_alias_exists(
        data=data,
        user_api_key_dict=user_api_key_dict,
    )

    _update_advisor_models_if_team_alias_exists(
        data=cast(dict[str, object], data),  # cast-ok: request body is a str-keyed JSON object
        user_api_key_dict=user_api_key_dict,
    )

    # Key Model Aliases
    _update_model_if_key_alias_exists(
        data=data,
        user_api_key_dict=user_api_key_dict,
    )

    data[_metadata_variable_name]["litellm_roi_estimator"] = (
        getattr(request.state, "litellm_roi_estimator", False) is True
    )

    # Team/Project credential overrides from model_config
    _apply_credential_overrides_from_model_config(
        data=data,
        user_api_key_dict=user_api_key_dict,
        pre_alias_model_name=cast("str | None", _pre_alias_model),  # cast-ok: the pre-alias model name arrives as a str
        llm_router=llm_router,
    )

    await _resolve_user_provider_credentials_for_request(
        data=cast("dict[str, object]", data),  # cast-ok: data is the untyped request body dict
        authenticated_user_id=authenticated_user_id,
        team_id=user_api_key_dict.team_id,
        llm_router=llm_router,
        router_settings=(
            cast("dict[str, object]", rs)  # cast-ok: router_settings is a plain config dict
            if isinstance(
                rs := cast("object", user_api_key_dict.router_settings),  # cast-ok: config dict
                dict,
            )
            else None
        ),
    )

    if holds_api_key_secret_reference(data):  # pyright: ignore[reportUnknownArgumentType]  # data is an untyped dict
        raise HTTPException(status_code=400, detail=API_KEY_SECRET_REFERENCE_REJECTION)

    check_customer_request_model_access(_REQUEST_FIELDS.validate_python(data), _customer_request_auth, llm_router)

    ## ENFORCED PARAMS CHECK
    # loop through each enforced param
    # example enforced_params ['user', 'metadata', 'metadata.generation_name']
    _enforced_params_check(
        request_body=data,
        general_settings=general_settings,
        user_api_key_dict=user_api_key_dict,
        premium_user=premium_user,
    )

    if stampable_hash is not None and route_type == "anthropic_messages":
        request_fields: Final = cast("Mapping[str, object]", data)  # cast-ok: normalized request has string keys
        provider_metadata: Final = as_str_mapping(request_fields.get("metadata"))
        cache_key_hint: Final = (
            prompt_cache_key_from_user_id(provider_metadata.get("user_id")) if provider_metadata is not None else None
        )
        data["metadata"] = {**(provider_metadata or {}), "user_id": stampable_hash}  # rebind-ok: data is an out-param
        messages_stamp: Final = MessagesKeyHashStamp(stampable_hash, cache_key_hint)
        request.state.litellm_messages_key_hash_stamp = messages_stamp  # rebind-ok: per-request proxy state

    if general_settings is not None and general_settings.get("bill_all_guardrail_entries_on_failure") is True:
        prepare_custom_guardrail_billing(cast("dict[str, object]", data))  # cast-ok: proxy request JSON object

    end_time: Final = time.time()
    asyncio.create_task(
        service_logger_obj.async_service_success_hook(
            service=ServiceTypes.PROXY_PRE_CALL,
            duration=end_time - start_time,
            call_type="add_litellm_data_to_request",
            start_time=start_time,
            end_time=end_time,
            parent_otel_span=user_api_key_dict.parent_otel_span,
        )
    )

    return data


_REQUEST_FALLBACK_KEYS: Final = ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks")
_FALLBACK_DISCOVERY_LIMIT: Final = 256


def _per_user_oauth_configured() -> bool:
    """Whether any configured credential opted into per-user GitHub OAuth.

    Cheap in-memory precondition for all of the fallback discovery below: with
    no per-user credential there is nothing to discover, so every code path in
    this section (traversal, request-list size limit) must stay byte-identical
    to shared-mode behavior."""
    from litellm.constants import (
        GITHUB_COPILOT_AUTH_TYPE_KEY,
        GITHUB_COPILOT_PER_USER_AUTH_TYPE,
    )

    return any(
        credential.credential_values.get(GITHUB_COPILOT_AUTH_TYPE_KEY) == GITHUB_COPILOT_PER_USER_AUTH_TYPE
        for credential in (litellm.credential_list or ())
    )


def _all_per_user_credential_names() -> tuple[str, ...]:
    """Every credential name configured for per-user GitHub OAuth, so one DB
    query can prefetch all of the caller's connections when an auto-router
    deployment may route to a Copilot group at request time."""
    from litellm.constants import (
        GITHUB_COPILOT_AUTH_TYPE_KEY,
        GITHUB_COPILOT_PER_USER_AUTH_TYPE,
    )

    return tuple(
        credential.credential_name
        for credential in (litellm.credential_list or ())
        if credential.credential_name
        and credential.credential_values.get(GITHUB_COPILOT_AUTH_TYPE_KEY) == GITHUB_COPILOT_PER_USER_AUTH_TYPE
    )


def _fallback_entry_target_count(entry: object) -> int:
    """Work units one fallback entry carries, floored so nothing counts as zero:
    a bare string or any non-dict counts 1; a dict entry counts one unit per
    key plus one per target in its value lists, so empty lists and scalar
    values still cost what the router scan costs."""
    if isinstance(entry, dict):
        entry_dict: Final = cast("dict[object, object]", entry)  # cast-ok: fallback entries are plain dicts at runtime
        return sum(
            max(1, len(cast("Sequence[object]", value)))  # cast-ok: fallback values are scalar or list entries
            if isinstance(value, list)
            else 1
            for value in entry_dict.values()
        )
    return 1


def _fallback_lists(
    data: Mapping[str, object],
    llm_router: litellm.Router,
    router_settings: Mapping[str, object] | None,
    team_router_settings: Mapping[str, object] | None,
) -> tuple[Sequence[object], ...]:
    """Every fallback list the router can route this request through: the three
    router-level lists, the same three keys from the request body (which replace
    the router's when present, so the union is the safe superset), and the same
    three keys from key/team ``router_settings``, which the proxy forwards into
    the request after this discovery runs."""
    lists: Final[list[Sequence[object]]] = []  # mutable-ok: accumulates each fallback list found
    configured: Final = llm_router.settings()
    for router_list in (
        cast("object", configured.fallbacks),  # cast-ok: router fallback attrs are untyped
        cast("object", configured.context_window_fallbacks),  # cast-ok: router fallback attrs are untyped
        cast("object", configured.content_policy_fallbacks),  # cast-ok: router fallback attrs are untyped
    ):
        if isinstance(router_list, list):
            lists.append(cast("Sequence[object]", router_list))  # cast-ok: fallback lists hold mixed entry shapes
    for key in _REQUEST_FALLBACK_KEYS:
        entries: object = data.get(key)
        if isinstance(entries, list):
            lists.append(cast("Sequence[object]", entries))  # cast-ok: request fallback lists hold mixed entry shapes
    for settings in (router_settings, team_router_settings):
        for key in _REQUEST_FALLBACK_KEYS:
            key_fallbacks: object = settings.get(key) if settings is not None else None
            if isinstance(key_fallbacks, list):
                lists.append(
                    cast("Sequence[object]", key_fallbacks)  # cast-ok: settings fallback lists hold mixed entry shapes
                )
    return tuple(lists)


_FallbackIndex: TypeAlias = tuple[Mapping[str, tuple[str, ...]], tuple[object, ...]]


def _index_fallback_list(fallback_list: Sequence[object]) -> _FallbackIndex:
    """Index one fallback list once: an exact ``{source_key: targets}`` map for
    bare keys (duplicate keys union their targets, a superset of the router's
    first-wins resolution), plus the entries only the router matcher can score
    ("*" keys, provider-prefixed keys, bare-string generic targets)."""
    exact: Final[dict[str, tuple[str, ...]]] = {}  # mutable-ok: one entry per bare source key
    fuzzy: Final[list[object]] = []  # mutable-ok: accumulates matcher-only entries
    for entry in fallback_list:
        if isinstance(entry, dict) and entry:
            entry_dict = cast("dict[object, object]", entry)  # cast-ok: fallback entries are plain dicts at runtime
            key = next(iter(entry_dict))
            raw = entry_dict[key]
            values = (
                cast("Sequence[object]", raw)  # cast-ok: fallback values are scalar or list entries
                if isinstance(raw, list)
                else ([raw] if raw is not None else [])
            )
            targets = tuple(name for value in values if (name := _fallback_target_name(value)) is not None)
            if isinstance(key, str) and not ("*" in key or "/" in key):
                exact[key] = exact.get(key, ()) + targets
            else:
                fuzzy.append(entry)
        else:
            fuzzy.append(entry)
    return exact, tuple(fuzzy)


def _fuzzy_entry_matched(entry: object, resolved: object) -> bool:
    """Whether a fuzzy entry is the one the router matcher returned for a group,
    so its targets never get expanded a second time."""
    if isinstance(entry, dict) and entry:
        entry_dict: Final = cast("dict[object, object]", entry)  # cast-ok: fallback entries are plain dicts at runtime
        value: Final = entry_dict[next(iter(entry_dict))]
        return value is resolved or value == resolved
    if isinstance(entry, str):
        return resolved == [entry]
    return False


def _fallback_edges(
    indexed_lists: Sequence[_FallbackIndex],
    model_group: str,
    fired_fuzzy: set[tuple[int, int]],  # mutable-ok: records which fuzzy entries already expanded
) -> frozenset[str]:
    """Targets routing would pick for ``model_group``: exact-map hits on the group
    and its provider-stripped suffix, plus the router matcher run over the fuzzy
    entries that have not fired yet (tracked in ``fired_fuzzy`` by
    ``(list_index, entry_index)``), so each entry's targets are expanded once."""
    from litellm.router_api import fallback_chain

    stripped: Final = model_group.split("/", 1)[1] if "/" in model_group else None
    targets: Final[set[str]] = set()  # mutable-ok: accumulates fallback targets
    for list_index, (exact, fuzzy) in enumerate(indexed_lists):
        targets.update(exact.get(model_group, ()))
        if stripped is not None:
            targets.update(exact.get(stripped, ()))
        pending = tuple(index for index in range(len(fuzzy)) if (list_index, index) not in fired_fuzzy)
        if not pending:
            continue
        resolved = fallback_chain([fuzzy[index] for index in pending], model_group)[0]
        values = resolved if isinstance(resolved, list) else ([resolved] if resolved is not None else [])
        targets.update(name for value in values if (name := _fallback_target_name(value)) is not None)
        if resolved is not None:
            fired_fuzzy.update((list_index, index) for index in pending if _fuzzy_entry_matched(fuzzy[index], resolved))
    return frozenset(targets)


def _fallback_target_name(value: object) -> str | None:
    """The group a single fallback target names: a bare string, or the
    ``{"model": "..."}`` advanced entry the router accepts."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        model_value: Final = cast("dict[str, object]", value).get(  # cast-ok: fallback dict entries are str-keyed
            "model"
        )
        return model_value if isinstance(model_value, str) else None
    return None


def _fallback_target_groups(
    llm_router: litellm.Router,
    data: Mapping[str, object],
    router_settings: Mapping[str, object] | None,
    team_router_settings: Mapping[str, object] | None,
    model_group: str,
) -> frozenset[str]:
    """Transitive closure over every fallback graph that can route this request:
    a chain like A -> B -> C must still surface C's per-user credential. Every
    entry the router could match is indexed or matcher-scored, so discovery is
    a faithful superset of what routing can reach; the only bound is the 400 on
    caller-supplied fallback lists in the resolver. A fuzzy entry whose targets
    already expanded once is marked fired in ``fired_fuzzy`` and never matched
    or expanded again, so total target visits stay O(total targets)."""
    indexed: Final = tuple(
        _index_fallback_list(fallback_list)
        for fallback_list in _fallback_lists(data, llm_router, router_settings, team_router_settings)
    )
    seen: Final[set[str]] = set()  # mutable-ok: BFS visited set
    frontier: Final[list[str]] = [model_group]  # mutable-ok: BFS work list
    fired_fuzzy: Final[set[tuple[int, int]]] = set()  # mutable-ok: fired (list, entry) indexes
    while frontier:
        group = frontier.pop()
        for target in _fallback_edges(indexed, group, fired_fuzzy):
            if target not in seen and target != model_group:
                seen.add(target)
                frontier.append(target)
    return frozenset(seen)


def _per_user_credential_names_for_groups(
    llm_router: litellm.Router,
    model_groups: frozenset[str],
    team_id: str | None,
) -> tuple[str, ...]:
    from litellm.constants import (
        GITHUB_COPILOT_AUTH_TYPE_KEY,
        GITHUB_COPILOT_PER_USER_AUTH_TYPE,
    )
    from litellm.router_strategy.auto_router.auto_router_model_naming import classify_strategy_router_model

    registry: Final = llm_router.registry()
    names: Final[list[str]] = []  # mutable-ok: accumulates one name per per-user deployment
    for group in model_groups:
        by_name = registry.deployments(model_name=group, team_id=team_id) or ()
        deployment_id_match = registry.deployment(group)
        deployments: Sequence[object] = (
            *by_name,
            *((deployment_id_match,) if deployment_id_match is not None else ()),
        )
        for deployment in deployments:
            dep_map = (
                cast("Mapping[str, object]", deployment)  # cast-ok: deployments are str-keyed dicts or objects
                if isinstance(deployment, Mapping)
                else None
            )
            litellm_params: object = (
                dep_map.get("litellm_params") if dep_map is not None else getattr(deployment, "litellm_params", None)
            )
            lp_map = (
                cast("Mapping[str, object]", litellm_params)  # cast-ok: deployment litellm_params is a str-keyed dict
                if isinstance(litellm_params, Mapping)
                else None
            )
            deployment_model: object = (
                lp_map.get("model")
                if lp_map is not None
                else getattr(
                    litellm_params,
                    "model",
                    None,
                )
            )
            if isinstance(deployment_model, str) and classify_strategy_router_model(deployment_model) is not None:
                return _all_per_user_credential_names()
            credential_name_obj: object = (
                lp_map.get("litellm_credential_name")
                if lp_map is not None
                else getattr(
                    litellm_params,
                    "litellm_credential_name",
                    None,
                )
            )
            if not isinstance(credential_name_obj, str) or not credential_name_obj or credential_name_obj in names:
                continue
            credential = CredentialAccessor.find_credential(credential_name_obj)
            if credential is None:
                continue
            values = cast(  # cast-ok: credential_values is a plain dict at runtime
                Mapping[object, object], credential.credential_values
            )
            if values.get(GITHUB_COPILOT_AUTH_TYPE_KEY) == GITHUB_COPILOT_PER_USER_AUTH_TYPE:
                names.append(credential_name_obj)
    return tuple(names)


async def _team_router_settings(user_api_key_dict_team_id: str | None) -> Mapping[str, object] | None:
    """The team's router_settings, which _configured_fallbacks prefers after the
    key's (hierarchical Key > Team). Mirrors the cached get_team_object lookup the
    proxy uses so no extra DB read lands on the hot path."""
    if not user_api_key_dict_team_id:
        return None
    try:
        from litellm.proxy.auth.auth_checks import get_team_object
        from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

        if prisma_client is None:
            return None
        team_obj: Final = await get_team_object(
            team_id=user_api_key_dict_team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            for_auth=True,
        )
        settings: Final = getattr(team_obj, "router_settings", None)
        return (
            cast("Mapping[str, object]", settings)  # cast-ok: team router_settings is a plain config dict
            if isinstance(settings, Mapping)
            else None
        )
    except Exception:  # noqa: BLE001  # advisory discovery must never break the request
        return None


async def _resolve_user_provider_credentials_for_request(
    data: dict[str, object],  # mutable-ok: writes resolved credentials into the nested secret_fields dict
    authenticated_user_id: str | None,
    team_id: str | None,
    llm_router: litellm.Router | None,
    router_settings: Mapping[str, object] | None = None,
) -> None:
    """Resolve the calling user's per-user provider connections into secret_fields.

    Runs after model alias rewrites so ``data['model']`` is the final requested
    model. ``authenticated_user_id`` is the identity established by the validated
    API key or JWT, never a header-mapped value, so a caller cannot load another
    user's stored token. Never raises for "not connected": shared deployments in
    the same group still serve the request, so the provider-side helper is the
    one that fails the call with a 401 when per-user mode applies."""
    user_id: Final = authenticated_user_id
    model: Final = data.get("model")
    if llm_router is None or not isinstance(model, str):
        return
    # With no per-user credential configured there is nothing to discover: no
    # traversal, no size check, identical behavior to a shared-mode-only proxy.
    if not _per_user_oauth_configured():
        return
    # The one caller-controlled input to discovery is the request body's own
    # fallback lists, so the size bound lives here instead of on the scan: admin
    # lists (router, key/team router_settings) are always read in full. The
    # bound is on aggregate target names, not outer entries, so a single dict
    # holding thousands of targets is counted honestly.
    request_fallback_targets: Final = sum(
        sum(
            _fallback_entry_target_count(entry)
            for entry in cast("Sequence[object]", entries)  # cast-ok: request fallback lists hold mixed entry shapes
        )
        for key in _REQUEST_FALLBACK_KEYS
        if isinstance(entries := data.get(key), list)
    )
    if request_fallback_targets > _FALLBACK_DISCOVERY_LIMIT:
        raise HTTPException(
            status_code=400,
            detail=(f"fallback lists in the request body cannot exceed {_FALLBACK_DISCOVERY_LIMIT} entries"),
        )
    from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias

    # Discovery must see the group the router actually routes to, so include the
    # post-alias name from every alias map that may still rewrite data["model"]
    # after this function (litellm.model_alias_map, router_settings.model_group_alias).
    requested_groups: Final = frozenset(
        target
        for target in (
            model,
            litellm.model_alias_map.get(model),
            (
                resolve_model_group_alias(router_settings.get("model_group_alias"), model)
                if router_settings is not None
                else None
            ),
        )
        if isinstance(target, str) and target
    )
    team_router_settings: Final = await _team_router_settings(user_api_key_dict_team_id=team_id)
    model_groups: Final = frozenset(
        itertools.chain.from_iterable(
            (requested_groups,)
            + tuple(
                _fallback_target_groups(llm_router, data, router_settings, team_router_settings, group)
                for group in requested_groups
            )
        )
    )
    credential_names: Final = _per_user_credential_names_for_groups(llm_router, model_groups, team_id)
    if credential_names and "litellm_credential_name" in data:
        raise HTTPException(
            status_code=400,
            detail="litellm_credential_name cannot be set in the request body for a model that uses per-user GitHub OAuth",
        )
    if not isinstance(user_id, str) or not user_id or not credential_names:
        return

    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache
    from litellm.types.proxy.litellm_pre_call_utils import RedactedDict

    from .credential_endpoints.user_provider_credentials import aget_user_provider_credentials

    secret_fields: Final = data.get("secret_fields")
    if not isinstance(secret_fields, dict):
        return
    secret_fields["user_provider_credentials_user_id"] = user_id
    if prisma_client is None:
        return
    try:
        connections: Final = await aget_user_provider_credentials(
            prisma_client=prisma_client,
            cache=user_api_key_cache,
            user_id=user_id,
            credential_names=credential_names,
        )
    except Exception:  # noqa: BLE001  # credential lookup failures degrade to the shared deployment, never break the request
        verbose_proxy_logger.exception(
            "_resolve_user_provider_credentials_for_request: failed to load user provider credentials"
        )
        return
    secret_fields["user_provider_credentials"] = RedactedDict(dict(connections))


def _warn_stale_team_alias_once(warning_key: str, message: str, *args: str) -> None:
    if warning_key in _STALE_TEAM_ALIAS_WARNING_KEYS:
        return
    _STALE_TEAM_ALIAS_WARNING_KEYS[warning_key] = None
    while len(_STALE_TEAM_ALIAS_WARNING_KEYS) > _MAX_STALE_ALIAS_WARNING_KEYS:
        _STALE_TEAM_ALIAS_WARNING_KEYS.popitem(last=False)
    verbose_proxy_logger.warning(message, *args)


def _update_model_if_team_alias_exists(
    data: dict[str, object],  # mutable-ok: request preparation rewrites the body model in place
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """
    Update the model if the team alias exists

    If a alias map has been set on a team, then we want to make the request with the model the team alias is pointing to

    eg.
        - user calls `gpt-4o`
        - team.model_alias_map = {
            "gpt-4o": "gpt-4o-team-1"
        }
        - requested_model = "gpt-4o-team-1"

    Note: model_aliases for team models are deprecated. This function only applies
    to legacy non-team-scoped aliases. Team-scoped deployments use team_public_model_name
    and are resolved via map_team_model in route_llm_request.

    An alias that targets a team-scoped internal name (``model_name_{team_id}_{uuid}``)
    with no live deployment behind it is never applied: the deployment was deleted, so
    the rewrite could only fail with an error naming a model the caller never sent.
    Keeping the requested model name lets it resolve against the deployments that still
    exist (e.g. a gateway-level model group shared with the team).
    """
    from litellm.proxy.proxy_server import llm_router

    rewrite: Final = _team_alias_rewrite(data.get("model"), user_api_key_dict, llm_router)
    if rewrite.warning is not None:
        _warn_stale_team_alias_once(rewrite.warning.key, rewrite.warning.message, *rewrite.warning.args)
    if rewrite.target is not None:
        data["model"] = rewrite.target


def _advisor_tool_with_team_alias(tool: object, user_api_key_dict: UserAPIKeyAuth, llm_router: Router | None) -> object:
    fields: Final = as_str_mapping(tool)
    if fields is None or fields.get("type") != ANTHROPIC_ADVISOR_TOOL_TYPE:
        return tool
    target: Final = team_alias_target(fields.get("model"), user_api_key_dict, llm_router)
    return tool if target is None else {**fields, "model": target}


def _update_advisor_models_if_team_alias_exists(
    data: dict[str, object],  # mutable-ok: request preparation rewrites the body tools in place
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """Point each native advisor tool's model at the team's alias target, as is done for ``model``."""
    tools: Final = as_object_list(data.get("tools"))
    if not tools or not user_api_key_dict.team_model_aliases:
        return
    from litellm.proxy.proxy_server import llm_router

    data["tools"] = [  # rebind-ok: data is an out-param
        _advisor_tool_with_team_alias(tool, user_api_key_dict, llm_router) for tool in tools
    ]


@dataclass(frozen=True, slots=True)
class _StaleTeamAliasWarning:
    key: str
    message: str
    args: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _TeamAliasRewrite:
    target: str | None
    warning: _StaleTeamAliasWarning | None = None


_NO_TEAM_ALIAS_REWRITE: Final = _TeamAliasRewrite(target=None)


def team_alias_target(model: object, user_api_key_dict: UserAPIKeyAuth, llm_router: Router | None) -> str | None:
    return _team_alias_rewrite(model, user_api_key_dict, llm_router).target


def _team_alias_rewrite(
    model: object, user_api_key_dict: UserAPIKeyAuth, llm_router: Router | None
) -> _TeamAliasRewrite:
    team_model_aliases: Final = as_str_mapping(user_api_key_dict.team_model_aliases)
    if not isinstance(model, str) or not model or not team_model_aliases or model not in team_model_aliases:
        return _NO_TEAM_ALIAS_REWRITE
    aliased_target: Final = team_model_aliases[model]
    if not isinstance(aliased_target, str):
        return _NO_TEAM_ALIAS_REWRITE
    is_stale_team_alias: Final = aliased_target.startswith(f"model_name_{user_api_key_dict.team_id}_")
    if not is_stale_team_alias or not llm_router:
        return _TeamAliasRewrite(target=aliased_target)
    if aliased_target not in llm_router.registry().index("model_name"):
        return _TeamAliasRewrite(
            target=None,
            warning=_StaleTeamAliasWarning(
                f"deleted:{user_api_key_dict.team_id}:{model}:{aliased_target}",
                "Team model alias for model='%s', team_id='%s' targets '%s', which has no live "
                "deployment. Routing with the requested model name instead; remove the stale "
                "entry from the team's model_aliases to silence this warning.",
                (
                    _sanitize_for_log(model),
                    _sanitize_for_log(user_api_key_dict.team_id),
                    _sanitize_for_log(aliased_target),
                ),
            ),
        )
    if (user_api_key_dict.team_id, model) not in llm_router.registry().index("team_model"):
        return _TeamAliasRewrite(target=aliased_target)
    if _stale_team_alias_bypass_enabled():
        return _NO_TEAM_ALIAS_REWRITE
    return _TeamAliasRewrite(
        target=aliased_target,
        warning=_StaleTeamAliasWarning(
            f"{user_api_key_dict.team_id}:{model}:{aliased_target}",
            "Stale team model alias detected for model='%s', team_id='%s'. "
            "New sibling deployments may be unreachable. "
            "Set LITELLM_ENABLE_TEAM_STALE_ALIAS_BYPASS=true to enable "
            "team-scoped sibling routing.",
            (_sanitize_for_log(model), _sanitize_for_log(user_api_key_dict.team_id)),
        ),
    )


def _stale_team_alias_bypass_enabled() -> bool:
    global _ENABLE_TEAM_STALE_ALIAS_BYPASS
    cached: Final = _ENABLE_TEAM_STALE_ALIAS_BYPASS
    if cached is not None:
        return cached
    enabled: Final = get_secret_bool("LITELLM_ENABLE_TEAM_STALE_ALIAS_BYPASS", False) is True
    _ENABLE_TEAM_STALE_ALIAS_BYPASS = enabled
    return enabled


def _update_model_if_key_alias_exists(
    data: dict[str, object],  # mutable-ok: request preparation rewrites the body model in place
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """
    Update the model if the key alias exists

    If an alias map has been set on a key, then we want to make the request with the model the key alias is pointing to

    eg.
        - user calls `modelAlias`
        - key.aliases = {
            "modelAlias": "xai/grok-4-fast-non-reasoning"
        }
        - requested_model = "xai/grok-4-fast-non-reasoning"
    """
    requested: Final = data.get("model")
    if isinstance(requested, str):
        data["model"] = key_alias_target(requested, user_api_key_dict)


def key_alias_target(model: str, user_api_key_dict: UserAPIKeyAuth) -> str:
    from litellm.proxy.auth.auth_checks import (  # noqa: PLC0415  # auth checks import request preparation
        key_model_aliases_for_auth_check,
    )

    key_aliases: Final = key_model_aliases_for_auth_check(user_api_key_dict)
    return key_aliases.get(model, model) if key_aliases else model


def caller_alias_target(model: str, user_api_key_dict: UserAPIKeyAuth, llm_router: Router | None) -> str:
    """The model `add_litellm_data_to_request` leaves after the team's and then the key's aliases."""
    team_target: Final = team_alias_target(model, user_api_key_dict, llm_router)
    return key_alias_target(team_target if team_target is not None else model, user_api_key_dict)


def global_then_key_alias_target(model: str, user_api_key_dict: UserAPIKeyAuth) -> str:
    """The model `common_processing_pre_call_logic` leaves after the global `model_alias_map` and then the
    key's aliases, ahead of the key's or team's `router_settings.model_group_alias`."""
    return key_alias_target(litellm.model_alias_map.get(model, model), user_api_key_dict)


def pre_call_served_model(model: str, user_api_key_dict: UserAPIKeyAuth, model_group_alias: object) -> str:
    """The model group `common_processing_pre_call_logic` sends `model` to."""
    prepared: Final = global_then_key_alias_target(model, user_api_key_dict)
    return resolve_model_group_alias(model_group_alias, prepared) or prepared


def _request_session_id(request: Request, body: Mapping[str, object]) -> str | None:
    return (
        get_chain_id_from_headers(dict(request.headers))
        or _get_anthropic_session_id_from_metadata(body.get("metadata"))
        or _caller_body_session_id(body, "litellm_metadata")
        or _session_id_from_baggage(request.headers.get("baggage", ""))
    )


def request_routing_metadata(
    request: Request, body: Mapping[str, object], caller: UserAPIKeyAuth
) -> Mapping[str, object]:
    session_id: Final = _request_session_id(request, body)
    metadata_buckets: Final = tuple(
        bucket
        for bucket in (as_str_mapping(body.get("metadata")), as_str_mapping(body.get("litellm_metadata")))
        if bucket is not None
    )
    tags: Final = LiteLLMProxyRequestSetup.merged_request_tags(
        request=request, metadata_buckets=metadata_buckets, body_tags=body.get("tags"), user_api_key_dict=caller
    )
    return {
        "user_agent": request.headers.get("user-agent", ""),
        **({"session_id": session_id} if session_id else {}),
        **({"tags": list(tags)} if tags else {}),
    }


def request_served_model(
    model: str, user_api_key_dict: UserAPIKeyAuth, model_group_alias: object, llm_router: Router | None
) -> str:
    """The model group a request whose body names `model` is sent to, through every alias rewrite."""
    return pre_call_served_model(
        caller_alias_target(model, user_api_key_dict, llm_router), user_api_key_dict, model_group_alias
    )


def _apply_credential_overrides_from_model_config(
    data: dict,
    user_api_key_dict: UserAPIKeyAuth,
    pre_alias_model_name: str | None = None,
    llm_router: Router | None = None,
) -> None:
    """
    Walk the model_config precedence chain in team/project metadata.
    If a matching credential is found, set api_base/api_key/api_version on data
    so they override deployment defaults in the router.

    Precedence (highest to lowest):
    1. Clientside credentials (already in data — skip if present)
    2. Project model-specific override
    3. Project default override (defaultconfig)
    4. Team model-specific override
    5. Team default override (defaultconfig)
    6. Deployment default (no action needed)
    """
    # Feature flag gate — disabled by default, opt in with litellm.enable_model_config_credential_overrides = True
    if not litellm.enable_model_config_credential_overrides:
        return

    # Respect clientside credentials — highest precedence
    fields: Final = _REQUEST_FIELDS.validate_python(data)
    caller_api_key: Final = fields.get("api_key")
    if not is_blank_credential(fields.get("api_base")):
        return
    if not is_blank_credential(caller_api_key) and not is_whitespace_only(caller_api_key):
        return

    model_name: Final = data.get("model")
    if not model_name:
        return

    project_metadata: Final = user_api_key_dict.project_metadata or {}
    team_metadata: Final = user_api_key_dict.team_metadata or {}

    project_model_config: Final = project_metadata.get("model_config")
    team_model_config: Final = team_metadata.get("model_config")

    if not project_model_config and not team_model_config:
        return

    # Extract provider hint from model name (e.g. "azure/gpt-4" -> "azure").
    # When the user-facing name has no provider prefix, fall back to the
    # deployment's litellm_params so multi-provider defaultconfig entries
    # don't silently match the first dict key (#27516).
    provider: str | None = None
    if "/" in model_name:
        provider = model_name.split("/", 1)[0]
    elif llm_router is not None:
        provider = _resolve_provider_from_deployment(
            llm_router=llm_router,
            model_name=model_name,
            pre_alias_model_name=pre_alias_model_name,
        )

    credential_name: Final = _resolve_credential_from_model_config(
        model_name=model_name,
        project_model_config=project_model_config,
        team_model_config=team_model_config,
        pre_alias_model_name=pre_alias_model_name,
        provider=provider,
    )

    if not credential_name:
        return

    credential_values: Final = CredentialAccessor.get_credential_values(credential_name)
    if not credential_values:
        _safe_cred = str(credential_name).replace("\n", "").replace("\r", "")
        verbose_proxy_logger.warning(
            "model_config references credential '%s' but it was not found or has no values",
            _safe_cred,
        )
        return

    if is_whitespace_only(caller_api_key):
        if "api_key" not in credential_values:
            return
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_request",
                "param": "api_key",
                "message": "api_key is only whitespace. Send a real key, or leave api_key out to use the model's own.",
            },
        )

    # Apply credential overrides only for keys not already in the request
    for key in ("api_base", "api_key", "api_version"):
        if key in credential_values and is_blank_credential(fields.get(key)):
            data[key] = credential_values[key]

    _safe_model: Final = str(model_name).replace("\n", "").replace("\r", "")
    _safe_cred = str(credential_name).replace("\n", "").replace("\r", "")
    verbose_proxy_logger.debug(
        "Applied credential override '%s' for model '%s'",
        _safe_cred,
        _safe_model,
    )


def _resolve_provider_from_deployment(
    llm_router: Router,
    model_name: str,
    pre_alias_model_name: str | None = None,
) -> str | None:
    """
    Resolve a provider hint from the deployment's litellm_params when the
    user-facing model name has no provider prefix.

    Tries the post-alias name first (the resolved model group), then the
    pre-alias name. Returns None if no deployment is found or the deployment
    has no usable provider info.
    """
    candidates: Final = [model_name]
    if pre_alias_model_name and pre_alias_model_name != model_name:
        candidates.append(pre_alias_model_name)

    for name in candidates:
        try:
            deployment = llm_router.registry().deployments(name, source="first_in_group")
        except Exception:
            deployment = None
        if deployment is None:
            continue

        litellm_params: object = getattr(deployment, "litellm_params", None)
        if litellm_params is None:
            continue

        custom_provider = getattr(litellm_params, "custom_llm_provider", None)
        if isinstance(custom_provider, str) and custom_provider:
            return custom_provider

        deployment_model = getattr(litellm_params, "model", "")
        if isinstance(deployment_model, str) and "/" in deployment_model:
            return deployment_model.split("/", 1)[0]

    return None


def _resolve_credential_from_model_config(
    model_name: str,
    project_model_config: Mapping[str, object] | None,
    team_model_config: Mapping[str, object] | None,
    pre_alias_model_name: str | None = None,
    provider: str | None = None,
) -> str | None:
    """
    Walk the precedence chain and return the first matching credential name.

    Checks (in order):
    1. project_model_config[model_name][provider] — project model-specific
    2. project_model_config[pre_alias_model_name][provider] — project pre-alias
    3. project_model_config["defaultconfig"][provider] — project default
    4. team_model_config[model_name][provider] — team model-specific
    5. team_model_config[pre_alias_model_name][provider] — team pre-alias
    6. team_model_config["defaultconfig"][provider] — team default

    When a model-specific entry exists but contains no litellm_credentials,
    the function falls through to defaultconfig. This is intentional —
    an entry without litellm_credentials is treated as incomplete config,
    not as an explicit "no override" signal.
    """
    # Build the list of model names to try (post-alias first, then pre-alias)
    model_names_to_try: Final = [model_name]
    if pre_alias_model_name and pre_alias_model_name != model_name:
        model_names_to_try.append(pre_alias_model_name)

    for model_config in (project_model_config, team_model_config):
        if not model_config or not isinstance(model_config, dict):
            continue

        # Model-specific check (try resolved name, then pre-alias name)
        for name in model_names_to_try:
            model_entry = model_config.get(name)
            if model_entry:
                credential_name = _extract_credential_from_entry(model_entry, provider=provider)
                if credential_name:
                    return credential_name
                _safe_name = str(name).replace("\n", "").replace("\r", "")
                verbose_proxy_logger.debug(
                    "model_config entry '%s' found but has no litellm_credentials, trying next candidate",
                    _safe_name,
                )

        # Default check
        default_entry = model_config.get("defaultconfig")
        if default_entry:
            credential_name = _extract_credential_from_entry(default_entry, provider=provider)
            if credential_name:
                return credential_name

    return None


def _extract_credential_from_entry(entry: object, provider: str | None = None) -> str | None:
    """
    Extract litellm_credentials from a model_config entry.

    Entry structure: {"azure": {"litellm_credentials": "name"}, ...}

    When provider is given (e.g. "azure"), tries an exact provider match first.
    Falls back to the first credential found across all provider keys.
    """
    if not isinstance(entry, dict):
        return None

    # Prefer exact provider match when provider hint is available
    if provider and provider in entry:
        provider_config = entry[provider]
        if isinstance(provider_config, dict):
            credential_name = provider_config.get("litellm_credentials")
            if credential_name:
                return credential_name

    # Fall back to first available provider
    for provider_config in entry.values():
        if isinstance(provider_config, dict):
            credential_name = provider_config.get("litellm_credentials")
            if credential_name:
                return credential_name
    return None


def _get_enforced_params(general_settings: dict | None, user_api_key_dict: UserAPIKeyAuth) -> list | None:
    enforced_params: list[object] | None = None
    if general_settings is not None:
        enforced_params = general_settings.get("enforced_params")
        if (
            "service_account_settings" in general_settings
            and check_if_token_is_service_account(user_api_key_dict) is True
        ):
            service_account_settings: Final = general_settings["service_account_settings"]
            if "enforced_params" in service_account_settings:
                if enforced_params is None:
                    enforced_params = []
                enforced_params.extend(service_account_settings["enforced_params"])
    if user_api_key_dict.metadata.get("enforced_params", None) is not None:
        if enforced_params is None:
            enforced_params = []
        enforced_params.extend(user_api_key_dict.metadata["enforced_params"])
    return enforced_params


def check_if_token_is_service_account(valid_token: UserAPIKeyAuth) -> bool:
    """
    Checks if the token is a service account

    Returns:
        bool: True if token is a service account

    """
    if valid_token.metadata:
        if "service_account_id" in valid_token.metadata:
            return True
    return False


def _enforced_params_check(
    request_body: Mapping[str, object],
    general_settings: dict[str, object] | None,
    user_api_key_dict: UserAPIKeyAuth,
    premium_user: bool,
) -> bool:
    """
    If enforced params are set, check if the request body contains the enforced params.
    """
    enforced_params: Final[list | None] = _get_enforced_params(
        general_settings=general_settings, user_api_key_dict=user_api_key_dict
    )
    if enforced_params is None:
        return True
    if enforced_params and premium_user is not True:
        raise ValueError(
            f"Enforced Params is an Enterprise feature. Enforced Params: {enforced_params}. {CommonProxyErrors.not_premium_user.value}"
        )

    for enforced_param in enforced_params:
        _enforced_params = enforced_param.split(".")
        if len(_enforced_params) == 1:
            if _enforced_params[0] not in request_body:
                raise ValueError(
                    f"BadRequest please pass param={_enforced_params[0]} in request body. This is a required param"
                )
        elif len(_enforced_params) == 2:
            # this is a scenario where user requires request['metadata']['generation_name'] to exist
            if _enforced_params[0] not in request_body:
                raise ValueError(
                    f"BadRequest please pass param={_enforced_params[0]} in request body. This is a required param"
                )
            if _enforced_params[1] not in request_body[_enforced_params[0]]:
                raise ValueError(
                    f"BadRequest please pass param=[{_enforced_params[0]}][{_enforced_params[1]}] in request body. This is a required param"
                )
    return True


def add_guardrails_from_key_or_team_metadata(
    key_metadata: dict | None,
    team_metadata: dict | None,
    data: dict,
    metadata_variable_name: str,
    project_metadata: dict | None = None,
) -> None:
    """
    Helper add guardrails from key, team, or project metadata to request data

    Key guardrails are set first, then team and project guardrails are appended (without duplicates).

    Args:
        key_metadata: The key metadata dictionary to check for guardrails
        team_metadata: The team metadata dictionary to check for guardrails
        data: The request data to update
        metadata_variable_name: The name of the metadata field in data
        project_metadata: The project metadata dictionary to check for guardrails

    """
    from litellm.proxy.utils import premium_user_check

    configured_guardrails: Final = tuple(
        metadata["guardrails"]
        for metadata in (key_metadata, team_metadata, project_metadata)
        if metadata and isinstance(metadata.get("guardrails"), list) and len(metadata["guardrails"]) > 0
    )
    if configured_guardrails:
        premium_user_check()
        data[metadata_variable_name]["guardrails"] = merged_guardrail_entries(*configured_guardrails)


_add_guardrails_from_key_or_team_metadata: Final = add_guardrails_from_key_or_team_metadata


def _add_guardrails_from_policies_in_metadata(
    key_metadata: Mapping[str, object] | None,
    team_metadata: Mapping[str, object] | None,
    data: dict,
    metadata_variable_name: str,
    project_metadata: Mapping[str, object] | None = None,
) -> None:
    """
    Helper to resolve guardrails from policies attached to key/team/project metadata.

    This function:
    1. Gets policy names from key, team, and project metadata
    2. Resolves guardrails from those policies (including inheritance)
    3. Adds resolved guardrails to request metadata

    Args:
        key_metadata: The key metadata dictionary to check for policies
        team_metadata: The team metadata dictionary to check for policies
        data: The request data to update
        metadata_variable_name: The name of the metadata field in data
        project_metadata: The project metadata dictionary to check for policies
    """
    from litellm._logging import verbose_proxy_logger
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.proxy.policy_engine.policy_resolver import PolicyResolver
    from litellm.proxy.utils import premium_user_check
    from litellm.types.proxy.policy_engine import PolicyMatchContext

    # Collect policy names from key and team metadata
    policy_names: Final[set] = set()

    # Add key-level policies first
    if key_metadata and "policies" in key_metadata:
        if isinstance(key_metadata["policies"], list) and len(key_metadata["policies"]) > 0:
            premium_user_check()
            policy_names.update(key_metadata["policies"])

    # Add team-level policies
    if team_metadata and "policies" in team_metadata:
        if isinstance(team_metadata["policies"], list) and len(team_metadata["policies"]) > 0:
            premium_user_check()
            policy_names.update(team_metadata["policies"])

    # Add project-level policies
    if project_metadata and "policies" in project_metadata:
        if isinstance(project_metadata["policies"], list) and len(project_metadata["policies"]) > 0:
            premium_user_check()
            policy_names.update(project_metadata["policies"])

    if not policy_names:
        return

    verbose_proxy_logger.debug("Policy engine: resolving guardrails from key/team policies: %s", policy_names)

    # Check if policy registry is initialized
    registry: Final = get_policy_registry()
    if not registry.is_initialized():
        verbose_proxy_logger.debug("Policy engine not initialized, skipping policy resolution from metadata")
        return

    # Build context for policy resolution (model from request data)
    context: Final = PolicyMatchContext(model=data.get("model"))

    # Get all policies from registry
    all_policies: Final = registry.get_all_policies()

    # Resolve guardrails from the specified policies
    resolved_guardrails: Final[set[str]] = set()
    for policy_name in policy_names:
        if registry.has_policy(policy_name):
            resolved_policy = PolicyResolver.resolve_policy_guardrails(
                policy_name=policy_name,
                policies=all_policies,
                context=context,
            )
            resolved_guardrails.update(resolved_policy.guardrails)
            verbose_proxy_logger.debug(
                "Policy engine: resolved guardrails from policy '%s': %s", policy_name, resolved_policy.guardrails
            )
        else:
            verbose_proxy_logger.warning("Policy engine: policy '%s' not found in registry", policy_name)

    if not resolved_guardrails:
        return

    # Add resolved guardrails to request metadata
    if metadata_variable_name not in data:
        data[metadata_variable_name] = {}

    existing_guardrails: Final = data[metadata_variable_name].get("guardrails", [])
    data[metadata_variable_name]["guardrails"] = merged_guardrail_entries(
        existing_guardrails if isinstance(existing_guardrails, list) else (), resolved_guardrails
    )

    # Store applied policies in metadata for tracking
    if "applied_policies" not in data[metadata_variable_name]:
        data[metadata_variable_name]["applied_policies"] = []
    data[metadata_variable_name]["applied_policies"].extend(list(policy_names))

    verbose_proxy_logger.debug(
        "Policy engine: added guardrails from key/team policies to request metadata: %s", list(resolved_guardrails)
    )


def _guardrail_entry_names(entry: object) -> tuple[str, ...]:
    if isinstance(entry, str):
        return (entry,)
    if isinstance(entry, dict):
        keys: Final = cast("dict[object, object]", entry)  # cast-ok: keys are narrowed to str below
        return tuple(key for key in keys if isinstance(key, str))
    return ()


def _guardrail_names(bucket: object) -> frozenset[str]:
    fields: Final = as_str_mapping(bucket)
    entries: Final = as_object_list(fields.get("guardrails")) if fields is not None else None
    return frozenset(itertools.chain.from_iterable(_guardrail_entry_names(entry) for entry in entries or ()))


def _directly_enabled_guardrail_names(data: Mapping[str, object]) -> frozenset[str]:
    """Guardrails the key, team, project, or request enabled by name, as the request buckets list them right now."""
    return (
        _guardrail_names(data) | _guardrail_names(data.get("metadata")) | _guardrail_names(data.get("litellm_metadata"))
    )


def directly_enabled_guardrails(
    user_api_key_dict: UserAPIKeyAuth, request_guardrails: Sequence[object] = ()
) -> frozenset[str]:
    """Guardrails the key, team, project, or request enables by name, for a caller whose request bucket already
    holds the guardrails policies added and so can no longer tell the two apart."""
    auth_buckets: Final = ("metadata", "team_metadata", "project_metadata")
    sources: Final[tuple[object, ...]] = (
        *(getattr(user_api_key_dict, field, None) for field in auth_buckets),
        {"guardrails": list(request_guardrails)},
    )
    return frozenset(itertools.chain.from_iterable(_guardrail_names(source) for source in sources))


def add_guardrails_from_auth_metadata(
    user_api_key_dict: UserAPIKeyAuth,
    data: dict[str, object],  # mutable-ok: writes guardrails into the live request dict, same contract as helpers
    metadata_variable_name: str,
) -> frozenset[str]:
    """
    Resolve key, team, and project guardrails, direct and via policies, onto the request metadata.

    Returns the guardrails enabled by name, read before the key, team, and project policies add theirs.
    """
    add_guardrails_from_key_or_team_metadata(
        key_metadata=user_api_key_dict.metadata,
        team_metadata=user_api_key_dict.team_metadata,
        project_metadata=user_api_key_dict.project_metadata,
        data=data,
        metadata_variable_name=metadata_variable_name,
    )
    directly_enabled: Final = _directly_enabled_guardrail_names(data)
    _add_guardrails_from_policies_in_metadata(
        key_metadata=user_api_key_dict.metadata,
        team_metadata=user_api_key_dict.team_metadata,
        project_metadata=user_api_key_dict.project_metadata,
        data=data,
        metadata_variable_name=metadata_variable_name,
    )
    return directly_enabled


async def move_guardrails_to_metadata(
    data: dict,
    _metadata_variable_name: str,
    user_api_key_dict: UserAPIKeyAuth,
):
    """
    Helper to add guardrails from request to metadata

    - If guardrails set on API Key metadata then sets guardrails on request metadata
    - If guardrails not set on API key, then checks request metadata
    - Adds guardrails from policies attached to key/team metadata
    - Adds guardrails from policy engine based on team/key/model context
    - Moves include_guardrail_response into request metadata before provider dispatch
    """
    if "include_guardrail_response" in data:
        data[_metadata_variable_name]["include_guardrail_response"] = data.pop("include_guardrail_response") is True

    # Early-out: skip all guardrails processing when nothing is configured
    key_metadata: Final = user_api_key_dict.metadata
    team_metadata: Final = user_api_key_dict.team_metadata
    project_metadata: Final = user_api_key_dict.project_metadata or {}

    has_key_config: Final = key_metadata and ("guardrails" in key_metadata or "policies" in key_metadata)
    has_team_config: Final = team_metadata and ("guardrails" in team_metadata or "policies" in team_metadata)
    has_project_config = project_metadata and ("guardrails" in project_metadata or "policies" in project_metadata)
    has_request_config: Final = "guardrails" in data or "guardrail_config" in data or "policies" in data

    # Only check policy engine if no local config (avoid import + registry lookup)
    if not (has_key_config or has_team_config or has_project_config or has_request_config):
        from litellm.proxy.policy_engine.policy_registry import get_policy_registry

        if not get_policy_registry().is_initialized():
            # Nothing configured anywhere - clean up request body fields and return
            data.pop("policies", None)
            return

    directly_enabled_guardrails: Final = add_guardrails_from_auth_metadata(
        user_api_key_dict=user_api_key_dict,
        data=data,  # pyright: ignore[reportUnknownArgumentType]  # request data retains a legacy dynamic shape
        metadata_variable_name=_metadata_variable_name,
    )

    #########################################################################################
    # Add guardrails from policy engine based on team/key/model context
    #########################################################################################
    await add_guardrails_from_policy_engine(
        data=data,
        metadata_variable_name=_metadata_variable_name,
        user_api_key_dict=user_api_key_dict,
        directly_enabled_guardrails=directly_enabled_guardrails,
    )

    #########################################################################################
    # User's might send "guardrails" in the request body, we need to add them to the request metadata.
    # Since downstream logic requires "guardrails" to be in the request metadata
    #########################################################################################
    if "guardrails" in data:
        request_body_guardrails: Final = data.pop("guardrails")
        if "guardrails" in data[_metadata_variable_name] and isinstance(
            data[_metadata_variable_name]["guardrails"], list
        ):
            data[_metadata_variable_name]["guardrails"].extend(request_body_guardrails)
        else:
            data[_metadata_variable_name]["guardrails"] = request_body_guardrails

    #########################################################################################
    if "guardrail_config" in data:
        request_body_guardrail_config: Final = data.pop("guardrail_config")
        if "guardrail_config" in data[_metadata_variable_name] and isinstance(
            data[_metadata_variable_name]["guardrail_config"], dict
        ):
            data[_metadata_variable_name]["guardrail_config"].update(request_body_guardrail_config)
        else:
            data[_metadata_variable_name]["guardrail_config"] = request_body_guardrail_config


def _is_policy_version_id(s: str) -> bool:
    """Return True if string is a policy version ID (starts with policy_<uuid> prefix)."""
    from litellm.proxy.policy_engine.policy_registry import POLICY_VERSION_ID_PREFIX

    return isinstance(s, str) and s.startswith(POLICY_VERSION_ID_PREFIX)


def _extract_policy_id(s: str) -> str | None:
    """Extract raw UUID from policy_<uuid> string, or None if not a valid version ID."""
    from litellm.proxy.policy_engine.policy_registry import POLICY_VERSION_ID_PREFIX

    if not _is_policy_version_id(s):
        return None
    return s[len(POLICY_VERSION_ID_PREFIX) :].strip() or None


def _match_and_track_policies(
    data: dict[str, object],
    context: "PolicyMatchContext",
    request_body_policies: Sequence[str],
    policies_override: dict[str, "Policy"] | None = None,
    attachment_registry_override: "AttachmentRegistry | None" = None,
    directly_enabled_guardrails: frozenset[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """
    Match policies via attachments and request body, track them in metadata.

    `directly_enabled_guardrails` is the set read before key, team, and project policies added theirs. Without
    it the request buckets are read as they are, for callers that resolve no such policies first.

    Returns:
        Tuple of (applied_policy_names, policy_reasons)
    """
    from litellm._logging import verbose_proxy_logger
    from litellm.proxy.common_utils.callback_utils import (
        add_policy_sources_to_metadata,
        add_policy_to_applied_policies_header,
    )
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_matcher import PolicyMatcher

    # Get matching policies via attachments (with match reasons for attribution)
    attachment_registry: Final = (
        attachment_registry_override if attachment_registry_override is not None else get_attachment_registry()
    )
    matches_with_reasons: Final = attachment_registry.get_attached_policies_with_reasons(
        context,
        PolicyMatcher.policy_applies(context, policies_override),
        PolicyMatcher.policy_hooks(policies_override),
        PolicyMatcher.pipeline_steps_any_of(
            _guardrail_names(data) | directly_enabled_guardrails
            if directly_enabled_guardrails is not None
            else _directly_enabled_guardrail_names(data),
            context,
            policies_override,
        ),
    )
    matching_policy_names: Final = [m["policy_name"] for m in matches_with_reasons]
    policy_reasons: Final = {m["policy_name"]: m["matched_via"] for m in matches_with_reasons}

    verbose_proxy_logger.debug("Policy engine: matched policies via attachments: %s", matching_policy_names)

    # Combine attachment-based policies with dynamic request body policies
    request_body_policies_list: Final = (
        tuple(request_body_policies) if request_body_policies and isinstance(request_body_policies, list) else ()
    )
    all_policy_names: Final = tuple(dict.fromkeys((*matching_policy_names, *request_body_policies_list)))
    if request_body_policies_list:
        verbose_proxy_logger.debug("Policy engine: added dynamic policies from request body: %s", request_body_policies)

    if not all_policy_names:
        return [], {}

    # Filter to only policies whose conditions match the context
    applied_policy_names: Final = PolicyMatcher.get_policies_with_matching_conditions(
        policy_names=list(all_policy_names),
        context=context,
        policies=policies_override,
    )

    verbose_proxy_logger.debug("Policy engine: applied policies (conditions matched): %s", applied_policy_names)

    # Track applied policies in metadata for response headers
    for policy_name in applied_policy_names:
        add_policy_to_applied_policies_header(request_data=data, policy_name=policy_name)

    # Track policy attribution sources for x-litellm-policy-sources header
    applied_reasons: Final = {name: policy_reasons[name] for name in applied_policy_names if name in policy_reasons}
    add_policy_sources_to_metadata(request_data=data, policy_sources=applied_reasons)

    return applied_policy_names, policy_reasons


def _apply_resolved_guardrails_to_metadata(
    data: dict,
    metadata_variable_name: str,
    context: "PolicyMatchContext",
    policy_names: list[str] | None = None,
    policies: dict[str, "Policy"] | None = None,
) -> None:
    """Apply resolved guardrails and pipelines to request metadata."""
    from litellm._logging import verbose_proxy_logger
    from litellm.proxy.policy_engine.policy_resolver import PolicyResolver

    # Resolve guardrails from matching policies
    resolved_guardrails: Final = PolicyResolver.resolve_guardrails_for_context(
        context=context,
        policies=policies,
        policy_names=policy_names,
    )

    verbose_proxy_logger.debug("Policy engine: resolved guardrails: %s", resolved_guardrails)

    # Resolve pipelines from matching policies
    pipelines: Final = PolicyResolver.resolve_pipelines_for_context(
        context=context,
        policies=policies,
        policy_names=policy_names,
    )

    # Add resolved guardrails to request metadata
    if metadata_variable_name not in data:
        data[metadata_variable_name] = {}

    # Record the pipelines and the guardrails they step; the hook loops skip those per pipeline mode
    if pipelines:
        pipeline_managed_guardrails: Final = PolicyResolver.get_pipeline_managed_guardrails(pipelines)
        data[metadata_variable_name]["_guardrail_pipelines"] = pipelines
        data[metadata_variable_name]["_pipeline_managed_guardrails"] = pipeline_managed_guardrails
        verbose_proxy_logger.debug(
            "Policy engine: resolved %s pipeline(s), managed guardrails: %s",
            len(pipelines),
            pipeline_managed_guardrails,
        )

    if not resolved_guardrails and not pipelines:
        return

    existing_guardrails: Final = data[metadata_variable_name].get("guardrails", [])
    existing_guardrails_list: Final = (
        _REQUEST_ENTRIES.validate_python(existing_guardrails) if isinstance(existing_guardrails, list) else ()
    )

    combined: Final = merged_guardrail_entries(existing_guardrails_list, resolved_guardrails)
    data[metadata_variable_name]["guardrails"] = combined

    verbose_proxy_logger.debug("Policy engine: added guardrails to request metadata: %s", combined)


def _policy_match_tags(request_data: Mapping[str, object], metadata_variable_name: str) -> list[str] | None:
    from litellm.proxy.common_utils.http_parsing_utils import get_tags_from_request_body
    from litellm.router_strategy.tag_based_routing import without_baggage_mapped_tags

    tags: Final = without_baggage_mapped_tags(
        get_tags_from_request_body(request_data), request_data.get(metadata_variable_name)
    )
    return list(tags) if tags else None


def policy_match_context(
    data: Mapping[str, object], metadata_variable_name: str, user_api_key_dict: UserAPIKeyAuth
) -> "PolicyMatchContext":
    """The team, key, model and tags of a request that policy attachments are matched against."""
    from litellm.types.proxy.policy_engine import PolicyMatchContext

    _team_alias: Final = user_api_key_dict.team_alias
    _key_alias: Final = user_api_key_dict.key_alias
    return PolicyMatchContext.model_validate(
        {
            "team_alias": _team_alias if isinstance(_team_alias, str) else None,
            "key_alias": _key_alias if isinstance(_key_alias, str) else None,
            "model": data.get("model"),
            "tags": _policy_match_tags(data, metadata_variable_name),
        }
    )


async def add_guardrails_from_policy_engine(
    data: dict[str, object],  # mutable-ok: pops the request's policies and records the resolved guardrails in place
    metadata_variable_name: str,
    user_api_key_dict: UserAPIKeyAuth,
    directly_enabled_guardrails: frozenset[str] | None = None,
) -> None:
    """
    Add guardrails from the policy engine based on request context.

    This function:
    1. Extracts "policies" from request body (if present) for dynamic policy application
    2. Supports policy_<uuid> in policies to execute a specific version (e.g. published)
    3. Gets matching policies based on team_alias, key_alias, and model (via attachments)
    4. Combines dynamic policies with attachment-based policies
    5. Resolves guardrails from all policies (including inheritance)
    6. Adds guardrails to request metadata
    7. Tracks applied policies in metadata for response headers
    8. Removes "policies" from request body so it's not forwarded to LLM provider

    Args:
        data: The request data to update
        metadata_variable_name: The name of the metadata field in data
        user_api_key_dict: The user's API key authentication info
        directly_enabled_guardrails: Guardrails enabled by name, read before key, team, and project policies
            added theirs. Without it the request buckets are read as they are
    """
    from litellm._logging import verbose_proxy_logger
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry

    # Extract dynamic policies from request body (if present)
    request_body_policies_raw: Final = data.pop("policies", None)

    registry: Final = get_policy_registry()
    verbose_proxy_logger.debug(
        "Policy engine: registry initialized=%s, policy_count=%s",
        registry.is_initialized(),
        len(registry.get_all_policies()),
    )
    if not registry.is_initialized():
        verbose_proxy_logger.debug("Policy engine not initialized, skipping policy matching")
        return

    context: Final = policy_match_context(data, metadata_variable_name, user_api_key_dict)

    verbose_proxy_logger.debug(
        "Policy engine: matching policies for context team_alias=%s, key_alias=%s, model=%s, tags=%s",
        context.team_alias,
        context.key_alias,
        context.model,
        context.tags,
    )

    # Separate policy names from policy version IDs (policy_<uuid>)
    request_body_names: Final[list[str]] = []
    request_body_version_ids: Final[list[str]] = []
    if request_body_policies_raw and isinstance(request_body_policies_raw, list):
        for item in request_body_policies_raw:
            if not isinstance(item, str):
                continue
            if _is_policy_version_id(item):
                policy_id = _extract_policy_id(item)
                if policy_id:
                    request_body_version_ids.append(policy_id)
            else:
                request_body_names.append(item)

    # Resolve policy versions by ID from in-memory cache (populated by sync job; no DB in hot path)
    merged_policies: Final[dict[str, Policy]] = dict(registry.get_all_policies())
    fetched_policy_names: Final[list[str]] = []
    for policy_id in request_body_version_ids:
        result = registry.get_policy_by_id_for_request(policy_id=policy_id)
        if result is not None:
            pname, policy = result
            merged_policies[pname] = policy
            fetched_policy_names.append(pname)
            verbose_proxy_logger.debug("Policy engine: loaded version by ID policy_%s -> %s", policy_id, pname)
        else:
            verbose_proxy_logger.debug("Policy engine: policy version %s not found in cache, skipping", policy_id)

    # Build request body list: names + policy names from fetched versions
    request_body_policies: Final = request_body_names + fetched_policy_names

    # Match and track policies (with merged_policies when we have version overrides)
    applied_policy_names, _ = _match_and_track_policies(
        data,
        context,
        request_body_policies,
        policies_override=merged_policies if request_body_version_ids else None,
        directly_enabled_guardrails=directly_enabled_guardrails,
    )

    # Resolve and apply guardrails. Use applied_policy_names so request-body policies
    # (names + version IDs) are included. Use merged_policies when we have version overrides.
    _apply_resolved_guardrails_to_metadata(
        data,
        metadata_variable_name,
        context,
        policy_names=applied_policy_names if applied_policy_names else None,
        policies=merged_policies if request_body_version_ids else None,
    )


_ANTHROPIC_API_HEADER_PROVIDERS: Final = ",".join(
    (
        LlmProviders.ANTHROPIC.value,
        LlmProviders.ANTHROPIC_GOOGLE_CLOUD.value,
        LlmProviders.BEDROCK.value,
        LlmProviders.BEDROCK_MANTLE.value,
        LlmProviders.VERTEX_AI.value,
    )
)
_NATIVE_MESSAGES_ANTHROPIC_API_HEADER_PROVIDERS: Final = ",".join(
    (
        LlmProviders.AZURE_AI.value,
        LlmProviders.DATABRICKS.value,
        LlmProviders.OPENCODE.value,
        LlmProviders.OPENCODE_GO.value,
    )
)
_ANTHROPIC_OAUTH_CREDENTIAL_PROVIDERS: Final = ",".join(sorted(ANTHROPIC_OAUTH_FORWARD_PROVIDERS))
_CHATGPT_OAUTH_CREDENTIAL_PROVIDERS: Final = LlmProviders.CHATGPT.value
_PROVIDERS_A_CALLER_API_KEY_AUTHENTICATES: Final = frozenset(
    (
        LlmProviders.ANTHROPIC.value,
        LlmProviders.AZURE_AI.value,
        LlmProviders.BEDROCK.value,
        LlmProviders.BEDROCK_MANTLE.value,
    )
)


def _is_filled_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _providers_on_caller_credentials(data: Mapping[str, object]) -> frozenset[str]:
    return _PROVIDERS_A_CALLER_API_KEY_AUTHENTICATES if _is_filled_string(data.get("api_key")) else frozenset()


def _anthropic_bearer_oauth_credentials(headers: object) -> tuple[str, ...]:
    return tuple(
        value
        for name, value in _request_fields(headers).items()
        if name.lower() == "authorization" and isinstance(value, str) and anthropic_oauth_token_from_header(value)
    )


def anthropic_user_profile_id_in_headers(params: Mapping[str, object]) -> str | None:
    for field in ("extra_headers", "headers"):
        for name, value in reversed(tuple(_request_fields(params.get(field)).items())):
            if name.lower() == ANTHROPIC_USER_PROFILE_ID_HEADER and isinstance(value, str):
                return value
    return None


def _user_profile_id_body_field(fields: Mapping[str, object]) -> str | None:
    values: Final = (
        fields.get("user_profile_id"),
        _request_fields(fields.get("additionalModelRequestFields")).get("user_profile_id"),
    )
    return next((value for value in values if isinstance(value, str) and value), None)


def _caller_anthropic_user_profile_id(params: Mapping[str, object]) -> str | None:
    return (
        anthropic_user_profile_id_in_headers(params)
        or _user_profile_id_body_field(params)
        or _user_profile_id_body_field(_request_fields(params.get("extra_body")))
    )


def _user_profile_id_header(
    providers: frozenset[str], user_profile_id: str | None, yields_to_configured: bool = False
) -> ProviderSpecificHeader:
    return ProviderSpecificHeader(
        custom_llm_provider=",".join(sorted(providers)),
        extra_headers={ANTHROPIC_USER_PROFILE_ID_HEADER: user_profile_id} if user_profile_id and providers else {},
        user_profile_id_models_only=True,
        yields_to_configured=yields_to_configured,
    )


_CREDENTIAL_HEADERS_MESSAGES_SENDS_OVER_A_CALLER_KEY: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        LlmProviders.ANTHROPIC.value: ("authorization", "x-api-key"),
        LlmProviders.AZURE_AI.value: ("authorization", "x-api-key", "api-key"),
        LlmProviders.BEDROCK.value: ("authorization", "x-api-key", "api-key"),
        LlmProviders.BEDROCK_MANTLE.value: ("authorization", "x-api-key", "api-key"),
    }
)
_CREDENTIAL_HEADERS_CHAT_SENDS_BESIDE_OR_OVER_A_CALLER_KEY: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        LlmProviders.ANTHROPIC.value: ("authorization",),
        LlmProviders.AZURE_AI.value: ("authorization", "x-api-key"),
    }
)


def _pin_where_a_configured_credential_authenticates(
    providers: frozenset[str],
    user_profile_id: str | None,
    credential_headers: tuple[str, ...],
    native_anthropic_messages_only: bool,
) -> ProviderSpecificHeader:
    return ProviderSpecificHeader(
        custom_llm_provider=",".join(sorted(providers)),
        extra_headers={ANTHROPIC_USER_PROFILE_ID_HEADER: user_profile_id} if user_profile_id and providers else {},
        user_profile_id_models_only=True,
        native_anthropic_messages_only=native_anthropic_messages_only,
        configured_credential_headers=credential_headers,
    )


_CALLER_PROVIDER_SPECIFIC_HEADERS: Final[
    TypeAdapter[ProviderSpecificHeader | Sequence[ProviderSpecificHeader] | None]
] = TypeAdapter(ProviderSpecificHeader | Sequence[ProviderSpecificHeader] | None)
_CALLER_PROVIDER_SPECIFIC_HEADER: Final = TypeAdapter(ProviderSpecificHeader)


_CALLER_CREDENTIAL_HEADERS_A_PIN_REPLACES: Final = frozenset(("authorization", "x-api-key", "api-key"))


def _caller_entries_beside_the_proxys(
    providers: frozenset[str], entry: ProviderSpecificHeader, pinned: bool
) -> tuple[ProviderSpecificHeader, ...]:
    replaced: Final = frozenset(
        (ANTHROPIC_USER_PROFILE_ID_HEADER, *(_CALLER_CREDENTIAL_HEADERS_A_PIN_REPLACES if pinned else ()))
    )
    scoped: Final = tuple(provider.strip() for provider in entry["custom_llm_provider"].split(",") if provider.strip())
    groups: Final = (
        (tuple(provider for provider in scoped if provider not in providers), entry["extra_headers"]),
        (
            tuple(provider for provider in scoped if provider in providers),
            {name: value for name, value in entry["extra_headers"].items() if name.lower() not in replaced},
        ),
    )
    return tuple(
        _CALLER_PROVIDER_SPECIFIC_HEADER.validate_python(
            {**entry, "custom_llm_provider": ",".join(group), "extra_headers": headers}
        )
        for group, headers in groups
        if group and headers
    )


def _caller_entries_beside_the_proxys_entries(
    providers: frozenset[str], provider_specific_header: object, pinned: bool
) -> tuple[ProviderSpecificHeader, ...]:
    try:
        validated: Final = _CALLER_PROVIDER_SPECIFIC_HEADERS.validate_python(provider_specific_header)
    except PydanticValidationError:
        return ()
    entries: Final = (validated,) if isinstance(validated, dict) else tuple(validated or ())
    return tuple(
        itertools.chain.from_iterable(_caller_entries_beside_the_proxys(providers, entry, pinned) for entry in entries)
    )


def _caller_profile_unless_a_configured_credential_authenticates(
    providers: frozenset[str],
    caller_profile: str | None,
    credential_headers: tuple[str, ...],
    native_anthropic_messages: bool,
) -> ProviderSpecificHeader:
    return ProviderSpecificHeader(
        custom_llm_provider=",".join(sorted(providers)),
        extra_headers={ANTHROPIC_USER_PROFILE_ID_HEADER: caller_profile} if caller_profile and providers else {},
        user_profile_id_models_only=True,
        native_anthropic_messages_only=native_anthropic_messages,
        non_native_anthropic_messages_only=not native_anthropic_messages,
        configured_credential_headers=credential_headers,
        without_configured_credential=True,
    )


def _profile_by_which_oauth_token_is_sent(
    providers: frozenset[str],
    user_profile_id: str | None,
    caller_credentials: tuple[str, ...],
    sends_the_callers_token: bool,
    yields_to_configured: bool = False,
) -> ProviderSpecificHeader:
    return ProviderSpecificHeader(
        custom_llm_provider=",".join(sorted(providers)),
        extra_headers={ANTHROPIC_USER_PROFILE_ID_HEADER: user_profile_id} if user_profile_id and providers else {},
        user_profile_id_models_only=True,
        yields_to_configured=yields_to_configured,
        configured_credential_headers=("authorization",),
        configured_credential_prefix=f"Bearer {ANTHROPIC_OAUTH_TOKEN_PREFIX}",
        caller_credentials=caller_credentials,
        without_configured_credential=sends_the_callers_token,
    )


_OPENCODE_PROVIDERS: Final = ",".join((LlmProviders.OPENCODE.value, LlmProviders.OPENCODE_GO.value))


def forwarded_client_headers_stamp(
    headers: object, *, forwarded_globally: bool, forwarded_for_model_group: bool
) -> Mapping[str, object] | None:
    """The record of the ``headers`` the proxy forwarded from the client, so a router fallback can tell them from
    headers a caller or a later hook set. None when the proxy forwarded none."""
    forwarded: Final = as_str_mapping(headers)
    if not (forwarded_globally or forwarded_for_model_group) or forwarded is None:
        return None
    return ForwardedClientHeaders.of(forwarded, model_group_scoped=not forwarded_globally).model_dump()


def add_provider_specific_headers_to_request(
    data: dict[str, object],
    headers: Mapping[str, str],
    user_profile_id: str | None = None,
    caller_user_profile_id: str | None = None,
    forwards_client_user_profile_id: bool = False,
) -> bool:
    from litellm.llms.anthropic.common_utils import is_anthropic_oauth_key
    from litellm.llms.chatgpt.common_utils import select_chatgpt_client_credential_headers
    from litellm.llms.github_copilot.common_utils import copilot_supported_anthropic_betas

    anthropic_api_headers: Final = {header: headers[header] for header in ANTHROPIC_API_HEADERS if header in headers}
    caller_beta: Final = anthropic_api_headers.get("anthropic-beta")
    copilot_beta: Final = None if caller_beta is None else copilot_supported_anthropic_betas(caller_beta)
    copilot_anthropic_api_headers: Final = {
        **{header: value for header, value in anthropic_api_headers.items() if header != "anthropic-beta"},
        **({"anthropic-beta": copilot_beta} if copilot_beta is not None else {}),
    }
    anthropic_oauth_credential_headers: Final = {
        header: value
        for header, value in headers.items()
        if header.lower() == "authorization" and is_anthropic_oauth_key(value)
    }
    chatgpt_oauth_credential_headers: Final = dict(select_chatgpt_client_credential_headers(headers))
    request_fields: Final = _REQUEST_FIELDS.validate_python(data)
    caller_bearer_oauth_credentials: Final = tuple(
        itertools.chain.from_iterable(
            map(
                _anthropic_bearer_oauth_credentials,
                (headers, request_fields.get("extra_headers"), request_fields.get("headers")),
            )
        )
    )
    caller_api_key: Final = request_fields.get("api_key")
    sends_anthropic_oauth: Final = bool(caller_bearer_oauth_credentials) or (
        isinstance(caller_api_key, str) and caller_api_key.startswith(ANTHROPIC_OAUTH_TOKEN_PREFIX)
    )
    caller_oauth_providers: Final = ANTHROPIC_OAUTH_FORWARD_PROVIDERS if sends_anthropic_oauth else frozenset[str]()
    caller_api_key_providers: Final = _providers_on_caller_credentials(request_fields)
    caller_key_only_providers: Final = caller_api_key_providers - caller_oauth_providers
    caller_credential_providers: Final = caller_oauth_providers | caller_api_key_providers
    caller_profile: Final = headers.get(ANTHROPIC_USER_PROFILE_ID_HEADER, caller_user_profile_id)
    client_profile: Final = headers.get(ANTHROPIC_USER_PROFILE_ID_HEADER) if forwards_client_user_profile_id else None

    typesafe_danger_zone_headers: Final = {
        header: value
        for header, value in headers.items()
        if header.lower().startswith(TYPESAFE_DANGER_ZONE_HEADER_PREFIX)
    }
    opencode_session_headers: Final = {
        header: value for header, value in headers.items() if header.lower() == "x-opencode-session" and value.strip()
    }

    scoped_headers: Final = [
        scoped_header
        for scoped_header in (
            ProviderSpecificHeader(
                custom_llm_provider=_ANTHROPIC_API_HEADER_PROVIDERS, extra_headers=anthropic_api_headers
            ),
            ProviderSpecificHeader(
                custom_llm_provider=_NATIVE_MESSAGES_ANTHROPIC_API_HEADER_PROVIDERS,
                extra_headers=anthropic_api_headers,
                native_anthropic_messages_only=True,
            ),
            _user_profile_id_header(
                ANTHROPIC_USER_PROFILE_ID_PROVIDERS - caller_credential_providers,
                user_profile_id or client_profile,
                yields_to_configured=user_profile_id is None,
            ),
            *(
                _caller_profile_unless_a_configured_credential_authenticates(
                    frozenset((provider,)) & caller_key_only_providers,
                    caller_profile,
                    credential_headers,
                    native_anthropic_messages=True,
                )
                for provider, credential_headers in _CREDENTIAL_HEADERS_MESSAGES_SENDS_OVER_A_CALLER_KEY.items()
            ),
            *(
                _caller_profile_unless_a_configured_credential_authenticates(
                    frozenset((provider,)) & caller_key_only_providers,
                    caller_profile,
                    _CREDENTIAL_HEADERS_CHAT_SENDS_BESIDE_OR_OVER_A_CALLER_KEY.get(provider, ()),
                    native_anthropic_messages=False,
                )
                for provider in sorted(_PROVIDERS_A_CALLER_API_KEY_AUTHENTICATES)
            ),
            _profile_by_which_oauth_token_is_sent(
                caller_oauth_providers, caller_profile, caller_bearer_oauth_credentials, sends_the_callers_token=True
            ),
            *(
                _pin_where_a_configured_credential_authenticates(
                    frozenset((provider,)) & caller_key_only_providers,
                    user_profile_id or client_profile,
                    credential_headers,
                    native_anthropic_messages_only=True,
                )
                for provider, credential_headers in _CREDENTIAL_HEADERS_MESSAGES_SENDS_OVER_A_CALLER_KEY.items()
            ),
            *(
                _pin_where_a_configured_credential_authenticates(
                    frozenset((provider,)) & caller_key_only_providers,
                    user_profile_id or client_profile,
                    credential_headers,
                    native_anthropic_messages_only=False,
                )
                for provider, credential_headers in _CREDENTIAL_HEADERS_CHAT_SENDS_BESIDE_OR_OVER_A_CALLER_KEY.items()
            ),
            _profile_by_which_oauth_token_is_sent(
                caller_oauth_providers,
                user_profile_id or client_profile,
                caller_bearer_oauth_credentials,
                sends_the_callers_token=False,
                yields_to_configured=user_profile_id is None,
            ),
            ProviderSpecificHeader(
                custom_llm_provider=LlmProviders.GITHUB_COPILOT.value,
                extra_headers=copilot_anthropic_api_headers,
                native_anthropic_messages_only=True,
            ),
            ProviderSpecificHeader(
                custom_llm_provider=_ANTHROPIC_OAUTH_CREDENTIAL_PROVIDERS,
                extra_headers=anthropic_oauth_credential_headers,
            ),
            ProviderSpecificHeader(
                custom_llm_provider=LlmProviders.TYPESAFE.value, extra_headers=typesafe_danger_zone_headers
            ),
            ProviderSpecificHeader(custom_llm_provider=_OPENCODE_PROVIDERS, extra_headers=opencode_session_headers),
            ProviderSpecificHeader(
                custom_llm_provider=_CHATGPT_OAUTH_CREDENTIAL_PROVIDERS,
                extra_headers=chatgpt_oauth_credential_headers,
            ),
        )
        if scoped_header["extra_headers"]
    ]

    kept_headers: Final = [
        *(
            _caller_entries_beside_the_proxys_entries(
                ANTHROPIC_USER_PROFILE_ID_PROVIDERS,
                request_fields.get("provider_specific_header"),
                pinned=user_profile_id is not None,
            )
            if all(scoped_header.get("user_profile_id_models_only") for scoped_header in scoped_headers)
            else ()
        ),
        *scoped_headers,
    ]
    if scoped_headers:
        data["provider_specific_header"] = kept_headers[0] if len(kept_headers) == 1 else kept_headers
    return any(
        anthropic_oauth_token_from_header(value) is not None for value in anthropic_oauth_credential_headers.values()
    )


def _add_otel_traceparent_to_data(data: dict[str, object], request: Request):
    from litellm.proxy.proxy_server import open_telemetry_logger

    if data is None:
        return
    if open_telemetry_logger is None:
        # if user is not use OTEL don't send extra_headers
        # relevant issue: https://github.com/BerriAI/litellm/issues/4448
        return

    if litellm.forward_traceparent_to_llm_provider is True:
        if request.headers:
            if "traceparent" in request.headers:
                # we want to forward this to the LLM Provider
                # Relevant issue: https://github.com/BerriAI/litellm/issues/4419
                # pass this in extra_headers
                if "extra_headers" not in data or (not data["extra_headers"] and data["extra_headers"] != {}):
                    data["extra_headers"] = {}
                extra_headers: Final[object] = data["extra_headers"]
                if isinstance(extra_headers, dict) and "traceparent" not in extra_headers:
                    extra_headers["traceparent"] = request.headers["traceparent"]
