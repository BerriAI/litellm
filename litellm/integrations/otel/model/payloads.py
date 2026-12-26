"""Typed span-data inputs: frozen dataclasses the engine and mappers consume."""

from __future__ import annotations

import json
import traceback
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final, Literal, Protocol, cast
from urllib.parse import urlsplit

from openai.types.responses.response_function_web_search import ResponseFunctionWebSearch
from pydantic import BaseModel, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm.constants import REDACTED_BY_LITELLM
from litellm.integrations.otel.model.metadata import (
    RequestContext,
    RequestIdentity,
    allowlisted_metadata,
    exported_request_metadata,
)
from litellm.integrations.otel.model.semconv import (
    ExceptionEvent,
    GenAIOperation,
    GenAIOutputType,
    MCPMethod,
    resolve_operation,
    resolve_output_type,
    resolve_provider,
)
from litellm.integrations.otel.model.trace_controls import TraceControls
from litellm.integrations.otel.model.utils import (
    as_bool,
    as_float,
    as_int,
    as_str,
    as_str_mapping,
    as_str_tuple,
)
from litellm.integrations.otel.routing import RoutingAttributeValue, routing_decision_attributes
from litellm.litellm_core_utils.core_helpers import SupportsGet, as_object_list, iter_items, json_contains, require_get
from litellm.litellm_core_utils.provider_error_fields import (
    redact_prompt_fields_from_provider_error,
    redact_prompt_leaks_in_error_string,
)
from litellm.types.llms.anthropic import claude_hosted_web_tool_call
from litellm.types.logged_response import (
    LoggedChatResponse,
    LoggedEmbeddingResponse,
    LoggedImageResponse,
    LoggedItemsResponse,
    LoggedOtherResponse,
    LoggedRerankResponse,
    LoggedTextResponse,
    parse_logged_response,
)

# ``RequestIdentity`` and the request-metadata translation now live in
# :mod:`metadata`; re-exported here so existing ``model.payloads`` imports keep
# resolving it.
__all__ = [
    "GuardrailSpanData",
    "LLMCallSpanData",
    "LLMCost",
    "LLMRequestParams",
    "LLMUsage",
    "MCPListToolsSpanData",
    "MCPToolCallSpanData",
    "ProxyRequestSpanData",
    "RequestContext",
    "RequestIdentity",
    "ServerInfo",
    "ServiceSpanData",
    "SpanError",
    "ToolDefinition",
    "is_mcp_list_tools",
    "is_mcp_tool_call",
]

if TYPE_CHECKING:
    from litellm.types.services import ServiceLoggerPayload
    from litellm.types.utils import (
        StandardLoggingGuardrailInformation,
        StandardLoggingPayload,
    )

_EMPTY_METADATA: Final[Mapping[str, str]] = MappingProxyType({})


# --- typed sub-structures ---------------------------------------------------- #


def _cache_token_value(*values: object) -> int | None:
    explicit_zero = False
    invalid_before_zero = False
    for raw_value in values:
        if raw_value is None:
            continue
        if isinstance(raw_value, bool):
            parsed = None
        else:
            try:
                parsed = as_int(raw_value)
            except (OverflowError, ValueError):
                parsed = None
        if parsed is None:
            if not explicit_zero:
                invalid_before_zero = True
        elif parsed > 0:
            return parsed
        elif parsed == 0:
            explicit_zero = True
        elif not explicit_zero:
            invalid_before_zero = True
    return 0 if explicit_zero and not invalid_before_zero else None


@dataclass(frozen=True)
class LLMRequestParams:
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    max_tokens: int | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    stop_sequences: tuple[str, ...] | None = None
    seed: int | None = None

    @classmethod
    def from_model_parameters(cls, params: Mapping[str, object]) -> LLMRequestParams:
        max_tokens = as_int(params.get("max_tokens"))
        if max_tokens is None:
            max_tokens = as_int(params.get("max_completion_tokens"))
        return cls(
            temperature=as_float(params.get("temperature")),
            top_p=as_float(params.get("top_p")),
            top_k=as_int(params.get("top_k")),
            max_tokens=max_tokens,
            frequency_penalty=as_float(params.get("frequency_penalty")),
            presence_penalty=as_float(params.get("presence_penalty")),
            stop_sequences=as_str_tuple(params.get("stop")),
            seed=as_int(params.get("seed")),
        )


@dataclass(frozen=True)
class LLMUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    reasoning_tokens: int | None = None

    @property
    def uncached_input_tokens(self) -> int | None:
        if self.input_tokens is None:
            return None
        cached: Final = (self.cache_read_input_tokens or 0) + (self.cache_creation_input_tokens or 0)
        return max(self.input_tokens - cached, 0)

    @property
    def non_reasoning_output_tokens(self) -> int | None:
        if self.output_tokens is None:
            return None
        return max(self.output_tokens - (self.reasoning_tokens or 0), 0)

    @classmethod
    def from_standard_logging_payload(cls, payload: StandardLoggingPayload) -> LLMUsage:
        # Cache token counts only exist on the raw provider usage object under metadata
        metadata: Final[Mapping[str, object]] = payload.get("metadata") or {}
        usage_object: Final = _getter_or_empty(metadata.get("usage_object"), Mapping)
        prompt_details: Final = _getter_or_empty(usage_object.get("prompt_tokens_details"), Mapping)
        completion_details: Final = _getter_or_empty(usage_object.get("completion_tokens_details"), Mapping)
        return cls(
            input_tokens=as_int(payload.get("prompt_tokens")),
            output_tokens=as_int(payload.get("completion_tokens")),
            total_tokens=as_int(payload.get("total_tokens")),
            cache_creation_input_tokens=_cache_token_value(
                usage_object.get("cache_creation_input_tokens"),
                prompt_details.get("cache_write_tokens"),
                prompt_details.get("cache_creation_tokens"),
                prompt_details.get("cache_creation_input_tokens"),
            ),
            cache_read_input_tokens=_cache_token_value(
                usage_object.get("cache_read_input_tokens"),
                prompt_details.get("cached_tokens"),
                usage_object.get("prompt_cache_hit_tokens"),
            ),
            reasoning_tokens=_cache_token_value(completion_details.get("reasoning_tokens")),
        )


@dataclass(frozen=True)
class LLMCost:
    """Per-component cost breakdown, from the StandardLoggingPayload
    ``cost_breakdown`` (``litellm.types.utils.CostBreakdown``).

    Each field is the USD cost of one component, or ``None`` when the source did
    not report it — so the mapper omits absent components instead of emitting 0.
    The final (post-discount/post-margin) total is carried separately on
    ``LLMCallSpanData.response_cost``. Free-form ``additional_costs`` are not
    surfaced here: span attributes are scalar and there is no agreed key shape
    for them yet.
    """

    input: float | None = None
    output: float | None = None
    cache_read: float | None = None
    cache_creation: float | None = None
    tool_usage: float | None = None
    original: float | None = None
    discount_amount: float | None = None
    discount_percent: float | None = None
    margin_fixed_amount: float | None = None
    margin_percent: float | None = None
    margin_total_amount: float | None = None

    @classmethod
    def from_breakdown(cls, breakdown: Mapping[str, object] | None) -> LLMCost:
        b: Final = breakdown or {}
        return cls(
            input=as_float(b.get("input_cost")),
            output=as_float(b.get("output_cost")),
            cache_read=as_float(b.get("cache_read_cost")),
            cache_creation=as_float(b.get("cache_creation_cost")),
            tool_usage=as_float(b.get("tool_usage_cost")),
            original=as_float(b.get("original_cost")),
            discount_amount=as_float(b.get("discount_amount")),
            discount_percent=as_float(b.get("discount_percent")),
            margin_fixed_amount=as_float(b.get("margin_fixed_amount")),
            margin_percent=as_float(b.get("margin_percent")),
            margin_total_amount=as_float(b.get("margin_total_amount")),
        )


@dataclass(frozen=True)
class SpanError:
    error_type: str | None = None
    message: str | None = None
    code: str | None = None
    stack_trace: str | None = None
    llm_provider: str | None = None
    provider_specific_fields: str | None = None


@dataclass(frozen=True)
class ServerInfo:
    address: str | None = None
    port: int | None = None

    @classmethod
    def from_api_base(cls, api_base: str | None) -> ServerInfo | None:
        if not api_base:
            return None
        parsed: Final = urlsplit(api_base if "://" in api_base else f"//{api_base}")
        if not parsed.hostname:
            return None
        return cls(address=parsed.hostname, port=parsed.port)


@dataclass(frozen=True)
class GuardrailSpanData:
    guardrail_name: str
    mode: str | None = None
    status: str | None = None
    masked_entity_count: int | None = None
    provider: str | None = None
    action: str | None = None
    # The guardrail verdict / provider response (e.g. the moderation result),
    # JSON-serialized. This is the detail that belongs on the guardrail span.
    response_json: str | None = None
    violation_categories: tuple[str, ...] = ()
    confidence_score: float | None = None
    risk_score: float | None = None
    duration: float | None = None
    # Actual execution window (epoch seconds) from the logging entry, so the span
    # is placed when the guardrail really ran — a pre_call guardrail before the
    # LLM call — rather than at post-call emission time.
    start_time: float | None = None
    end_time: float | None = None
    # Provider-agnostic configuration/detection metadata (see
    # ``StandardLoggingGuardrailInformation``). Present for any guardrail that
    # populates them, not just one provider's shape.
    guardrail_id: str | None = None
    policy_template: str | None = None
    detection_method: str | None = None
    # Provider-reported billable usage counters (JSON-serialized) and the USD cost
    # priced from them by the provider hook (``guardrail_usage`` /
    # ``guardrail_cost`` on ``StandardLoggingGuardrailInformation``).
    usage_json: str | None = None
    cost: float | None = None
    # Whether ``cost`` participates in the request's billed spend (absent means
    # billed, the default; False means report-only). Mirrors
    # ``guardrail_cost_in_spend`` so trace consumers can avoid double-counting.
    cost_in_spend: bool | None = None
    # Set when the guardrail intervened/blocked or failed, so the emitter marks
    # the span ERROR — a blocking guardrail is an error outcome for that span.
    error: SpanError | None = None

    # Guardrail statuses that mean the guardrail did not pass the request through.
    _ERROR_STATUSES: ClassVar[frozenset[str]] = frozenset({"guardrail_intervened", "guardrail_failed_to_respond"})

    @classmethod
    def from_logging_entry(cls, entry: StandardLoggingGuardrailInformation) -> GuardrailSpanData:
        """Build from one ``standard_logging_guardrail_information`` entry.

        Reads the canonical, provider-agnostic ``StandardLoggingGuardrailInformation``
        keys only — no guessing at a single provider's field names. Values that are
        typed as enums or lists (e.g. ``guardrail_mode``) are normalized to a
        stable string rather than assumed to already be plain strings.
        """
        get: Final = cast(Mapping[str, object], entry).get
        status: Final = as_str(get("guardrail_status"))
        response: Final = get("guardrail_response")
        usage: Final = get("guardrail_usage")
        in_spend: Final = get("guardrail_cost_in_spend")
        error: Final = (
            SpanError(error_type=status, message=as_str(get("guardrail_action")))
            if status in cls._ERROR_STATUSES
            else None
        )
        return cls(
            guardrail_name=as_str(get("guardrail_name")) or "guardrail",
            mode=_guardrail_mode_str(get("guardrail_mode")),
            status=status,
            masked_entity_count=_total_masked_entities(get("masked_entity_count")),
            provider=as_str(get("guardrail_provider")),
            action=as_str(get("guardrail_action")),
            response_json=_json_or_none(response) if response is not None else None,
            violation_categories=as_str_tuple(get("violation_categories")) or (),
            confidence_score=as_float(get("confidence_score")),
            risk_score=as_float(get("risk_score")),
            duration=as_float(get("duration")),
            start_time=as_float(get("start_time")),
            end_time=as_float(get("end_time")),
            guardrail_id=as_str(get("guardrail_id")),
            policy_template=as_str(get("policy_template")),
            detection_method=as_str(get("detection_method")),
            usage_json=_json_or_none(usage) if usage is not None else None,
            cost=as_float(get("guardrail_cost")),
            cost_in_spend=in_spend if isinstance(in_spend, bool) else None,
            error=error,
        )


MetadataScalar = str | int | float | bool


@dataclass(frozen=True)
class ServiceSpanData:
    service_name: str
    call_type: str | None = None
    caller: str | None = None
    target: str | None = None
    error: SpanError | None = None
    # Caller-supplied attributes to stamp on the service span, passed through
    # from ``async_service_*_hook(event_metadata=...)``. The mapper owns how
    # these are namespaced: the canonical vocabulary uses ``litellm.metadata.*``
    # keys, the semconv-ai / Traceloop vocabulary uses the bare key names.
    event_metadata: Mapping[str, MetadataScalar] = field(default_factory=dict[str, MetadataScalar])

    @classmethod
    def from_payload(
        cls,
        payload: ServiceLoggerPayload,
        event_metadata: Mapping[str, object] | None = None,
    ) -> ServiceSpanData:
        # ``payload.service`` is a ``ServiceTypes(str, Enum)`` and ``error`` is
        # ``Optional[str]`` on the Pydantic model — no defensive reads needed.
        # ``event_metadata`` is sanitized: the legacy service decorators pass raw
        # call-site data (live objects, full request metadata, response headers),
        # none of which belongs on a span.
        return cls(
            service_name=payload.service.value,
            call_type=payload.call_type,
            caller=payload.caller,
            target=payload.target,
            error=SpanError(message=payload.error) if payload.error else None,
            event_metadata=sanitize_event_metadata(event_metadata),
        )


@dataclass(frozen=True)
class ProxyRequestSpanData:
    http_method: str
    route: str
    url_path: str | None = None
    status_code: int | None = None
    identity: RequestIdentity | None = None


# --- the primary LLM-call model ---------------------------------------------- #


@dataclass(frozen=True)
class ToolDefinition:
    """A single function/tool declared on a chat-completion request."""

    name: str
    description: str | None = None
    parameters_json: str | None = None  # JSON-serialized schema (str so it's an AttrValue)


@dataclass(frozen=True, slots=True)
class EmbeddingOutput:
    count: int
    dimensions: int | None

    @classmethod
    def from_response(cls, response: Mapping[str, object]) -> EmbeddingOutput | None:
        match parse_logged_response(response):
            case LoggedEmbeddingResponse(data=(first, *_) as rows):
                return cls(
                    count=len(rows), dimensions=None if isinstance(first.embedding, str) else len(first.embedding)
                )
            case (
                LoggedEmbeddingResponse()
                | LoggedChatResponse()
                | LoggedImageResponse()
                | LoggedRerankResponse()
                | LoggedTextResponse()
                | LoggedItemsResponse()
                | LoggedOtherResponse()
                | None
            ):
                return None

    def as_json(self) -> str:
        return json.dumps({"count": self.count, "dimensions": self.dimensions})


@dataclass(frozen=True)
class LLMCallSpanData:
    operation: GenAIOperation
    provider: str
    request_model: str
    response_model: str | None
    response_id: str | None
    request_params: LLMRequestParams
    usage: LLMUsage
    finish_reasons: tuple[str, ...]
    error: SpanError | None
    response_cost: float | None
    server: ServerInfo | None
    identity: RequestIdentity
    request_metadata: Mapping[str, str] = field(default_factory=lambda: _EMPTY_METADATA)
    is_streaming: bool | None = None
    cost: LLMCost = field(default_factory=LLMCost)
    tools: tuple[ToolDefinition, ...] = ()
    # Raw messages and response, needed by vendor mappers (OpenInference,
    # Langfuse, Weave) that stamp message-level attributes. ``messages_in`` is
    # the request payload; ``choices_out`` mirrors ``response.choices`` from
    # the StandardLoggingPayload. Both are tuples of immutable mappings so the
    # dataclass stays hashable and frozen.
    messages_in: tuple[Mapping[str, object], ...] = ()
    choices_out: tuple[Mapping[str, object], ...] = ()
    system_fingerprint: str | None = None
    time_to_first_chunk_seconds: float | None = None
    completion_start_seconds: float | None = None
    # The requested output modality, set only on the routes that pin one (image
    # generation, speech, transcription, OCR), and the litellm route itself, which
    # keeps routes the convention folds into one operation distinguishable.
    output_type: GenAIOutputType | None = None
    call_type: str | None = None
    request_route: str | None = None
    request_purpose: str | None = None
    trace: TraceControls = field(default_factory=TraceControls)
    session_id: str | None = None
    embedding_output: EmbeddingOutput | None = None
    promoted_metadata: Mapping[str, str] = field(default_factory=lambda: _EMPTY_METADATA)
    routing_attributes: Mapping[str, RoutingAttributeValue] = field(default_factory=lambda: MappingProxyType({}))
    cache_hit: bool | None = None
    saved_cache_cost: float | None = None
    used_client_oauth_token: bool | None = None

    @classmethod
    def from_standard_logging_payload(
        cls,
        payload: StandardLoggingPayload,
        capture_content: bool = False,
        time_to_first_chunk_seconds: float | None = None,
        completion_start_seconds: float | None = None,
        request_route: str | None = None,
        request_purpose: str | None = None,
        trace: TraceControls | None = None,
        session_id: str | None = None,
        *,
        metadata_keys: tuple[str, ...] = (),
        named_user_id: str | None = None,
        operation: GenAIOperation | None = None,
    ) -> LLMCallSpanData:
        params: Final = cast(Mapping[str, object], payload.get("model_parameters") or {})
        cache_hit: Final = as_bool(payload.get("cache_hit")) is True  # pyright: ignore[reportUnknownMemberType]  # TypedDict .get on a str key is partially unknown
        # The single parse of the request's metadata — the request-vs-provider
        # model split, the response model, api base, and identity all come from
        # here rather than being re-derived from the raw payload dicts.
        context: Final = RequestContext.from_standard_logging_payload(payload, named_user_id=named_user_id)
        metadata: Final = payload.get("metadata")
        decision: Final = metadata["routing_decision"] if metadata and "routing_decision" in metadata else None
        promoted_metadata: Final = allowlisted_metadata(context.identity.metadata, metadata_keys)
        # Normalize ``response`` to a dict once so the content/id reads below are a
        # plain ``.get`` — no repeated ``isinstance`` guards.
        raw_response: Final = payload.get("response")
        response: Final = cast(Mapping[str, object], raw_response if isinstance(raw_response, dict) else {})
        choices_out: Final = _output_choices(response)
        # ``finish_reasons`` is metadata, not content, so derive it from
        # ``choices_out`` before gating. The raw message/choice bodies are only
        # retained when content capture is enabled (see ``capture_span_content``);
        # otherwise the content-bearing mappers receive empty sequences and emit
        # no prompt/response text.
        finish_reasons: Final = _finish_reasons(choices_out)
        call_type: Final = as_str(payload.get("call_type"))
        resolved_operation: Final = operation or resolve_operation(call_type)
        embedding_output: Final = (
            EmbeddingOutput.from_response(response) if resolved_operation is GenAIOperation.EMBEDDINGS else None
        )
        cost_lookup_failed: Final = payload.get("response_cost_failure_debug_info") is not None and not cache_hit
        return cls(
            operation=resolved_operation,
            provider=resolve_provider(as_str(payload.get("custom_llm_provider"))),
            request_model=context.request_model,
            response_model=context.response_model,
            response_id=as_str(response.get("id")),
            request_params=LLMRequestParams.from_model_parameters(params),
            usage=LLMUsage.from_standard_logging_payload(payload),
            finish_reasons=finish_reasons,
            error=_parse_error(payload, capture_content=capture_content),
            response_cost=None if cost_lookup_failed else as_float(payload.get("response_cost")),
            cost=LLMCost.from_breakdown(cast("Mapping[str, object] | None", payload.get("cost_breakdown"))),
            server=None if cache_hit else ServerInfo.from_api_base(context.api_base),
            identity=context.identity,
            request_metadata=exported_request_metadata(
                {
                    "user_api_key_team_id": context.identity.team_id,
                    "user_api_key_team_alias": context.identity.team_alias,
                    **promoted_metadata,
                }
            ),
            promoted_metadata=promoted_metadata,
            is_streaming=as_bool(payload.get("stream")),
            tools=_extract_tools(params),
            messages_in=_message_dicts(payload.get("messages")) if capture_content else (),
            choices_out=choices_out if capture_content else (),
            system_fingerprint=as_str(response.get("system_fingerprint")),
            time_to_first_chunk_seconds=time_to_first_chunk_seconds,
            completion_start_seconds=completion_start_seconds,
            output_type=resolve_output_type(call_type),
            call_type=call_type or None,
            request_route=request_route or context.identity.request_route,
            request_purpose=request_purpose,
            trace=trace or TraceControls(),
            session_id=session_id or None,
            embedding_output=embedding_output if capture_content else None,
            routing_attributes=routing_decision_attributes(decision),
            cache_hit=cache_hit,
            used_client_oauth_token=(
                metadata["used_client_oauth_token"] if metadata and "used_client_oauth_token" in metadata else None
            ),
            saved_cache_cost=as_float(payload.get("saved_cache_cost")) if cache_hit else None,  # pyright: ignore[reportUnknownMemberType]  # TypedDict .get on a str key is partially unknown
        )


# --- the MCP tool-call model ------------------------------------------------- #


def _upstream_address_port(resource: str | None) -> tuple[str | None, int | None]:
    """Split a redacted MCP server origin into ``server.address`` / ``server.port``.

    ``mcp_server_resource`` is a scheme + host + port origin with userinfo, path,
    query and fragment already stripped. The port falls back to the scheme default
    when the origin omits it, because a consumer that keys a downstream dependency
    off the address renders a missing port as ``0``.

    The origin is rebuilt without its IPv6 brackets upstream, so reading the port can
    raise on an address the host check still admits: a zone-scoped ``fe80::1%25eth0``
    leaves a truthy hostname of ``fe80`` behind. Both halves are read inside the guard
    so an unparseable origin yields no address rather than propagating out of span
    construction, matching how the redactor guards the same split.
    """
    if not resource:
        return None, None
    try:
        parsed: Final = urlsplit(resource)
        hostname: Final = parsed.hostname
        port: Final = parsed.port
    except ValueError:
        return None, None
    if not hostname:
        return None, None
    default_port: Final = 443 if parsed.scheme == "https" else 80 if parsed.scheme == "http" else None
    return hostname, port or default_port


@dataclass(frozen=True)
class MCPToolCallSpanData:
    """One MCP ``tools/call`` execution, parsed from a closed request's payload.

    The proxy is an MCP *client* to the upstream server it forwards the call to,
    so this is a CLIENT span. ``arguments_json``/``result_json`` are the tool's
    input/output — sensitive content, so they're only retained when content
    capture is enabled, mirroring ``LLMCallSpanData``'s message bodies.
    """

    operation: GenAIOperation
    method: str
    tool_name: str
    server_name: str | None
    server_address: str | None
    server_port: int | None
    session_id: str | None
    arguments_json: str | None
    result_json: str | None
    error: SpanError | None
    response_cost: float | None
    identity: RequestIdentity

    @classmethod
    def from_standard_logging_payload(
        cls, payload: StandardLoggingPayload, capture_content: bool = False
    ) -> MCPToolCallSpanData:
        meta: Final = _mcp_tool_call_metadata(cast(Mapping[str, object], payload))
        address, port = _upstream_address_port(as_str(meta.get("mcp_server_resource")) or None)
        return cls(
            operation=resolve_operation(as_str(payload.get("call_type"))),
            method=MCPMethod.TOOLS_CALL.value,
            tool_name=as_str(meta.get("name")) or "",
            server_name=as_str(meta.get("mcp_server_name")),
            server_address=address,
            server_port=port,
            session_id=as_str(meta.get("mcp_session_id")),
            arguments_json=(
                _json_or_none(meta.get("arguments")) if capture_content and meta.get("arguments") is not None else None
            ),
            result_json=(
                _json_or_none(meta.get("result")) if capture_content and meta.get("result") is not None else None
            ),
            error=_parse_error(payload, capture_content=capture_content),
            response_cost=as_float(payload.get("response_cost")),
            identity=RequestContext.from_standard_logging_payload(payload).identity,
        )


_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


def _getter_of(value: object, kind: type[object]) -> SupportsGet | None:
    """The value's key reader when it is an instance of kind, else None."""
    return require_get(value) if isinstance(value, kind) else None


def _getter_or_empty(value: object, kind: type[object]) -> SupportsGet:
    """The value's key reader when it is an instance of kind, else an empty one."""
    reader: Final = _getter_of(value, kind)
    return reader if reader is not None else _NO_FIELDS


def _mcp_tool_call_metadata(payload: Mapping[str, object]) -> Mapping[str, object]:
    """The MCP gateway's tool-call metadata, which lives under
    ``StandardLoggingPayload.metadata`` (a ``StandardLoggingMetadata`` key), not
    at the payload's top level."""
    metadata: Final = _getter_of(payload.get("metadata"), Mapping)
    if metadata is None:
        return {}
    meta: Final = metadata.get("mcp_tool_call_metadata")
    return meta if isinstance(meta, Mapping) else {}


def is_mcp_tool_call(payload: Mapping[str, object]) -> bool:
    """Whether a closed request's payload is an MCP tool call rather than an LLM
    call — true when the MCP gateway stamped its tool-call metadata, or the call
    type says so on a path that hasn't populated the metadata yet."""
    return bool(_mcp_tool_call_metadata(payload)) or (payload.get("call_type") == "call_mcp_tool")


@dataclass(frozen=True)
class MCPListToolsSpanData:
    """One MCP ``tools/list`` discovery call, parsed from a closed request's payload.

    The proxy is an MCP *client* enumerating an upstream server's tools, so this is
    a CLIENT span. It carries neither ``gen_ai.operation.name`` nor ``gen_ai.tool.name``:
    the GenAI semconv sets ``execute_tool`` (and the tool name) only for tool *calls*,
    and listing executes no tool.
    """

    method: str
    session_id: str | None
    error: SpanError | None
    identity: RequestIdentity

    @classmethod
    def from_standard_logging_payload(
        cls, payload: StandardLoggingPayload, capture_content: bool = False
    ) -> MCPListToolsSpanData:
        # The list-tools logging path does not thread an MCP session id into the
        # payload (only the tool-call path stamps ``mcp_tool_call_metadata``), so
        # there is none to read here; ``mcp.session.id`` is simply omitted.
        return cls(
            method=MCPMethod.TOOLS_LIST.value,
            session_id=None,
            error=_parse_error(payload, capture_content=capture_content),
            identity=RequestContext.from_standard_logging_payload(payload).identity,
        )


def is_mcp_list_tools(payload: Mapping[str, object]) -> bool:
    """Whether a closed request's payload is an MCP ``tools/list`` discovery call
    rather than a tool call or an LLM call — true when the call type says so."""
    return payload.get("call_type") == "list_mcp_tools"


# --- service event_metadata sanitization ------------------------------------ #

# Substrings (case-insensitive) of keys that must never reach a span: secrets,
# tokens, and raw request/response dumps the legacy service decorators pass.
_SENSITIVE_METADATA_SUBSTRINGS: Final[tuple[str, ...]] = (
    "api_key",
    "token",
    "secret",
    "password",
    "cookie",
    "authorization",
    "header",
    "hidden_params",
)
# Keys that carry raw call-site internals — live objects, full kwargs/args. The
# operation name is already the span's ``call_type``, so ``function_name`` is
# redundant.
_DROP_METADATA_KEYS: Final[frozenset[str]] = frozenset({"function_kwargs", "function_args", "function_name"})
_MAX_METADATA_VALUE_LEN: Final = 1024
_MAX_METADATA_ITEMS: Final = 32


def sanitize_event_metadata(
    event_metadata: Mapping[str, object] | None,
) -> dict[str, MetadataScalar]:
    """Reduce caller-supplied ``event_metadata`` to span-safe primitive attributes.

    Keeps only primitive values (str/int/float/bool, each in its own type so a
    count stays a number) under non-sensitive keys — never ``repr()``-ing objects,
    dicts, or lists, never stamping secrets/headers, and bounding the count and
    per-string length. This is the single chokepoint: both the GenAI and legacy
    mappers read the cleaned result.
    """
    if not event_metadata:
        return {}
    clean: Final[dict[str, MetadataScalar]] = {}
    for key, value in event_metadata.items():
        if len(clean) >= _MAX_METADATA_ITEMS:
            break
        if not isinstance(key, str) or key in _DROP_METADATA_KEYS:
            continue
        lowered = key.lower()
        if any(token in lowered for token in _SENSITIVE_METADATA_SUBSTRINGS):
            continue
        # ``bool`` is a subclass of ``int``, so it's covered. Non-primitive values
        # (objects, dicts, lists) are dropped rather than stringified.
        if isinstance(value, str):
            clean[key] = value[:_MAX_METADATA_VALUE_LEN]
        elif isinstance(value, (int, float)):
            clean[key] = value
    return clean


def _json_or_none(value: object) -> str | None:
    """JSON-serialize ``value`` (already-string values pass through). ``None`` on failure."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except Exception:
        return None


class _EnumValue(Protocol):
    @property
    def value(self) -> object: ...


def _enum_value(item: _EnumValue) -> object:
    return item.value


def _guardrail_mode_str(value: object) -> str | None:
    """Normalize ``guardrail_mode`` to a stable string.

    ``guardrail_mode`` is typed as a ``GuardrailEventHooks`` enum, a list of them,
    or a ``GuardrailMode`` — not a plain string. Emit the enum *value* (e.g.
    ``"pre_call"``) rather than ``str(enum)`` (``"GuardrailEventHooks.pre_call"``),
    and join a list of modes so a guardrail that runs at multiple hooks is
    represented faithfully.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        parts: Final[list[str]] = []
        for item in iter_items(value):
            if item is None:
                continue
            part = as_str(_enum_value(item)) if isinstance(item, Enum) else as_str(item)
            if part:
                parts.append(part)
        return ",".join(parts) or None
    if isinstance(value, Enum):
        return as_str(_enum_value(value))
    return as_str(value)


def _total_masked_entities(value: object) -> int | None:
    """``masked_entity_count`` is a ``{entity_type: count}`` map — sum to a total."""
    if isinstance(value, Mapping):
        total: Final = sum(v for v in value.values() if isinstance(v, int))
        return total or None
    return as_int(value)


def _dicts(value: object) -> tuple[Mapping[str, object], ...]:
    """The dict items of ``value`` (when it's a list), as a tuple. Else empty."""
    items: Final = as_object_list(value)
    if items is None:
        return ()
    return tuple(item for item in items if isinstance(item, dict))


_OBJECTS: Final = TypeAdapter(tuple[object, ...])
_ANY_KEY_MAPPING: Final = TypeAdapter(Mapping[object, object])


def _message_dict(message: object) -> Mapping[str, object] | None:
    if isinstance(message, dict):
        return {str(key): value for key, value in _ANY_KEY_MAPPING.validate_python(message).items()}
    if not isinstance(message, BaseModel):
        return None
    try:
        return message.model_dump(mode="json", fallback=str)
    except ValueError:
        return None


def _message_dicts(value: object) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, list):
        return ()
    return tuple(message for item in _OBJECTS.validate_python(value) if (message := _message_dict(item)) is not None)


def _finish_reasons(choices: tuple[Mapping[str, object], ...]) -> tuple[str, ...]:
    """Non-empty ``finish_reason`` of each response choice."""
    return tuple(r for c in choices if (r := as_str(c.get("finish_reason"))))


class _ToolFunction(TypedDict):
    name: ReadOnly[str]
    arguments: ReadOnly[str]


class _ToolCall(TypedDict):
    id: ReadOnly[str]
    type: ReadOnly[Literal["function"]]
    function: ReadOnly[_ToolFunction]


class _AssistantMessage(TypedDict):
    role: ReadOnly[str]
    content: ReadOnly[str | None]
    refusal: ReadOnly[str | None]
    tool_calls: ReadOnly[tuple[_ToolCall, ...] | None]


class _Choice(TypedDict):
    message: ReadOnly[_AssistantMessage]
    finish_reason: ReadOnly[str | None]


_RESPONSES_TOOL_CALL_TYPES: Final = frozenset({"function_call", "custom_tool_call"})
_WEB_SEARCH_CALL: Final = TypeAdapter(ResponseFunctionWebSearch)


def _responses_choices(response: Mapping[str, object]) -> tuple[_Choice, ...]:
    """A Responses API ``output`` folded into one chat-shaped assistant choice."""
    items: Final = _dicts(response.get("output"))
    messages: Final = tuple(item for item in items if item.get("type") == "message")
    parts: Final = tuple(part for item in messages for part in _dicts(item.get("content")))
    client_tool_calls: Final = tuple(
        _responses_tool_call(item) for item in items if item.get("type") in _RESPONSES_TOOL_CALL_TYPES
    )
    tool_calls: Final = (
        *(call for item in items if (call := _claude_web_search_tool_call(item)) is not None),
        *client_tool_calls,
    )
    if not messages and not tool_calls:
        return ()
    message: Final[_AssistantMessage] = {
        "role": next((role for item in messages if (role := as_str(item.get("role")))), "assistant"),
        "content": _responses_parts_text(parts, "output_text", "text"),
        "refusal": _responses_parts_text(parts, "refusal", "refusal"),
        "tool_calls": tool_calls or None,
    }
    choice: Final[_Choice] = {
        "message": message,
        "finish_reason": _responses_finish_reason(response, bool(client_tool_calls)),
    }
    return (choice,)


def _output_choices(response: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    """The response output as chat-shaped choices; images and binary bodies become size summaries, never bytes."""
    return (
        _completion_choices(response)
        or _responses_choices(response)
        or _ocr_choices(response)
        or _transcription_choices(response)
        or _moderation_choices(response)
        or _rerank_choices(response)
        or _search_choices(response)
        or _image_choices(response)
        or _binary_choices(response)
    )


def _text_choice(content: str, finish_reason: str | None = None) -> _Choice:
    message: Final[_AssistantMessage] = {"role": "assistant", "content": content, "refusal": None, "tool_calls": None}
    return {"message": message, "finish_reason": finish_reason}


def _joined_choice(parts: tuple[str, ...]) -> tuple[_Choice, ...]:
    return (_text_choice("\n\n".join(parts)),) if parts else ()


def _text_completion_choice(choice: Mapping[str, object], text: str) -> Mapping[str, object]:
    synthesized: Final = _text_choice(text, as_str(choice.get("finish_reason")))
    merged: Final = (*choice.items(), *synthesized.items())
    return {k: v for k, v in merged if k != "text"}


def _completion_choices(response: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return tuple(
        _text_completion_choice(choice, text)
        if "message" not in choice and isinstance(text := choice.get("text"), str)
        else choice
        for choice in _dicts(response.get("choices"))
    )


def _ocr_choices(response: Mapping[str, object]) -> tuple[_Choice, ...]:
    return _joined_choice(
        tuple(text for page in _dicts(response.get("pages")) if (text := as_str(page.get("markdown"))) is not None)
    )


def _transcription_choices(response: Mapping[str, object]) -> tuple[_Choice, ...]:
    text: Final = response.get("text")
    return (_text_choice(text),) if isinstance(text, str) and text else ()


def _moderation_choices(response: Mapping[str, object]) -> tuple[_Choice, ...]:
    return _joined_choice(
        tuple(
            _moderation_verdict(flagged, result.get("categories"))
            for result in _dicts(response.get("results"))
            if isinstance(flagged := result.get("flagged"), bool)
        )
    )


def _moderation_verdict(flagged: bool, categories: object) -> str:
    if not flagged:
        return "not flagged"
    hits: Final = (
        tuple(name for name, hit in cast(Mapping[str, object], categories).items() if hit is True)
        if isinstance(categories, dict)
        else ()
    )
    return f"flagged: {', '.join(hits)}" if hits else "flagged"


def _rerank_choices(response: Mapping[str, object]) -> tuple[_Choice, ...]:
    return _joined_choice(
        tuple(
            _rerank_line(index, score, result.get("document"))
            for result in _dicts(response.get("results"))
            if (index := as_int(result.get("index"))) is not None
            if (score := as_float(result.get("relevance_score"))) is not None
        )
    )


def _rerank_line(index: int, score: float, document: object) -> str:
    text: Final = as_str((as_str_mapping(document) or {}).get("text"))
    return f"[{index}] {score}\n{text}" if text else f"[{index}] {score}"


def _search_choices(response: Mapping[str, object]) -> tuple[_Choice, ...]:
    return _joined_choice(
        tuple(
            line
            for result in _dicts(response.get("results"))
            if (line := "\n".join(part for key in ("title", "url", "snippet") if (part := as_str(result.get(key)))))
        )
    )


def _image_choices(response: Mapping[str, object]) -> tuple[_Choice, ...]:
    return _joined_choice(
        tuple(summary for item in _dicts(response.get("data")) if (summary := _image_summary(item)) is not None)
    )


def _image_summary(item: Mapping[str, object]) -> str | None:
    location: Final = _image_location(item)
    if location is None:
        return None
    revised: Final = as_str(item.get("revised_prompt"))
    return f"{revised}\n{location}" if revised else location


def _image_location(item: Mapping[str, object]) -> str | None:
    url: Final = as_str(item.get("url"))
    if url is not None:
        return url
    encoded: Final = item.get("b64_json")
    if not isinstance(encoded, str):
        return None
    return f"b64_json image ({len(encoded) * 3 // 4 - encoded[-2:].count('=')} bytes)"


def _binary_choices(response: Mapping[str, object]) -> tuple[_Choice, ...]:
    size: Final = as_int(response.get("num_bytes"))
    if size is None:
        return ()
    content_type: Final = as_str(response.get("content_type"))
    return (_text_choice(f"{content_type} ({size} bytes)" if content_type else f"{size} bytes"),)


def _responses_parts_text(parts: tuple[Mapping[str, object], ...], part_type: str, field: str) -> str | None:
    texts: Final = tuple(
        text for part in parts if part.get("type") == part_type if (text := as_str(part.get(field))) is not None
    )
    return "".join(texts) if texts else None


def _responses_tool_call(item: Mapping[str, object]) -> _ToolCall:
    custom: Final = item.get("type") == "custom_tool_call"
    function: Final[_ToolFunction] = {
        "name": as_str(item.get("name")) or "",
        "arguments": as_str(item.get("input" if custom else "arguments")) or "",
    }
    tool_call: Final[_ToolCall] = {
        "id": as_str(item.get("call_id")) or as_str(item.get("id")) or "",
        "type": "function",
        "function": function,
    }
    return tool_call


def _claude_web_search_tool_call(item: Mapping[str, object]) -> _ToolCall | None:
    if item.get("type") != "web_search_call":
        return None
    try:
        search: Final = _WEB_SEARCH_CALL.validate_python(item)
    except ValidationError:
        return None
    claude_call: Final = claude_hosted_web_tool_call(search)
    if claude_call is None:
        return None
    tool_id, name, arguments = claude_call
    return {"id": tool_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _responses_finish_reason(response: Mapping[str, object], has_tool_calls: bool) -> str | None:
    status: Final = as_str(response.get("status"))
    if status == "completed":
        return "tool_calls" if has_tool_calls else "stop"
    if status != "incomplete":
        return None
    details: Final = as_str_mapping(response.get("incomplete_details"))
    reason: Final = details.get("reason") if details is not None else None
    return "content_filter" if reason == "content_filter" else "length"


def without_prompt_text(text: str) -> str:
    return redact_prompt_leaks_in_error_string(text, REDACTED_BY_LITELLM)


def exception_event_without_prompt_text(exception: BaseException) -> Mapping[str, str]:
    return MappingProxyType(
        {
            ExceptionEvent.MESSAGE: without_prompt_text(str(exception)),
            ExceptionEvent.STACKTRACE: without_prompt_text("".join(traceback.format_exception(exception))),
        }
    )


def _parse_error(payload: StandardLoggingPayload, *, capture_content: bool = False) -> SpanError | None:
    """A ``SpanError`` for a failed request, or ``None`` on success."""
    if payload.get("status") != "failure":
        return None
    info: Final = cast(Mapping[str, object], payload.get("error_information") or {})
    provider_fields: Final = info.get("provider_specific_fields")
    serialized_provider_fields: Final = (
        json.dumps(
            provider_fields
            if capture_content
            else redact_prompt_fields_from_provider_error(provider_fields, REDACTED_BY_LITELLM),
            default=str,
        )
        if provider_fields
        else None
    )
    return SpanError(
        error_type=as_str(info.get("error_class")) or as_str(info.get("error_code")),
        message=as_str(info.get("error_message")) or as_str(payload.get("error_str")),
        code=as_str(info.get("error_code")),
        stack_trace=as_str(info.get("traceback")),
        llm_provider=as_str(info.get("llm_provider")),
        provider_specific_fields=serialized_provider_fields,
    )


def _tool_from_entry(entry: object) -> ToolDefinition | None:
    """One ``tools``/``functions`` entry → ``ToolDefinition``, or ``None`` if unusable."""
    entry_fields: Final = _getter_of(entry, dict)
    if entry_fields is None:
        return None
    fn: Final = _getter_of(entry_fields.get("function") if json_contains(entry, "function") else entry, dict)
    if fn is None:
        return None
    name: Final = as_str(fn.get("name"))
    if not name:
        return None
    params: Final = fn.get("parameters")
    parameters_json: str | None = None
    if params is not None:
        try:
            parameters_json = json.dumps(params, default=str)
        except Exception:
            parameters_json = None
    return ToolDefinition(
        name=name,
        description=as_str(fn.get("description")),
        parameters_json=parameters_json,
    )


def _extract_tools(
    model_parameters: Mapping[str, object],
) -> tuple[ToolDefinition, ...]:
    """Pull declared tools from request params (OpenAI / Anthropic shape).

    Accepts the chat-completion ``tools=[{"type":"function", "function":
    {...}}, ...]`` shape, and falls back to the ``functions=[...]`` shape.
    Returns an empty tuple when neither is present.
    """
    raw_tools = as_object_list(model_parameters.get("tools"))
    if raw_tools is None:
        raw_tools = as_object_list(model_parameters.get("functions"))  # ``functions`` shape
    if raw_tools is None:
        return ()
    return tuple(t for entry in raw_tools if (t := _tool_from_entry(entry)) is not None)
