"""
`clickhouse` logging callback: one `spend_logs` row per LiteLLM request.

Agent LLM spans join to these rows on `otel_traces.LiteLLMRequestId = spend_logs.response_id`,
so `response_id` is always the raw provider response id (cache-hit suffix stripped).
"""

import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from math import isfinite
from types import MappingProxyType
from typing import Any, Final, Protocol

from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.constants import ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY, USAGE_BASED_ROUTING_COUNTED_TOKENS_METADATA_KEY
from litellm.integrations.clickhouse.clickhouse_batch_logger import ClickHouseBatchLogger
from litellm.integrations.clickhouse.schema import SPEND_LOGS_TABLE
from litellm.integrations.clickhouse.spend_log_types import SpendLogPayload, SpendLogRecord
from litellm.integrations.custom_logger import cost_left_after_exported_failures
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.litellm_core_utils.internal_call_metadata import logged_event_key
from litellm.litellm_core_utils.llm_response_utils.get_headers import get_provider_request_id
from litellm.litellm_core_utils.sensitive_data_masker import redact_credentials_in_payload
from litellm.types.utils import StandardLoggingPayload

# litellm_logging.py rewrites cache-hit ids as f"{id}_cache_hit{time.time()}"
MILLISECONDS_PER_SECOND: Final = 1000
_CACHE_HIT_SUFFIX: Final = re.compile(r"_cache_hit[0-9.]*$")
# W3C trace context: version-traceid-parentid-flags
_TRACEPARENT: Final = re.compile(r"^[0-9a-f]{2}-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$")
_INVALID_TRACE_ID: Final = "0" * 32
_INVALID_SPAN_ID: Final = "0" * 16
TRACE_INGEST_ROUTE: Final = "/v1/traces"
_METADATA_MAPPING: Final = TypeAdapter(Mapping[str, object])
_METADATA_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_EMPTY_MAPPING: Final[Mapping[str, object]] = MappingProxyType({})
_INTERNAL_METADATA_KEYS: Final = frozenset(
    (
        "user_api_key",
        "user_api_key_auth",
        "user_api_key_budget_reservation",
        "proxy_server_request",
        ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY,
        USAGE_BASED_ROUTING_COUNTED_TOKENS_METADATA_KEY,
    )
)


class _SupportsGet(Protocol):
    def get(self, key: str, /) -> object: ...


class _SupportsItems(Protocol):
    def items(self) -> Iterable[tuple[object, object]]: ...


class _SpendLogKwargs(TypedDict, total=False, extra_items=object):
    standard_logging_object: ReadOnly[StandardLoggingPayload | None]


def _request_metadata_fields(value: object) -> Iterator[tuple[str, JsonValue]]:
    if value is None:
        return
    fields: Final = _METADATA_MAPPING.validate_python(value)
    for key, field in fields.items():
        if key in _INTERNAL_METADATA_KEYS:
            continue
        try:
            yield key, _METADATA_VALUE.validate_python(field)
        except ValidationError:
            continue


def strip_cache_hit_suffix(request_id: str) -> str:
    return _CACHE_HIT_SUFFIX.sub("", request_id)


def parse_traceparent(value: object) -> tuple[str, str]:
    """(trace_id, span_id) from a W3C `traceparent` header, or ("", "") if absent/invalid."""
    if not isinstance(value, str):
        return "", ""
    match = _TRACEPARENT.match(value.strip().lower())
    if match is None or match.group(1) == _INVALID_TRACE_ID or match.group(2) == _INVALID_SPAN_ID:
        return "", ""
    return match.group(1), match.group(2)


def _to_ms(seconds: object) -> int | None:
    return int(float(seconds) * MILLISECONDS_PER_SECOND) if isinstance(seconds, (int, float)) else None


def _int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _json(value: object) -> str:
    if value is None or value == "":
        return ""
    return value if isinstance(value, str) else json.dumps(value, default=str)


def _json_mapping(value: Mapping[str, object]) -> str:
    return _json(dict(value))


def _find_traceparent(metadata: Mapping[str, object], kwargs: Mapping[str, object]) -> tuple[str, str]:
    custom_headers: Final = metadata.get("requester_custom_headers") or _EMPTY_MAPPING
    proxy_request: Final = (
        require_attributes(kwargs.get("litellm_params") or _EMPTY_MAPPING, _SupportsGet, "get").get(
            "proxy_server_request"
        )
        or _EMPTY_MAPPING
    )
    request_headers: Final = require_attributes(proxy_request, _SupportsGet, "get").get("headers") or _EMPTY_MAPPING
    for headers in (custom_headers, request_headers):
        for name, value in require_attributes(headers, _SupportsItems, "items").items():
            if str(name).lower() == "traceparent":
                return parse_traceparent(value)
    return "", ""


def _cache_tokens(usage: _SupportsGet) -> tuple[int, int]:
    """(cache_read, cache_write) from a Usage dict: OpenAI prompt_tokens_details first, Anthropic fields as fallback."""
    details: Final = require_attributes(usage.get("prompt_tokens_details") or _EMPTY_MAPPING, _SupportsGet, "get")
    cache_read = _int(details.get("cached_tokens")) or _int(usage.get("cache_read_input_tokens"))
    cache_write = (
        _int(details.get("cache_write_tokens"))
        or _int(details.get("cache_creation_tokens"))
        or _int(usage.get("cache_creation_input_tokens"))
    )
    return cache_read, cache_write


def _request_tags(value: Sequence[object] | None) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(tag) for tag in value]


def _session_id(payload: StandardLoggingPayload | SpendLogPayload, kwargs: Mapping[str, object]) -> str:
    """Mirrors proxy `_get_session_id_for_spend_log`: explicit session id, else the payload trace id."""
    request_metadata: Final = (
        require_attributes(kwargs.get("litellm_params") or _EMPTY_MAPPING, _SupportsGet, "get").get("metadata")
        or _EMPTY_MAPPING
    )
    return str(
        payload.get("session_id")
        or require_attributes(request_metadata, _SupportsGet, "get").get("session_id")
        or payload.get("trace_id")
        or ""
    )


def _is_trace_ingest(payload: StandardLoggingPayload) -> bool:
    """OTLP exports to POST /v1/traces are not LLM requests; don't write them as spend rows."""
    return str(payload.get("call_type") or "").startswith(TRACE_INGEST_ROUTE)


def spend_log_row_from_payload(
    payload: StandardLoggingPayload | SpendLogPayload, kwargs: Mapping[str, object]
) -> SpendLogRecord:
    metadata: Mapping[str, Any] = payload.get("metadata") or MappingProxyType({})
    hidden_params: Final[Mapping[str, object]] = payload.get("hidden_params") or _EMPTY_MAPPING
    usage: Final = require_attributes(
        metadata.get("usage_object") or hidden_params.get("usage_object") or _EMPTY_MAPPING, _SupportsGet, "get"
    )
    cache_read_tokens, cache_write_tokens = _cache_tokens(usage)
    trace_id, span_id = _find_traceparent(metadata, kwargs)
    response_id: Final = str(payload.get("id") or "")
    redact = litellm.turn_off_message_logging is True
    track_end_user: Final = not litellm.disable_end_user_cost_tracking
    completion_start_ms = _to_ms(payload.get("completionStartTime"))
    response_cost: Final = payload.get("response_cost")
    unknown_success_cost: Final[bool] = payload.get("status") == "success" and kwargs.get("response_cost") is None
    spend: Final = (
        None
        if unknown_success_cost or response_cost is None or not isfinite(response_cost)
        else cost_left_after_exported_failures(payload.get("status"), kwargs, response_cost)
    )
    litellm_params: Final = _METADATA_MAPPING.validate_python(kwargs.get("litellm_params") or {})
    request_metadata: Final = (
        _EMPTY_MAPPING
        if redact
        else redact_credentials_in_payload(
            MappingProxyType(
                {
                    **dict(_request_metadata_fields(litellm_params.get("litellm_metadata"))),
                    **dict(_request_metadata_fields(litellm_params.get("metadata"))),
                }
            )
        )
    )
    return SpendLogRecord(
        request_id=logged_event_key(kwargs, response_id),
        response_id=strip_cache_hit_suffix(response_id),
        provider_request_id=(
            get_provider_request_id(kwargs.get("response_headers"))
            or get_provider_request_id(hidden_params.get("additional_headers"))
            or ""
        ),
        litellm_call_id=payload.get("litellm_call_id") or "",
        call_type=payload.get("call_type") or "",
        api_key=metadata.get("user_api_key_hash") or "",
        key_alias=metadata.get("user_api_key_alias") or "",
        team_id=metadata.get("user_api_key_team_id") or metadata.get("team_id") or "",
        team_alias=metadata.get("user_api_key_team_alias") or metadata.get("team_alias") or "",
        organization_id=metadata.get("user_api_key_org_id") or "",
        user=metadata.get("user_api_key_user_id") or "",
        end_user=(payload.get("end_user") or metadata.get("user_api_key_end_user_id") or "") if track_end_user else "",
        model=payload.get("model") or "",
        model_group=payload.get("model_group") or "",
        model_id=payload.get("model_id") or "",
        custom_llm_provider=payload.get("custom_llm_provider") or "",
        api_base=payload.get("api_base") or "",
        spend=spend,
        prompt_tokens=_int(payload.get("prompt_tokens")),
        completion_tokens=_int(payload.get("completion_tokens")),
        total_tokens=_int(payload.get("total_tokens")),
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        start_time=_to_ms(payload.get("startTime")) or 0,
        end_time=_to_ms(payload.get("endTime")) or 0,
        completion_start_time=completion_start_ms or None,
        status=payload.get("status") or "",
        error_str=payload.get("error_str") or "",
        cache_hit=payload.get("cache_hit") is True,
        session_id=_session_id(payload, kwargs),
        trace_id=trace_id,
        span_id=span_id,
        request_tags=_request_tags(payload.get("request_tags")),
        metadata=_json_mapping(
            MappingProxyType(
                {
                    **request_metadata,
                    **metadata,
                    **({} if track_end_user else {"user_api_key_end_user_id": None}),
                }
            )
        ),
        messages="" if redact else _json(payload.get("messages")),
        response="" if redact else _json(payload.get("response")),
    )


class ClickHouseSpendLogger(ClickHouseBatchLogger):
    table = SPEND_LOGS_TABLE

    async def async_log_success_event(
        self, kwargs: _SpendLogKwargs, response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._log(kwargs)

    async def async_log_failure_event(
        self, kwargs: _SpendLogKwargs, response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._log(kwargs)

    def _log(self, kwargs: _SpendLogKwargs) -> None:
        try:
            payload = kwargs.get("standard_logging_object")
            if payload is None or _is_trace_ingest(payload):
                return
            row: Final = spend_log_row_from_payload(payload, kwargs)
            self.enqueue([dict(row)])
        except Exception as e:
            verbose_logger.exception("ClickHouseSpendLogger: failed to log request: %s", e)
